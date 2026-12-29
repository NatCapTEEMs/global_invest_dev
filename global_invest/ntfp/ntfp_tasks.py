"""NTFP GEP tasks: the NWFP value per hectare times FAO total forest, with its alternatives.

`fao_forest` and `gep_calculation` give the account's value from two tables and no raster. The
alternatives each have their own task and table: `divide_by_five_sensitivity`, the rate times the
area CWoN publishes (`cwon_forest`, `cwon_forest_comparison`), the rate times all mapped ESA
forest (`esa_forest`, `esa_forest_sensitivity`) and the earlier valuation over accessible forest
(`accessible_forest`, `accessible_forest_valuation`).

The two forest rasters are on the account's own grid, WGS84 at 10 arcsec, the grid `ha_per_cell_10sec.tif`
defines. Accessibility is the reach grown 10 km from the road and river lines, and the forest
mask is screened by a five-year mean NDVI. The roads (`ntfp_roads_vector_path`) and rivers
(`ntfp_rivers_path`, Natural Earth 10 m centre lines) are the configured inputs. They carry the file
names the registered source code reads, and their identity with the authors' files is not verified.
The screens, thresholds and class ranges are the source module's choices, pinned by tests.

The source module works on a second grid, Mollweide at 300 m, because equal-area makes a cell
a flat 9.0 hectares. That area is already exact on the pyramid, read from ha_per_cell, and the
projection costs the map: `hb.make_path_pog` refuses a Mollweide raster, so nothing on that grid
can be published or compared with another service cell for cell.
"""
import os
from osgeo import gdal, ogr
import numpy as np

import hazelbean as hb
from global_invest import utilities

from global_invest.ntfp import ntfp_functions as nf

# The country id raster the zonal totals are keyed on, and the highest id it carries. The r250
# ids are ISO numeric codes, so they run past 250; bincount needs the ceiling, not the count.
COUNTRY_ID_MAX = 900



# The analysis grid is the account's own: WGS84 at 10 arcsec, the grid `ha_per_cell_10sec.tif`
# defines and every other service works on. A cell is about 309 m tall everywhere and
# 309*cos(latitude) m wide, so its area is not a constant and is read from `ha_per_cell` rather
# than assumed -- which is the house rule, and is exact where a fixed hectares-per-cell is not.
GTIFF_CREATION_OPTIONS = ('TILED=YES', 'COMPRESS=DEFLATE', 'BIGTIFF=YES')
# How far to grow the reach in one pass. A band takes the cell width of its own middle latitude,
# so what has to stay small is the LATITUDE the band spans, not the number of rows: half a degree
# changes cos(latitude) by under a percent below 60 degrees, and the row count that comes to
# depends on the grid. Bounding the rows as well keeps the working array a sane size.
REACHABLE_BAND_MAX_DEGREES = 0.5
REACHABLE_BAND_ROWS = 256
# Above this latitude the reach in cells runs away as cos(latitude) goes to zero, and there is
# no forest there to reach. The growth stops rather than widening without bound.
REACHABLE_MAX_LATITUDE = 84.0


BURN_STRIPE_ROWS = 4096


def burn_lines_in_stripes(vector_paths, template_path, out_path, log=None):
    """Burn line layers onto the template grid a horizontal stripe at a time.

    One RasterizeLayer call over the whole world segfaults: the target is 8.4 billion cells and
    the roads layer carries 21,438,033 features, and GDAL is asked to hold both at once. A stripe
    is bounded by construction, and the layer's spatial filter is set to the stripe's own extent
    so each pass touches only the features that fall inside it.

    The raster is created SPARSE_OK. Away from the road network most stripes write no data at
    all, and an unwritten block in a sparse GeoTIFF occupies no disk -- which is what keeps an
    8.4 GB nominal raster to a fraction of that.
    """
    log = log or hb.log
    template = gdal.Open(template_path)
    width, height = template.RasterXSize, template.RasterYSize
    transform = template.GetGeoTransform()
    target = gdal.GetDriverByName('GTiff').Create(
        out_path, width, height, 1, gdal.GDT_Byte,
        options=list(GTIFF_CREATION_OPTIONS) + ['SPARSE_OK=TRUE'])
    target.SetGeoTransform(transform)
    target.SetProjection(template.GetProjection())
    target = None                     # closed, so each stripe reopens it for update

    # A spatial filter without an index is a full sequential scan, so striping a layer of
    # 21,438,033 features would read every one of them once per stripe. Shapefiles carry their
    # index in a sidecar `.qix`, which the roads layer does not ship with; building it once here
    # turns each stripe's filter into a lookup. The file is written beside the shapefile, so a
    # second run finds it already there.
    sources = []
    for path in vector_paths:
        source = ogr.Open(path)
        if str(path).lower().endswith('.shp') and not hb.path_exists(str(path)[:-4] + '.qix'):
            log('  building a spatial index for %s' % os.path.basename(str(path)))
            layer_name = os.path.splitext(os.path.basename(str(path)))[0]
            source.ExecuteSQL('CREATE SPATIAL INDEX ON "%s"' % layer_name)
        sources.append(source)
    for row in range(0, height, BURN_STRIPE_ROWS):
        rows = min(BURN_STRIPE_ROWS, height - row)
        top = transform[3] + transform[5] * row
        bottom = transform[3] + transform[5] * (row + rows)
        stripe = gdal.Open(out_path, gdal.GA_Update)
        for source in sources:
            layer = source.GetLayer(0)
            layer.SetSpatialFilterRect(transform[0], bottom,
                                       transform[0] + transform[1] * width, top)
            gdal.RasterizeLayer(stripe, [1], layer, burn_values=[1],
                                options=['ALL_TOUCHED=TRUE'])
            layer.SetSpatialFilter(None)
        stripe = None
        if row % (BURN_STRIPE_ROWS * 4) == 0:
            log('  burned to row %d of %d' % (row, height))
    return out_path


def reachable_mask_on_pyramid(vector_paths, template_path, out_path, distance_m,
                              log=None):
    """The reachable area, grown from the road and river lines on the account's own grid.

    The source module buffers the geometries in Mollweide and burns the dissolved polygon.
    That buffer is only as round as the projection is conformal, and Mollweide is not: it holds
    area, not distance, so a nominal 10 km stretches further the further it sits from the central
    meridian. Growing the reach on the pyramid instead makes the distance explicit -- the cell
    is 309 m tall everywhere and 309*cos(latitude) m wide -- and removes the second grid.

    The growth runs a band of rows at a time, because the exact transform over the whole world
    at 10 arcsec is 8.4 billion cells. Each band takes the cell width of its own middle latitude,
    and is read with a halo deep enough to see every line that could reach into it. The world
    wraps at the antimeridian, so the halo wraps too: a road in Chukotka reaches Alaska.

    `hb.distance_transform_edt` is pygeoprocessing's, which takes one sampling distance for a
    whole raster and writes a file. The cell width here changes with latitude, so the sampling
    has to change with it, which that signature cannot express. This calls scipy's array form,
    the same transform underneath.

    Args:
        vector_paths (list): the road and river line layers, in the template's own CRS.
        template_path (str): a raster on the account's grid, for shape, transform and projection.
        out_path (str): where the 0/1 reachable mask is written.
        distance_m (float): how far from a road or river counts as reachable.
        log (callable): where progress goes.

    Returns:
        str: out_path.
    """
    import math
    from scipy import ndimage

    log = log or hb.log
    lines_path = hb.suri(out_path, 'lines')
    if not hb.path_exists(lines_path):
        # all_touched, because a road is narrower than a cell everywhere. Burning on the centre
        # rule would drop most of the network before anything was grown from it. Burned in
        # LATITUDE STRIPES, not in one call; burn_lines_in_stripes says why.
        log('  burning the road and river lines onto the grid, in stripes')
        burn_lines_in_stripes(vector_paths, template_path, lines_path, log=log)

    template = gdal.Open(template_path)
    width, height = template.RasterXSize, template.RasterYSize
    origin_y, cell_degrees = template.GetGeoTransform()[3], -template.GetGeoTransform()[5]
    metres_per_degree = 111_320.0
    cell_height_m = cell_degrees * metres_per_degree
    halo_rows = int(math.ceil(distance_m / cell_height_m))

    lines = gdal.Open(lines_path)
    target = gdal.GetDriverByName('GTiff').Create(
        out_path, width, height, 1, gdal.GDT_Byte, options=list(GTIFF_CREATION_OPTIONS))
    target.SetGeoTransform(template.GetGeoTransform())
    target.SetProjection(template.GetProjection())
    band = target.GetRasterBand(1)

    band_rows = max(1, min(REACHABLE_BAND_ROWS,
                           int(REACHABLE_BAND_MAX_DEGREES / cell_degrees)))
    for row in range(0, height, band_rows):
        rows = min(band_rows, height - row)
        top = max(0, row - halo_rows)
        bottom = min(height, row + rows + halo_rows)
        latitude = origin_y - (row + rows / 2.0) * cell_degrees
        cell_width_m = cell_height_m * max(math.cos(math.radians(
            min(abs(latitude), REACHABLE_MAX_LATITUDE))), 1e-6)
        halo_cols = min(int(math.ceil(distance_m / cell_width_m)), width // 2)

        block = lines.GetRasterBand(1).ReadAsArray(0, top, width, bottom - top) > 0
        # The world wraps, so the halo is taken from the far edge rather than padded with
        # emptiness, which would make every cell near the antimeridian unreachable.
        wrapped = np.concatenate(
            [block[:, width - halo_cols:], block, block[:, :halo_cols]], axis=1)
        distance = ndimage.distance_transform_edt(
            ~wrapped, sampling=(cell_height_m, cell_width_m))
        reachable = (distance <= distance_m)[:, halo_cols:halo_cols + width]
        band.WriteArray(reachable[row - top:row - top + rows].astype('uint8'), 0, row)
        if row % (band_rows * 32) == 0:
            log('  grown to row %d of %d' % (row, height))
    band.FlushCache()
    target = None
    return out_path


def assert_raster_has_data(path, label, log=None):
    """Three spread rows of a freshly built raster must hold data, or the builder failed silently.

    A broken environment makes gdal.Warp and RasterizeLayer write empty rasters WITH exit 0, and
    the existence guard then caches them. Sampling at the moment of writing turns a six-minute
    run over empty tiles into an immediate failure that names the artifact.
    """
    log = log or hb.log
    ds = gdal.Open(path)
    height, width = ds.RasterYSize, ds.RasterXSize
    band = ds.GetRasterBand(1)
    ndv = band.GetNoDataValue()
    found = 0
    for row in (height // 4, height // 2, (3 * height) // 4):
        a = band.ReadAsArray(0, row, width, 1)
        valid = a != ndv if ndv is not None else a != 0
        found += int(valid.sum())
    if not found:
        raise RuntimeError('%s came out EMPTY at %s: the builder failed silently. Delete the '
                           'file and check the GDAL/PROJ environment.' % (label, path))
    log('  %s: %d valid cells in three sampled rows' % (label, found))


def rasterize_polygon_to_grid(vector_path, reference_raster_path, out_path,
                              attribute=None, output_type=gdal.GDT_Byte, all_touched=False,
                              append=False):
    """Burn a vector layer onto the reference grid, as a 0/1 mask or as one attribute's value.

    Args:
        vector_path (str): the geometries, in the grid's own CRS.
        reference_raster_path (str): a raster on the analysis grid, for shape and geotransform.
        out_path (str): where the burned raster is written.
        attribute (str): the field whose value is burned. None burns 1 everywhere a geometry covers.
        output_type: the GDAL type, wide enough to hold the attribute.
        all_touched (bool): whether a cell any part of the geometry touches is burned, or only one
            whose centre it covers. Passed explicitly at every call rather than left to
            the GDAL default, because it is the rule that decides what a boundary cell counts as.
        append (bool): burn into the existing raster instead of creating one, so several layers
            land in a single mask.
    """
    if append:
        target = gdal.Open(out_path, gdal.GA_Update)
    else:
        reference = gdal.Open(reference_raster_path)
        target = gdal.GetDriverByName('GTiff').Create(
            out_path, reference.RasterXSize, reference.RasterYSize, 1, output_type,
            options=list(GTIFF_CREATION_OPTIONS))
        target.SetGeoTransform(reference.GetGeoTransform())
        target.SetProjection(reference.GetProjection())
    source = ogr.Open(vector_path)
    options = ['ALL_TOUCHED=%s' % ('TRUE' if all_touched else 'FALSE')]
    if attribute is None:
        gdal.RasterizeLayer(target, [1], source.GetLayer(0), burn_values=[1], options=options)
    else:
        gdal.RasterizeLayer(target, [1], source.GetLayer(0),
                            options=options + ['ATTRIBUTE=%s' % attribute])
    target = None
    return out_path


def warp_to_analysis_grid(src_path, out_path, template_path, resample_algorithm,
                          output_type=gdal.GDT_Float32, src_nodata=None, dst_nodata=None):
    """One raster on the account's grid, taking its projection, extent and cell size from
    `ha_per_cell_10sec.tif` rather than from the input.

    Reading them off the template is what keeps every raster the same shape so the arrays can be
    combined cell by cell. Deriving them per input can produce a country raster of all zeros or
    an NDVI raster rows short of the land cover, and neither announces itself.
    """
    template = gdal.Open(template_path)
    transform = template.GetGeoTransform()
    bounds = (transform[0], transform[3] + transform[5] * template.RasterYSize,
              transform[0] + transform[1] * template.RasterXSize, transform[3])
    warped = gdal.Warp(out_path, src_path,
                       dstSRS=template.GetProjection(),
                       xRes=transform[1], yRes=-transform[5],
                       outputBounds=bounds,
                       resampleAlg=resample_algorithm, outputType=output_type,
                       srcNodata=src_nodata, dstNodata=dst_nodata,
                       multithread=True, creationOptions=list(GTIFF_CREATION_OPTIONS))
    # Closed HERE, not left to garbage collection: gdal.Warp returns an open dataset, and a
    # crash anywhere later in the process leaves the file with unflushed blocks -- readable,
    # plausible-looking, and missing data.
    warped = None
    return out_path


ROWS_PER_BLOCK = 512


def accessible_forest_hectares_by_country(lulc_path, access_path, country_id_path,
                                          ha_per_cell_path, n_countries, ndvi_path=None):
    """Accessible forest hectares summed per country id, read in blocks.

    A cell counts when the land cover calls it forest, the reachable mask covers it, and, where
    an NDVI raster is given, it carries enough live vegetation to yield a product.

    A cell's area is READ, from `ha_per_cell_10sec.tif`, not assumed. On the account's grid it
    runs from about 9.5 hectares at the equator to nearly nothing at the poles.

    The rasters are read a few hundred rows at a time. A single band on this grid is 8.4 billion
    cells, so the five this needs cannot be held at once, and the totals accumulate across blocks
    instead.

    Args:
        lulc_path (str): land cover on the analysis grid.
        access_path (str): the reachable mask on the same grid.
        country_id_path (str): country ids on the same grid.
        ha_per_cell_path (str): the account's hectares-per-cell grid.
        n_countries (int): the highest country id, so the accumulator is long enough.
        ndvi_path (str): the NDVI on the same grid, or None to skip that screen.

    Returns:
        np.ndarray: hectares per country id, length n_countries + 1.
    """
    sources = [gdal.Open(lulc_path), gdal.Open(access_path), gdal.Open(country_id_path),
               gdal.Open(ha_per_cell_path)]
    if ndvi_path is not None:
        sources.append(gdal.Open(ndvi_path))
    shapes = {(s.RasterXSize, s.RasterYSize) for s in sources}
    if len(shapes) != 1:
        raise ValueError('the inputs are not on one grid: %s' % sorted(shapes))

    width, height = sources[0].RasterXSize, sources[0].RasterYSize
    totals = np.zeros(n_countries + 1, dtype='float64')
    for row in range(0, height, ROWS_PER_BLOCK):
        rows = min(ROWS_PER_BLOCK, height - row)
        blocks = [s.GetRasterBand(1).ReadAsArray(0, row, width, rows) for s in sources]
        forest = nf.forest_mask(blocks[0])
        if ndvi_path is not None:
            forest = nf.vegetated_forest_mask(forest, blocks[4])
        per_cell = nf.accessible_forest_hectares(forest, blocks[1] > 0, blocks[3])
        totals += nf.hectares_by_zone(per_cell, blocks[2], n_countries)
    return totals


def publish_inputs(p):
    """Every GEP task's first line: the ntfp es_config row and the data references from
    es_parameters (defaults layer -- a caller-set value prevails), the shared country
    references and the results registry."""
    utilities.hydrate_es_config(p, 'ntfp', log=hb.log)
    utilities.hydrate_es_parameters(p, 'ntfp', log=hb.log)
    utilities.initialize_country_paths(p)
    # The grid every raster here lands on, published the way coastal_carbon and terrestrial_carbon
    # publish it, so no service resolves the pyramid for itself and drifts onto a different grid.
    utilities.initialize_pyramid_paths(p)
    if not hasattr(p, 'results'):
        p.results = {}
    return p


def accessible_forest(p):
    """Forest hectares reachable from a road or river, per country, on the account's grid.

    The land cover and the NDVI are put on the grid `ha_per_cell_10sec.tif` defines, the reach is
    grown 10 km from the road and river lines, and forest is counted where it is inside that reach
    and green enough to yield a product. Every screen and threshold is the source module's; the
    grid is not, and the module docstring says why.

    Everything is read in blocks. The grid is 129,600 by 64,800, so a single band is 8.4 billion
    cells and the five this needs would not fit in memory at once.
    """
    publish_inputs(p)
    p.ntfp_accessible_forest_path = os.path.join(p.cur_dir, 'accessible_forest_ha_by_country.csv')
    # The rasters on the account grid, published for esa_forest, which counts all forest on them.
    p.ntfp_lulc_10sec_path = os.path.join(p.cur_dir, 'lulc_10sec.tif')
    p.ntfp_country_id_10sec_path = os.path.join(p.cur_dir, 'country_id_10sec.tif')
    p.ntfp_ndvi_10sec_path = (os.path.join(p.cur_dir, 'ndvi_10sec.tif')
                              if hb.path_exists(getattr(p, 'ntfp_ndvi_mean_path', None)) else None)
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_accessible_forest_path):
        hb.log('Accessible forest already computed. Skipping.')
        return

    from osgeo import gdal

    # Every raster here lands on the account's own grid, whose projection, extent and cell size
    # are read off ha_per_cell rather than declared. Nothing is reprojected into a second CRS,
    # so no vector needs reprojecting either: the boundaries, roads and rivers are already in
    # the grid's CRS and burn onto it directly.
    template_path = p.ha_per_cell_10sec_path

    # Nearest neighbour rather than dominant class: 10 arcsec is about 309 m at the equator,
    # near enough the land cover's own 300 m that there is no majority to take, and classifying
    # before or after a nearest-neighbour resample gives the same cells either way.
    lulc_path = p.ntfp_lulc_10sec_path
    if not hb.path_exists(lulc_path):
        hb.log('ntfp: putting the land cover on the account grid')
        warp_to_analysis_grid(p.gep_lulc_input_path, lulc_path, template_path, 'near',
                              output_type=gdal.GDT_Int16)
        assert_raster_has_data(lulc_path, 'land cover')

    # Countries come from the boundary polygons burned onto the grid, which is the zonal step the
    # source module takes, done once for every country at once. A cell goes to whichever polygon
    # covers its centre. Reprojecting a ready-made id raster instead would assign border and
    # coastal cells by nearest neighbour, which is a different rule.
    countries_path = p.ntfp_country_id_10sec_path
    if not hb.path_exists(countries_path):
        hb.log('ntfp: burning the country ids onto the account grid')
        # Centre rule, so a cell belongs to exactly one country. Burning every country a cell
        # touches would give a border cell to whichever country happens to be drawn last.
        # coastal_carbon builds its country id raster on the same rule.
        rasterize_polygon_to_grid(p.gdf_countries_vector_path, template_path, countries_path,
                                  attribute='iso3_r250_id', output_type=gdal.GDT_Int32,
                                  all_touched=False)
        assert_raster_has_data(countries_path, 'country ids')

    # Bilinear because NDVI is continuous, and the integer type is kept so the threshold is
    # compared in the raster's own units rather than on scaled floats.
    ndvi_path = p.ntfp_ndvi_10sec_path
    if ndvi_path is not None:
        if not hb.path_exists(ndvi_path):
            hb.log('ntfp: putting the five-year mean NDVI on the account grid')
            warp_to_analysis_grid(p.ntfp_ndvi_mean_path, ndvi_path, template_path, 'bilinear',
                                  output_type=gdal.GDT_Int16,
                                  src_nodata=nf.NDVI_NODATA, dst_nodata=nf.NDVI_NODATA)
            assert_raster_has_data(ndvi_path, 'NDVI')
    else:
        hb.log('ntfp: no NDVI raster staged, so the forest mask is the land-cover class alone.')

    access_path = os.path.join(p.cur_dir, 'reachable_10sec.tif')
    if not hb.path_exists(access_path):
        hb.log('ntfp: growing the reach %d km from the roads and rivers'
               % (nf.NTFP_ACCESS_BUFFER_M / 1000))
        reachable_mask_on_pyramid(
            [p.ntfp_roads_vector_path, p.ntfp_rivers_path],
            template_path, access_path, nf.NTFP_ACCESS_BUFFER_M, log=hb.log)
        assert_raster_has_data(access_path, 'reachable mask')

    hectares = accessible_forest_hectares_by_country(
        lulc_path, access_path, countries_path, template_path, COUNTRY_ID_MAX,
        ndvi_path=ndvi_path)
    # A zero table must fail here, not publish. Everything landing in zone 0 -- outside every
    # country -- means the country id raster is empty, which is what a boundary vector without
    # the iso3_r250_id field burns. The existence guard then caches that empty raster, so the
    # error names the file to delete rather than letting a $0 total flow into the account.
    if not hectares[1:].any():
        raise RuntimeError('accessible_forest: the zonal total is zero everywhere. One of three '
                           'rasters is empty: the country ids (%s), the NDVI (%s), or the '
                           'reachable mask (%s). Check each with gdalinfo -stats, delete the '
                           'empty one, and rerun -- the existence guard will otherwise keep '
                           'reusing it.' % (countries_path, ndvi_path, access_path))

    countries = hectares_table(p, hectares, 'accessible_forest_ha')
    hb.df_write(countries, p.ntfp_accessible_forest_path)
    hb.log(f'ntfp: {countries["accessible_forest_ha"].sum():,.0f} accessible forest hectares '
           f'over {int((countries["accessible_forest_ha"] > 0).sum())} countries')
    return True


def country_keys(p):
    """One row per country id, with its label: the keys every NTFP table is written on."""
    countries = p.df_countries[['iso3_r250_id', 'iso3_r250_label']].drop_duplicates('iso3_r250_id')
    return countries[countries['iso3_r250_id'].notna()].copy()


def hectares_table(p, hectares, column):
    """A zonal total by country id as a table on the country keys, missing past COUNTRY_ID_MAX."""
    countries = country_keys(p)
    countries[column] = [float(hectares[int(i)]) if int(i) <= COUNTRY_ID_MAX else float('nan')
                         for i in countries['iso3_r250_id']]
    return countries


def esa_forest(p):
    """All mapped ESA forest hectares per country, on the rasters accessible_forest builds.

    The forest mask is the same, ESA classes 50 to 90 with the NDVI screen, and every forest cell
    counts whether a road or river reaches it or not. It feeds esa_forest_sensitivity only.

    It reads the land cover, country ids and NDVI on the account grid from accessible_forest's
    directory, so on a machine holding only that task's table it cannot run and says so. The
    table can then be staged from a cluster run of the same call.
    """
    publish_inputs(p)
    p.ntfp_esa_forest_path = os.path.join(p.cur_dir, 'esa_forest_ha_by_country.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_esa_forest_path):
        hb.log('ESA forest already computed. Skipping.')
        return

    rasters = [p.ntfp_lulc_10sec_path, p.ntfp_country_id_10sec_path, p.ha_per_cell_10sec_path]
    if p.ntfp_ndvi_10sec_path is not None:
        rasters.append(p.ntfp_ndvi_10sec_path)
    absent = [r for r in rasters if not hb.path_exists(r)]
    if absent:
        raise RuntimeError('esa_forest needs the rasters accessible_forest builds on the account '
                           'grid, and these are not here: %s. Run accessible_forest\'s raster stage '
                           'on the cluster, or stage %s from such a run.' % (absent, p.ntfp_esa_forest_path))

    # Every forest class is above zero, so the land cover is itself a reach covering every forest
    # cell, and the call that counts accessible forest counts all of it.
    hectares = accessible_forest_hectares_by_country(
        p.ntfp_lulc_10sec_path, p.ntfp_lulc_10sec_path, p.ntfp_country_id_10sec_path,
        p.ha_per_cell_10sec_path, COUNTRY_ID_MAX, ndvi_path=p.ntfp_ndvi_10sec_path)
    if not hectares[1:].any():
        raise RuntimeError('esa_forest: the zonal total is zero everywhere. Check %s and %s.'
                           % (p.ntfp_lulc_10sec_path, p.ntfp_country_id_10sec_path))
    countries = hectares_table(p, hectares, 'esa_forest_ha')
    hb.df_write(countries, p.ntfp_esa_forest_path)
    hb.log(f'ntfp: {countries["esa_forest_ha"].sum():,.0f} ESA forest hectares '
           f'over {int((countries["esa_forest_ha"] > 0).sum())} countries')
    return True


def fao_forest(p):
    """FAO total forest per country in the base year, the area the account values.

    FAO FRA 2020 interpolated to the base year by CWoN's rule, in every country, from the copy the
    CWoN 2024 reproducibility package stages, registered in es_parameters. Hectares. A country FRA
    2020 cannot give stays missing, with no source named.
    """
    publish_inputs(p)
    p.ntfp_fao_forest_path = os.path.join(p.cur_dir, 'fao_forest_ha_by_country.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_fao_forest_path):
        hb.log('FAO forest already computed. Skipping.')
        return

    year = int(p.gep_base_year)
    fra = nf.fra_forest_area(hb.df_read(p.ntfp_fra_forest_input_path), year)
    table = nf.fao_forest_ha_by_country(country_keys(p), fra)
    hb.df_write(table, p.ntfp_fao_forest_path)
    counts = table['fao_forest_source'].fillna('none').value_counts().to_dict()
    hb.log('ntfp: FAO total forest %s ha in %d, by source %s, missing for %s'
           % (format(table['fao_forest_ha'].sum(), ',.0f'), year, counts,
              sorted(table.loc[table['fao_forest_ha'].isna(), 'iso3_r250_label'])))
    return True


def valuation_table(p, area_path, area_column, value_column, value_per_ha):
    """The rate times one area table, joined onto the shared country attributes."""
    area = hb.df_read(area_path)
    df = nf.ntfp_gep_by_country(area, value_per_ha, int(p.gep_base_year), area_column, value_column)
    df = utilities.country_attributes(p).merge(df.drop(columns=['iso3_r250_id'], errors='ignore'),
                                               on='iso3_r250_label', how='left')
    df['year'] = int(p.gep_base_year)
    hb.log('ntfp: %s %s over %d valued countries'
           % (value_column, format(df[value_column].sum(), ',.2f'), int(df[value_column].notna().sum())))
    return df


def displace_table_on_another_basis(p, table_path, area_path, area_column,
                                    value_per_ha=None, year=None):
    """Move aside a cached valuation table that does not match the current area and rate basis.

    The shared existence check reuses any table already on disk. A workspace that ran the
    valuation on another area (accessible forest or FAO FRA 2020) or on another rate adjustment
    (unadjusted versus divide-by-five) would otherwise keep it silently. The table is renamed,
    never deleted.
    """
    if not hb.path_exists(table_path) or not hb.path_exists(area_path):
        return False
    cached_df = hb.df_read(table_path)
    area_df = hb.df_read(area_path)
    if value_per_ha is not None and year is not None:
        matches = nf.table_rests_on_area_and_rates(cached_df, area_df, area_column,
                                                   value_per_ha, year)
    else:
        matches = nf.table_rests_on_area(cached_df, area_df, area_column)
    if matches:
        return False
    displaced_path = hb.rsuri(table_path, 'displaced_other_basis')
    os.rename(table_path, displaced_path)
    hb.log('ntfp: %s does not match basis %s (%s). Moved to %s and recomputing.'
           % (table_path, area_path, area_column, displaced_path))
    return True


def displace_table_on_another_area(p, table_path, area_path, area_column):
    """Backward-compatible area-only wrapper around `displace_table_on_another_basis`."""
    return displace_table_on_another_basis(p, table_path, area_path, area_column)


def gep_calculation(p):
    """GEP valuation for NTFP: exact CWoN 2024 annual flow replication.

    Multiplies CWoN 2024 published total forest area (`forest_nontimber_total_area.xlsx`) by the
    IUCN NWFP value per hectare (`nontimber_price_iucn_edited.csv`), applying `forest_nontimber.do`
    line 305 divide-by-five for `ntfp_divide_by_five_labels` (COD, MOZ, CAF). Outputs annual flow
    in 2019 USD, not capitalized wealth.
    """
    publish_inputs(p)
    value_per_ha = None
    if p.run_this:
        value_per_ha = nf.divided_rates(nf.nwfp_rate_long(hb.df_read(p.ntfp_value_per_ha_path)),
                                        p.ntfp_divide_by_five_labels, p.ntfp_divide_by_five_divisor)
        displace_table_on_another_basis(p, os.path.join(p.cur_dir, 'gep_by_country_base_year.csv'),
                                        p.ntfp_cwon_forest_path, 'cwon_forest_ha',
                                        value_per_ha=value_per_ha, year=int(p.gep_base_year))
    service_results, already_done = utilities.begin_gep_calculation(p, 'ntfp')
    if already_done:
        return

    if not p.run_this:
        return p
    df_gep = valuation_table(p, p.ntfp_cwon_forest_path, 'cwon_forest_ha', 'ntfp_gep', value_per_ha)
    hb.df_write(df_gep, service_results['gep_by_country_base_year'])
    return True


def divide_by_five_sensitivity(p):
    """FAO FRA 2020 total forest with CWoN's divide-by-five applied, as a sensitivity table.

    Reads the raw unadjusted rate table once and applies divide-by-five for
    `ntfp_divide_by_five_labels` over FAO FRA 2020 total forest (223 valued countries), isolating
    the country-coverage and six-country FRA-2010 difference relative to the main CWoN replication.
    """
    publish_inputs(p)
    p.ntfp_divide_by_five_path = os.path.join(p.cur_dir, 'gep_by_country_divide_by_five.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_divide_by_five_path):
        hb.log('Divide-by-five sensitivity already computed. Skipping.')
        return
    value_per_ha = nf.divided_rates(nf.nwfp_rate_long(hb.df_read(p.ntfp_value_per_ha_path)),
                                    p.ntfp_divide_by_five_labels, p.ntfp_divide_by_five_divisor)
    hb.df_write(valuation_table(p, p.ntfp_fao_forest_path, 'fao_forest_ha',
                                'ntfp_gep_divide_by_five', value_per_ha), p.ntfp_divide_by_five_path)
    return True


def cwon_forest(p):
    """The total forest area CWoN publishes per country in the base year.

    CWoN 2024's `forest_nontimber_total_area.xlsx`, registered in es_parameters, read as published.
    Hectares, missing wherever CWoN publishes none (151 countries in 2019). Feeds `gep_calculation`
    and `cwon_forest_comparison`.
    """
    publish_inputs(p)
    p.ntfp_cwon_forest_path = os.path.join(p.cur_dir, 'cwon_forest_ha_by_country.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_cwon_forest_path):
        hb.log('CWoN forest already computed. Skipping.')
        return

    import pandas as pd

    year = int(p.gep_base_year)
    cwon = nf.cwon_forest_area(pd.read_excel(p.ntfp_cwon_forest_area_input_path), year)
    table = nf.cwon_forest_ha_by_country(country_keys(p), cwon)
    hb.df_write(table, p.ntfp_cwon_forest_path)
    hb.log('ntfp: CWoN total forest %s ha in %d over %d countries'
           % (format(table['cwon_forest_ha'].sum(), ',.0f'), year, int(table['cwon_forest_ha'].notna().sum())))
    return True


def cwon_forest_comparison(p):
    """Unadjusted published rates times CWoN total forest area, as a rate-adjustment sensitivity.

    Applies the raw unadjusted IUCN rates over CWoN's published total forest area (149 valued
    countries). Isolates the effect of CWoN's `forest_nontimber.do` line 305 divide-by-five rule on
    COD, MOZ and CAF relative to the main account.
    """
    publish_inputs(p)
    p.ntfp_cwon_forest_comparison_path = os.path.join(p.cur_dir, 'gep_by_country_cwon_forest.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_cwon_forest_comparison_path):
        hb.log('CWoN forest comparison already computed. Skipping.')
        return
    value_per_ha = nf.nwfp_rate_long(hb.df_read(p.ntfp_value_per_ha_path))
    hb.df_write(valuation_table(p, p.ntfp_cwon_forest_path, 'cwon_forest_ha',
                                'ntfp_gep_cwon_forest', value_per_ha), p.ntfp_cwon_forest_comparison_path)
    return True


def esa_forest_sensitivity(p):
    """The rate times all mapped ESA forest, as a sensitivity on the area source.

    The same rate over the land cover's own forest rather than FAO's statistics. It separates
    what the area source does from what accessibility does.
    """
    publish_inputs(p)
    p.ntfp_esa_forest_sensitivity_path = os.path.join(p.cur_dir, 'gep_by_country_esa_forest.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_esa_forest_sensitivity_path):
        hb.log('ESA forest sensitivity already computed. Skipping.')
        return
    value_per_ha = nf.nwfp_rate_long(hb.df_read(p.ntfp_value_per_ha_path))
    hb.df_write(valuation_table(p, p.ntfp_esa_forest_path, 'esa_forest_ha',
                                'ntfp_gep_esa_forest', value_per_ha), p.ntfp_esa_forest_sensitivity_path)
    return True


def accessible_forest_valuation(p):
    """The rate times accessible forest, kept for comparison.

    The source module's own valuation, and the write-up's of 17 November 2026. The source report
    averages the rate over all forest and multiplies by FAO total forest, so the rate over accessible
    forest only counts access a second time if non-service forest enters that average as zero.
    """
    publish_inputs(p)
    p.ntfp_accessible_forest_valuation_path = os.path.join(p.cur_dir, 'gep_by_country_accessible_forest.csv')
    if not p.run_this:
        return
    if hb.path_exists(p.ntfp_accessible_forest_valuation_path):
        hb.log('Accessible forest valuation already computed. Skipping.')
        return
    value_per_ha = nf.nwfp_rate_long(hb.df_read(p.ntfp_value_per_ha_path))
    hb.df_write(valuation_table(p, p.ntfp_accessible_forest_path, 'accessible_forest_ha',
                                'ntfp_gep_accessible_forest', value_per_ha),
                p.ntfp_accessible_forest_valuation_path)
    return True


def gep_result(p):
    """Render the results report(s). Shared implementation in utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.render_service_results(p)
