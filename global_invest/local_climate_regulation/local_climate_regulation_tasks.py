"""Local-climate-regulation GEP tasks.

The account basis is the es_parameters row local_climate_regulation_account_basis. The shipped
value, imported_final, carries the author's delivered country table. written_method computes the
service from the rasters as the written method states it; its three upstream tasks do nothing
under imported_final, so the tree is the same for both bases.
"""
import json
import os

import numpy as np
import pandas as pd
import hazelbean as hb
from global_invest import utilities
from global_invest.local_climate_regulation import local_climate_regulation_functions as lc

# The author's stitched GSHTD files mark missing cells with absolute zero in Celsius.
TEMPERATURE_ABSOLUTE_ZERO_TOLERANCE_C = 1e-3
# Columns of the World Bank Doing Business electricity price workbook.
PRICE_COUNTRY_COLUMN = 'Economy ISO3'
PRICE_YEAR_COLUMN = 'Year'
# The price column and its unit are es_parameters rows, because copies of the workbook label the
# same 2019 values differently ('Price' with a cents note, or 'Price (Nominal USD cents per kWh)').
PRICE_UNIT_DIVISORS = {'usd_cents_per_kwh': 100.0, 'usd_per_kwh': 1.0}
# How a source states each unit, lower-cased. 'usd cents per kwh' never contains 'usd per kwh'.
PRICE_UNIT_DECLARATIONS = {'usd_cents_per_kwh': ('cents per kwh',), 'usd_per_kwh': ('usd per kwh', 'usd/kwh', '$/kwh')}


def declared_price_units(raw):
    """The price units a workbook states in its column names or in the text cells of its first
    five rows, as keys of PRICE_UNIT_DIVISORS. Empty when it states none."""
    texts = [str(c) for c in raw.columns] + [str(v) for v in raw.head(5).to_numpy().ravel() if isinstance(v, str)]
    found = set()
    for text in texts:
        lowered = ' '.join(text.lower().split())
        for unit, phrases in PRICE_UNIT_DECLARATIONS.items():
            if any(phrase in lowered for phrase in phrases):
                found.add(unit)
    return found
MONTHS = list(range(1, 13))
# Rows of a temperature raster read at once by the country mean.
TEMPERATURE_BLOCK_ROWS = 512
# Largest in-memory country zone raster the country mean may allocate (2 bytes a pixel).
ZONE_RASTER_MAX_BYTES = 3 * 2 ** 30


def code_fingerprint():
    """The science and task modules' content, so a cached table made by other code is refused."""
    return {'functions': utilities.file_fingerprint(lc.__file__),
            'tasks': utilities.file_fingerprint(os.path.abspath(__file__))}


def selected_countries(p):
    """The optional country list (local_climate_regulation_countries), upper-cased, or None for all."""
    countries = getattr(p, 'local_climate_regulation_countries', None)
    if countries in (None, ''):
        return None
    if isinstance(countries, str):
        countries = [countries]
    return sorted({str(c).strip().upper() for c in countries})


def publish_inputs(p):
    """Every GEP task's first line: the local_climate_regulation es_config row and the data
    reference from es_parameters (defaults layer -- a caller-set value prevails), the shared
    country references and the results registry."""
    utilities.hydrate_es_config(p, 'local_climate_regulation', log=hb.log)
    utilities.hydrate_es_parameters(p, 'local_climate_regulation', log=hb.log)
    utilities.initialize_country_paths(p)
    if not hasattr(p, 'results'):
        p.results = {}
    return p


def account_basis(p):
    """The configured account basis, refused unless it is one this module knows."""
    basis = getattr(p, 'local_climate_regulation_account_basis', None)
    if basis not in lc.ACCOUNT_BASES:
        raise ValueError('local_climate_regulation_account_basis is %r; it must be one of %s'
                         % (basis, lc.ACCOUNT_BASES))
    return basis


def require_parameters(p, names, purpose):
    """Raise naming every listed es_parameters row that is blank, so a run stops before work."""
    missing = [n for n in names if getattr(p, n, None) in (None, '')]
    if missing:
        raise ValueError('%s needs these es_parameters rows filled: %s' % (purpose, ', '.join(missing)))


def temperature_paths(p):
    """The 12 monthly temperature rasters, from the directory and file-name template rows."""
    directory = p.get_path(p.local_climate_regulation_temperature_dir)
    return [os.path.join(directory, p.local_climate_regulation_temperature_file_template.format(month=m))
            for m in MONTHS]


def population_paths(p, countries):
    """The population raster for each country: one file for all (local_climate_regulation_population_path)
    or one file per country from a directory and a template with {iso3} or {iso3_lower}.

    Returns:
        str | dict: the single path, or {iso3: path} for the countries given.
    """
    single = getattr(p, 'local_climate_regulation_population_path', None)
    if single not in (None, ''):
        return p.get_path(single)
    require_parameters(p, ['local_climate_regulation_population_dir',
                           'local_climate_regulation_population_file_template'], 'Per-country population')
    directory = p.get_path(p.local_climate_regulation_population_dir)
    return {c: os.path.join(directory, p.local_climate_regulation_population_file_template.format(
        iso3=c, iso3_lower=c.lower())) for c in countries}


def read_temperature_c(band, nodata, x_offset, y_offset, width, height):
    """A Celsius window decoded with band scale/offset after masking raw nodata.

    It does not check the unit. A window can hold cells the method does not use, so each caller
    checks only the cells it selects: country cells in the country step, sampled cells in the
    urban step.
    """
    values = band.ReadAsArray(int(x_offset), int(y_offset), int(width), int(height)).astype(float)
    if nodata is not None and np.isfinite(nodata):
        values[values == nodata] = np.nan
    scale = band.GetScale()
    offset = band.GetOffset()
    values = values * (1.0 if scale is None else scale) + (0.0 if offset is None else offset)
    values[np.isclose(values, -273.15, atol=TEMPERATURE_ABSOLUTE_ZERO_TOLERANCE_C)] = np.nan
    return values


def same_crs(first, second):
    """Whether two spatial references are the same system, whatever the axis order each layer
    reports (a GeoPackage in EPSG:4326 reports latitude first, a GeoTIFF longitude first)."""
    return bool(first.IsSame(second, ['IGNORE_DATA_AXIS_TO_SRS_AXIS_MAPPING=YES']))


def read_urban_country_correspondence(path):
    """Urban area id -> account country for urban areas whose source country label is not an
    account country (GUPPD's XCA polygons). Columns urban_id, original_iso, account_iso.

    The source label and geometry stay as they are. Only the country an area is aggregated to,
    and whose population raster it reads, changes. Duplicate ids, blank or malformed account
    labels, and an id mapped to its own source label are refused.

    Returns:
        dict: {urban_id: (original_iso, account_iso)}, upper-cased labels.
    """
    table = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    for column in ('urban_id', 'original_iso', 'account_iso'):
        if column not in table.columns:
            raise ValueError('%s has no %s column' % (path, column))
    table = table.apply(lambda c: c.str.strip())
    if table['urban_id'].isna().any() or table['urban_id'].duplicated().any():
        raise ValueError('%s has blank or duplicate urban ids' % path)
    account = table['account_iso'].str.upper()
    if account.isna().any() or not account.str.fullmatch('[A-Z]{3}').all():
        raise ValueError('%s has a blank or malformed account country' % path)
    original = table['original_iso'].str.upper()
    if (original == account).any():
        raise ValueError('%s maps an urban area to its own source label' % path)
    return {u: (o, a) for u, o, a in zip(table['urban_id'], original, account)}


def urban_geometries(urban_areas_path, layer_name, id_field, country_field, countries=None, correspondence=None):
    """One geometry per urban area id (the union of its polygons) and its country label.

    Args:
        countries (list | None): keep only urban areas in these country labels (after the
            correspondence); None keeps all.
        correspondence (dict | None): {urban_id: (original_iso, account_iso)} from
            read_urban_country_correspondence. A mapped area is labelled with its account
            country. Every area whose source label is a mapped source label must be listed, so
            no such area is ever pooled under the source label, and every listed id must be
            found with the stated source label.
    """
    from osgeo import ogr
    correspondence = correspondence or {}
    mapped_sources = {original for original, _ in correspondence.values()}
    source = ogr.Open(urban_areas_path)
    layer = source.GetLayerByName(layer_name) if layer_name else source.GetLayer(0)
    if layer is None:
        raise ValueError('no layer %r in %s' % (layer_name, urban_areas_path))
    keep = None if countries is None else set(countries)
    geometries, countries_by_area, skipped = {}, {}, 0
    seen_mapped = set()
    for feature in layer:
        country = str(feature.GetField(country_field)).strip().upper()
        area_id = str(feature.GetField(id_field))
        if area_id in correspondence:
            original, account = correspondence[area_id]
            if country != original:
                raise ValueError('urban area %s has source label %s, not the %s the correspondence states'
                                 % (area_id, country, original))
            seen_mapped.add(area_id)
            country = account
        elif country in mapped_sources:
            raise ValueError('urban area %s has source label %s but no account country in the correspondence'
                             % (area_id, country))
        if keep is not None and country not in keep:
            continue
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            skipped += 1
            continue
        if area_id in countries_by_area and countries_by_area[area_id] != country:
            raise ValueError('urban area %s spans countries %s and %s' % (area_id, countries_by_area[area_id], country))
        countries_by_area[area_id] = country
        geometries[area_id] = geometry.Clone() if area_id not in geometries else \
            geometries[area_id].Union(geometry)
    unknown = sorted(set(correspondence) - seen_mapped)
    if unknown:
        raise ValueError('correspondence ids not found in %s: %s' % (urban_areas_path, unknown))
    spatial_reference = layer.GetSpatialRef().Clone()
    return geometries, countries_by_area, skipped, spatial_reference


def calculate_cooling_by_urban_area(urban_areas_path, layer_name, id_field, country_field,
                                    population, monthly_temperature_paths, output_path, countries=None,
                                    correspondence=None):
    """Equation (1) and the person-weighted CDD reduction for every urban area and month.

    The population grid is the reference. Each urban area is rasterized onto it (a pixel belongs
    to the area when its centre lies inside, GDAL's default), and each month's temperature is
    sampled at those pixel centres from the temperature grid. One row per urban area and month.

    Calculate each supplied urban area independently, then aggregate its savings as specified
    by the method. Retain the whole polygon for T_max; do not impose first-id ownership or split
    people between polygons. Report repeated pixel assignments and positive population as a
    diagnostic, not as proof of unique beneficiary coverage. Counts refer to earlier polygons
    on the same population raster and are repeated across monthly rows, not additive over months.

    Args:
        population (str | dict): one population raster, or {iso3: raster} per country.
        countries (list | None): value only these country labels; None values all.
        correspondence (dict | None): urban area id -> (source label, account country), see
            urban_geometries. The output keeps the source label in source_country_label.
    """
    from osgeo import gdal, ogr, osr
    temperature_rasters = [gdal.Open(path) for path in monthly_temperature_paths]
    for path, raster in zip(monthly_temperature_paths, temperature_rasters):
        if raster is None:
            raise FileNotFoundError(path)
    temperature_gt = temperature_rasters[0].GetGeoTransform()
    temperature_size = (temperature_rasters[0].RasterYSize, temperature_rasters[0].RasterXSize)
    temperature_srs = osr.SpatialReference(wkt=temperature_rasters[0].GetProjection())
    for path, raster in zip(monthly_temperature_paths, temperature_rasters):
        if raster.GetGeoTransform() != temperature_gt or \
                (raster.RasterYSize, raster.RasterXSize) != temperature_size:
            raise ValueError('%s is not on the grid of the January temperature raster' % path)
        if not same_crs(osr.SpatialReference(wkt=raster.GetProjection()), temperature_srs):
            raise ValueError('%s is not in the January temperature raster\'s coordinate system' % path)

    geometries, area_countries, skipped, urban_srs = urban_geometries(
        urban_areas_path, layer_name, id_field, country_field, countries, correspondence)
    source_label = {a: (correspondence or {}).get(a, (c, c))[0] for a, c in area_countries.items()}
    hb.log('Urban areas: %d ids, %d features without geometry skipped.' % (len(geometries), skipped))
    if isinstance(population, dict):
        missing = sorted({c for c in area_countries.values() if not hb.path_exists(population.get(c))})
        if missing:
            raise FileNotFoundError('no population raster for: %s' % missing)

    opened = {}

    def population_grid(country):
        path = population[country] if isinstance(population, dict) else population
        if path not in opened:
            raster = gdal.Open(path)
            if raster is None:
                raise FileNotFoundError(path)
            srs = osr.SpatialReference(wkt=raster.GetProjection())
            if not same_crs(srs, temperature_srs):
                raise ValueError('%s is not in the temperature rasters\' coordinate system' % path)
            if not same_crs(urban_srs, srs):
                raise ValueError('the urban areas are not in the coordinate system of %s' % path)
            band = raster.GetRasterBand(1)
            hb.log('Population raster %s: %d x %d pixels.' % (path, raster.RasterXSize, raster.RasterYSize))
            opened[path] = dict(raster=raster, band=band, nodata=band.GetNoDataValue(),
                                gt=raster.GetGeoTransform(), path=path)
        return opened[path]

    def pixel_window(area_id):
        grid = population_grid(area_countries[area_id])
        gt, raster = grid['gt'], grid['raster']
        min_x, max_x, min_y, max_y = geometries[area_id].GetEnvelope()
        col_0 = max(int(np.floor((min_x - gt[0]) / gt[1])), 0)
        col_1 = min(int(np.ceil((max_x - gt[0]) / gt[1])), raster.RasterXSize)
        row_0 = max(int(np.floor((max_y - gt[3]) / gt[5])), 0)
        row_1 = min(int(np.ceil((min_y - gt[3]) / gt[5])), raster.RasterYSize)
        return grid['path'], col_0, col_1, row_0, row_1

    rows = []
    memory_driver = gdal.GetDriverByName('MEM')
    ordered_ids = sorted(geometries)
    # Overlap check without a whole-raster owner array (a 100 m tile of a large country has
    # billions of pixels). Two areas can share a population pixel only if their pixel windows on
    # the same raster intersect, so only those areas keep their selected pixel indices, and each
    # is compared with its earlier window neighbours only.
    windows = {area_id: pixel_window(area_id) for area_id in ordered_ids}
    position_of = {area_id: position for position, area_id in enumerate(ordered_ids, start=1)}
    neighbours = {area_id: [] for area_id in ordered_ids}
    by_path = {}
    for area_id, (path, col_0, col_1, row_0, row_1) in windows.items():
        if col_1 > col_0 and row_1 > row_0:
            by_path.setdefault(path, []).append((col_0, col_1, row_0, row_1, area_id))
    for items in by_path.values():
        items.sort()
        active = []
        for col_0, col_1, row_0, row_1, area_id in items:
            active = [a for a in active if a[1] > col_0]
            for other in active:
                if other[2] < row_1 and row_0 < other[3]:
                    first, second = sorted((area_id, other[4]), key=position_of.get)
                    neighbours[second].append(first)
            active.append((col_0, col_1, row_0, row_1, area_id))
    has_neighbour = {a for a, n in neighbours.items() if n} | {b for n in neighbours.values() for b in n}
    claimed = {}
    for position, area_id in enumerate(ordered_ids, start=1):
        geometry = geometries[area_id]
        grid = population_grid(area_countries[area_id])
        population_raster, population_gt = grid['raster'], grid['gt']
        _, col_0, col_1, row_0, row_1 = windows[area_id]
        width, height = col_1 - col_0, row_1 - row_0
        shared = set()
        if width <= 0 or height <= 0:
            inside = np.zeros((0, 0), bool)
            population_values = np.zeros((0, 0))
        else:
            window_gt = (population_gt[0] + col_0 * population_gt[1], population_gt[1], 0.0,
                         population_gt[3] + row_0 * population_gt[5], 0.0, population_gt[5])
            mask = memory_driver.Create('', width, height, 1, gdal.GDT_Byte)
            mask.SetGeoTransform(window_gt)
            mask.SetProjection(population_raster.GetProjection())
            vector = ogr.GetDriverByName('Memory').CreateDataSource('')
            # No spatial reference on the in-memory layer: the systems are already checked to be
            # the same, and leaving it off keeps GDAL from transforming (or swapping) coordinates.
            layer = vector.CreateLayer('area')
            feature = ogr.Feature(layer.GetLayerDefn())
            feature.SetGeometry(geometry)
            layer.CreateFeature(feature)
            gdal.PushErrorHandler('CPLQuietErrorHandler')   # the absent reference is deliberate
            try:
                gdal.RasterizeLayer(mask, [1], layer, burn_values=[1])
            finally:
                gdal.PopErrorHandler()
            inside = mask.ReadAsArray().astype(bool)
            if area_id in has_neighbour:
                local_rows, local_cols = np.nonzero(inside)
                flat = (local_rows + row_0).astype(np.int64) * population_raster.RasterXSize + (local_cols + col_0)
                shared_with, shared = [], set()
                for other in neighbours[area_id]:
                    common = np.intersect1d(flat, claimed.get(other, np.zeros(0, np.int64)), assume_unique=True)
                    if common.size:
                        shared_with.append(other)
                        shared.update(common.tolist())
                claimed[area_id] = flat
            population_values = grid['band'].ReadAsArray(col_0, row_0, width, height).astype(float)
            if grid['nodata'] is not None:
                population_values[population_values == grid['nodata']] = np.nan
        repeated_population = 0.0
        repeated_positive_pixels = 0
        if shared:
            shared_flat = np.fromiter(shared, dtype=np.int64)
            shared_rows = shared_flat // population_raster.RasterXSize - row_0
            shared_cols = shared_flat % population_raster.RasterXSize - col_0
            shared_values = population_values[shared_rows, shared_cols]
            positive = np.isfinite(shared_values) & (shared_values > 0)
            repeated_positive_pixels = int(positive.sum())
            repeated_population = float(shared_values[positive].sum())
        rows_index, cols_index = np.nonzero(inside)
        source_rows, source_cols = lc.nearest_source_indices(
            population_gt, rows_index + row_0, cols_index + col_0, temperature_gt)
        on_grid = (source_rows >= 0) & (source_rows < temperature_size[0]) & \
                  (source_cols >= 0) & (source_cols < temperature_size[1])
        for month, raster in zip(MONTHS, temperature_rasters):
            temperature = np.full(inside.shape, np.nan)
            if on_grid.any():
                r0, r1 = source_rows[on_grid].min(), source_rows[on_grid].max() + 1
                c0, c1 = source_cols[on_grid].min(), source_cols[on_grid].max() + 1
                band = raster.GetRasterBand(1)
                window = read_temperature_c(band, band.GetNoDataValue(), c0, r0, c1 - c0, r1 - r0)
                sampled = window[source_rows[on_grid] - r0, source_cols[on_grid] - c0]
                lc.validate_temperature_c(sampled, '%s month %d' % (area_id, month))   # the cells this area uses
                temperature[rows_index[on_grid], cols_index[on_grid]] = sampled
            result = lc.urban_area_month_cooling(temperature, population_values, inside)
            rows.append(dict(urban_area_id=area_id, iso3_r250_label=area_countries[area_id], month=month,
                             source_country_label=source_label[area_id],
                             overlap_pixels_with_prior_areas=len(shared),
                             overlap_positive_population_pixels=repeated_positive_pixels,
                             overlap_population_assignments=repeated_population, **result))
    out = pd.DataFrame(rows, columns=['urban_area_id', 'iso3_r250_label', 'month', 't_max_c',
                                      'cdd_person_reduction', 'population', 'population_with_temperature',
                                      'pixels', 'valid_population_pixels', 'source_country_label',
                                      'overlap_pixels_with_prior_areas', 'overlap_positive_population_pixels',
                                      'overlap_population_assignments'])
    utilities.write_csv(out, output_path)
    return out


def cooling_by_urban_area(p):
    """Per urban area and month: the hottest pixel, and people times the CDD reduction to it.

    The task's table depends on the rasters and the urban areas only, never on the gradient or
    the prices, so those can change without repeating the raster work. A table made from other
    inputs is refused rather than silently reused or overwritten.
    """
    publish_inputs(p)
    p.lcr_cooling_by_urban_area_month_path = os.path.join(p.cur_dir, 'cooling_by_urban_area_month.csv')
    if not p.run_this:
        return p
    if account_basis(p) != 'written_method':
        hb.log('local_climate_regulation_account_basis is imported_final; no raster work.')
        return p
    require_parameters(p, ['local_climate_regulation_urban_areas_path', 'local_climate_regulation_urban_areas_layer',
                           'local_climate_regulation_urban_id_field', 'local_climate_regulation_urban_country_field',
                           'local_climate_regulation_temperature_dir',
                           'local_climate_regulation_temperature_file_template'], 'The written-method raster step')
    monthly = temperature_paths(p)
    output = p.lcr_cooling_by_urban_area_month_path
    countries = selected_countries(p)
    correspondence_path = getattr(p, 'local_climate_regulation_urban_country_correspondence_path', None)
    correspondence = None if correspondence_path in (None, '') else \
        read_urban_country_correspondence(p.get_path(correspondence_path))
    _, area_countries, _, _ = urban_geometries(
        p.local_climate_regulation_urban_areas_path, p.local_climate_regulation_urban_areas_layer,
        p.local_climate_regulation_urban_id_field, p.local_climate_regulation_urban_country_field, countries,
        correspondence)
    population = population_paths(p, sorted(set(area_countries.values())))
    population_inputs = {'population': utilities.file_fingerprint(population, content=False)} \
        if isinstance(population, str) else \
        {'population_%s' % c: utilities.file_fingerprint(path, content=False) for c, path in population.items()}
    signature = {
        'settings': {name: getattr(p, name) for name in (
            'local_climate_regulation_urban_areas_layer', 'local_climate_regulation_urban_id_field',
            'local_climate_regulation_urban_country_field', 'local_climate_regulation_temperature_file_template')},
        'inputs': dict(
            {'urban_areas': utilities.file_fingerprint(p.local_climate_regulation_urban_areas_path)},
            **population_inputs,
            **{'temperature_%02d' % m: utilities.file_fingerprint(path, content=False)
               for m, path in zip(MONTHS, monthly)})}
    if correspondence is not None:   # only when used, so tables made without one keep their signature
        signature['inputs']['urban_country_correspondence'] = utilities.file_fingerprint(p.get_path(correspondence_path))
    # Under settings, because utilities.outputs_reuse_reason compares only settings and inputs:
    # a top-level key is recorded but never checked.
    signature['settings']['code'] = code_fingerprint()
    signature['settings']['countries'] = countries
    signature['settings']['equation'] = [lc.ROXON_FLOOR_F, lc.ROXON_BREAK_F, lc.ROXON_BLEND_WINDOW_F,
                                         lc.ROXON_POWER_COEFFICIENT, lc.ROXON_POWER_EXPONENT,
                                         lc.ROXON_LINEAR_SLOPE, lc.ROXON_LINEAR_INTERCEPT_F]
    signature_path = os.path.join(p.cur_dir, 'cooling_by_urban_area_signature.json')
    reason = utilities.outputs_reuse_reason([output], signature, signature_path)
    if reason is None:
        hb.log('Reusing %s: its recorded inputs are the ones in force.' % output)
        return p
    if hb.path_exists(output):
        raise ValueError('%s cannot be reused: %s. Run in a new project folder.' % (output, reason))
    calculate_cooling_by_urban_area(
        p.local_climate_regulation_urban_areas_path, p.local_climate_regulation_urban_areas_layer,
        p.local_climate_regulation_urban_id_field, p.local_climate_regulation_urban_country_field,
        population, monthly, output, countries, correspondence)
    utilities.write_outputs_signature(signature, signature_path)
    return p


def calculate_country_month_temperature(countries_vector_path, monthly_temperature_paths, output_path):
    """Mean monthly temperature per account country: the plain pixel mean over the country's
    polygons, the predictor the author's v03 calculate_mc builds.

    The countries are rasterized once onto the temperature grid (a pixel belongs to the country
    whose polygon holds its centre, so a pixel counts for one country only), then each month is
    read in row blocks. The band nodata and the absolute-zero marker are both missing, as in the
    urban-area step. A country with no pixel centre inside it has no temperature.
    """
    from osgeo import gdal, ogr, osr
    rasters = [gdal.Open(path) for path in monthly_temperature_paths]
    for path, raster in zip(monthly_temperature_paths, rasters):
        if raster is None:
            raise FileNotFoundError(path)
    gt, size = rasters[0].GetGeoTransform(), (rasters[0].RasterYSize, rasters[0].RasterXSize)
    srs = osr.SpatialReference(wkt=rasters[0].GetProjection())
    for path, raster in zip(monthly_temperature_paths, rasters):
        if raster.GetGeoTransform() != gt or (raster.RasterYSize, raster.RasterXSize) != size:
            raise ValueError('%s is not on the grid of the January temperature raster' % path)
        if not same_crs(osr.SpatialReference(wkt=raster.GetProjection()), srs):
            raise ValueError('%s is not in the January temperature raster\'s coordinate system' % path)
    zone_bytes = 2 * size[0] * size[1]
    hb.log('Temperature grid %d x %d pixels: country zone raster %.2f GiB in memory, plus one block of '
           '%d rows (%.2f GiB as float64).' % (size[1], size[0], zone_bytes / 2 ** 30, TEMPERATURE_BLOCK_ROWS,
                                                8 * TEMPERATURE_BLOCK_ROWS * size[1] / 2 ** 30))
    if zone_bytes > ZONE_RASTER_MAX_BYTES:
        raise MemoryError('the country zone raster needs %.2f GiB, above the %.2f GiB allowed'
                          % (zone_bytes / 2 ** 30, ZONE_RASTER_MAX_BYTES / 2 ** 30))
    source = ogr.Open(countries_vector_path)
    layer = source.GetLayer(0)
    if not same_crs(layer.GetSpatialRef(), srs):
        raise ValueError('the countries are not in the temperature rasters\' coordinate system')
    labels = sorted({str(f.GetField('iso3_r250_label')) for f in layer})
    if len(labels) >= 2 ** 16:
        raise ValueError('%d countries do not fit a 16-bit zone raster' % len(labels))
    zone_of = {label: i + 1 for i, label in enumerate(labels)}
    vector = ogr.GetDriverByName('Memory').CreateDataSource('')
    zones_layer = vector.CreateLayer('zones')
    zones_layer.CreateField(ogr.FieldDefn('zone', ogr.OFTInteger))
    layer.ResetReading()
    for feature in layer:
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            continue
        out_feature = ogr.Feature(zones_layer.GetLayerDefn())
        out_feature.SetField('zone', zone_of[str(feature.GetField('iso3_r250_label'))])
        out_feature.SetGeometry(geometry.Clone())
        zones_layer.CreateFeature(out_feature)
    zones = gdal.GetDriverByName('MEM').Create('', size[1], size[0], 1, gdal.GDT_UInt16)
    zones.SetGeoTransform(gt)
    zones.SetProjection(rasters[0].GetProjection())
    gdal.PushErrorHandler('CPLQuietErrorHandler')       # the absent layer reference is deliberate
    try:
        gdal.RasterizeLayer(zones, [1], zones_layer, options=['ATTRIBUTE=zone'])
    finally:
        gdal.PopErrorHandler()
    zone_band = zones.GetRasterBand(1)
    label_of_zone = {zone: label for label, zone in zone_of.items()}
    low, high = lc.TEMPERATURE_C_RANGE
    rows, report = [], {}
    for month, raster in zip(MONTHS, rasters):
        band = raster.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        sums = np.zeros(len(labels) + 1)
        counts = np.zeros(len(labels) + 1, dtype=np.int64)
        # Reported, never changed: cells outside the Celsius range that no country uses, and the
        # coldest cell a country does use. Every finite country cell enters the mean, as in the
        # authors' zonal statistics. A used cell above the range always stops the step. Used cells
        # below it are allowed only where the country's CDD for the month is provably the same
        # wherever in the accepted range they really lie (low_cells_cdd_invariance).
        month_report = {'cells_outside_range_outside_every_country': 0, 'their_min_c': None, 'their_max_c': None,
                        'coldest_country_cell_c': None, 'coldest_country_cell_country': None,
                        'used_cells_below_range_cdd_invariant': {}}
        low_sums = np.zeros(len(labels) + 1)
        low_counts = np.zeros(len(labels) + 1, dtype=np.int64)
        used_min, used_max = np.inf, -np.inf
        for row_0 in range(0, size[0], TEMPERATURE_BLOCK_ROWS):
            height = min(TEMPERATURE_BLOCK_ROWS, size[0] - row_0)
            zone_block = zone_band.ReadAsArray(0, row_0, size[1], height)
            if not zone_block.any():
                continue
            values = read_temperature_c(band, nodata, 0, row_0, size[1], height)
            used = zone_block > 0
            used_values = values[used]
            used_low = np.isfinite(used_values) & (used_values < low)
            lc.validate_temperature_c(np.where(used_low, np.nan, used_values), 'month %d' % month)   # above the range stops
            if np.isfinite(used_values).any():
                used_min = min(used_min, float(np.nanmin(used_values)))
                used_max = max(used_max, float(np.nanmax(used_values)))
            if used_low.any():
                block_low_sums, block_low_counts = lc.zone_sums(zone_block, np.where(used & (values < low), values, np.nan), len(labels))
                low_sums += block_low_sums
                low_counts += block_low_counts
            unused = values[~used]
            outside = unused[np.isfinite(unused) & ((unused < low) | (unused > high))]
            if outside.size:
                month_report['cells_outside_range_outside_every_country'] += int(outside.size)
                month_report['their_min_c'] = min(float(outside.min()), month_report['their_min_c'] or np.inf)
                month_report['their_max_c'] = max(float(outside.max()), month_report['their_max_c'] or -np.inf)
            counted = used & np.isfinite(values)
            if counted.any():
                coldest = int(np.argmin(np.where(counted, values, np.inf)))
                value = float(values.flat[coldest])
                if month_report['coldest_country_cell_c'] is None or value < month_report['coldest_country_cell_c']:
                    month_report['coldest_country_cell_c'] = value
                    month_report['coldest_country_cell_country'] = label_of_zone[int(zone_block.flat[coldest])]
            block_sums, block_counts = lc.zone_sums(zone_block, values, len(labels))
            sums += block_sums
            counts += block_counts
        for zone in np.flatnonzero(low_counts):
            check = lc.low_cells_cdd_invariance(sums[zone], counts[zone], low_sums[zone], low_counts[zone])
            if not check['invariant']:
                raise ValueError('month %d holds temperatures from %.2f to %.2f, outside the Celsius range %s, in '
                                 '%s, and its CDD is not the same wherever its %d cell(s) below %.1f C lie in that '
                                 'range (CDD %.6g, %.6g to %.6g). Check the unit and nodata value before valuing '
                                 'cooling.' % (month, used_min, used_max, lc.TEMPERATURE_C_RANGE, label_of_zone[int(zone)],
                                               check['cells'], low, check['cdd'], check['cdd_if_replaced_low'],
                                               check['cdd_if_replaced_high']))
            month_report['used_cells_below_range_cdd_invariant'][label_of_zone[int(zone)]] = check
        for label, zone in zone_of.items():
            rows.append({'iso3_r250_label': label, 'month': month, 'pixels': int(counts[zone]),
                         'temperature_c': sums[zone] / counts[zone] if counts[zone] else np.nan})
        report[month] = month_report
    out = pd.DataFrame(rows)[['iso3_r250_label', 'month', 'temperature_c', 'pixels']]
    lc.validate_temperature_c(out['temperature_c'], 'country mean temperature')
    utilities.write_csv(out, output_path)
    hb.write_to_file(json.dumps(report, indent=2, sort_keys=True), range_report_path(output_path))
    return out


def range_report_path(output_path):
    """Where the country temperature step reports the cells it checked and left unchanged."""
    return os.path.splitext(output_path)[0] + '_range_report.json'


def country_month_temperature(p):
    """The country mean monthly temperatures the gradient regression uses as its predictor.

    Only needed when m_c is fitted here; a gradient given directly in es_parameters skips it.
    """
    publish_inputs(p)
    p.lcr_country_month_temperature_path = os.path.join(p.cur_dir, 'country_month_temperature.csv')
    if not p.run_this:
        return p
    if account_basis(p) != 'written_method' or \
            getattr(p, 'local_climate_regulation_mc_kwh_per_person_cdd', None) not in (None, ''):
        hb.log('No country temperatures needed for local_climate_regulation.')
        return p
    require_parameters(p, ['local_climate_regulation_temperature_dir',
                           'local_climate_regulation_temperature_file_template'], 'The country temperature step')
    monthly = temperature_paths(p)
    output = p.lcr_country_month_temperature_path
    signature = {'settings': {'statistic': 'pixel mean over each country', 'countries': 'iso3_r250_label',
                              'code': code_fingerprint()},       # under settings, the part the reuse check reads
                 'inputs': dict({'countries': utilities.file_fingerprint(p.gdf_countries_vector_path)},
                                **{'temperature_%02d' % m: utilities.file_fingerprint(path, content=False)
                                   for m, path in zip(MONTHS, monthly)})}
    signature_path = os.path.join(p.cur_dir, 'country_month_temperature_signature.json')
    reason = utilities.outputs_reuse_reason([output, range_report_path(output)], signature, signature_path)
    if reason is None:
        return p
    if hb.path_exists(output):
        raise ValueError('%s cannot be reused: %s. Run in a new project folder.' % (output, reason))
    calculate_country_month_temperature(p.gdf_countries_vector_path, monthly, output)
    utilities.write_outputs_signature(signature, signature_path)
    return p


def cooling_gradient(p):
    """The one cross-country gradient m_c, in kWh per person per CDD.

    Either given directly (local_climate_regulation_mc_kwh_per_person_cdd) or fitted by ordinary
    least squares of the named energy column on annual CDD built from the country temperatures.
    Neither has a shipped value: the written method does not fix the energy column, and the
    author's regression input is not held.
    """
    publish_inputs(p)
    p.lcr_cooling_gradient_path = os.path.join(p.cur_dir, 'cooling_gradient.json')
    if not p.run_this:
        return p
    if account_basis(p) != 'written_method':
        return p
    given = getattr(p, 'local_climate_regulation_mc_kwh_per_person_cdd', None)
    if given in (None, ''):
        require_parameters(p, ['local_climate_regulation_mc_energy_path', 'local_climate_regulation_mc_energy_column',
                               'local_climate_regulation_mc_intercept'],
                           'Fitting the cooling gradient (or give local_climate_regulation_mc_kwh_per_person_cdd)')
    output = p.lcr_cooling_gradient_path
    # What produces cooling_gradient.json now. A given m_c is the whole answer. A fitted m_c depends on
    # the energy column, intercept, excluded countries, zero diagnostic, code and both input tables.
    if given not in (None, ''):
        signature = {'settings': {'m_c_given': float(given), 'code': code_fingerprint()}, 'inputs': {}}
    else:
        signature = {'settings': {'energy_column': p.local_climate_regulation_mc_energy_column,
                                  'intercept': p.local_climate_regulation_mc_intercept,
                                  'excluded_countries': sorted({str(c).strip().upper() for c in
                                                                (getattr(p, 'local_climate_regulation_mc_excluded_countries', None) or [])}),
                                  'zero_diagnostic': getattr(p, 'local_climate_regulation_mc_zero_diagnostic', False) is True,
                                  'code': code_fingerprint()},
                     'inputs': {'energy': utilities.file_fingerprint(p.local_climate_regulation_mc_energy_path),
                                'country_month_temperature': utilities.file_fingerprint(p.lcr_country_month_temperature_path)}}
    signature_path = os.path.join(p.cur_dir, 'cooling_gradient_signature.json')
    reason = utilities.outputs_reuse_reason([output], signature, signature_path)
    if reason is None:
        record = json.loads(open(output, encoding='utf-8').read())
        hb.log('Cooling gradient m_c = %r kWh per person per CDD (%s), reused.' % (record['m_c'], record['source']))
        return p
    if hb.path_exists(output):
        raise ValueError('%s cannot be reused: %s. Run in a new project folder.' % (output, reason))
    if given not in (None, ''):
        record = {'source': 'es_parameters local_climate_regulation_mc_kwh_per_person_cdd',
                  'm_c': float(given)}
    else:
        energy = hb.df_read(p.local_climate_regulation_mc_energy_path)
        energy['iso3_r250_label'] = energy['iso3'].astype(str).str.strip().str.upper()
        if energy['iso3_r250_label'].duplicated().any():
            raise ValueError('the energy table repeats countries: %s'
                             % sorted(energy.loc[energy['iso3_r250_label'].duplicated(), 'iso3_r250_label']))
        column = p.local_climate_regulation_mc_energy_column
        annual = lc.annual_cdd_by_country(hb.df_read(p.lcr_country_month_temperature_path))
        table = annual.merge(energy[['iso3_r250_label', column]], on='iso3_r250_label', how='inner')
        # Approved coverage limit: these countries' annual observations leave the fit (main and
        # diagnostic alike). Recorded, never silent.
        excluded = sorted({str(c).strip().upper() for c in
                           (getattr(p, 'local_climate_regulation_mc_excluded_countries', None) or [])})
        excluded_present = sorted(set(excluded) & set(table['iso3_r250_label']))
        table = table[~table['iso3_r250_label'].isin(excluded)]
        fit = lc.fit_cooling_gradient(table, column, 'annual_cdd', p.local_climate_regulation_mc_intercept)
        record = dict(fit, source='fitted', energy_path=str(p.local_climate_regulation_mc_energy_path),
                      energy_column=column,
                      energy_countries_without_temperature=sorted(set(energy['iso3_r250_label']) - set(annual['iso3_r250_label'])),
                      temperature_countries_without_energy=sorted(set(annual['iso3_r250_label']) - set(energy['iso3_r250_label'])),
                      countries_with_incomplete_months=sorted(annual.loc[annual['months'] != 12, 'iso3_r250_label']),
                      excluded_from_fit_coverage_limited=excluded, excluded_from_fit_present=excluded_present)
        if getattr(p, 'local_climate_regulation_mc_zero_diagnostic', False) is True:
            # A diagnostic beside the main fit, never in its place: m_c stays the main slope.
            nonzero = table[pd.to_numeric(table[column], errors='coerce') != 0]
            record['diagnostic_without_reported_zeros'] = lc.fit_cooling_gradient(
                nonzero, column, 'annual_cdd', p.local_climate_regulation_mc_intercept)
    hb.write_to_file(json.dumps(record, indent=2, sort_keys=True), output)
    utilities.write_outputs_signature(signature, signature_path)
    hb.log('Cooling gradient m_c = %r kWh per person per CDD (%s).' % (record['m_c'], record['source']))
    return p


def read_electricity_prices(path, sheet, year, fallback, price_column, price_unit):
    """Prices for one year in USD per kWh by country label, with the source of each.

    Args:
        path (str): the World Bank Doing Business price workbook.
        sheet (str): its data sheet.
        year (int): the price year.
        fallback (dict | None): {"year": int, "factor": float} to fill a missing price from an
            earlier year times a deflator, as the author's code does; None leaves it missing.
        price_column (str): the workbook column holding the price.
        price_unit (str): one of PRICE_UNIT_DIVISORS; usd_cents_per_kwh is divided by 100.

    The configured unit is refused when the workbook declares another one (or two at once). When
    the workbook declares none, the configured unit is used as given and the price_unit_basis
    column says so: no value range can tell cents from dollars.

    Returns:
        pd.DataFrame: iso3_r250_label, price_usd_per_kwh, price_source, price_unit_basis.
    """
    if price_unit not in PRICE_UNIT_DIVISORS:
        raise ValueError('price unit %r is not one of %s' % (price_unit, sorted(PRICE_UNIT_DIVISORS)))
    raw = pd.read_excel(path, sheet_name=sheet)
    declared = declared_price_units(raw)
    if len(declared) > 1:
        raise ValueError('%s declares more than one price unit: %s' % (path, sorted(declared)))
    if declared and declared != {price_unit}:
        raise ValueError('the configured price unit %r contradicts the unit %s declares (%r)'
                         % (price_unit, path, declared.pop()))
    unit_basis = 'declared in the workbook' if declared else 'configured only; the workbook declares no unit'
    if price_column not in raw.columns:
        raise ValueError('no column %r in %s; it has %s' % (price_column, path, list(raw.columns)))
    raw['iso3_r250_label'] = raw[PRICE_COUNTRY_COLUMN].astype(str).str.strip().str.upper()
    raw['price_usd_per_kwh'] = pd.to_numeric(raw[price_column], errors='coerce') / PRICE_UNIT_DIVISORS[price_unit]
    main = raw[(raw[PRICE_YEAR_COLUMN] == int(year)) & raw['price_usd_per_kwh'].notna()]
    if main['iso3_r250_label'].duplicated().any():
        raise ValueError('more than one %s price for a country in %s' % (year, path))
    out = main[['iso3_r250_label', 'price_usd_per_kwh']].assign(price_source='%s price' % year)
    if fallback:
        earlier = raw[(raw[PRICE_YEAR_COLUMN] == int(fallback['year'])) & raw['price_usd_per_kwh'].notna()
                      & ~raw['iso3_r250_label'].isin(out['iso3_r250_label'])]
        earlier = earlier[['iso3_r250_label', 'price_usd_per_kwh']].assign(
            price_usd_per_kwh=lambda d: d['price_usd_per_kwh'] * float(fallback['factor']),
            price_source='%s price x %s' % (fallback['year'], fallback['factor']))
        out = pd.concat([out, earlier], ignore_index=True)
    lc.validate_prices_usd(out)
    return out.assign(price_unit_basis=unit_basis)


def read_city_savings(merged_dir):
    """The per-country city-month valuation files, concatenated.

    One file per country, each a row per city and month. Reading them here rather than in the
    science module keeps the summing testable on a small frame.
    """
    import glob
    paths = sorted(glob.glob(os.path.join(merged_dir, '*_all_urban_valuations.csv')))
    if not paths:
        raise FileNotFoundError(f'no city valuation files under {merged_dir}')
    return pd.concat([hb.df_read(path) for path in paths], ignore_index=True)


def country_codes(value):
    """Read country exclusions from either a parameter CSV or a Python list."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.replace(';', ',').split(',')
    return sorted({str(code).strip().upper() for code in value if str(code).strip()})


def written_method_gep(p, countries):
    """The written-method country table, with the imported final beside it for comparison."""
    require_parameters(p, ['local_climate_regulation_electricity_price_path',
                           'local_climate_regulation_electricity_price_sheet',
                           'local_climate_regulation_electricity_price_year',
                           'local_climate_regulation_electricity_price_column',
                           'local_climate_regulation_electricity_price_unit'], 'Pricing the written method')
    urban_month = hb.df_read(p.lcr_cooling_by_urban_area_month_path)
    urban_month['urban_area_id'] = urban_month['urban_area_id'].astype(str)
    gradient = json.loads(open(p.lcr_cooling_gradient_path, encoding='utf-8').read())
    prices = read_electricity_prices(
        p.local_climate_regulation_electricity_price_path, p.local_climate_regulation_electricity_price_sheet,
        p.local_climate_regulation_electricity_price_year,
        getattr(p, 'local_climate_regulation_electricity_price_fallback', None),
        p.local_climate_regulation_electricity_price_column, p.local_climate_regulation_electricity_price_unit)
    require_parameters(p, ['local_climate_regulation_coverage_ledger_path'],
                       'Preserving population coverage in the written method')
    with open(p.local_climate_regulation_coverage_ledger_path, encoding='utf-8') as stream:
        coverage = json.load(stream)
    if 'without_population_file' not in coverage:
        raise ValueError('population coverage ledger must identify without_population_file')
    withheld = country_codes(getattr(p, 'local_climate_regulation_withheld_countries', ''))
    missing = set(coverage['without_population_file']) | set(country_codes(
        getattr(p, 'local_climate_regulation_missing_population_countries', '')))
    df_gep = lc.written_method_gep_by_country(
        urban_month, gradient['m_c'], prices, countries, withheld_countries=withheld)
    missing_rows = df_gep['iso3_r250_label'].isin(missing)
    df_gep.loc[missing_rows, 'local_climate_regulation_status'] = 'missing_population_input'
    df_gep.loc[missing_rows, 'local_climate_regulation_gep'] = float('nan')
    df_gep = df_gep.merge(prices[['iso3_r250_label', 'price_source']], on='iso3_r250_label', how='left')
    imported = lc.local_climate_gep_by_country(
        hb.df_read(p.local_climate_regulation_final_path), countries[['iso3_r250_label']]).rename(
        columns={'local_climate_regulation_gep': 'local_climate_regulation_gep_imported_final'})
    df_gep = df_gep.merge(imported, on='iso3_r250_label', how='left')
    df_gep['cooling_gradient_kwh_per_person_cdd'] = gradient['m_c']
    return df_gep


def gep_calculation(p):
    """GEP valuation for local climate regulation on the configured account basis.

    imported_final: the author's delivered final of 13 July 2026, joined onto the r250 country
    list, with the December 2025 city sums and the CAS 2019 results beside it. written_method: the
    raster calculation of the upstream tasks, priced; see the functions module.
    """
    publish_inputs(p)
    service_results, already_done = utilities.begin_gep_calculation(p, 'local_climate_regulation')
    if already_done:
        return

    if not p.run_this:
        return p
    attr_cols = ['iso3_r250_id', 'iso3_r250_label', 'iso3_r250_name',
                 'continent', 'region_un', 'region_wb', 'income_grp', 'subregion']
    countries = utilities.collapse_countries_to_r250(p.df_countries)[attr_cols]

    if account_basis(p) == 'written_method':
        df_gep = written_method_gep(p, countries)
        df_gep['year'] = int(p.gep_base_year)
        hb.df_write(df_gep, service_results['gep_by_country_base_year'])
        counts = df_gep['local_climate_regulation_status'].value_counts().to_dict()
        hb.log('Written-method local climate regulation GEP for %s: %s, statuses %s. Imported final '
               'beside it: %s' % (p.gep_base_year, f"{df_gep['local_climate_regulation_gep'].sum():,.2f}", counts,
                                  f"{df_gep['local_climate_regulation_gep_imported_final'].sum():,.2f}"))
        return True

    # The account's cooling row is the author's delivered final.
    adopted = lc.local_climate_gep_by_country(
        hb.df_read(p.local_climate_regulation_final_path), countries[['iso3_r250_label']])
    df_gep = countries.merge(adopted, on='iso3_r250_label', how='left')

    # Beside it: the December 2025 city sums the final was rescaled from, and the CAS 2019
    # results the code register names as the cross-check.
    city = read_city_savings(p.local_climate_regulation_city_savings_path)
    lineage = lc.city_savings_by_country(city).rename(
        columns={'local_climate_regulation_gep': 'local_climate_regulation_gep_city_sum_lineage'})
    cas = pd.read_excel(str(p.get_path(p.local_climate_regulation_cas_results_path)),
                        sheet_name='2019 Results')
    cas = lc.cas_cooling_by_country(cas, countries).rename(
        columns={'local_climate_regulation_gep': 'local_climate_regulation_gep_cas',
                 'cooling_kwh': 'cooling_kwh_cas'})
    df_gep = df_gep.merge(lineage, on='iso3_r250_id', how='left')
    df_gep = df_gep.merge(cas, on='iso3_r250_id', how='left')
    df_gep['year'] = int(p.gep_base_year)
    hb.df_write(df_gep[attr_cols + ['year', 'local_climate_regulation_gep',
                                    'local_climate_regulation_gep_city_sum_lineage',
                                    'local_climate_regulation_gep_cas', 'cooling_kwh_cas']],
                service_results['gep_by_country_base_year'])

    hb.log('Total local climate regulation GEP (the author\'s delivered final) for base year %s: '
           '%s over %d countries. Beside it: city-sum lineage %s, CAS %s'
           % (p.gep_base_year, f"{df_gep['local_climate_regulation_gep'].sum():,.2f}",
              int(df_gep['local_climate_regulation_gep'].notna().sum()),
              f"{df_gep['local_climate_regulation_gep_city_sum_lineage'].sum():,.0f}",
              f"{df_gep['local_climate_regulation_gep_cas'].sum():,.0f}"))
    return True


def gep_result(p):
    """Render the results report(s). Shared implementation in utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    result_path = p.results['local_climate_regulation']['gep_by_country_base_year']
    key = 'LOCAL_CLIMATE_REGULATION_RESULT_PATH'
    previous = os.environ.get(key)
    os.environ[key] = os.path.abspath(result_path)
    try:
        utilities.render_service_results(p)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
