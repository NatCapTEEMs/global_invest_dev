"""Coastal-carbon GEP tasks: mapped habitat -> per-pixel carbon stock -> storage value.

This layer owns every file read and write. The science it calls lives in
coastal_carbon_functions, which never opens a file, so each step is checkable on hand-built
inputs.

Each habitat runs the same three tasks -- area within regions, carbon stock, storage value --
and the last two tasks combine them and collapse the result to one row per country.
"""
import contextlib
import functools
import glob
import hashlib
import json
import math
import os
import time
import zipfile
from collections import defaultdict

import geopandas as gpd
import hazelbean as hb
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.features
import rasterio.transform
import rasterio.warp
import rasterio.windows
import shapely
from rasterio.enums import Resampling
from shapely.geometry import box
from tqdm import tqdm

from global_invest import utilities
from global_invest.coastal_carbon import coastal_carbon_functions as ccf

# Region-id raster: uint16 spans the eemarine_r566 ids, and 0 means "outside every region".
# Types are GDAL codes because that is the currency hazelbean's raster writers take.
REGION_ID_GDAL_TYPE = 2   # UInt16
RASTER_NDV = 0
# Habitat extent mask: 1 where the habitat polygon covers the cell.
MASK_GDAL_TYPE = 1        # Byte
MASK_VALUE = 1
# Rows of the 10 arc-second grid read per iteration of the streaming stock pass.
STOCK_CHUNK_ROWS = 2048
# Smaller strip size when reading full-width latitude bands of the native 30 arc-second Beck grid.
BECK_STOCK_CHUNK_ROWS = 64
# Template cells per side of one exact-coverage processing tile.
EXACT_COVERAGE_TILE_CELLS = 512
# Signature token actively controlling cache invalidation for Maxwell v2 native 0-30 cm runs.
MAXWELL_SALT_MARSH_ALGORITHM_TAG = 'salt_marsh_maxwell_v2_native30cm_parent_exact_v4_antimeridian'
# Pixels per side of a read window in the seagrass extent tiles. Most of a tile is open water, and
# a window this size is skipped before any region is burned; the densest tile ran in 5.5 s at 1024
# against 8.0 s at 4096.
SEAGRASS_WINDOW_PIXELS = 1024


def publish_inputs(p):
    """Every config-consuming task's first line. TWO SURFACES BY DESIGN: the marine r566
    correspondence (the gep_regions_input_path cell) is the per-EEZ aggregation surface with its
    gep_regions_id_col; the r264 correspondence (initialize_country_paths) is the iso3_r250-
    collapse crosswalk gep_calculation reads. Science inputs (habitat extents, SOC rasters,
    precipitation, the soil depth and the seagrass densities) hydrate from es_parameters -- the
    raster rows may be blank, and a named raster that is missing stops its stock task.
    ha_per_cell is pyramid infrastructure, in code."""
    utilities.hydrate_es_config(p, 'coastal_carbon', log=hb.log)
    utilities.hydrate_es_parameters(p, 'coastal_carbon', log=hb.log)
    utilities.initialize_country_paths(p, simplified='30sec')
    utilities.initialize_pyramid_paths(p)
    if not hasattr(p, 'results'):
        p.results = {}
    return p


# ============================================================================
# Raster reads and writes
# ============================================================================

def _rasterize_to_template(vector_path, template_raster_path, out_path, field=None,
                           gdal_type=MASK_GDAL_TYPE, nodata=RASTER_NDV, all_touched=True):
    """Burn polygons from `vector_path` onto the grid of `template_raster_path`.

    Defaults produce a binary mask. Pass `field` to burn a numeric attribute (e.g. a region id).

    hazelbean owns the burn, so this module grids a vector the same way the rest of the stack
    does. It burns in place rather than reprojecting, so a vector arriving in another CRS would
    land silently in the wrong cells, which is why the CRS is checked rather than assumed.
    """
    with rasterio.open(template_raster_path) as src:
        template_crs = src.crs
    vector_crs = gpd.read_file(vector_path, rows=1).crs
    if vector_crs != template_crs:
        raise ValueError(
            f'{os.path.basename(vector_path)} is in {vector_crs} but {os.path.basename(template_raster_path)} '
            f'is in {template_crs}. Reproject the vector before burning it.')

    hb.rasterize_to_match(
        input_vector_path=vector_path,
        match_raster_path=template_raster_path,
        output_raster_path=out_path,
        burn_column_name=field,
        burn_values=None if field else [MASK_VALUE],
        datatype=gdal_type,
        ndv=nodata,
        all_touched=all_touched,
    )
    return out_path


def _align_to_template(src_raster_path, template_raster_path, out_path,
                       resampling='average', dtype=None):
    """Reproject and resample a source raster onto the grid of a template raster.

    Brings external products (Sanderman 2018 SOC, Maxwell 2024 MarSOC, precipitation) onto the
    ha_per_cell grid so they can be read in lockstep with the windowed streaming pass. An
    existing out_path is returned as-is.
    """
    if hb.path_exists(out_path):
        return out_path

    with rasterio.open(template_raster_path) as tmpl, \
         rasterio.open(src_raster_path) as src:
        out_meta = tmpl.meta.copy()
        out_meta.update({
            'count': 1,
            'dtype': dtype or src.dtypes[0],
            'nodata': src.nodata if src.nodata is not None else 0,
            'compress': 'lzw',
        })
        with rasterio.open(out_path, 'w', **out_meta) as dst:
            rasterio.warp.reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=tmpl.transform,
                dst_crs=tmpl.crs,
                resampling=getattr(Resampling, resampling),
            )
    return out_path


def _build_country_id_raster_if_needed(p):
    """Rasterize the region vector to a uint16 id grid aligned with ha_per_cell.

    Cross-task reuse: if a previous task already set p.country_id_raster_path and the file
    exists, reuse it (no rebuild and no path overwrite). Otherwise the raster is built into the
    calling task's p.cur_dir, so the first stock task to run owns the file and downstream
    callers find it via the shared p.country_id_raster_path attribute.
    """
    existing = getattr(p, 'country_id_raster_path', None)
    if existing and hb.path_exists(existing):
        return
    p.country_id_raster_path = os.path.join(p.cur_dir, "country_id_raster_10sec.tif")
    if not hb.path_exists(p.country_id_raster_path):
        _rasterize_to_template(
            vector_path=p.gep_regions_input_path,
            template_raster_path=p.ha_per_cell_10sec_path,
            out_path=p.country_id_raster_path,
            field=p.gep_regions_id_col,
            gdal_type=REGION_ID_GDAL_TYPE,
            nodata=RASTER_NDV,
            all_touched=False,
        )


def _habitat_mask(p, vector_path, mask_file_name):
    """The habitat extent burned onto the ha_per_cell grid as a 0/1 mask, built once.

    all_touched, so this is every cell the extent reaches. That makes it a superset of the true
    extent, which is what lets it pick the tiles _habitat_coverage_fraction has to visit.
    """
    mask_path = os.path.join(p.cur_dir, mask_file_name)
    if not hb.path_exists(mask_path):
        _rasterize_to_template(
            vector_path=vector_path,
            template_raster_path=p.ha_per_cell_10sec_path,
            out_path=mask_path,
            all_touched=True,
        )
    return mask_path


def _habitat_coverage_fraction(p, vector_path, mask_path, fraction_file_name):
    """Write fractional polygon coverage in [0, 1] per template cell, built once."""
    fraction_path = os.path.join(p.cur_dir, fraction_file_name)
    if hb.path_exists(fraction_path):
        return fraction_path

    gdf = gpd.read_file(vector_path)
    if gdf.empty:
        raise ValueError(f'No geometries found: {vector_path}')
    with rasterio.open(p.ha_per_cell_10sec_path) as template:
        if gdf.crs != template.crs:
            raise ValueError(
                f'{os.path.basename(vector_path)} is in {gdf.crs} but the template is in '
                f'{template.crs}. Reproject the vector before measuring coverage.')
        if (template.transform.b != 0 or template.transform.d != 0
                or template.transform.a <= 0 or template.transform.e >= 0):
            raise ValueError(
                'Exact coverage requires an unrotated north-up template grid '
                '(b == 0, d == 0, a > 0, e < 0).')

        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        invalid = ~gdf.geometry.is_valid
        if invalid.any():
            gdf.loc[invalid, 'geometry'] = gdf.loc[invalid, 'geometry'].map(shapely.make_valid)
        gdf = gdf.explode(index_parts=False)
        gdf = gdf[gdf.geom_type.isin(['Polygon', 'MultiPolygon'])
                  & gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
        if gdf.empty:
            raise ValueError(f'No polygon geometries found: {vector_path}')

        meta = template.meta.copy()
        meta.update({'count': 1, 'dtype': 'float32', 'nodata': 0.0, 'compress': 'deflate',
                     'predictor': 3, 'tiled': True, 'blockxsize': 512, 'blockysize': 512,
                     'BIGTIFF': 'YES', 'SPARSE_OK': True})
        geoms = gdf.geometry.to_numpy()
        sindex = gdf.sindex
        step = EXACT_COVERAGE_TILE_CELLS
        tiles_written = 0
        temp_path = f'{fraction_path}.tmp'

        with rasterio.open(mask_path) as mask_src,              rasterio.open(temp_path, 'w', **meta) as dst:
            for row_off in tqdm(range(0, template.height, step), desc='Coverage'):
                for col_off in range(0, template.width, step):
                    n_rows = min(step, template.height - row_off)
                    n_cols = min(step, template.width - col_off)
                    window = rasterio.windows.Window(col_off, row_off, n_cols, n_rows)
                    if not mask_src.read(1, window=window).any():
                        continue
                    win_transform = template.window_transform(window)
                    fraction = ccf.exact_tile_coverage(geoms, sindex, win_transform, n_rows, n_cols)
                    if fraction.any():
                        dst.write(fraction, 1, window=window)
                        tiles_written += 1
        os.replace(temp_path, fraction_path)

    hb.log(f'{fraction_file_name}: exact planar coverage written over {tiles_written} tiles')
    return fraction_path


def _aligned_density_input(p, src_path, aligned_file_name, label):
    """An external raster on the ha_per_cell grid, or None when the run names none.

    An empty path is a choice: the density function uses its latitude values. A path that names a
    missing file is not, and the latitude values give a different number, so it raises.

    Raises:
        FileNotFoundError: if src_path is set and the file does not exist.
    """
    if not src_path:
        hb.log(f'  {label}: no raster named, using the latitude values')
        return None
    if not hb.path_exists(src_path):
        raise FileNotFoundError(
            f'{label}: {src_path} is named in es_parameters and does not exist. Supply the file, or '
            f"set this path to '' in the run file to use the latitude values in coastal_carbon_functions.")
    hb.log(f'  {label}: {src_path}')
    return _align_to_template(src_path, p.ha_per_cell_10sec_path,
                              os.path.join(p.cur_dir, aligned_file_name),
                              resampling='average', dtype='float32')


def _sample_beck_classes(src, longitude, latitude, search_metres=ccf.BECK_SEARCH_METRES):
    """Read native Beck V3 classes at mangrove centres, filling coastal NoData within 5 km.

    Validates the global 30 arc-second EPSG:4326 grid (43200 x 21600, origin -180/90, NoData 0),
    reads only the needed latitude strip, and delegates array sampling to
    `ccf.sample_beck_classes_from_band`.
    """
    if (src.crs != rasterio.crs.CRS.from_epsg(4326)
            or (src.width, src.height) != (43200, 21600)
            or not src.transform.almost_equals(rasterio.transform.from_origin(
                -180, 90, 1 / 120, 1 / 120))
            or src.nodata != 0):
        raise ValueError('Expected global Beck V3 30 arc-second grid with NoData 0')
    col, row = ~src.transform * (longitude, latitude)
    y = np.floor(row).astype(int)
    radius = int(np.ceil(search_metres / ccf.BECK_METRES_PER_CELL))
    start = max(0, int(y.min()) - radius)
    stop = min(src.height, int(y.max()) + radius + 1)
    band = src.read(1, window=rasterio.windows.Window(0, start, src.width, stop - start))
    return ccf.sample_beck_classes_from_band(
        band, start, src.width, col, row, latitude, search_metres=search_metres)


def _stock_by_region(p, ecosystem, coverage_path, density_func, extra_raster_paths,
                     beck_path=None):
    """Stream the per-pixel stock pass over the 10 arc-second grid, region by region.

    This function owns the reads; the arithmetic on each block is ccf.pixel_stock_sums. A block
    with no habitat is skipped before the other rasters are read. When `beck_path` is provided,
    native Beck V3 classes are sampled directly at valid habitat cell centres without resampling.
    """
    gdf_regions = gpd.read_file(p.gep_regions_input_path)
    region_ids = gdf_regions[p.gep_regions_id_col].dropna().astype(int).unique()
    n_region_ids = int(np.max(region_ids)) + 1
    sums = {pool: np.zeros(n_region_ids, dtype=np.float64)
            for pool in ('agb', 'bgb', 'soil', 'total')}
    missing_ha = {name: 0.0 for name in extra_raster_paths}
    beck_ha = {'direct': 0.0, 'proximity': 0.0, 'fallback': 0.0}
    chunk_rows = BECK_STOCK_CHUNK_ROWS if beck_path else STOCK_CHUNK_ROWS

    with contextlib.ExitStack() as stack:
        src_ha = stack.enter_context(rasterio.open(p.ha_per_cell_10sec_path))
        src_coverage = stack.enter_context(rasterio.open(coverage_path))
        src_region = stack.enter_context(rasterio.open(p.country_id_raster_path))
        extra_srcs = {name: stack.enter_context(rasterio.open(path))
                      for name, path in extra_raster_paths.items()}
        src_beck = stack.enter_context(rasterio.open(beck_path)) if beck_path else None

        if not src_ha.crs.is_geographic:
            raise ValueError(
                f"ha_per_cell raster must be in a geographic CRS (degrees); got {src_ha.crs}")
        height, width = src_ha.height, src_ha.width
        longitudes = (
            src_ha.transform.c + (np.arange(width, dtype=np.float64) + 0.5) * src_ha.transform.a
        ) if src_beck is not None else None

        for row_off in tqdm(range(0, height, chunk_rows), desc=f'Stock {ecosystem}'):
            rows = min(chunk_rows, height - row_off)
            window = rasterio.windows.Window(0, row_off, width, rows)
            coverage_block = src_coverage.read(1, window=window).astype(np.float64)
            if not coverage_block.any():
                continue

            extras = {}
            for name, src in extra_srcs.items():
                arr = src.read(1, window=window).astype(np.float64)
                if src.nodata is not None:
                    arr = np.where(arr == src.nodata, np.nan, arr)
                extras[name] = arr

            region_block = src_region.read(1, window=window)
            ha_block = src_ha.read(1, window=window).astype(np.float64)
            for name, arr in extras.items():
                missing_ha[name] += ccf.habitat_ha_without_input(
                    coverage_block, region_block, ha_block, arr)

            latitudes = np.array(
                [rasterio.transform.xy(src_ha.transform, row, 0, offset='center')[1]
                 for row in range(row_off, row_off + rows)], dtype=np.float64)
            lat_block = np.broadcast_to(latitudes[:, None], (rows, width))

            if src_beck is not None:
                valid = (coverage_block > 0) & (region_block > 0) & (ha_block > 0)
                koppen_block = np.zeros((rows, width), dtype=np.uint8)
                if valid.any():
                    vy, vx = np.nonzero(valid)
                    codes, filled = _sample_beck_classes(
                        src_beck, longitudes[vx], latitudes[vy])
                    koppen_block[vy, vx] = codes
                    ha_valid = ha_block[vy, vx] * coverage_block[vy, vx]
                    known = np.isin(codes, ccf.BECK_MAPPED_CODES)
                    beck_ha['direct'] += float(ha_valid[known & ~filled].sum())
                    beck_ha['proximity'] += float(ha_valid[known & filled].sum())
                    beck_ha['fallback'] += float(ha_valid[~known].sum())
                extras['koppen_arr'] = koppen_block

            block_sums = ccf.pixel_stock_sums(
                coverage_block=coverage_block,
                region_id_block=region_block,
                ha_per_cell_block=ha_block,
                latitude_block=lat_block,
                density_func=density_func,
                n_region_ids=n_region_ids,
                extras=extras,
            )
            for pool in sums:
                sums[pool] += block_sums[pool]

    for name, hectares in missing_ha.items():
        hb.log(f'  {ecosystem} {name}: {hectares:,.1f} ha of habitat has no value in this raster')
    if src_beck is not None:
        hb.log(f'  {ecosystem} Beck V3 assignment: direct {beck_ha["direct"]:,.1f} ha, '
               f'5 km proximity {beck_ha["proximity"]:,.1f} ha, '
               f'latitude fallback {beck_ha["fallback"]:,.1f} ha')

    return ccf.stock_by_region_frame(region_ids, sums, ecosystem, p.gep_regions_id_col)


def _write_storage_value(p, ecosystem, stock_csv_path, out_path):
    """Write one habitat's per-region storage value: every pool's stock at the rental SCC.

    Splits the GEP calculation into two stages explicitly. The physical stage (per-pool stock in
    Mg C) is produced upstream by the habitat's stock task and read here; the GEP stage prices
    each pool at the base-year rental SCC. The written CSV holds the stock columns, the value
    columns, the year, and the price it was valued at.
    """
    if hb.path_exists(out_path) and hb.path_exists(stock_csv_path):
        if os.path.getmtime(out_path) >= os.path.getmtime(stock_csv_path):
            hb.log(f'{ecosystem} storage value: skipped (output exists and is current at {out_path})')
            return
        hb.log(f'{ecosystem} storage value: recomputing (stock CSV is newer than {out_path})')
    if not hb.path_exists(stock_csv_path):
        raise FileNotFoundError(
            f'{ecosystem} storage value: stock CSV missing ({stock_csv_path!r}) -- the stock '
            f'task upstream in the same tree must produce it; a silent skip here would drop the '
            f'habitat from the coastal total without a trace.')

    rental_scc = ccf.rental_price_for_year(
        pd.read_excel(p.gep_price_input_path), p.gep_base_year, p.gep_price_convention)
    df_stock = hb.df_read(stock_csv_path)
    stock_to_value = dict(ccf.stock_to_value_columns(ecosystem))
    if f'{ecosystem}_soil_c_covered_mg' in df_stock.columns:
        stock_to_value[f'{ecosystem}_soil_c_covered_mg'] = f'{ecosystem}_soil_storage_value_covered'
    partial_stock = f'{ecosystem}_total_c_all_biomass_plus_covered_soil_mg'
    partial_val = f'{ecosystem}_storage_value_all_biomass_plus_covered_soil'
    if partial_stock in df_stock.columns:
        stock_to_value[partial_stock] = partial_val
    df_value = ccf.apply_rental_price(df_stock, stock_to_value, rental_scc,
                                      p.gep_base_year, p.gep_price_convention)
    df_value.to_csv(out_path, index=False)

    total_value_col = f'{ecosystem}_storage_value'
    n_incomplete = int(df_value[total_value_col].isna().sum())
    strict_val = ccf.strict_series_sum(df_value[total_value_col])
    hb.log(f'{ecosystem} COMPLETE storage value ({p.gep_base_year}): '
           f'{"INCOMPLETE (NaN; " + str(n_incomplete) + " incomplete regions)" if np.isnan(strict_val) else f"${strict_val:,.2f}"}')
    if partial_val in df_value.columns:
        hb.log(f'{ecosystem} ALL-BIOMASS+COVERED-SOIL subtotal ({p.gep_base_year}): '
               f'${df_value[partial_val].sum():,.2f}')
    hb.log(f'Saved {ecosystem} storage value: {out_path}')


# ============================================================================
# Mangrove: Global Mangrove Watch extent
# ============================================================================

def mangrove_area_within_countries(p):
    """Mangrove area within each region's marine EEZ, from the Global Mangrove Watch extent."""
    publish_inputs(p)
    p.mangrove_area_by_countries_base_year_path = os.path.join(
        p.cur_dir, "mangrove_area_by_countries2019.gpkg"
    )
    csv_path = p.mangrove_area_by_countries_base_year_path.replace('.gpkg', '.csv')
    if not p.run_this:
        return

    gdf_regions = gpd.read_file(p.gep_regions_input_path)
    gdf_mangroves = gpd.read_file(p.mangrove_vector_path).to_crs(gdf_regions.crs)
    hb.log(f'Loaded {len(gdf_mangroves)} mangrove polygons, {len(gdf_regions)} marine regions')

    pieces = ccf.add_equal_area_ha(ccf.intersect_features_with_regions(
        gdf_mangroves, gdf_regions, desc='Intersecting mangroves with countries'))
    pieces.to_file(os.path.join(p.cur_dir, "mangroves_within_countries2019.gpkg"), driver="GPKG")

    # 'left': the mangrove table carries only the regions mangroves reach. The regions it omits
    # come back in as zero when combined_ecosystem_areas merges the three habitats.
    area = ccf.area_by_region(pieces, gdf_regions, p.gep_regions_id_col, how='left')
    area.to_file(p.mangrove_area_by_countries_base_year_path, driver="GPKG")
    area.drop(columns=['geometry']).to_csv(csv_path, index=False)
    hb.log(f'Saved mangrove area by countries: {p.mangrove_area_by_countries_base_year_path}')


def mangrove_carbon_stock(p):
    """Per-region mangrove carbon stock (Mg C) via per-pixel density x ha_per_cell.

    AGB: Hamilton & Friess (2018) latitude regression.
    BGB: AGB x IPCC 2014 zone-specific ratio, assigned from the native 30 arc-second
         Beck et al. (2023) 1991-2020 Köppen-Geiger raster at p.mangrove_koppen_path
         (with 5 km nearest-nonzero-cell search and 23.5 deg latitude fallback).
         A named climate file that does not exist stops the task before any burn.
    SOC: the Sanderman 2018 raster at p.mangrove_soc_path, or the latitude values when that row is
         blank, both for the top 1 m and taken as the share p.coastal_carbon_soil_depth_cm /
         p.coastal_carbon_soil_source_depth_cm of it.
    """
    publish_inputs(p)
    p.mangrove_carbon_stock_path = os.path.join(
        p.cur_dir, "mangrove_carbon_stock_by_countries2019.csv"
    )
    if not p.run_this:
        return

    beck_path = getattr(p, 'mangrove_koppen_path', None) or None
    if beck_path:
        if not hb.path_exists(beck_path):
            raise FileNotFoundError(
                f'Mangrove BGB Köppen-Geiger: {beck_path} is named in es_parameters and does not '
                f'exist. Stage the Beck V3 1991-2020 raster before running mangrove_carbon_stock.')
        hb.log(f'  Mangrove BGB Köppen-Geiger (Beck V3): {beck_path}')

    extras = {}
    if not beck_path:
        aligned_precip = _aligned_density_input(
            p, getattr(p, 'precipitation_path', None),
            "precipitation_aligned_10sec.tif", 'Mangrove BGB ratio precipitation')
        if aligned_precip:
            extras['precipitation_arr'] = aligned_precip
    aligned_soc = _aligned_density_input(
        p, getattr(p, 'mangrove_soc_path', None),
        "sanderman_soc_aligned_10sec.tif", 'Mangrove SOC (Sanderman 2018)')
    if aligned_soc:
        extras['soc_arr'] = aligned_soc

    _build_country_id_raster_if_needed(p)
    mask_path = _habitat_mask(p, p.mangrove_vector_path, "mangrove_mask_10sec.tif")
    coverage_path = _habitat_coverage_fraction(
        p, p.mangrove_vector_path, mask_path, "mangrove_exact_coverage_10sec.tif")

    density_func = functools.partial(
        ccf.calculate_mangrove_density_array,
        soil_depth_share=p.coastal_carbon_soil_depth_cm / p.coastal_carbon_soil_source_depth_cm)
    df_stock = _stock_by_region(
        p, 'mangrove', coverage_path, density_func, extras, beck_path=beck_path)
    df_stock.to_csv(p.mangrove_carbon_stock_path, index=False)
    hb.log(f'Saved mangrove carbon stock by countries: {p.mangrove_carbon_stock_path}')


def mangrove_storage_value(p):
    """Per-region mangrove storage value (USD), per pool: each pool's stock x the rental SCC."""
    publish_inputs(p)
    p.mangrove_storage_value_path = os.path.join(
        p.cur_dir, "mangrove_storage_value_by_countries2019.csv")
    if not p.run_this:
        return
    _write_storage_value(p, 'mangrove', p.mangrove_carbon_stock_path,
                         p.mangrove_storage_value_path)


# ============================================================================
# Salt marsh: global salt marsh extent
# ============================================================================

def salt_marsh_area_within_countries(p):
    """Salt marsh area within each region's marine EEZ.

    The area is the equal-area geometric area of each clipped piece, the same measure the other
    two habitats use.
    """
    publish_inputs(p)
    p.salt_marsh_area_by_countries_base_year_path = os.path.join(
        p.cur_dir, "salt_marsh_area_by_countries2019.gpkg"
    )
    csv_path = p.salt_marsh_area_by_countries_base_year_path.replace('.gpkg', '.csv')
    if not p.run_this:
        return

    gdf_regions = gpd.read_file(p.gep_regions_input_path)
    gdf_salt_marsh = gpd.read_file(p.salt_marsh_vector_path).to_crs(gdf_regions.crs)
    hb.log(f'Loaded {len(gdf_salt_marsh)} salt marsh polygons, {len(gdf_regions)} marine regions')

    # The area is the equal-area geometric area from add_equal_area_ha, as for the other two
    # habitats. A zonal pass over ha_per_cell would take hours and nothing reads it.
    pieces = ccf.add_equal_area_ha(ccf.intersect_features_with_regions(
        gdf_salt_marsh, gdf_regions, desc='Intersecting salt marsh with countries'))

    area = ccf.area_by_region(pieces, gdf_regions, p.gep_regions_id_col, how='right')
    area.to_file(p.salt_marsh_area_by_countries_base_year_path, driver="GPKG")
    area.drop(columns=['geometry']).to_csv(csv_path, index=False)
    hb.log(f'Saved salt marsh area by countries: '
           f'{p.salt_marsh_area_by_countries_base_year_path}')


def _md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _file_stat_sig(path):
    st = os.stat(path)
    return {'path': path, 'size_bytes': int(st.st_size), 'mtime_epoch': round(float(st.st_mtime), 3)}


def _is_geographic_wgs84_lonlat(crs):
    """Semantic check for geographic WGS84 in degrees (lon/lat), accepting unnamed ESRI WGS84 WKT."""
    if crs is None:
        return False
    c = pyproj.CRS.from_user_input(crs)
    if not c.is_geographic or not c.equals(pyproj.CRS.from_epsg(4326), ignore_axis_order=True):
        return False
    if len(c.axis_info) < 2 or not all(ax.unit_name.lower() == 'degree' for ax in c.axis_info[:2]):
        return False
    if (c.axis_info[0].direction.lower(), c.axis_info[1].direction.lower()) == ('east', 'north'):
        return True
    return c.to_authority(min_confidence=100) == ('EPSG', '4326')


def _validate_maxwell_v2_archive(zip_path, grid_zip_path, expected_zip_md5, expected_grid_md5, restrict_bbox=None):
    """Fail visibly on missing Maxwell v2 archive/grid, MD5 mismatch, unsafe paths, or overlapping tiles.

    When `restrict_bbox` is provided (for bounded validation), validates all archive/index
    metadata and opens only the tiles intersecting `restrict_bbox`.
    """
    if not zip_path or not hb.path_exists(zip_path):
        raise FileNotFoundError(
            f'Maxwell v2 0-30 cm archive missing (p.salt_marsh_soc_zip_path={zip_path!r}). '
            f'Latitude fallback is disabled.')
    if not grid_zip_path or not hb.path_exists(grid_zip_path):
        raise FileNotFoundError(
            f'Maxwell v2 tile index missing (p.salt_marsh_soc_grid_path={grid_zip_path!r}).')
    if not expected_zip_md5 or not expected_grid_md5:
        raise ValueError('Pinned salt_marsh_soc_zip_md5 and salt_marsh_soc_grid_md5 are mandatory.')
    if _md5_file(zip_path) != expected_zip_md5:
        raise ValueError(f'Maxwell v2 archive MD5 mismatch for {zip_path}')
    if _md5_file(grid_zip_path) != expected_grid_md5:
        raise ValueError(f'Maxwell v2 GRID.zip MD5 mismatch for {grid_zip_path}')

    with zipfile.ZipFile(zip_path) as zf:
        tif_members = set()
        for info in zf.infolist():
            if info.filename.startswith('/') or '..' in info.filename.split('/'):
                raise ValueError(f'Unsafe zip member path in Maxwell archive: {info.filename}')
            if not info.is_dir() and info.filename.lower().endswith('.tif'):
                tif_members.add(info.filename)
    grid = gpd.read_file(f'zip://{grid_zip_path}!GRID/TidalMarsh_Exports.shp')
    if not _is_geographic_wgs84_lonlat(grid.crs):
        raise ValueError(f'Maxwell v2 GRID.zip must be geographic WGS84 (lon/lat degrees), got {grid.crs}')
    expected = {f"pred0_aoa/pred0_aoa_{n.replace('tidal_marsh_', '')}.tif" for n in grid['Name']}
    if expected != tif_members:
        raise ValueError('Maxwell v2 GRID.zip tiles do not match pred0_aoa.zip members 1-to-1.')

    sub_grid = grid[grid.intersects(box(*restrict_bbox))] if restrict_bbox is not None else grid
    actual_tiles = []
    for tname, idx_geom in zip(sub_grid['Name'], sub_grid.geometry):
        suffix = tname.replace('tidal_marsh_', '')
        member = f'pred0_aoa/pred0_aoa_{suffix}.tif'
        vsi = f'/vsizip/{zip_path}/{member}'
        with rasterio.open(vsi) as mx_src:
            a, e = abs(mx_src.transform.a), abs(mx_src.transform.e)
            if (mx_src.crs is None or mx_src.crs.to_epsg() != 4326
                    or mx_src.transform.b != 0 or mx_src.transform.d != 0
                    or mx_src.transform.a <= 0 or mx_src.transform.e >= 0
                    or abs(a - e) > 1e-9
                    or mx_src.dtypes[0] != 'float32'
                    or mx_src.nodata is None or not math.isnan(mx_src.nodata)
                    or not (0.0002 <= a <= 0.00035)):
                raise ValueError(f'Invalid CRS, orientation, square res, dtype, or nodata on {member}')
            tb = mx_src.bounds
            gb = idx_geom.bounds
            lon_shift = 0.0
            direct_diff = max(
                abs(tb.left - gb[0]), abs(tb.bottom - gb[1]),
                abs(tb.right - gb[2]), abs(tb.top - gb[3]),
            )
            if direct_diff > 1e-3:
                wrap_diff = max(
                    abs((tb.left - 360.0) - gb[0]), abs(tb.bottom - gb[1]),
                    abs((tb.right - 360.0) - gb[2]), abs(tb.top - gb[3]),
                )
                if tb.left >= 179.0 and gb[0] <= -179.0 and wrap_diff <= 1e-3:
                    lon_shift = -360.0
                else:
                    raise ValueError(f'Strict tile-bounds mismatch (>1e-3 deg) against GRID.zip for {member}')
            eff_left = max(-180.0, tb.left + lon_shift)
            eff_right = min(180.0, tb.right + lon_shift)
            actual_tiles.append({
                'name': tname, 'member': member, 'vsi': vsi,
                'lon_shift': lon_shift,
                'footprint': box(eff_left, tb.bottom, eff_right, tb.top),
            })

    tile_gdf = gpd.GeoDataFrame(actual_tiles, geometry='footprint', crs='EPSG:4326')
    tsidx = tile_gdf.sindex
    tgeoms = tile_gdf.geometry.to_numpy().copy()
    for i in range(len(tgeoms)):
        for j in tsidx.query(tgeoms[i], predicate='intersects'):
            if j <= i:
                continue
            ov = shapely.intersection(tgeoms[i], tgeoms[j])
            area = float(shapely.area(ov))
            if area <= 1e-12:
                continue
            # Allow trimming ONLY a sub-pixel (<= 1 pixel width) antimeridian-export seam
            # when one tile was -360-wrapped and the neighbor was not; keep strict zero-overlap
            # on the resulting footprints so no area is ever double-counted or dropped.
            si, sj = actual_tiles[i]['lon_shift'], actual_tiles[j]['lon_shift']
            ovb = ov.bounds
            ov_w = ovb[2] - ovb[0]
            if (si != sj) and ov_w <= 0.00035:
                wrap_idx, other_idx = (i, j) if si != 0.0 else (j, i)
                tgeoms[wrap_idx] = shapely.difference(tgeoms[wrap_idx], tgeoms[other_idx])
            else:
                raise ValueError(f'Positive overlap area between Maxwell tiles {actual_tiles[i]["member"]} and {actual_tiles[j]["member"]}')
    tile_gdf['footprint'] = tgeoms
    # Re-verify strict zero overlap after any sub-pixel seam trim.
    tsidx2 = tile_gdf.sindex
    tgeoms2 = tile_gdf.geometry.to_numpy()
    for i, g in enumerate(tgeoms2):
        for j in tsidx2.query(g, predicate='intersects'):
            if j > i and float(shapely.area(shapely.intersection(g, tgeoms2[j]))) > 1e-12:
                raise ValueError(f'Positive overlap area between Maxwell tiles {actual_tiles[i]["member"]} and {actual_tiles[j]["member"]}')
    return tile_gdf


def salt_marsh_carbon_stock(p):
    """Per-region salt marsh carbon stock (Mg C) using Maxwell v2 native 0-30 cm SOC.

    Uses symmetric input+algorithm signatures (with skip_existing=0 on this task), floor/ceil
    covering windows, exact parent-10-arc-second-cell / native-30m / habitat partitioning,
    and a separate block pass checking partition consistency against the exact coverage raster.
    """
    publish_inputs(p)
    p.salt_marsh_carbon_stock_path = os.path.join(
        p.cur_dir, "salt_marsh_carbon_stock_by_countries2019.csv"
    )
    sig_path = f'{p.salt_marsh_carbon_stock_path}.signature.json'
    if not p.run_this:
        return

    zip_path = getattr(p, 'salt_marsh_soc_zip_path', None)
    grid_zip_path = getattr(p, 'salt_marsh_soc_grid_path', None)
    zip_md5 = getattr(p, 'salt_marsh_soc_zip_md5', None)
    grid_md5 = getattr(p, 'salt_marsh_soc_grid_md5', None)
    _build_country_id_raster_if_needed(p)
    expected_sig = {
        'algorithm_tag': MAXWELL_SALT_MARSH_ALGORITHM_TAG,
        'zip_md5': zip_md5,
        'grid_md5': grid_md5,
        'salt_marsh_vector': _file_stat_sig(p.salt_marsh_vector_path),
        'ha_per_cell_10sec': _file_stat_sig(p.ha_per_cell_10sec_path),
        'country_id_raster': _file_stat_sig(p.country_id_raster_path),
    }
    if hb.path_exists(p.salt_marsh_carbon_stock_path) and hb.path_exists(sig_path):
        with open(sig_path) as sf:
            stored = json.load(sf)
        if stored.get('signature') == expected_sig:
            hb.log(f'salt_marsh_carbon_stock reused: signature {MAXWELL_SALT_MARSH_ALGORITHM_TAG} unchanged.')
            return

    tile_gdf = _validate_maxwell_v2_archive(zip_path, grid_zip_path, zip_md5, grid_md5)
    mask_path = _habitat_mask(p, p.salt_marsh_vector_path, "salt_marsh_mask_10sec.tif")
    cov_path = _habitat_coverage_fraction(p, p.salt_marsh_vector_path, mask_path, "salt_marsh_exact_coverage_10sec.tif")

    gdf_regions = gpd.read_file(p.gep_regions_input_path)
    region_ids = gdf_regions[p.gep_regions_id_col].dropna().astype(int).unique()
    n_ids = int(np.max(region_ids)) + 1
    sums = {k: np.zeros(n_ids, dtype=np.float64)
            for k in ('agb', 'bgb', 'soil_covered', 'target_ha', 'supported_soil_ha', 'unsupported_soil_ha')}
    raster_reference_ha = np.zeros(n_ids, dtype=np.float64)
    unassigned_salt_marsh_ha = 0.0

    gdf_sm = gpd.read_file(p.salt_marsh_vector_path)
    if gdf_sm.crs is None or gdf_sm.crs.to_epsg() != 4326:
        raise ValueError(f'Salt-marsh vector must be EPSG:4326, got {gdf_sm.crs}')
    gdf_sm = gdf_sm[gdf_sm.geometry.notna() & ~gdf_sm.geometry.is_empty].copy()
    invalid = ~gdf_sm.geometry.is_valid
    if invalid.any():
        gdf_sm.loc[invalid, 'geometry'] = gdf_sm.loc[invalid, 'geometry'].map(shapely.make_valid)
    gdf_sm = gdf_sm.explode(index_parts=False)
    gdf_sm = gdf_sm[gdf_sm.geom_type.isin(['Polygon', 'MultiPolygon'])
                    & gdf_sm.geometry.notna() & ~gdf_sm.geometry.is_empty].reset_index(drop=True)
    geoms = gdf_sm.geometry.to_numpy()
    sindex = gdf_sm.sindex
    tile_sidx = tile_gdf.sindex
    bstep = EXACT_COVERAGE_TILE_CELLS

    with rasterio.open(cov_path) as cov_src,          rasterio.open(p.country_id_raster_path) as cid_src,          rasterio.open(p.ha_per_cell_10sec_path) as ha_src:
        if (cov_src.shape != cid_src.shape or cov_src.shape != ha_src.shape
                or cov_src.transform != cid_src.transform or cov_src.transform != ha_src.transform
                or cov_src.crs != cid_src.crs or cov_src.crs != ha_src.crs):
            raise ValueError('Grid mismatch between salt_marsh_exact_coverage, country_id, and ha_per_cell rasters.')

        # Separate vectorized pass to accumulate exact coverage-raster reference hectares per region.
        for r0 in range(0, ha_src.height, bstep):
            h = min(bstep, ha_src.height - r0)
            for c0 in range(0, ha_src.width, bstep):
                w = min(bstep, ha_src.width - c0)
                win = rasterio.windows.Window(c0, r0, w, h)
                cov = cov_src.read(1, window=win)
                if not (cov > 0).any():
                    continue
                cid = cid_src.read(1, window=win)
                ha = ha_src.read(1, window=win)
                unassigned = (cov > 0) & ((cid <= 0) | (ha <= 0))
                if unassigned.any():
                    unassigned_salt_marsh_ha += float((np.maximum(ha[unassigned], 0.0) * cov[unassigned]).sum())
                valid = (cov > 0) & (cid > 0) & (ha > 0)
                if valid.any():
                    raster_reference_ha += np.bincount(
                        cid[valid].astype(np.int64),
                        weights=(ha[valid] * cov[valid]).astype(np.float64),
                        minlength=n_ids,
                    )

        # Parent-cell Maxwell partition pass using floor/ceil covering windows.
        for r0 in range(0, ha_src.height, bstep):
            h = min(bstep, ha_src.height - r0)
            for c0 in range(0, ha_src.width, bstep):
                w = min(bstep, ha_src.width - c0)
                win = rasterio.windows.Window(c0, r0, w, h)
                cov = cov_src.read(1, window=win)
                if not (cov > 0).any():
                    continue
                cid = cid_src.read(1, window=win)
                ha = ha_src.read(1, window=win)
                valid = (cov > 0) & (cid > 0) & (ha > 0)
                if not valid.any():
                    continue

                wtr = ha_src.window_transform(win)
                wb = rasterio.windows.bounds(win, ha_src.transform)
                cand = list(sindex.intersection(wb))
                local_union = shapely.intersection(shapely.union_all(geoms[cand]), box(*wb)) if cand else None
                hit_tile_rows = list(tile_sidx.intersection(wb))
                open_tiles = [
                    (
                        rasterio.open(tile_gdf.iloc[ti]['vsi']),
                        float(tile_gdf.iloc[ti]['lon_shift']),
                        tile_gdf.iloc[ti]['footprint'],
                    )
                    for ti in hit_tile_rows
                ]
                try:
                    rr, cc = np.nonzero(valid)
                    ys = wtr.f + (rr + 0.5) * wtr.e
                    agb_t = np.where(np.abs(ys) < ccf.SALT_MARSH_TROPICAL_BOOST_LAT,
                                     ccf.SALT_MARSH_AGB_MEDIAN_T_HA * ccf.SALT_MARSH_TROPICAL_BOOST_FACTOR,
                                     ccf.SALT_MARSH_AGB_MEDIAN_T_HA)
                    for idx in range(rr.size):
                        r_i, c_i = int(rr[idx]), int(cc[idx])
                        rid = int(cid[r_i, c_i])
                        t_ha = float(ha[r_i, c_i] * cov[r_i, c_i])
                        sums['target_ha'][rid] += t_ha
                        sums['agb'][rid] += t_ha * float(agb_t[idx]) * ccf.SALT_MARSH_AGB_TO_C
                        sums['bgb'][rid] += t_ha * float(agb_t[idx]) * ccf.SALT_MARSH_BGB_AGB_RATIO * ccf.SALT_MARSH_BGB_TO_C

                        cx0 = wtr.c + c_i * wtr.a
                        cx1 = cx0 + wtr.a
                        cy1 = wtr.f + r_i * wtr.e
                        cy0 = cy1 + wtr.e
                        cell_box = box(min(cx0, cx1), min(cy0, cy1), max(cx0, cx1), max(cy0, cy1))
                        cell_marsh = shapely.intersection(local_union, cell_box) if local_union is not None else None
                        if cell_marsh is None or cell_marsh.is_empty or not open_tiles:
                            sums['unsupported_soil_ha'][rid] += t_ha
                            continue

                        cell_sup = 0.0
                        cell_soil = 0.0
                        cell_marsh_area = float(shapely.area(cell_marsh))
                        for t_src, lon_shift, t_fp in open_tiles:
                            piece = shapely.intersection(cell_marsh, t_fp)
                            if piece.is_empty or float(shapely.area(piece)) <= 0.0:
                                continue
                            piece_ha = t_ha * (float(shapely.area(piece)) / cell_marsh_area)
                            t_tr = rasterio.Affine(
                                t_src.transform.a, t_src.transform.b, t_src.transform.c + lon_shift,
                                t_src.transform.d, t_src.transform.e, t_src.transform.f,
                            )
                            wb_px = ccf.covering_window_bounds(piece.bounds, t_tr, t_src.height, t_src.width)
                            if wb_px is None:
                                continue
                            mwin = rasterio.windows.Window(*wb_px)
                            marr = t_src.read(1, window=mwin)
                            wtr_m = t_src.window_transform(mwin)
                            mtr = rasterio.Affine(
                                wtr_m.a, wtr_m.b, wtr_m.c + lon_shift,
                                wtr_m.d, wtr_m.e, wtr_m.f,
                            )
                            s_ha, _, s_mg = ccf.exact_parent_cell_soil_partition(piece, piece_ha, marr, mtr)
                            cell_sup += s_ha
                            cell_soil += s_mg
                        if cell_sup > t_ha * (1.0 + ccf.PARTITION_OVERLAP_ERROR_TOL):
                            raise ValueError(f'Multi-tile supported ha {cell_sup} exceeds cell target {t_ha}')
                        cell_sup = min(t_ha, cell_sup)
                        unsup = t_ha - cell_sup
                        if abs(unsup) <= ccf.PARTITION_ROUNDOFF_TOL * max(1.0, t_ha):
                            unsup = 0.0
                            cell_sup = t_ha
                        sums['supported_soil_ha'][rid] += cell_sup
                        sums['unsupported_soil_ha'][rid] += unsup
                        sums['soil_covered'][rid] += cell_soil
                finally:
                    for t_src, _, _ in open_tiles:
                        t_src.close()

    audit_path = os.path.join(p.cur_dir, 'salt_marsh_partition_sums_audit.json')
    audit_payload = {
        'algorithm_tag': MAXWELL_SALT_MARSH_ALGORITHM_TAG,
        'unassigned_salt_marsh_ha': float(unassigned_salt_marsh_ha),
        'region_ids': [int(rid) for rid in region_ids],
        'raster_reference_ha': {int(rid): float(raster_reference_ha[int(rid)]) for rid in region_ids},
        'sums': {
            k: {int(rid): float(sums[k][int(rid)]) for rid in region_ids}
            for k in sums
        },
    }
    with open(audit_path, 'w') as af:
        json.dump(audit_payload, af, indent=2)

    if not np.allclose(sums['target_ha'], raster_reference_ha, rtol=1e-12, atol=1e-9):
        raise AssertionError('Partition consistency failed: target_ha != exact coverage-raster sum.')
    hb.log(f'salt_marsh_carbon_stock: unassigned salt marsh outside country_id_raster = {unassigned_salt_marsh_ha:,.4f} ha')

    df_stock = ccf.salt_marsh_stock_by_region_frame(region_ids, sums, p.gep_regions_id_col)
    df_stock.to_csv(p.salt_marsh_carbon_stock_path, index=False)
    with open(sig_path, 'w') as sf:
        json.dump({'signature': expected_sig, 'diagnostics': {'unassigned_salt_marsh_ha': unassigned_salt_marsh_ha}}, sf, indent=2)
    hb.log(f'Saved salt marsh carbon stock ({MAXWELL_SALT_MARSH_ALGORITHM_TAG}) to {p.salt_marsh_carbon_stock_path}')

def salt_marsh_storage_value(p):
    """Per-region salt marsh storage value (USD), per pool: each pool's stock x the rental SCC."""
    publish_inputs(p)
    p.salt_marsh_storage_value_path = os.path.join(
        p.cur_dir, "salt_marsh_storage_value_by_countries2019.csv")
    if not p.run_this:
        return
    _write_storage_value(p, 'salt_marsh', p.salt_marsh_carbon_stock_path,
                         p.salt_marsh_storage_value_path)


# ============================================================================
# Seagrass: GlobalSeagrass 2019-2020, 10 m presence tiles
#
# The extent is a raster of presence with no genus, so the area is measured pixel by pixel on the
# source grid and every mapped pixel takes the same configured densities. A missing extent RAISES:
# seagrass is excluded by building the tree with include_seagrass=False, never by letting a data
# gap silently understate the coastal total.
# ============================================================================

def _seagrass_tile_area(tif_path, gdf_regions, id_col):
    """One extent tile's seagrass hectares per marine region, and what the tile holds in all.

    A pixel belongs to every region that holds its centre (all_touched=False), and its area is the
    WGS84 ellipsoid area of its row. The tile is read in SEAGRASS_WINDOW_PIXELS windows, a window
    with no seagrass is skipped before anything is burned, and a region that covers a whole window
    holds every pixel in it without a burn.

    Returns (area_ha, shared_ha, diagnostic): the first two map region id -> hectares as
    ccf.presence_area_by_zone defines them, summed over the tile's windows.
    """
    start = time.monotonic()
    area_ha, shared_ha = defaultdict(float), defaultdict(float)
    diagnostic = {'tile': os.path.basename(tif_path), 'positive_pixels': 0, 'presence_ha': 0.0,
                  'unique_ha': 0.0, 'overlap_counted_ha': 0.0}
    with rasterio.open(tif_path) as src:
        cell_degrees = src.transform.a
        if src.crs.to_epsg() != 4326 or src.transform.e != -cell_degrees:
            raise ValueError(f'{os.path.basename(tif_path)}: the area per row needs square cells in '
                             f'EPSG:4326, found {src.crs} with cells {src.res}')
        row_ha = hb.get_area_of_pixel_column_from_center_lats(
            cell_degrees, src.bounds.top - cell_degrees * (np.arange(src.height) + 0.5)) / 10000.0
        tile_box = box(*src.bounds)
        regions = gdf_regions.iloc[gdf_regions.sindex.query(tile_box, predicate='intersects')]
        geometries = shapely.intersection(regions.geometry.to_numpy(), tile_box)
        region_ids = regions[id_col].astype(int).to_numpy()
        tree = shapely.STRtree(geometries)

        for row_off in range(0, src.height, SEAGRASS_WINDOW_PIXELS):
            for col_off in range(0, src.width, SEAGRASS_WINDOW_PIXELS):
                window = rasterio.windows.Window(
                    col_off, row_off, min(SEAGRASS_WINDOW_PIXELS, src.width - col_off),
                    min(SEAGRASS_WINDOW_PIXELS, src.height - row_off))
                presence = src.read(1, window=window) > 0
                if not presence.any():
                    continue
                bounds = rasterio.windows.bounds(window, src.transform)
                window_box = box(*bounds)
                masks = {}
                for i in tree.query(window_box, predicate='intersects'):
                    if geometries[i].covers(window_box):
                        masks[region_ids[i]] = np.ones(presence.shape, dtype=bool)
                        continue
                    # Only a polygonal piece can hold a pixel centre. A region that merely touches
                    # the window clips to a line or a point, which GDAL burns as a run of pixels.
                    pieces = [piece for piece in shapely.get_parts(geometries[i].intersection(window_box))
                              if piece.geom_type in ('Polygon', 'MultiPolygon')]
                    if pieces:
                        # rasterio rather than hazelbean here: the burn is one window of a source
                        # tile and never becomes a file, and hb.rasterize_to_match writes a whole
                        # raster matching a template on disk.
                        masks[region_ids[i]] = rasterio.features.rasterize(
                            [(piece, 1) for piece in pieces], out_shape=presence.shape,
                            transform=rasterio.windows.transform(window, src.transform),
                            fill=0, dtype='uint8', all_touched=False).astype(bool)

                block = ccf.presence_area_by_zone(
                    presence, masks, row_ha[row_off:row_off + presence.shape[0], None])
                for region_id, hectares in block['area_ha'].items():
                    area_ha[region_id] += hectares
                    shared_ha[region_id] += block['shared_ha'][region_id]
                diagnostic['positive_pixels'] += int(np.count_nonzero(presence))
                for key in ('presence_ha', 'unique_ha', 'overlap_counted_ha'):
                    diagnostic[key] += block[key]

    diagnostic['region_summed_ha'] = sum(area_ha.values())
    diagnostic['seconds'] = time.monotonic() - start
    return area_ha, shared_ha, diagnostic


def seagrass_area_within_countries(p):
    """Seagrass hectares within each marine region, from the GlobalSeagrass 10 m presence tiles.

    Every r566 region is measured, the same surface the other two habitats are clipped to; the
    `_EEZ` rows are the ones gep_calculation values.

    Outputs
    -------
    seagrass_area_by_countries2019.{gpkg,csv}
        Per marine region, area_ha and overlap_ha, the part of it another region also holds.
    seagrass_tiles2019.csv
        Per tile: positive pixels, hectares present, hectares some region holds (once), the
        overlap-counted hectares, the regions' sum, and seconds.

    The tables are written only after the last tile, each under a temporary name and then renamed
    into place, so an interrupted run leaves nothing a later task could read as finished.
    """
    publish_inputs(p)
    p.seagrass_area_by_countries_base_year_path = os.path.join(
        p.cur_dir, "seagrass_area_by_countries2019.gpkg"
    )
    csv_path = p.seagrass_area_by_countries_base_year_path.replace('.gpkg', '.csv')
    p.seagrass_tiles_path = os.path.join(p.cur_dir, "seagrass_tiles2019.csv")
    if not p.run_this:
        return

    extent_dir = getattr(p, 'seagrass_extent_dir_path', None)
    tile_paths = sorted(glob.glob(os.path.join(extent_dir, '*.tif'))) if hb.path_exists(extent_dir) else []
    if not tile_paths:
        raise FileNotFoundError(
            "seagrass extent tiles not found (p.seagrass_extent_dir_path=%r). A built seagrass tree "
            "with no data would silently understate the coastal GEP total; to exclude seagrass, "
            "build the tree with include_seagrass=False instead." % (extent_dir,))

    id_col = p.gep_regions_id_col
    gdf_regions = gpd.read_file(p.gep_regions_input_path)
    hb.log(f'Seagrass: {len(tile_paths)} extent tiles in {extent_dir}, {len(gdf_regions)} marine regions')

    area_ha, shared_ha, diagnostics = defaultdict(float), defaultdict(float), []
    for tif_path in tqdm(tile_paths, desc='Seagrass tiles'):
        tile_area, tile_shared, diagnostic = _seagrass_tile_area(tif_path, gdf_regions, id_col)
        for region_id, hectares in tile_area.items():
            area_ha[region_id] += hectares
            shared_ha[region_id] += tile_shared[region_id]
        diagnostics.append(diagnostic)

    df_area = pd.DataFrame({id_col: list(area_ha), 'area_ha': list(area_ha.values()),
                            'overlap_ha': [shared_ha[region_id] for region_id in area_ha]})
    area = ccf.area_by_region(df_area, gdf_regions, id_col, how='right')
    area = area.merge(df_area[[id_col, 'overlap_ha']], on=id_col, how='left')
    area['overlap_ha'] = area['overlap_ha'].fillna(0.0)
    df_tiles = pd.DataFrame(diagnostics)

    partial = {path: '%s_partial%s' % os.path.splitext(path)
               for path in (p.seagrass_area_by_countries_base_year_path, csv_path, p.seagrass_tiles_path)}
    area.to_file(partial[p.seagrass_area_by_countries_base_year_path], driver='GPKG')
    area.drop(columns=['geometry']).to_csv(partial[csv_path], index=False)
    df_tiles.to_csv(partial[p.seagrass_tiles_path], index=False)
    for path, partial_path in partial.items():
        os.replace(partial_path, path)

    totals = df_tiles[['presence_ha', 'unique_ha', 'overlap_counted_ha', 'region_summed_ha']].sum()
    hb.log(f'Seagrass: {totals["presence_ha"]:,.3f} ha mapped, {totals["unique_ha"]:,.3f} ha inside '
           f'a marine region, {totals["overlap_counted_ha"]:,.3f} ha counted again by an overlapping '
           f'region; {df_tiles["seconds"].sum():,.0f} s over {len(df_tiles)} tiles')
    hb.log(f'Saved seagrass area by countries: {p.seagrass_area_by_countries_base_year_path}')


def seagrass_carbon_stock(p):
    """Per-region seagrass carbon stock (Mg C): each region's mapped hectares times the configured
    densities, p.seagrass_biomass_c_mg_per_ha split by p.seagrass_agb_fraction, and
    p.seagrass_soil_c_mg_per_ha for the configured soil depth.
    """
    publish_inputs(p)
    p.seagrass_carbon_stock_path = os.path.join(
        p.cur_dir, "seagrass_carbon_stock_by_countries2019.csv"
    )
    if not p.run_this:
        return

    area_gpkg = getattr(p, 'seagrass_area_by_countries_base_year_path', None)
    area_csv = area_gpkg.replace('.gpkg', '.csv') if area_gpkg else None
    if not hb.path_exists(area_csv):
        raise FileNotFoundError(
            "seagrass area table missing (%r) -- seagrass_area_within_countries must run first "
            "(same tree). Skipping here would silently zero seagrass in the total." % (area_csv,))

    densities = ccf.seagrass_pool_densities(
        p.seagrass_biomass_c_mg_per_ha, p.seagrass_agb_fraction, p.seagrass_soil_c_mg_per_ha)
    hb.log('Seagrass densities (Mg C/ha): ' + ', '.join(
        f'{pool} {value:g}' for pool, value in densities.items()))
    df_stock = ccf.seagrass_stock_by_region(hb.df_read(area_csv), p.gep_regions_id_col, densities)
    df_stock.to_csv(p.seagrass_carbon_stock_path, index=False)

    total_stock = df_stock['seagrass_total_c_stock_mg'].sum()
    hb.log(f'Saved seagrass carbon stock by countries: {p.seagrass_carbon_stock_path}  '
           f'(global total {total_stock:,.0f} Mg C, {total_stock / ccf.MG_C_PER_PG:.4f} Pg C)')


def seagrass_storage_value(p):
    """Per-region seagrass storage value (USD), per pool: each pool's stock x the rental SCC."""
    publish_inputs(p)
    p.seagrass_storage_value_path = os.path.join(
        p.cur_dir, "seagrass_storage_value_by_countries2019.csv")
    if not p.run_this:
        return
    _write_storage_value(p, 'seagrass', getattr(p, 'seagrass_carbon_stock_path', None),
                         p.seagrass_storage_value_path)


# ============================================================================
# Cross-habitat combination and GEP
# ============================================================================

def combined_ecosystem_areas(p):
    """Mangrove, salt marsh and seagrass areas plus carbon stocks in one per-region table.

    Mangrove and salt marsh are required -- a missing table there is a broken run, not a
    zero. Seagrass is the optional habitat (include_seagrass on the tree builder), and its
    absence contributes zero columns.
    """
    publish_inputs(p)
    p.combined_area_path = os.path.join(p.cur_dir, "combined_ecosystem_areas.csv")
    if not p.run_this:
        return

    area_frames = {
        'mangrove': hb.df_read(
            p.mangrove_area_by_countries_base_year_path.replace('.gpkg', '.csv')),
        'salt_marsh': hb.df_read(
            p.salt_marsh_area_by_countries_base_year_path.replace('.gpkg', '.csv')),
    }
    stock_frames = {
        'mangrove': hb.df_read(p.mangrove_carbon_stock_path),
        'salt_marsh': hb.df_read(p.salt_marsh_carbon_stock_path),
    }

    seagrass_area_gpkg = getattr(p, 'seagrass_area_by_countries_base_year_path', None)
    seagrass_area_csv = (
        seagrass_area_gpkg.replace('.gpkg', '.csv') if seagrass_area_gpkg else None
    )
    if hb.path_exists(seagrass_area_csv):
        area_frames['seagrass'] = hb.df_read(seagrass_area_csv)
    else:
        hb.log('combined_ecosystem_areas: seagrass area CSV not found '
               f'({seagrass_area_csv!r}); seagrass area set to 0.')

    seagrass_stock_path = getattr(p, 'seagrass_carbon_stock_path', None)
    if hb.path_exists(seagrass_stock_path):
        stock_frames['seagrass'] = hb.df_read(seagrass_stock_path)
    elif 'seagrass' in area_frames:
        hb.log('combined_ecosystem_areas: seagrass area present but seagrass stock CSV missing '
               f'({seagrass_stock_path!r}); seagrass stock columns set to 0.')

    df_regions = gpd.read_file(p.gep_regions_input_path).drop(columns=['geometry'])
    df_combined = ccf.combine_ecosystem_areas_and_stocks(
        area_frames, stock_frames, df_regions, p.gep_regions_id_col)
    df_combined.to_csv(p.combined_area_path, index=False)
    hb.log(f'Saved combined ecosystem areas: {p.combined_area_path}')


def gep_calculation(p):
    """GEP for coastal blue carbon: storage-only, per-habitat stock (Mg C) x rental SCC ($/Mg C).

    Two outputs in p.cur_dir:
      - gep_by_country_base_year_r566.{csv,gpkg}: the full marine-surface detail (per-habitat
        area, stock pools, storage values), one row per eemarine region.
      - gep_by_country_base_year.csv: the iso3_r250 final, built by keeping the marine `_EEZ`
        rows and joining them onto the canonical r264 row per country.
    """
    publish_inputs(p)
    service_results = {}
    p.results['coastal_carbon'] = service_results
    service_results['gep_by_country_base_year_r566'] = os.path.join(
        p.cur_dir, "gep_by_country_base_year_r566.csv")
    service_results['gep_by_country_base_year'] = os.path.join(
        p.cur_dir, "gep_by_country_base_year.csv")
    # Only register results this task actually writes. Per-year results (gep_by_country_year,
    # gep_by_year) belong to a multi-year run and are registered there, not in this base-year
    # valuation.

    final_csv = service_results['gep_by_country_base_year']
    if not p.run_this:
        return p
    light_inputs = [
        p.combined_area_path,
        p.gep_price_input_path,
        f'{p.salt_marsh_carbon_stock_path}.signature.json',
        *[getattr(p, f'{ecosystem}_storage_value_path') for ecosystem in ccf.COASTAL_ECOSYSTEMS],
    ]
    reason = utilities.reuse_reason(
        p, 'coastal_carbon', list(service_results.values()), light_inputs=light_inputs)
    if reason is None:
        hb.log('coastal_carbon reuses its gep outputs: the signature is unchanged.')
        return
    hb.log('coastal_carbon recomputes its gep, %s' % reason)

    r566_csv = service_results['gep_by_country_base_year_r566']
    r566_gpkg = r566_csv.replace('.csv', '.gpkg')

    # Stage 1: the marine surface (r566). Recompute whenever reuse_reason invalidated the
    # signature so a stale r566_csv/gpkg can never silently shadow refreshed upstream storage values.
    hb.log("gep_calculation: computing r566 storage values "
           "(mangrove + salt marsh + seagrass)...")
    df_gep = ccf.coastal_carbon_storage_value_frame(
        df_areas=hb.df_read(p.combined_area_path),
        df_price=pd.read_excel(p.gep_price_input_path)[['year', p.gep_price_convention]],
        value_frames={ecosystem: hb.df_read(getattr(p, f'{ecosystem}_storage_value_path'))
                      for ecosystem in ccf.COASTAL_ECOSYSTEMS},
        id_col=p.gep_regions_id_col,
        base_year=p.gep_base_year,
    )

    hb.df_write(df_gep, r566_csv)
    gdf_regions = gpd.read_file(p.gep_regions_input_path)
    gdf_regions.merge(df_gep, on=p.gep_regions_id_col, how='right').to_file(
        r566_gpkg, driver='GPKG')

    for ecosystem in ccf.COASTAL_ECOSYSTEMS + ('coastal_carbon',):
        col = f'{ecosystem}_storage_value'
        n_inc = int(df_gep[col].isna().sum())
        strict = ccf.strict_series_sum(df_gep[col])
        hb.log(f'r566 {ecosystem} COMPLETE storage value ({p.gep_base_year}): '
               f'{"INCOMPLETE (NaN; " + str(n_inc) + " incomplete regions)" if np.isnan(strict) else f"${strict:,.2f}"}')
    if 'coastal_carbon_storage_value_all_biomass_plus_covered_soil' in df_gep.columns:
        hb.log(f'r566 coastal_carbon ALL-BIOMASS+COVERED-SOIL subtotal ({p.gep_base_year}): '
               f'${df_gep["coastal_carbon_storage_value_all_biomass_plus_covered_soil"].sum():,.2f}')

    # Stage 2: derive positive_area_iso3 independently from upstream combined_area_path.
    df_up_areas = hb.df_read(p.combined_area_path)
    eez_pos_iso3 = df_up_areas.loc[
        df_up_areas['eemarine_r566_label'].astype(str).str.endswith(ccf.EEZ_LABEL_SUFFIX)
        & (df_up_areas['total_coastal_carbon_area_ha'] > 0),
        'iso3_r250_label',
    ].dropna().unique()
    df_r250_final = ccf.collapse_to_iso3_r250(
        ccf.eez_storage_value_by_iso3(df_gep), hb.df_read(p.df_countries_csv_path),
        positive_area_iso3=eez_pos_iso3)
    df_r250_final = df_r250_final.rename(columns={
        'value': 'coastal_carbon_gep',
        'coastal_carbon_storage_value_all_biomass_plus_covered_soil': 'coastal_carbon_gep_all_biomass_plus_covered_soil',
    })
    df_r250_final['year'] = int(p.gep_base_year)
    attributes = [c for c in utilities.GEP_COUNTRY_ATTRIBUTE_COLUMNS if c in df_r250_final.columns]
    extra_cols = [c for c in (
        'coastal_carbon_gep_all_biomass_plus_covered_soil', 'coastal_carbon_complete',
        'salt_marsh_target_ha', 'salt_marsh_soil_supported_ha',
        'salt_marsh_soil_unsupported_ha', 'salt_marsh_soil_coverage_frac',
    ) if c in df_r250_final.columns]
    df_r250_final = df_r250_final[attributes + ['year', 'coastal_carbon_gep'] + extra_cols]
    hb.df_write(df_r250_final, final_csv)
    utilities.write_reuse_signature(
        p, 'coastal_carbon', list(service_results.values()), light_inputs=light_inputs)

    n_inc_c = int(df_r250_final['coastal_carbon_gep'].isna().sum())
    n_comp_c = int(df_r250_final['coastal_carbon_gep'].notna().sum())
    strict_total = ccf.strict_series_sum(df_r250_final['coastal_carbon_gep'])
    hb.log('COMPLETE coastal_carbon GEP (%d): %s (%d complete, %d incomplete countries)'
           % (int(p.gep_base_year),
              'INCOMPLETE (NaN)' if np.isnan(strict_total) else format(strict_total, ',.2f'),
              n_comp_c, n_inc_c))
    if 'coastal_carbon_gep_all_biomass_plus_covered_soil' in df_r250_final.columns:
        hb.log('ALL-BIOMASS+COVERED-SOIL coastal_carbon subtotal (%d): %s'
               % (int(p.gep_base_year),
                  format(df_r250_final['coastal_carbon_gep_all_biomass_plus_covered_soil'].sum(), ',.2f')))
    return strict_total


def gep_result(p):
    """Render the results report(s). Shared implementation in utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.render_service_results(p)
