"""Coastal-carbon science: pure functions over arrays and frames.

Nothing here opens a file. The task layer reads the rasters and vectors, hands the arrays and
frames in, and writes back what it gets -- so every step below can be pinned on a hand-built
input in the test suite.

TWO SURFACES BY DESIGN. Every function up to and including `coastal_carbon_storage_value_frame`
works on the marine surface (eemarine_r566: one row per EEZ or coastal region, the
gep_regions_input_path cell in es_config). Only the last two collapse that surface to one row
per country: `eez_storage_value_by_iso3` keeps the marine `_EEZ` rows, and
`collapse_to_iso3_r250` joins them onto the canonical r264 row per country. Summing r264 rows
directly would count a split country once per sub-region -- see global_invest/utilities.py.

The valuation is storage-only, and identical in form to terrestrial carbon: mapped habitat
area x per-habitat carbon density = stock (Mg C), stock x the base-year rental social cost of
carbon = GEP ($).

Soil carbon is the stock in the configured top layer (coastal_carbon_soil_depth_cm). The
mangrove and salt marsh soil products and their latitude fallbacks are stated for the source
depth (coastal_carbon_soil_source_depth_cm), and the density functions take the ratio of the
two as `soil_depth_share`, a linear share of the profile.
"""

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box
from tqdm import tqdm

# The three habitats this service values, in the order every combined frame is written in.
COASTAL_ECOSYSTEMS = ('mangrove', 'salt_marsh', 'seagrass')

M2_PER_HA = 10000.0
# EPSG:6933 (NSIDC EASE-Grid 2.0 Global): the equal-area projection polygon extents are
# measured in. Areas measured in a geographic CRS are not areas.
EQUAL_AREA_EPSG = 6933
MG_C_PER_PG = 1e9
# The marine surface carries one row per EEZ plus land/territorial rows for the same coast;
# only the EEZ rows are valued, so the coast is counted once.
EEZ_LABEL_SUFFIX = '_EEZ'


# ============================================================================
# Per-pixel ecosystem carbon density
# ============================================================================

# Mangrove (Hamilton & Friess 2018 + IPCC 2014 zone BGB + Beck 2023 Köppen-Geiger + Sanderman 2018 SOC)
MANGROVE_BGB_AGB_RATIO_TROPICAL_WET = 0.49
MANGROVE_BGB_AGB_RATIO_TROPICAL_DRY = 0.29
MANGROVE_BGB_AGB_RATIO_SUBTROPICAL = 0.96
MANGROVE_TROPICAL_LAT_THRESHOLD = 23.5
MANGROVE_TROPICAL_WET_PRECIP_THRESHOLD_MM = 2000.0
MANGROVE_AGB_TO_C = 0.48   # Hamilton & Friess 2018
MANGROVE_BGB_TO_C = 0.39   # Howard et al. 2014

# IPCC Wetlands Supplement Table 4.5 supplies ratios. Code groups match the current coastal
# carbon method and PR #39, with codes 8 (Csa) and 26 (Dfb) assigned 0.96 as project proxies.
BECK_GROUPS = (
    ((1, 2, 3), MANGROVE_BGB_AGB_RATIO_TROPICAL_WET),
    ((4, 5, 6, 7, 9), MANGROVE_BGB_AGB_RATIO_TROPICAL_DRY),
    ((8, 11, 12, 14, 15, 26), MANGROVE_BGB_AGB_RATIO_SUBTROPICAL),
)
BECK_MAPPED_CODES = tuple(code for codes, _ in BECK_GROUPS for code in codes)
BECK_SEARCH_METRES = 5000.0
BECK_METRES_PER_CELL = 111195.0 / 120.0
# Hamilton & Friess 2018 EQ5: AGB (t/ha) falls linearly with distance from the equator.
MANGROVE_AGB_LAT_SLOPE_T_HA_PER_DEG = -6.4305
MANGROVE_AGB_LAT_INTERCEPT_T_HA = 271.747
# SOC used only when no SOC raster is supplied: Mg C/ha over the source depth (the top 1 m),
# poleward value first and then narrower latitude bands overriding it, so the equator ends up
# richest.
MANGROVE_FALLBACK_SOC_POLEWARD_MG_HA = 250.0
MANGROVE_FALLBACK_SOC_BANDS_MG_HA = ((25.0, 300.0), (20.0, 350.0), (15.0, 375.0), (10.0, 400.0))


def sample_beck_classes_from_band(band, band_row_start, grid_width, col, row, latitude,
                                  search_metres=BECK_SEARCH_METRES):
    """Sample native Beck V3 codes from a loaded latitude strip, filling NoData within 5 km.

    Pure array arithmetic matching PR #39 (`sample_beck_classes`): samples the containing cell
    directly, wraps longitude at the antimeridian, and for NoData (0) cells searches for the
    nearest nonzero climate class centre within `search_metres` using local cosine-latitude
    longitude scaling. Returns `(codes, filled_by_proximity)`.
    """
    col = np.asarray(col, dtype=np.float64)
    row = np.asarray(row, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)
    x = np.floor(col).astype(int)
    y = np.floor(row).astype(int)
    band_height = band.shape[0]
    stop = band_row_start + band_height

    codes = band[y - band_row_start, x % grid_width].copy()
    gaps = np.flatnonzero(codes == 0)
    filled = np.zeros(codes.shape, dtype=bool)
    if not gaps.size:
        return codes, filled

    radius = int(np.ceil(search_metres / BECK_METRES_PER_CELL))
    scale = np.cos(np.deg2rad(latitude[gaps]))
    width = int(np.ceil(radius / scale.min()))
    best = np.full(gaps.size, float(search_metres), dtype=np.float64)
    for dy in range(-radius, radius + 1):
        yy = y[gaps] + dy
        for dx in range(-width, width + 1):
            xx = x[gaps] + dx
            distance = BECK_METRES_PER_CELL * np.hypot(
                yy + 0.5 - row[gaps], (xx + 0.5 - col[gaps]) * scale)
            candidate = band[np.clip(yy - band_row_start, 0, band_height - 1), xx % grid_width]
            use = (candidate > 0) & (distance <= best) & (yy >= band_row_start) & (yy < stop)
            codes[gaps[use]] = candidate[use]
            best[use] = distance[use]
    filled[gaps] = codes[gaps] > 0
    return codes, filled


def calculate_mangrove_density_array(latitude_arr, soil_depth_share, precipitation_arr=None,
                                     soc_arr=None, koppen_arr=None):
    """
    Vectorised mangrove total carbon density (Mg C/ha).

    AGB: Hamilton & Friess (2018) EQ5 latitude regression
        AGB (t/ha) = max(0, -6.4305 * |lat| + 271.747)
    BGB: AGB x IPCC 2014 zone-specific ratio (0.49 tropical wet, 0.29 tropical
         dry, 0.96 subtropical). When koppen_arr is provided, Beck V3 classes
         mapped in BECK_GROUPS take priority, with NoData (0) and unmapped
         nonzero classes falling back to latitude (0.49 for |lat| < 23.5 deg,
         0.96 elsewhere). When koppen_arr is None and precipitation_arr is
         provided, legacy precipitation threshold applies.
    SOC: from soc_arr (Sanderman 2018 raster, 0-100 cm) when provided; otherwise a
         latitude step function for the top 1 m, 400 down to 250 Mg C/ha by zone.
         Either is multiplied by soil_depth_share, the configured depth over the
         source depth (0.3 for 30 of 100 cm).
    """
    lat_abs = np.abs(latitude_arr).astype(np.float64)
    agb_t_per_ha = np.maximum(
        0.0, MANGROVE_AGB_LAT_SLOPE_T_HA_PER_DEG * lat_abs + MANGROVE_AGB_LAT_INTERCEPT_T_HA)

    is_tropical = lat_abs < MANGROVE_TROPICAL_LAT_THRESHOLD
    if koppen_arr is None and precipitation_arr is not None:
        is_wet = precipitation_arr > MANGROVE_TROPICAL_WET_PRECIP_THRESHOLD_MM
        bgb_ratio = np.where(
            is_tropical & is_wet, MANGROVE_BGB_AGB_RATIO_TROPICAL_WET,
            np.where(is_tropical & ~is_wet, MANGROVE_BGB_AGB_RATIO_TROPICAL_DRY,
                     MANGROVE_BGB_AGB_RATIO_SUBTROPICAL),
        )
    else:
        bgb_ratio = np.where(
            is_tropical, MANGROVE_BGB_AGB_RATIO_TROPICAL_WET,
            MANGROVE_BGB_AGB_RATIO_SUBTROPICAL,
        )

    if koppen_arr is not None:
        for classes, ratio in BECK_GROUPS:
            bgb_ratio = np.where(np.isin(koppen_arr, classes), ratio, bgb_ratio)

    bgb_t_per_ha = agb_t_per_ha * bgb_ratio
    agb_c = agb_t_per_ha * MANGROVE_AGB_TO_C
    bgb_c = bgb_t_per_ha * MANGROVE_BGB_TO_C

    if soc_arr is not None:
        soc = soc_arr.astype(np.float64)
    else:
        soc = np.full_like(lat_abs, MANGROVE_FALLBACK_SOC_POLEWARD_MG_HA, dtype=np.float64)
        for lat_below, soc_mg_per_ha in MANGROVE_FALLBACK_SOC_BANDS_MG_HA:
            soc = np.where(lat_abs < lat_below, soc_mg_per_ha, soc)
    soc = soc * soil_depth_share

    return {
        'agb_c_mg_per_ha':   agb_c,
        'bgb_c_mg_per_ha':   bgb_c,
        'soil_c_mg_per_ha':  soc,
        'total_c_mg_per_ha': agb_c + bgb_c + soc,
    }


# Salt marsh (Chmura 2003 AGB + 2.5 BGB ratio + Maxwell 2024 MarSOC)
SALT_MARSH_AGB_MEDIAN_T_HA = 5.0
SALT_MARSH_BGB_AGB_RATIO = 2.5
SALT_MARSH_AGB_TO_C = 0.45
SALT_MARSH_BGB_TO_C = 0.41
SALT_MARSH_TROPICAL_BOOST_LAT = 25.0
SALT_MARSH_TROPICAL_BOOST_FACTOR = 1.2
# Salt-marsh SOC requires native 0-30 cm Maxwell v2 input (no latitude fallback).


def calculate_salt_marsh_density_array(latitude_arr, soil_depth_share=1.0, soc_arr=None):
    """Vectorised salt marsh carbon density (Mg C/ha) using native 0-30 cm Maxwell v2 SOC.

    Enforces soil_depth_share == 1.0, exact shape match with latitude_arr, and rejects
    missing soc_arr, +/-inf, or negative finite SOC. Preserves finite 0.0 and NaN missingness.
    """
    if soc_arr is None:
        raise ValueError(
            'Maxwell v2 native 0-30 cm salt-marsh SOC array is required; '
            'latitude-band fallback is disabled.')
    if float(soil_depth_share) != 1.0:
        raise ValueError(
            f'Native 0-30 cm Maxwell v2 salt-marsh SOC requires soil_depth_share == 1.0, '
            f'got {soil_depth_share!r}.')

    lat_abs = np.abs(np.asarray(latitude_arr, dtype=np.float64))
    soc = np.asarray(soc_arr, dtype=np.float64)
    if soc.shape != lat_abs.shape:
        raise ValueError(f'Salt-marsh soc_arr shape {soc.shape} != latitude_arr shape {lat_abs.shape}.')
    if np.isinf(soc).any():
        raise ValueError('Salt-marsh SOC contains +/-inf values.')
    finite = np.isfinite(soc)
    if (finite & (soc < 0.0)).any():
        raise ValueError('Salt-marsh SOC contains negative finite values.')

    agb_t_per_ha = np.where(
        lat_abs < SALT_MARSH_TROPICAL_BOOST_LAT,
        SALT_MARSH_AGB_MEDIAN_T_HA * SALT_MARSH_TROPICAL_BOOST_FACTOR,
        SALT_MARSH_AGB_MEDIAN_T_HA,
    ).astype(np.float64)
    bgb_t_per_ha = agb_t_per_ha * SALT_MARSH_BGB_AGB_RATIO
    agb_c = agb_t_per_ha * SALT_MARSH_AGB_TO_C
    bgb_c = bgb_t_per_ha * SALT_MARSH_BGB_TO_C

    return {
        'agb_c_mg_per_ha': agb_c,
        'bgb_c_mg_per_ha': bgb_c,
        'soil_c_mg_per_ha': soc,
        'total_c_mg_per_ha': agb_c + bgb_c + soc,
    }

def seagrass_pool_densities(biomass_c_mg_per_ha, agb_fraction, soil_c_mg_per_ha):
    """Per-pool seagrass carbon density (Mg C/ha), one value for every mapped pixel.

    The extent is a presence map with no genus or meadow type, so one biomass density is split
    above and below ground by `agb_fraction`, and soil is one density for the configured depth.
    """
    agb = biomass_c_mg_per_ha * agb_fraction
    bgb = biomass_c_mg_per_ha * (1.0 - agb_fraction)
    return {
        'agb_c_mg_per_ha':   agb,
        'bgb_c_mg_per_ha':   bgb,
        'soil_c_mg_per_ha':  soil_c_mg_per_ha,
        'total_c_mg_per_ha': agb + bgb + soil_c_mg_per_ha,
    }


# ============================================================================
# Column conventions
# ============================================================================

def stock_columns(ecosystem):
    """The four per-pool stock columns this module writes for an ecosystem, in write order (Mg C)."""
    return [f'{ecosystem}_agb_c_total_mg', f'{ecosystem}_bgb_c_total_mg',
            f'{ecosystem}_soil_c_total_mg', f'{ecosystem}_total_c_stock_mg']


def stock_to_value_columns(ecosystem):
    """Stock column -> storage-value column, in write order; the last pair is the ecosystem total.

    The ecosystem's own total drops the pool word (`mangrove_storage_value`), because that is
    the column gep_calculation sums across ecosystems.
    """
    agb, bgb, soil, total = stock_columns(ecosystem)
    return {agb: f'{ecosystem}_agb_storage_value',
            bgb: f'{ecosystem}_bgb_storage_value',
            soil: f'{ecosystem}_soil_storage_value',
            total: f'{ecosystem}_storage_value'}


# ============================================================================
# Per-pixel stock, accumulated per region
# ============================================================================

def pixel_stock_sums(coverage_block, region_id_block, ha_per_cell_block, latitude_block,
                     density_func, n_region_ids, extras=None):
    """Per-region carbon stock (Mg C) contributed by one block of pixels.

    Density is evaluated at each pixel's latitude -- plus whatever extra per-pixel rasters the
    ecosystem's density function takes -- multiplied by the hectares of habitat in the pixel, and
    accumulated into the region the pixel falls in. A pixel counts only where the habitat covers
    some of it, a region id is present, and the cell has area. A NaN soil density (a nodata pixel
    inside an external SOC raster) contributes zero instead of poisoning its region's total.

    coverage_block is the share of each cell the habitat covers, in [0, 1]. A 0/1 mask is the
    special case where a cell the habitat merely touches counts whole, which for a habitat about
    one cell wide roughly doubles its extent.

    Returns a dict keyed 'agb', 'bgb', 'soil', 'total', each a float array of length
    n_region_ids indexed by region id.
    """
    valid = (coverage_block > 0) & (region_id_block > 0) & (ha_per_cell_block > 0)
    densities = density_func(latitude_block, **(extras or {}))

    ha_valid = ha_per_cell_block[valid] * coverage_block[valid]
    region_valid = region_id_block[valid].astype(np.int64)
    agb_pixels = ha_valid * densities['agb_c_mg_per_ha'][valid]
    bgb_pixels = ha_valid * densities['bgb_c_mg_per_ha'][valid]
    soil_pixels = ha_valid * np.nan_to_num(densities['soil_c_mg_per_ha'][valid], nan=0.0)

    return {
        'agb': np.bincount(region_valid, weights=agb_pixels, minlength=n_region_ids),
        'bgb': np.bincount(region_valid, weights=bgb_pixels, minlength=n_region_ids),
        'soil': np.bincount(region_valid, weights=soil_pixels, minlength=n_region_ids),
        'total': np.bincount(region_valid, weights=agb_pixels + bgb_pixels + soil_pixels,
                             minlength=n_region_ids),
    }


def habitat_ha_without_input(coverage_block, region_id_block, ha_per_cell_block, input_block):
    """Hectares of counted habitat where an external raster holds no value (NaN).

    This diagnostic reports input coverage only. The calling task determines how missing
    inputs affect carbon stocks and completeness.
    """
    missing = ((coverage_block > 0) & (region_id_block > 0) & (ha_per_cell_block > 0)
               & np.isnan(input_block))
    return float((ha_per_cell_block[missing] * coverage_block[missing]).sum())


def covering_window_bounds(bounds, transform, height, width):
    """Floor-start / ceil-end integer pixel window guaranteed to cover `bounds` on a north-up grid.

    Returns `(col_start, row_start, n_cols, n_rows)` bounded strictly to `[0, width]` and
    `[0, height]`, or `None` if `bounds` does not intersect the raster extent.
    """
    if transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0:
        raise ValueError('covering_window_bounds requires an unrotated north-up transform.')
    left, bottom, right, top = bounds
    if left >= right or bottom >= top:
        return None
    col_start = max(0, int(math.floor((left - transform.c) / transform.a)))
    col_stop = min(int(width), int(math.ceil((right - transform.c) / transform.a)))
    row_start = max(0, int(math.floor((top - transform.f) / transform.e)))
    row_stop = min(int(height), int(math.ceil((bottom - transform.f) / transform.e)))
    if col_start >= col_stop or row_start >= row_stop:
        return None
    return col_start, row_start, col_stop - col_start, row_stop - row_start


def exact_tile_coverage(geoms, sindex, win_transform, n_rows, n_cols):
    """Compute exact planar polygon-cell intersection fractions on one north-up tile."""
    if (win_transform.b != 0 or win_transform.d != 0
            or win_transform.a <= 0 or win_transform.e >= 0):
        raise ValueError(
            'Exact coverage requires an unrotated north-up affine transform '
            '(b == 0, d == 0, a > 0, e < 0).')

    pixel_width = abs(win_transform.a)
    pixel_height = abs(win_transform.e)
    cell_area = pixel_width * pixel_height
    minx = win_transform.c
    maxy = win_transform.f
    maxx = minx + n_cols * pixel_width
    miny = maxy - n_rows * pixel_height
    tile_bounds = (minx, miny, maxx, maxy)

    coverage = np.zeros((n_rows, n_cols), dtype='float32')
    candidate_ids = list(sindex.intersection(tile_bounds))
    if not candidate_ids:
        return coverage

    local = shapely.intersection(
        shapely.union_all(geoms[candidate_ids]), box(*tile_bounds)
    )
    if local.is_empty or shapely.area(local) == 0:
        return coverage

    for part in shapely.get_parts(local):
        p_minx, p_miny, p_maxx, p_maxy = shapely.bounds(part)
        col_min_coord = (p_minx - win_transform.c) / pixel_width
        col_max_coord = (p_maxx - win_transform.c) / pixel_width
        row_min_coord = (win_transform.f - p_maxy) / pixel_height
        row_max_coord = (win_transform.f - p_miny) / pixel_height

        row_start = max(0, int(np.floor(row_min_coord)) - 1)
        row_stop = min(n_rows, int(np.ceil(row_max_coord)) + 2)
        col_start = max(0, int(np.floor(col_min_coord)) - 1)
        col_stop = min(n_cols, int(np.ceil(col_max_coord)) + 2)
        if row_start >= row_stop or col_start >= col_stop:
            continue

        candidate_rows, candidate_cols = np.meshgrid(
            np.arange(row_start, row_stop),
            np.arange(col_start, col_stop),
            indexing='ij',
        )
        x0 = win_transform.c + candidate_cols * win_transform.a
        x1 = win_transform.c + (candidate_cols + 1) * win_transform.a
        y0 = win_transform.f + candidate_rows * win_transform.e
        y1 = win_transform.f + (candidate_rows + 1) * win_transform.e
        cells = shapely.box(
            np.minimum(x0, x1), np.minimum(y0, y1),
            np.maximum(x0, x1), np.maximum(y0, y1),
        ).ravel()
        flat_rows = candidate_rows.ravel()
        flat_cols = candidate_cols.ravel()

        shapely.prepare(part)
        full = np.asarray(shapely.covers(part, cells), dtype=bool)
        values = np.zeros(len(cells), dtype='float32')
        values[full] = 1.0

        edge = ~full
        if edge.any():
            edge_intersects = edge & np.asarray(
                shapely.intersects(part, cells), dtype=bool
            )
        else:
            edge_intersects = edge
        if edge_intersects.any():
            clipped = shapely.area(
                shapely.intersection(cells[edge_intersects], part)
            )
            values[edge_intersects] = np.clip(
                clipped / cell_area, 0.0, 1.0
            ).astype('float32')

        np.add.at(coverage, (flat_rows, flat_cols), values)

    return np.clip(coverage, 0.0, 1.0)


# Floating-point polygon-clipping roundoff tolerance (distinct from real unsupported slivers).
PARTITION_ROUNDOFF_TOL = 1e-9
PARTITION_OVERLAP_ERROR_TOL = 1e-6


def exact_parent_cell_soil_partition(
    cell_marsh_geom,
    target_ha_cell,
    mx_sub_arr,
    mx_sub_transform,
):
    """Partition one parent 10-arc-second cell's exact marsh polygon over intersecting 30 m Maxwell pixels.

    Raises ValueError if total pixel-intersection weights exceed 1 + 1e-6 (detecting overlap
    errors rather than silently rescaling). Snaps only float64 roundoff <= 1e-9 to 1.0 so any
    substantive unsupported sliver remains unsupported and marks completeness False.
    """
    if cell_marsh_geom is None or cell_marsh_geom.is_empty or target_ha_cell <= 0.0:
        return 0.0, 0.0, 0.0
    marsh_area = float(shapely.area(cell_marsh_geom))
    if marsh_area <= 0.0:
        return 0.0, 0.0, 0.0
    if mx_sub_arr is None or mx_sub_arr.size == 0:
        return 0.0, float(target_ha_cell), 0.0

    soc = np.asarray(mx_sub_arr, dtype=np.float64)
    if np.isinf(soc).any():
        raise ValueError('Salt-marsh SOC contains +/-inf values.')
    finite = np.isfinite(soc)
    if (finite & (soc < 0.0)).any():
        raise ValueError('Salt-marsh SOC contains negative finite values.')
    if not finite.any():
        return 0.0, float(target_ha_cell), 0.0

    rr, cc = np.nonzero(finite)
    x0 = mx_sub_transform.c + cc * mx_sub_transform.a
    x1 = x0 + mx_sub_transform.a
    y0 = mx_sub_transform.f + rr * mx_sub_transform.e
    y1 = y0 + mx_sub_transform.e
    px_boxes = shapely.box(
        np.minimum(x0, x1), np.minimum(y0, y1),
        np.maximum(x0, x1), np.maximum(y0, y1),
    )
    shapely.prepare(cell_marsh_geom)
    hits = np.asarray(shapely.intersects(cell_marsh_geom, px_boxes), dtype=bool)
    if not hits.any():
        return 0.0, float(target_ha_cell), 0.0

    hit_areas = shapely.area(shapely.intersection(px_boxes[hits], cell_marsh_geom))
    weights = hit_areas / marsh_area
    w_sum = float(weights.sum())
    if w_sum > 1.0 + PARTITION_OVERLAP_ERROR_TOL:
        raise ValueError(
            f'Intersecting pixel weights sum to {w_sum:.9f} > 1 + {PARTITION_OVERLAP_ERROR_TOL}; '
            f'possible overlapping raster pixels or invalid geometry.')
    if abs(1.0 - w_sum) <= PARTITION_ROUNDOFF_TOL:
        w_sum = 1.0
    supported_ha = float(target_ha_cell) * min(1.0, w_sum)
    unsupported_ha = float(target_ha_cell) - supported_ha
    if abs(unsupported_ha) <= PARTITION_ROUNDOFF_TOL * max(1.0, float(target_ha_cell)):
        unsupported_ha = 0.0
        supported_ha = float(target_ha_cell)
    covered_soil_mg = float(target_ha_cell) * float((weights * soc[rr[hits], cc[hits]]).sum())
    return supported_ha, unsupported_ha, covered_soil_mg


def strict_series_sum(series):
    """Sum a pandas Series strictly: returns NaN if any entry is NaN."""
    s = pd.Series(series)
    return np.nan if s.isna().any() else float(s.sum())


def salt_marsh_stock_by_region_frame(region_ids, sums, id_col, area_atol=1e-9, area_rtol=1e-12):
    """Build per-region salt-marsh stock frame preserving missing-soil NaN vs true zero."""
    ids = [int(rid) for rid in region_ids]
    rows = []
    for rid in ids:
        target_ha = float(sums['target_ha'][rid])
        sup_ha = float(sums['supported_soil_ha'][rid])
        unsup_ha = float(sums['unsupported_soil_ha'][rid])
        area_tol = area_atol + area_rtol * abs(target_ha)
        if abs(target_ha - (sup_ha + unsup_ha)) > area_tol:
            raise ValueError(
                f'Area identity failed for region {rid}: target={target_ha} '
                f'vs supported+unsupported={sup_ha + unsup_ha} (tol={area_tol})')
        agb = float(sums['agb'][rid])
        bgb = float(sums['bgb'][rid])
        soil_cov = float(sums['soil_covered'][rid])
        complete = (target_ha == 0.0) or (unsup_ha <= PARTITION_ROUNDOFF_TOL * max(1.0, target_ha))
        soil_complete = soil_cov if complete else np.nan
        total_complete = (agb + bgb + soil_cov) if complete else np.nan
        rows.append({
            id_col: rid,
            'salt_marsh_agb_c_total_mg': agb,
            'salt_marsh_bgb_c_total_mg': bgb,
            'salt_marsh_soil_c_covered_mg': soil_cov,
            'salt_marsh_total_c_all_biomass_plus_covered_soil_mg': agb + bgb + soil_cov,
            'salt_marsh_soil_c_total_mg': soil_complete,
            'salt_marsh_total_c_stock_mg': total_complete,
            'salt_marsh_target_ha': target_ha,
            'salt_marsh_soil_supported_ha': sup_ha,
            'salt_marsh_soil_unsupported_ha': unsup_ha,
            'salt_marsh_soil_coverage_frac': (sup_ha / target_ha) if target_ha > 0.0 else np.nan,
            'salt_marsh_soil_complete': bool(complete),
        })
    return pd.DataFrame(rows)


def stock_by_region_frame(region_ids, sums, ecosystem, id_col):
    """The accumulated per-region sums as a frame, one row per region id in the order given."""
    ids = [int(region_id) for region_id in region_ids]
    agb, bgb, soil, total = stock_columns(ecosystem)
    return pd.DataFrame({
        id_col: ids,
        agb: [sums['agb'][region_id] for region_id in ids],
        bgb: [sums['bgb'][region_id] for region_id in ids],
        soil: [sums['soil'][region_id] for region_id in ids],
        total: [sums['total'][region_id] for region_id in ids],
    })


# ============================================================================
# Habitat extent on the marine surface
# ============================================================================

def intersect_features_with_regions(gdf_features, gdf_regions, desc):
    """Clip a habitat layer to each region, keeping the region's attributes on every piece.

    Region by region rather than one bulk overlay, so a global run stays legible behind a
    progress bar. Two things keep it from being slow:

    The candidate set comes from the spatial index's `intersects` predicate rather than a
    bounding-box hit. Coastal habitat is long and thin while an EEZ region is huge, so a box
    test returns almost the whole layer; asking for real intersections drops about four fifths
    of it.

    A polygon that lies WHOLLY inside a region does not need clipping at all, only the region's
    attributes, and about nine in ten of them do. Only the boundary-straddling remainder goes
    through the overlay, which is the expensive part. On the largest regions that turns roughly
    165,000 overlay inputs into 18,000.

    Regions the habitat does not reach contribute no rows.
    """
    feature_sindex = gdf_features.sindex
    region_columns = [c for c in gdf_regions.columns if c != 'geometry']
    pieces = []
    for _, region in tqdm(gdf_regions.iterrows(), total=len(gdf_regions), desc=desc):
        touching = feature_sindex.query(region.geometry, predicate='intersects')
        if not len(touching):
            continue
        wholly_inside = set(feature_sindex.query(region.geometry, predicate='contains').tolist())

        inside_positions = [i for i in touching if i in wholly_inside]
        if inside_positions:
            whole = gdf_features.iloc[inside_positions].reset_index(drop=True)
            for column in region_columns:
                whole[column] = region[column]
            pieces.append(whole)

        cut_positions = [i for i in touching if i not in wholly_inside]
        if cut_positions:
            region_gdf = gpd.GeoDataFrame([region], crs=gdf_regions.crs)
            clipped = gpd.overlay(gdf_features.iloc[cut_positions], region_gdf,
                                  how='intersection')
            if not clipped.empty:
                pieces.append(clipped)

    if not pieces:
        raise ValueError(f'No intersections found ({desc}).')
    return gpd.GeoDataFrame(pd.concat(pieces, ignore_index=True), crs=gdf_regions.crs)


def add_equal_area_ha(gdf):
    """Polygon extent measured on the equal-area grid, in m2 and hectares.

    The returned frame is in the equal-area projection, which is what the polygon-level outputs
    are written in.
    """
    gdf = gdf.to_crs(epsg=EQUAL_AREA_EPSG)
    gdf['area_m2'] = gdf.geometry.area
    gdf['area_ha'] = gdf['area_m2'] / M2_PER_HA
    return gdf


def area_by_region(gdf_pieces, gdf_regions, id_col, how):
    """Hectares of habitat per region, carrying the region's attributes and geometry.

    `how` is the merge onto the region table: 'right' keeps every region, so a region with no
    habitat reports zero hectares; 'left' keeps only the regions the habitat reaches.
    """
    totals = gdf_pieces.groupby(id_col)['area_ha'].sum().reset_index()
    totals = totals.merge(gdf_regions, how=how, on=id_col)
    totals['area_ha'] = totals['area_ha'].fillna(0)
    # The merge on the region id brought each region's geometry; never attach it by row position.
    return gpd.GeoDataFrame(totals, geometry='geometry', crs=gdf_regions.crs)


def presence_area_by_zone(presence, zone_masks, pixel_area_ha):
    """Hectares of present pixels in each zone, a pixel belonging to every zone that holds its centre.

    `zone_masks` maps a zone id to a boolean array shaped like `presence`, True where the zone holds
    the pixel's centre. `pixel_area_ha` broadcasts to `presence`; on a geographic grid it is one
    value per row. Zones can overlap, so a pixel inside two zones counts in both zone totals.

    Returns a dict:
        area_ha: zone id -> hectares the zone holds (zones holding none are absent).
        shared_ha: zone id -> the part of that area another zone also holds.
        presence_ha: every present pixel, whether or not a zone holds it.
        unique_ha: every pixel some zone holds, counted once.
        overlap_counted_ha: what the zone totals add on top of unique_ha, each pixel's area once
            for every zone past the first.
    """
    pixel_area_ha = np.broadcast_to(pixel_area_ha, presence.shape)
    selected = {zone_id: presence & mask for zone_id, mask in zone_masks.items()}
    holders = np.zeros(presence.shape, dtype=np.int32)
    for held in selected.values():
        holders += held
    multiple = holders > 1
    area_ha, shared_ha = {}, {}
    for zone_id, held in selected.items():
        if held.any():
            area_ha[zone_id] = float(pixel_area_ha[held].sum())
            shared_ha[zone_id] = float(pixel_area_ha[held & multiple].sum())
    return {
        'area_ha': area_ha,
        'shared_ha': shared_ha,
        'presence_ha': float(pixel_area_ha[presence].sum()),
        'unique_ha': float(pixel_area_ha[holders > 0].sum()),
        'overlap_counted_ha': float((pixel_area_ha[multiple] * (holders[multiple] - 1)).sum()),
    }


def seagrass_stock_by_region(df_area, id_col, densities):
    """Per-region seagrass stock (Mg C): the region's hectares times each pool's density.

    One density applies everywhere (seagrass_pool_densities), so the stock is the area table
    scaled, one row per row of `df_area`. The total is the three pools added.
    """
    area_ha = df_area['area_ha'].to_numpy(dtype=np.float64)
    agb, bgb, soil, total = stock_columns('seagrass')
    df_stock = pd.DataFrame({
        id_col: df_area[id_col].to_numpy(),
        agb: area_ha * densities['agb_c_mg_per_ha'],
        bgb: area_ha * densities['bgb_c_mg_per_ha'],
        soil: area_ha * densities['soil_c_mg_per_ha'],
    })
    df_stock[total] = df_stock[agb] + df_stock[bgb] + df_stock[soil]
    return df_stock


# ============================================================================
# Physical stock -> GEP
# ============================================================================

def rental_price_for_year(df_prices, year, price_column):
    """The rental social cost of carbon a year's stock is valued at ($ per Mg C)."""
    return float(df_prices.loc[df_prices['year'] == year, price_column].iloc[0])


def apply_rental_price(df_stock, stock_to_value, rental_scc, year, price_column):
    """Physical to GEP: every pool's stock (Mg C) priced at the rental SCC ($ per Mg C).

    The price and the year travel with the values so the written table states what it was
    valued at rather than leaving it to the filename.
    """
    df = df_stock.copy()
    df['year'] = year
    df[price_column] = rental_scc
    for stock_col, value_col in stock_to_value.items():
        df[value_col] = df[stock_col] * rental_scc
    return df


def combine_ecosystem_areas_and_stocks(area_frames, stock_frames, df_regions, id_col):
    """One row per region: each habitat's area, per-pool stock, coverage metadata, and totals."""
    df_combined = None
    for ecosystem in COASTAL_ECOSYSTEMS:
        if ecosystem not in area_frames:
            continue
        area = area_frames[ecosystem][[id_col, 'area_ha']].rename(
            columns={'area_ha': f'{ecosystem}_area_ha'})
        df_combined = area if df_combined is None else df_combined.merge(
            area, on=id_col, how='outer')

    area_cols = [f'{ecosystem}_area_ha' for ecosystem in COASTAL_ECOSYSTEMS]
    for ecosystem in COASTAL_ECOSYSTEMS:
        if ecosystem not in area_frames:
            df_combined[f'{ecosystem}_area_ha'] = 0.0
    df_combined[area_cols] = df_combined[area_cols].fillna(0.0)
    df_combined['total_coastal_carbon_area_ha'] = df_combined[area_cols].sum(axis=1)

    sm_meta_cols = [
        'salt_marsh_soil_c_covered_mg',
        'salt_marsh_total_c_all_biomass_plus_covered_soil_mg',
        'salt_marsh_target_ha', 'salt_marsh_soil_supported_ha',
        'salt_marsh_soil_unsupported_ha', 'salt_marsh_soil_coverage_frac',
        'salt_marsh_soil_complete',
    ]
    for ecosystem in COASTAL_ECOSYSTEMS:
        cols = stock_columns(ecosystem)
        extra = [c for c in sm_meta_cols if ecosystem == 'salt_marsh' and ecosystem in stock_frames and c in stock_frames[ecosystem].columns]
        if ecosystem in stock_frames:
            df_combined = df_combined.merge(
                stock_frames[ecosystem][[id_col] + cols + extra], on=id_col, how='left')
        else:
            for col in cols:
                df_combined[col] = 0.0

    for ecosystem in COASTAL_ECOSYSTEMS:
        no_hab = df_combined[f'{ecosystem}_area_ha'] == 0
        for col in stock_columns(ecosystem):
            df_combined.loc[no_hab, col] = df_combined.loc[no_hab, col].fillna(0.0)

    complete_total_cols = [f'{ecosystem}_total_c_stock_mg' for ecosystem in COASTAL_ECOSYSTEMS]
    df_combined['total_carbon_stock_mg'] = df_combined[complete_total_cols].sum(axis=1, skipna=False)
    partial_cols = [
        'mangrove_total_c_stock_mg',
        'salt_marsh_total_c_all_biomass_plus_covered_soil_mg'
        if 'salt_marsh_total_c_all_biomass_plus_covered_soil_mg' in df_combined.columns
        else 'salt_marsh_total_c_stock_mg',
        'seagrass_total_c_stock_mg',
    ]
    df_combined['total_carbon_stock_all_biomass_plus_covered_soil_mg'] = df_combined[partial_cols].sum(axis=1, skipna=False)

    return df_combined.merge(df_regions, on=id_col, how='left')


def coastal_carbon_storage_value_frame(df_areas, df_price, value_frames, id_col, base_year):
    """Marine-surface (r566) GEP frame preserving missingness for incomplete soil regions."""
    df_gep = df_areas.copy()
    df_gep['year'] = base_year
    df_gep = df_gep.merge(df_price, on='year', how='left')

    for ecosystem in COASTAL_ECOSYSTEMS:
        value_col = f'{ecosystem}_storage_value'
        partial_col = f'{ecosystem}_storage_value_all_biomass_plus_covered_soil'
        extra_cov = [partial_col] if partial_col in value_frames[ecosystem].columns else []
        df_gep = df_gep.merge(value_frames[ecosystem][[id_col, value_col] + extra_cov], on=id_col, how='left')
        no_hab = df_gep[f'{ecosystem}_area_ha'] == 0
        df_gep.loc[no_hab, value_col] = df_gep.loc[no_hab, value_col].fillna(0.0)
        for col in extra_cov:
            df_gep.loc[no_hab, col] = df_gep.loc[no_hab, col].fillna(0.0)

    val_cols = [f'{ecosystem}_storage_value' for ecosystem in COASTAL_ECOSYSTEMS]
    df_gep['coastal_carbon_storage_value'] = df_gep[val_cols].sum(axis=1, skipna=False)
    cov_cols = [
        'mangrove_storage_value',
        'salt_marsh_storage_value_all_biomass_plus_covered_soil'
        if 'salt_marsh_storage_value_all_biomass_plus_covered_soil' in df_gep.columns
        else 'salt_marsh_storage_value',
        'seagrass_storage_value',
    ]
    df_gep['coastal_carbon_storage_value_all_biomass_plus_covered_soil'] = df_gep[cov_cols].sum(axis=1, skipna=False)
    df_gep['coastal_carbon_complete'] = df_gep['coastal_carbon_storage_value'].notna()

    return df_gep[df_gep['total_coastal_carbon_area_ha'] > 0]


def eez_storage_value_by_iso3(df_r566, region_label_col='eemarine_r566_label'):
    """Marine surface reduced to `_EEZ` rows carrying complete value, partial subtotal, and coverage."""
    is_eez = df_r566[region_label_col].astype(str).str.endswith(EEZ_LABEL_SUFFIX)
    keep = ['iso3_r250_label', 'coastal_carbon_storage_value']
    optional = [
        'coastal_carbon_storage_value_all_biomass_plus_covered_soil',
        'coastal_carbon_complete', 'salt_marsh_target_ha',
        'salt_marsh_soil_supported_ha', 'salt_marsh_soil_unsupported_ha',
        'salt_marsh_soil_coverage_frac',
    ]
    keep.extend([c for c in optional if c in df_r566.columns])
    return df_r566[is_eez][keep].rename(columns={'coastal_carbon_storage_value': 'value'})


def collapse_to_iso3_r250(df_value_by_iso3, df_r264, positive_area_iso3=None):
    """One row per country preserving NaN for incomplete-soil countries vs 0.0 for no-habitat countries."""
    canonical = df_r264[df_r264['ee_r264_label'] == df_r264['iso3_r250_label']].copy()
    has_eez = set(df_value_by_iso3['iso3_r250_label'].unique())
    if positive_area_iso3 is not None:
        missing_pos = sorted(set(positive_area_iso3) - has_eez)
        if missing_pos:
            raise ValueError(
                f'Positive-area coastal countries unexpectedly omitted from EEZ value table: {missing_pos}')

    df_merged = canonical.merge(df_value_by_iso3, on='iso3_r250_label', how='left')
    no_coastal = ~df_merged['iso3_r250_label'].isin(has_eez)
    df_merged.loc[no_coastal, 'value'] = 0.0
    pcol = 'coastal_carbon_storage_value_all_biomass_plus_covered_soil'
    if pcol in df_merged.columns:
        df_merged.loc[no_coastal, pcol] = 0.0
    if 'coastal_carbon_complete' in df_merged.columns:
        df_merged.loc[no_coastal, 'coastal_carbon_complete'] = True
    for ha_col in ('salt_marsh_target_ha', 'salt_marsh_soil_supported_ha', 'salt_marsh_soil_unsupported_ha'):
        if ha_col in df_merged.columns:
            df_merged.loc[no_coastal, ha_col] = 0.0

    agg = {'value': strict_series_sum}
    if pcol in df_merged.columns:
        agg[pcol] = strict_series_sum
    if 'coastal_carbon_complete' in df_merged.columns:
        agg['coastal_carbon_complete'] = 'all'
    for ha_col in ('salt_marsh_target_ha', 'salt_marsh_soil_supported_ha', 'salt_marsh_soil_unsupported_ha'):
        if ha_col in df_merged.columns:
            agg[ha_col] = 'sum'
    metadata_cols = [c for c in df_merged.columns if c not in agg and c != 'iso3_r250_label']
    agg.update({c: 'first' for c in metadata_cols})
    out = df_merged.groupby('iso3_r250_label', as_index=False).agg(agg)
    if 'salt_marsh_target_ha' in out.columns and 'salt_marsh_soil_supported_ha' in out.columns:
        out['salt_marsh_soil_coverage_frac'] = np.where(
            out['salt_marsh_target_ha'] > 0,
            out['salt_marsh_soil_supported_ha'] / out['salt_marsh_target_ha'],
            np.nan,
        )
    return out
