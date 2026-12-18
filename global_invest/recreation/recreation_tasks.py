"""Recreation/tourism GEP tasks: site quality -> banded travel-cost flows -> three channels.

The method is the author's zonal travel-cost rewrite; tasks publish their own inputs
(publish_inputs), read data references from es_parameters.csv, and aggregate DIRECTLY on r250
(the country-id raster is iso3_r250_id, so the aggregation surface and the one-row-per-country
collapse coincide).

The flow engine windows by COUNTRY and latitude strip where the source windows by parameter group and tile. The maths is
pixel-local within the fixed 50 km cutoff and the country ids partition every group's pixels,
so the two give the same flows (convolution is linear over the partition); a test pins that on
a shared toy grid. Country windows are smaller: a worldwide archetype group's window is the
whole globe, a country's window is the country plus a 50 km buffer. Convolutions run in memory
(scipy fftconvolve) on those windows instead of through file-based tiles.

Data staging map (drive Recreation/data/ tree -> base_data/global_invest/recreation/):
0_inputs/* -> the module root; 0_processed_raster_inputs/<sub>/* -> <sub>/*. File names are
kept EXACTLY as shipped (including the fuel-cost CSV's spelling) so staging is a copy, not a
rename layer. The airfare matrix is the author's own staged scrape output; the scraper stays
in the author's repository, so this module makes no network request.
"""
import os

import numpy as np
import pandas as pd
import pygeoprocessing
from osgeo import gdal, osr
from scipy import ndimage, signal

import hazelbean as hb
from global_invest import utilities
from global_invest.recreation import recreation_functions as rf


# --- Raster-chain steps (site quality) ---
def calculate_environment_index(lulc_share_paths, pa_share_path, output_path):
    """LULC class-share rasters + PA share -> environment class raster (0-3)."""
    def op(crop, forest, grass, othernat, urban, water, pa):
        return rf.environment_class_array(crop, forest, grass, othernat, urban, water, pa)
    base_list = [(lulc_share_paths[c], 1) for c in rf.RECREATION_LULC_CLASSES] + [(pa_share_path, 1)]
    pygeoprocessing.raster_calculator(base_list, op, output_path, gdal.GDT_Int32, rf.INT_NDV,
                                      calc_raster_stats=True)


def calculate_accessibility_index(urban_share_path, road_distance_path, output_path):
    """Urban share + distance-to-road rasters -> accessibility class raster (1-5)."""
    pygeoprocessing.raster_calculator(
        [(urban_share_path, 1), (road_distance_path, 1)], rf.accessibility_class_array,
        output_path, gdal.GDT_Int32, rf.INT_NDV)


def rank_recreation_sites(accessibility_index_path, environment_index_path, output_path):
    pygeoprocessing.raster_calculator(
        [(accessibility_index_path, 1), (environment_index_path, 1)], rf.site_rank_array,
        output_path, gdal.GDT_Int32, rf.INT_NDV)


def extract_high_quality_sites(ranked_sites_path, output_path):
    def op(site_class):
        return np.where(site_class == rf.RECREATION_HQ_SITE_CLASS, 1, 0).astype(np.int32)
    pygeoprocessing.raster_calculator([(ranked_sites_path, 1)], op, output_path,
                                      gdal.GDT_Int32, rf.INT_NDV)


def dissolve_high_quality_sites(hq_sites_path, output_path, site_sizes_path):
    """Contiguous high-quality pixels labelled into discrete sites (8-connected), for reporting.

    The flows allocate to high-quality pixels. Within each distance band, trips are divided
    equally among reachable high-quality pixels. The site table then sums each site's pixels.
    Writes the site-id raster (0 = not a site, 1..N = site id) and a per-site pixel-count
    table."""
    hq_nodata = pygeoprocessing.get_raster_info(hq_sites_path)['nodata'][0]
    ds = gdal.Open(hq_sites_path)
    hq_array = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    is_hq = (hq_array == 1) if hq_nodata is None else ((hq_array != hq_nodata) & (hq_array == 1))
    labeled, n_sites = ndimage.label(is_hq, structure=np.ones((3, 3)))
    hb.log('recreation: %d discrete high-quality sites (%d HQ pixels, %.1f px/site mean)'
           % (n_sites, int(is_hq.sum()), is_hq.sum() / max(n_sites, 1)))

    pygeoprocessing.new_raster_from_base(hq_sites_path, output_path, gdal.GDT_Int32, [0])
    out_ds = gdal.Open(output_path, gdal.GA_Update)
    out_ds.GetRasterBand(1).WriteArray(labeled.astype(np.int32))
    out_ds.GetRasterBand(1).FlushCache()
    out_ds = None

    site_ids, pixel_counts = np.unique(labeled[labeled > 0], return_counts=True)
    pd.DataFrame({'site_id': site_ids, 'pixel_count': pixel_counts}).to_csv(
        site_sizes_path, index=False)


# --- Overnights ---
def rasterize_presence(vector_path, ref_raster_path, output_path):
    """Vector features -> additive presence counts on the reference grid (hotel points)."""
    ref_info = pygeoprocessing.geoprocessing.get_raster_info(ref_raster_path)
    pygeoprocessing.geoprocessing.create_raster_from_bounding_box(
        target_bounding_box=ref_info['bounding_box'], target_raster_path=output_path,
        target_pixel_size=ref_info['pixel_size'], target_pixel_type=gdal.GDT_Int16,
        target_srs_wkt=ref_info['projection_wkt'], target_nodata=rf.INT_NDV, fill_value=0)
    pygeoprocessing.geoprocessing.rasterize(
        vector_path=vector_path, target_raster_path=output_path, burn_values=[1],
        option_list=['ALL_TOUCHED=TRUE', 'MERGE_ALG=ADD'])


def count_hotels_by_country(hotel_raster_path, country_id_path):
    """National hotel-pixel counts in one streaming pass, so the allocation's denominator is
    the country's whole hotel stock rather than whatever one raster block holds."""
    totals = {}
    hotel_ds = gdal.Open(hotel_raster_path); hotel_band = hotel_ds.GetRasterBand(1)
    country_ds = gdal.Open(country_id_path); country_band = country_ds.GetRasterBand(1)
    for block_info in pygeoprocessing.iterblocks((hotel_raster_path, 1), offset_only=True):
        xoff, yoff = block_info['xoff'], block_info['yoff']
        wx, wy = block_info['win_xsize'], block_info['win_ysize']
        hotels = hotel_band.ReadAsArray(xoff, yoff, wx, wy)
        countries = country_band.ReadAsArray(xoff, yoff, wx, wy)
        mask = hotels > 0
        for country_id in np.unique(countries[mask]):
            if country_id > 0:
                totals[int(country_id)] = totals.get(int(country_id), 0.0) + float(
                    hotels[mask & (countries == country_id)].sum())
    hotel_band = None; hotel_ds = None
    country_band = None; country_ds = None
    return totals


def allocate_overnights_raster(country_overnights_map, hotel_raster_path, country_id_path,
                               output_path):
    country_hotel_totals = count_hotels_by_country(hotel_raster_path, country_id_path)
    pygeoprocessing.raster_calculator(
        [(hotel_raster_path, 1), (country_id_path, 1)],
        lambda hotels, countries: rf.allocate_overnights_array(
            hotels, countries, country_overnights_map, country_hotel_totals),
        output_path, gdal.GDT_Float32, rf.FLOAT_NDV)


def read_unwto_sheets(path):
    """The UNWTO all-data workbook's two accommodation sheets, each read from its own header row.

    Args:
        path (str): the UNWTO all-data workbook.

    Returns:
        dict: tourism type -> that type's accommodation sheet, ready for clean_unwto_data.
    """
    sheets = {}
    for tourism_type, sheet_name in rf.UNWTO_ACCOMMODATION_SHEETS.items():
        banner_sheet = pd.read_excel(path, sheet_name=sheet_name)
        sheets[tourism_type] = pd.read_excel(
            path, sheet_name=sheet_name, skiprows=rf.unwto_header_row_index(banner_sheet))
    return sheets


def read_unwto_arrivals_sheet(path, sheet_name='Inbound Tourism-Regions'):
    """An inbound-arrivals sheet (by region, purpose or transport) read from its own header row (same banner rule)."""
    banner_sheet = pd.read_excel(path, sheet_name=sheet_name)
    return pd.read_excel(path, sheet_name=sheet_name,
                         skiprows=rf.unwto_header_row_index(banner_sheet))


# --- The flow engine ---
def pixel_height_km(raster_path):
    """The raster's north-south pixel size in kilometers, and whether its grid is in degrees."""
    info = pygeoprocessing.get_raster_info(raster_path)
    pixel_size_native = abs(info['pixel_size'][1])
    srs = osr.SpatialReference()
    srs.ImportFromWkt(info['projection_wkt'])
    if srs.IsGeographic():
        return pixel_size_native * rf.KM_PER_DEGREE, True
    linear_unit_name = srs.GetLinearUnitsName()
    if linear_unit_name and 'kilomet' in linear_unit_name.lower():
        return pixel_size_native, False
    return pixel_size_native / 1000.0, False


def assert_rasters_aligned(reference_path, other_paths_by_name, tolerance=1e-6):
    """Raise if any raster leaves the reference's pixel grid: window offsets are reused
    across rasters, and a grid mismatch returns geographically wrong data instead of an
    error."""
    ref_info = pygeoprocessing.get_raster_info(reference_path)
    problems = []
    for name, path in other_paths_by_name.items():
        info = pygeoprocessing.get_raster_info(path)
        if info['raster_size'] != ref_info['raster_size']:
            problems.append(f"{name}: raster_size {info['raster_size']} != {ref_info['raster_size']}")
            continue
        if any(abs(a - b) > tolerance for a, b in zip(info['pixel_size'], ref_info['pixel_size'])):
            problems.append(f"{name}: pixel_size {info['pixel_size']} != {ref_info['pixel_size']}")
        if any(abs(a - b) > tolerance for a, b in zip(info['bounding_box'], ref_info['bounding_box'])):
            problems.append(f"{name}: bounding_box differs from the reference")
    if problems:
        raise ValueError('raster grid mismatch; align to the population grid first:\n'
                         + '\n'.join(problems))


def scan_id_bboxes(id_raster_path, nodata):
    """One streaming pass over an id raster: id -> [row_min, row_max, col_min, col_max]."""
    bboxes = {}
    ds = gdal.Open(id_raster_path)
    band = ds.GetRasterBand(1)
    for block_info in pygeoprocessing.iterblocks((id_raster_path, 1), offset_only=True):
        xoff, yoff = block_info['xoff'], block_info['yoff']
        block = band.ReadAsArray(xoff, yoff, block_info['win_xsize'], block_info['win_ysize'])
        present = np.unique(block[(block != nodata) & (block > 0)])
        for raw_id in present:
            raw_id = int(raw_id)
            rows, cols = np.where(block == raw_id)
            r0, r1 = rows.min() + yoff, rows.max() + yoff
            c0, c1 = cols.min() + xoff, cols.max() + xoff
            if raw_id not in bboxes:
                bboxes[raw_id] = [r0, r1, c0, c1]
            else:
                box = bboxes[raw_id]
                box[0], box[1] = min(box[0], r0), max(box[1], r1)
                box[2], box[3] = min(box[2], c0), max(box[3], c1)
    ds = None
    return bboxes


def accumulate_window(band, xoff, yoff, window_contribution):
    """Read-modify-write add: buffered country windows overlap, so a later country's
    contribution to a shared window adds to, never overwrites, an earlier one's."""
    existing = band.ReadAsArray(xoff, yoff, window_contribution.shape[1],
                                window_contribution.shape[0])
    band.WriteArray(existing + window_contribution, xoff, yoff)


def calculate_recreation_flows(inputs, outputs, country_to_group_map, group_params,
                               max_distance_km, max_bands, population_count_scale=1.0):
    """The banded flow model over per-country windows; maths as the source per pixel.

    Per population pixel with its country's (a, b): budget = pop * population_count_scale * a; each band's share is
    the closed-form CDF difference; a band's fixed budget splits evenly over the high-quality
    pixels its ring reaches (any country's pixels -- the window is buffered by the cutoff); no
    high-quality pixel in reach makes the share unmet; value prices the round trip to the band
    midpoint at the origin country's per-km fuel cost; demand beyond the cutoff is
    unconditionally unmet. On a degree grid each five-degree strip has its own east-west pixel size,
    so a ring keeps its distance at every latitude. Visits and value land on the high-quality pixels, and
    `write_site_table` then sums them over the dissolved sites.

    inputs: 'hq_sites', 'hq_sites_dissolved', 'population', 'country_id', 'country_costs', and
            'country_ids', the account's countries, for the list of gaps.
    outputs: 'visits', 'value', 'unmet' rasters; 'site_table', 'group_table',
             'missing_cost_iso3' CSVs.
    """
    assert_rasters_aligned(inputs['population'], {
        'hq_sites': inputs['hq_sites'], 'country_id': inputs['country_id']})

    raster_info = pygeoprocessing.get_raster_info(inputs['population'])
    px_x, px_y = abs(raster_info['pixel_size'][0]), abs(raster_info['pixel_size'][1])
    if abs(px_x - px_y) > 1e-9 * max(px_x, px_y):
        raise ValueError('population raster has non-square pixels; the ring geometry assumes '
                         'one pixel_size_km for both axes')
    dy_km, is_geographic = pixel_height_km(inputs['population'])
    geotransform = raster_info['geotransform']
    pop_nodata = raster_info['nodata'][0]
    n_cols, n_rows = raster_info['raster_size']

    cost_df = pd.read_csv(inputs['country_costs'])
    cost_map = {cid: price * rf.GFEI_LITERS_PER_KM for cid, price in
                zip(cost_df['iso3_r250_id'], cost_df[rf.RECREATION_FUEL_COST_COL])}

    for key in ('visits', 'value', 'unmet'):
        pygeoprocessing.new_raster_from_base(
            inputs['population'], outputs[key], gdal.GDT_Float32, [rf.FLOAT_NDV])
        ds = gdal.Open(outputs[key], gdal.GA_Update)
        ds.GetRasterBand(1).Fill(0)
        ds = None

    country_nodata = pygeoprocessing.get_raster_info(inputs['country_id'])['nodata'][0]
    bboxes = scan_id_bboxes(inputs['country_id'], country_nodata)

    # The cutoff and band edges are the same for every group (b only shapes the split). As in the source,
    # a group's strips run from its first row to its last, and each ring takes its strip's center latitude.
    cutoff_km, edges = rf.compute_group_bands(dy_km, max_distance_km, max_bands)
    n_bands = len(edges) - 1
    strips_by_group = {}
    for group_id in set(country_to_group_map.values()):
        rows = [bboxes[c][:2] for c in bboxes if country_to_group_map.get(c) == group_id]
        if rows:
            first_row, last_row = min(row[0] for row in rows), max(row[1] for row in rows)
            strips_by_group[group_id] = rf.latitude_strips(first_row, last_row) if is_geographic else [(first_row, last_row)]
    kernels_by_dx = {}

    # Every country of the account is checked, so one the loop below never reaches is still a gap and not a zero.
    every_country = set(bboxes) | set(country_to_group_map) | {int(c) for c in inputs.get('country_ids', [])}
    no_params = sorted(c for c in every_country if country_to_group_map.get(c) not in group_params)
    no_cost = sorted(c for c in every_country if not np.isfinite(cost_map.get(c, np.nan)))
    group_qa = {}

    hq_nodata = pygeoprocessing.get_raster_info(inputs['hq_sites'])['nodata'][0]
    pop_ds = gdal.Open(inputs['population']); pop_band = pop_ds.GetRasterBand(1)
    country_ds = gdal.Open(inputs['country_id']); country_band = country_ds.GetRasterBand(1)
    hq_ds = gdal.Open(inputs['hq_sites']); hq_band = hq_ds.GetRasterBand(1)
    out_handles = {}
    for key in ('visits', 'value', 'unmet'):
        ds = gdal.Open(outputs[key], gdal.GA_Update)
        out_handles[key] = (ds, ds.GetRasterBand(1))

    for country_id in sorted(bboxes):
        group_id = country_to_group_map.get(country_id)
        params = group_params.get(group_id) if group_id is not None else None
        if params is None:
            continue
        a, b = params['a'], params['b']
        cost_per_km = cost_map.get(country_id, np.nan)
        if not np.isfinite(cost_per_km):
            cost_per_km = 0.0

        r0, r1, c0, c1 = bboxes[country_id]
        qa = group_qa.setdefault(group_id, {
            'param_group': group_id, 'participation_param_a': a, 'distance_param_b': b,
            'cutoff_km': cutoff_km, 'n_bands': n_bands, 'population_count_scale': population_count_scale,
            'budget_total': 0.0, 'realized_total': 0.0, 'unmet_total': 0.0})

        for strip_first, strip_last in strips_by_group[group_id]:
            s0, s1 = max(r0, strip_first), min(r1, strip_last)
            if s0 > s1:
                continue
            if is_geographic:
                latitude = geotransform[3] + 0.5 * (strip_first + strip_last + 1) * geotransform[5]
                dx_km = rf.east_west_pixel_km(latitude, dy_km)
            else:
                dx_km = dy_km
            if dx_km not in kernels_by_dx:
                kernels_by_dx[dx_km] = [
                    rf.ring_kernel_array(edges[k], edges[k + 1], dx_km, dy_km).astype(np.float64) for k in range(n_bands)]
            kernels = kernels_by_dx[dx_km]
            buffer_x, buffer_y = int(np.ceil(cutoff_km / dx_km)), int(np.ceil(cutoff_km / dy_km))
            columns = c0 + np.flatnonzero(
                (country_band.ReadAsArray(int(c0), int(s0), int(c1 - c0 + 1), int(s1 - s0 + 1)) == country_id).any(axis=0))
            # A country split by the date line spans every column, so distant parts get their own windows.
            for first_col, last_col in rf.column_runs(columns, 2 * buffer_x):
                yoff, xoff = int(max(s0 - buffer_y, 0)), int(max(first_col - buffer_x, 0))
                wy = int(min(s1 + buffer_y + 1, n_rows)) - yoff
                wx = int(min(last_col + buffer_x + 1, n_cols)) - xoff

                pop_sub = pop_band.ReadAsArray(xoff, yoff, wx, wy).astype(np.float64)
                country_sub = country_band.ReadAsArray(xoff, yoff, wx, wy)
                # The margin is read for its sites. Its people belong to the window that owns them.
                own = np.zeros((wy, wx), dtype=bool)
                own[s0 - yoff:s1 - yoff + 1, first_col - xoff:last_col - xoff + 1] = True
                valid = (pop_sub != pop_nodata) & ~np.isnan(pop_sub) & (pop_sub > 0) \
                    & (country_sub == country_id) & own
                if not valid.any():
                    continue
                hq_sub = hq_band.ReadAsArray(xoff, yoff, wx, wy)
                budget = np.where(valid, pop_sub * population_count_scale * a, 0.0)
                site_ind = (hq_sub == 1).astype(np.float64) if hq_nodata is None \
                    else ((hq_sub != hq_nodata) & (hq_sub == 1)).astype(np.float64)
                del pop_sub, country_sub, hq_sub

                visits_accum = np.zeros((wy, wx))
                value_accum = np.zeros((wy, wx))
                unmet_total = np.where(valid, budget * (1.0 - rf.cdf_exp(cutoff_km, b)), 0.0)
                realized_sum = 0.0
                for k in range(n_bands):
                    r_lo, r_hi = edges[k], edges[k + 1]
                    band_share = rf.cdf_exp(r_hi, b) - rf.cdf_exp(r_lo, b)
                    q_band = budget * band_share
                    n_sites = signal.fftconvolve(site_ind, kernels[k], mode='same')
                    has_site = n_sites > 1e-6
                    unmet_total += np.where(has_site, 0.0, q_band)
                    realized_sum += float(q_band[has_site].sum())
                    q_visits = np.divide(q_band, n_sites, out=np.zeros_like(q_band), where=has_site)
                    visits = signal.fftconvolve(q_visits, kernels[k], mode='same') * site_ind
                    visits_accum += visits
                    # The fuel cost and the band midpoint are the same for every trip of this country and band.
                    value_accum += visits * cost_per_km * (r_lo + r_hi)

                qa['budget_total'] += float(budget.sum())
                qa['realized_total'] += realized_sum
                qa['unmet_total'] += float(unmet_total.sum())
                accumulate_window(out_handles['visits'][1], xoff, yoff, visits_accum.astype(np.float32))
                accumulate_window(out_handles['value'][1], xoff, yoff, value_accum.astype(np.float32))
                accumulate_window(out_handles['unmet'][1], xoff, yoff, unmet_total.astype(np.float32))

    for key in ('visits', 'value', 'unmet'):
        out_handles[key][1].FlushCache()
    pop_band = None; pop_ds = None
    country_band = None; country_ds = None
    hq_band = None; hq_ds = None
    for key in list(out_handles):
        out_handles[key] = None

    hb.log('recreation flows: %d countries computed, %d with no demand parameters, %d priced '
           'at zero for missing fuel cost (value set missing downstream)'
           % (sum(c in country_to_group_map for c in bboxes), len(no_params), len(no_cost)))
    pd.DataFrame([(c, rf.NO_DEMAND_PARAMETERS) for c in no_params] + [(c, rf.NO_FUEL_PRICE) for c in no_cost if c not in no_params],
                 columns=['iso3_r250_id', 'reason']).sort_values('iso3_r250_id').to_csv(outputs['missing_cost_iso3'], index=False)
    pd.DataFrame(sorted(group_qa.values(), key=lambda row: row['param_group'])).to_csv(
        outputs['group_table'], index=False)
    write_site_table(inputs['hq_sites'], inputs['country_id'], outputs['visits'],
                     outputs['value'], outputs['site_table'],
                     site_id_path=inputs.get('hq_sites_dissolved'))


def majority_country(country_ids):
    """The country holding most of a site's pixels. Pixels outside every country count only when all are."""
    inside = country_ids[country_ids > 0]
    return inside.value_counts().idxmax() if len(inside) else 0


def write_site_table(hq_sites_path, country_id_path, visits_path, value_path, output_path,
                     site_id_path=None):
    """One row per dissolved site: summed visits and value, the pixel count, and the site's
    dominant country. Streams over blocks; site pixels are a tiny share of the raster."""
    hq_nodata = pygeoprocessing.get_raster_info(hq_sites_path)['nodata'][0]
    hq_ds = gdal.Open(hq_sites_path); hq_band = hq_ds.GetRasterBand(1)
    country_ds = gdal.Open(country_id_path); country_band = country_ds.GetRasterBand(1)
    visits_ds = gdal.Open(visits_path); visits_band = visits_ds.GetRasterBand(1)
    value_ds = gdal.Open(value_path); value_band = value_ds.GetRasterBand(1)
    site_id_ds = gdal.Open(site_id_path) if hb.path_exists(site_id_path) else None
    site_id_band = site_id_ds.GetRasterBand(1) if site_id_ds is not None else None

    chunks = []
    for block_info in pygeoprocessing.iterblocks((hq_sites_path, 1), offset_only=True):
        xoff, yoff = block_info['xoff'], block_info['yoff']
        wx, wy = block_info['win_xsize'], block_info['win_ysize']
        hq_block = hq_band.ReadAsArray(xoff, yoff, wx, wy)
        is_hq = (hq_block == 1) if hq_nodata is None \
            else ((hq_block != hq_nodata) & (hq_block == 1))
        if not np.any(is_hq):
            continue
        country_block = country_band.ReadAsArray(xoff, yoff, wx, wy)
        visits_block = visits_band.ReadAsArray(xoff, yoff, wx, wy)
        value_block = value_band.ReadAsArray(xoff, yoff, wx, wy)
        site_id_block = site_id_band.ReadAsArray(xoff, yoff, wx, wy) \
            if site_id_band is not None else None
        mask = is_hq if site_id_block is None else (is_hq & (site_id_block > 0))
        rows, cols = np.where(mask)
        chunk = {'iso3_r250_id': country_block[rows, cols],
                 'visits': visits_block[rows, cols], 'value': value_block[rows, cols]}
        if site_id_block is not None:
            chunk['site_id'] = site_id_block[rows, cols]
        chunks.append(pd.DataFrame(chunk))

    hq_band = None; hq_ds = None
    country_band = None; country_ds = None
    visits_band = None; visits_ds = None
    value_band = None; value_ds = None
    has_site_id = site_id_band is not None
    site_id_band = None; site_id_ds = None

    per_pixel = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(
        columns=['site_id', 'iso3_r250_id', 'visits', 'value'])
    if has_site_id and len(per_pixel):
        per_pixel = per_pixel.groupby('site_id').agg(
            visits=('visits', 'sum'), value=('value', 'sum'),
            pixel_count=('visits', 'size'),
            iso3_r250_id=('iso3_r250_id', majority_country)).reset_index()
    per_pixel.to_csv(output_path, index=False)


# --- Tasks ---
def publish_inputs(p):
    """Every GEP task's first line: the recreation es_config row (defaults layer -- a
    caller-set value wins), the recreation data references from es_parameters (the staged
    drive data), the shared country references and the results registry. gep_base_year
    (2019) is the UNWTO target year, the fuel-cost price year and the airfare matrix's
    year."""
    utilities.hydrate_es_config(p, 'recreation', log=hb.log)
    utilities.hydrate_es_parameters(p, 'recreation', log=hb.log)
    utilities.initialize_country_paths(p)
    if not hasattr(p, 'results'):
        p.results = {}
    return p


def environment_index(p):
    """Environment class raster (0-3) from the six SEALS7 class-share rasters + PA share."""
    publish_inputs(p)
    p.environment_index_path = os.path.join(p.cur_dir, 'env_index_1km.tif')
    if not p.run_this:
        return
    if not hb.path_exists(p.environment_index_path):
        lulc_share_paths = {
            lulc_class: p.get_path(p.recreation_lulc_share_path_template.format(lulc_class=lulc_class))
            for lulc_class in rf.RECREATION_LULC_CLASSES}
        calculate_environment_index(lulc_share_paths, p.recreation_pa_share_path,
                                    p.environment_index_path)
    return True


def accessibility_index(p):
    """Accessibility class raster (1-5) from urban share + distance-to-road."""
    publish_inputs(p)
    p.accessibility_index_path = os.path.join(p.cur_dir, 'accessibility_index_1km.tif')
    if not p.run_this:
        return
    if not hb.path_exists(p.accessibility_index_path):
        urban_share_path = p.get_path(
            p.recreation_lulc_share_path_template.format(lulc_class='urban'))
        calculate_accessibility_index(urban_share_path, p.recreation_road_distance_path,
                                      p.accessibility_index_path)
    return True


def recreation_sites(p):
    """Site rank raster (1-9), the high-quality mask (rank 9), and the dissolved site ids."""
    publish_inputs(p)
    p.recreation_sites_ranked_path = os.path.join(p.cur_dir, 'rec_sites_ranked_1km.tif')
    p.recreation_hq_sites_path = os.path.join(p.cur_dir, 'high_quality_sites_1km.tif')
    p.recreation_hq_sites_dissolved_path = os.path.join(p.cur_dir, 'hq_sites_dissolved_1km.tif')
    p.recreation_site_sizes_path = os.path.join(p.cur_dir, 'hq_site_pixel_counts.csv')
    if not p.run_this:
        return
    if not hb.path_exists(p.recreation_sites_ranked_path):
        rank_recreation_sites(p.accessibility_index_path, p.environment_index_path,
                              p.recreation_sites_ranked_path)
    if not hb.path_exists(p.recreation_hq_sites_path):
        extract_high_quality_sites(p.recreation_sites_ranked_path, p.recreation_hq_sites_path)
    if not hb.path_exists(p.recreation_hq_sites_dissolved_path):
        dissolve_high_quality_sites(p.recreation_hq_sites_path,
                                    p.recreation_hq_sites_dissolved_path,
                                    p.recreation_site_sizes_path)
    return True


def check_overnights_follow_the_parameters(substitution_rows, max_year_distance):
    """Raise when saved overnights were made before the UNWTO code map or under another year limit.

    The site flows and the accommodation value are built on them, so a mixed project would publish
    old and new countries side by side.
    """
    ids = set(substitution_rows['iso3_r250_id'].astype(int))
    if 276 not in ids or (substitution_rows['year_distance'] > max_year_distance).any():
        raise ValueError('this project holds overnight stays made before the UNWTO code map or with a longer year '
                         'limit than %d. Run recreation in a new project folder.' % max_year_distance)


def overnight_allocation(p):
    """UNWTO national overnights allocated to hotel pixels, with the nearest reported year within
    recreation_max_year_distance standing in where the base year is unreported; also rasterizes the r250 country ids (the
    id raster every downstream task keys on). The substitution and missing-country reports
    are what keep a data gap distinguishable from zero tourism."""
    publish_inputs(p)
    p.recreation_country_id_path = os.path.join(p.cur_dir, 'iso3_r250_ids_1km.tif')
    p.recreation_hotels_raster_path = os.path.join(p.cur_dir, 'hotels_1km.tif')
    p.recreation_unwto_panel_path = os.path.join(p.cur_dir, 'unwto_panel.csv')
    p.recreation_overnights_path = os.path.join(p.cur_dir, 'overnights_1km.tif')
    p.recreation_overnights_substitution_path = os.path.join(
        p.cur_dir, 'overnights_year_substitution.csv')
    p.recreation_missing_overnights_path = os.path.join(p.cur_dir, 'missing_overnights_iso3.csv')
    if not p.run_this:
        return
    # The road-length raster is used ONLY as the 1 km reference grid for rasterization.
    if not hb.path_exists(p.recreation_hotels_raster_path):
        rasterize_presence(p.recreation_hotels_path, p.recreation_road_length_path,
                           p.recreation_hotels_raster_path)
    if not hb.path_exists(p.recreation_country_id_path):
        utilities.rasterize_id_column(p.gep_regions_input_path, p.recreation_road_length_path,
                                      p.gep_regions_id_col, p.recreation_country_id_path)
    if not hb.path_exists(p.recreation_overnights_path):
        if hb.path_exists(p.recreation_unwto_panel_path):
            overnight_df = hb.df_read(p.recreation_unwto_panel_path)
        else:
            overnight_df = rf.clean_unwto_data(read_unwto_sheets(p.recreation_unwto_path))
            overnight_df.to_csv(p.recreation_unwto_panel_path, index=False)
        country_overnights_map, substitution_rows = rf.build_country_overnights_map(
            overnight_df, int(p.gep_base_year), int(p.recreation_max_year_distance))
        exact = sum(1 for row in substitution_rows if row['year_distance'] == 0)
        hb.log('recreation: overnight totals mapped for %d countries (%d at %d exactly, %d '
               'from a substitute year; %.4g total overnights)'
               % (len(country_overnights_map), exact, int(p.gep_base_year),
                  len(country_overnights_map) - exact, sum(country_overnights_map.values())))
        pd.DataFrame(substitution_rows).sort_values('year_distance', ascending=False).to_csv(
            p.recreation_overnights_substitution_path, index=False)
        allocate_overnights_raster(country_overnights_map, p.recreation_hotels_raster_path,
                                   p.recreation_country_id_path, p.recreation_overnights_path)
        countries = utilities.collapse_countries_to_r250(p.df_countries)
        missing = sorted(set(countries['iso3_r250_id'].astype(int))
                         - set(int(k) for k in country_overnights_map))
        pd.DataFrame({'iso3_r250_id': missing}).to_csv(
            p.recreation_missing_overnights_path, index=False)
    check_overnights_follow_the_parameters(pd.read_csv(p.recreation_overnights_substitution_path),
                                           int(p.recreation_max_year_distance))
    return True


def _flow_io(p, task_dir):
    outputs = {
        'visits': os.path.join(task_dir, 'site_visits_1km.tif'),
        'value': os.path.join(task_dir, 'site_value_1km.tif'),
        'unmet': os.path.join(task_dir, 'unmet_demand_1km.tif'),
        'site_table': os.path.join(task_dir, 'site_visits_value.csv'),
        'group_table': os.path.join(task_dir, 'param_group_qa.csv'),
        'missing_cost_iso3': os.path.join(task_dir, 'missing_cost_countries.csv'),
    }
    params_df = pd.read_csv(str(p.get_path(p.recreation_demand_params_path)))
    country_to_group_map, group_params = rf.validate_recreation_params(params_df)
    return outputs, country_to_group_map, group_params


def site_flows(p, population_path, population_count_scale, outputs, country_to_group_map, group_params):
    """Run one flow pass, or reuse it when its recorded inputs and settings are the ones in force.

    The signature holds a content hash of the population map, sites, countries, fuel prices and parameter table, and the
    settings of the distance method. A project with flows made from anything else stops, as its other tasks may be
    just as old.
    """
    inputs = {'hq_sites': p.recreation_hq_sites_path, 'hq_sites_dissolved': p.recreation_hq_sites_dissolved_path,
              'population': str(population_path), 'country_id': p.recreation_country_id_path,
              'country_costs': str(p.get_path(p.recreation_fuel_cost_path))}
    settings = {'population_count_scale': float(population_count_scale), 'max_distance_km': float(p.recreation_max_distance_km),
                'max_bands': int(p.recreation_max_bands), 'strip_rows': rf.RECREATION_STRIP_ROWS,
                'km_per_degree': rf.KM_PER_DEGREE, 'min_pixel_width_share': rf.RECREATION_MIN_PIXEL_WIDTH_SHARE,
                'liters_per_km': rf.GFEI_LITERS_PER_KM, 'demand_parameters': [[g, v['a'], v['b']] for g, v in sorted(group_params.items())]}
    fingerprints = {name: utilities.file_fingerprint(path) for name, path in inputs.items()}
    fingerprints['demand_table'] = utilities.file_fingerprint(str(p.get_path(p.recreation_demand_params_path)))
    signature = {'settings': settings, 'inputs': fingerprints}
    signature_path = os.path.join(os.path.dirname(outputs['visits']), 'flow_signature.json')
    paths = list(outputs.values())
    reason = utilities.outputs_reuse_reason(paths, signature, signature_path)
    if reason is None:
        return
    if hb.path_all_exist(paths):
        raise ValueError('the saved site flows cannot be reused: %s. Run recreation in a new project folder.' % reason)
    calculate_recreation_flows(
        dict(inputs, country_ids=utilities.collapse_countries_to_r250(p.df_countries)['iso3_r250_id']), outputs,
        country_to_group_map, group_params, settings['max_distance_km'], settings['max_bands'], settings['population_count_scale'])
    utilities.write_outputs_signature(signature, signature_path)


def _register_flow_rasters_on_pyramid(p, outputs, prefix):
    """Publish a flow pass's three rasters: warp each onto the 150-arcsecond pyramid rung with
    sum-preserving resampling (they carry per-cell visits and dollars, so the warp must keep
    the map's total equal to the table's) and register them as results, so distribution
    converts them to POGs."""
    for key in ('visits', 'value', 'unmet'):
        result_name = '%s_%s_150sec.tif' % (prefix, os.path.basename(outputs[key])[:-len('_1km.tif')])
        pyramid_path = os.path.join(os.path.dirname(outputs[key]), result_name)
        if not hb.path_exists(pyramid_path):
            utilities.warp_raster_to_pyramid_sum(outputs[key], pyramid_path, 150)
        utilities.register_result(p, 'recreation', result_name, pyramid_path)


def daily_recreation(p):
    """Resident population -> site flows (visits, value, unmet demand)."""
    publish_inputs(p)
    p.daily_recreation_visits_path = os.path.join(p.cur_dir, 'site_visits_1km.tif')
    p.daily_recreation_value_path = os.path.join(p.cur_dir, 'site_value_1km.tif')
    p.daily_recreation_site_table_path = os.path.join(p.cur_dir, 'site_visits_value.csv')
    p.daily_recreation_missing_cost_path = os.path.join(p.cur_dir, 'missing_cost_countries.csv')
    if not p.run_this:
        return
    outputs, country_to_group_map, group_params = _flow_io(p, p.cur_dir)
    site_flows(p, p.get_path(p.recreation_population_path), p.recreation_population_count_scale, outputs, country_to_group_map,
               group_params)
    _register_flow_rasters_on_pyramid(p, outputs, 'recreation_daily')
    return True


def tourist_recreation(p):
    """Allocated overnights -> site flows: the same engine with overnights as population,
    each person-night carrying the daily share of the annual participation rate (a/365)."""
    publish_inputs(p)
    p.tourist_recreation_visits_path = os.path.join(p.cur_dir, 'site_visits_1km.tif')
    p.tourist_recreation_value_path = os.path.join(p.cur_dir, 'site_value_1km.tif')
    p.tourist_recreation_site_table_path = os.path.join(p.cur_dir, 'site_visits_value.csv')
    p.tourist_recreation_missing_cost_path = os.path.join(p.cur_dir, 'missing_cost_countries.csv')
    if not p.run_this:
        return
    outputs, country_to_group_map, group_params = _flow_io(p, p.cur_dir)
    # Stays are national totals, so they carry no population scale.
    site_flows(p, p.recreation_overnights_path, 1.0, outputs, country_to_group_map,
               rf.per_night_group_params(group_params))
    _register_flow_rasters_on_pyramid(p, outputs, 'recreation_tourist')
    return True


def accommodation_value(p):
    """Overnight stays priced at the hotel-price surface: overnights x price per person per
    night, with a price gap kept missing rather than free, and the per-country coverage share
    published beside the value."""
    publish_inputs(p)
    p.accommodation_price_1km_path = os.path.join(p.cur_dir, 'hotel_price_per_occupancy_mean_1km.tif')
    p.accommodation_value_raster_path = os.path.join(p.cur_dir, 'accommodation_value_1km.tif')
    p.accommodation_table_path = os.path.join(p.cur_dir, 'accommodation_value_by_country.csv')
    if not p.run_this:
        return
    if hb.path_all_exist([p.accommodation_value_raster_path, p.accommodation_table_path]):
        return True

    overnights_info = pygeoprocessing.get_raster_info(p.recreation_overnights_path)
    overnights_nodata = overnights_info['nodata'][0]
    if not hb.path_exists(p.accommodation_price_1km_path):
        pygeoprocessing.warp_raster(
            str(p.get_path(p.recreation_hotel_price_path)), overnights_info['pixel_size'],
            p.accommodation_price_1km_path, 'bilinear',
            target_bb=overnights_info['bounding_box'],
            target_projection_wkt=overnights_info['projection_wkt'])

    def value_op(overnights, price):
        has_overnights = (overnights != overnights_nodata) & (overnights > 0) \
            if overnights_nodata is not None else (overnights > 0)
        price_missing = np.isnan(price)
        result = np.zeros_like(overnights, dtype=np.float32)
        result[has_overnights & price_missing] = np.nan
        priced = has_overnights & ~price_missing
        result[priced] = overnights[priced] * price[priced]
        return result

    pygeoprocessing.raster_calculator(
        [(p.recreation_overnights_path, 1), (p.accommodation_price_1km_path, 1)], value_op,
        p.accommodation_value_raster_path, gdal.GDT_Float32, rf.FLOAT_NDV)

    country_nodata = pygeoprocessing.get_raster_info(p.recreation_country_id_path)['nodata'][0]
    overnights_ds = gdal.Open(p.recreation_overnights_path)
    overnights_band = overnights_ds.GetRasterBand(1)
    country_ds = gdal.Open(p.recreation_country_id_path)
    country_band = country_ds.GetRasterBand(1)
    value_ds = gdal.Open(p.accommodation_value_raster_path)
    value_band = value_ds.GetRasterBand(1)

    totals = {}
    for block_info in pygeoprocessing.iterblocks((p.recreation_overnights_path, 1),
                                                 offset_only=True):
        xoff, yoff = block_info['xoff'], block_info['yoff']
        wx, wy = block_info['win_xsize'], block_info['win_ysize']
        overnights_block = overnights_band.ReadAsArray(xoff, yoff, wx, wy)
        country_block = country_band.ReadAsArray(xoff, yoff, wx, wy)
        value_block = value_band.ReadAsArray(xoff, yoff, wx, wy)
        has_overnights = (overnights_block != overnights_nodata) & (overnights_block > 0) \
            if overnights_nodata is not None else (overnights_block > 0)
        valid_country = (country_block != country_nodata) & (country_block > 0) \
            if country_nodata is not None else (country_block > 0)
        mask = has_overnights & valid_country
        if not np.any(mask):
            continue
        priced_mask = mask & ~np.isnan(value_block)
        for country_id in np.unique(country_block[mask]):
            country_id = int(country_id)
            country_mask = mask & (country_block == country_id)
            entry = totals.setdefault(country_id, {
                'total_overnights': 0.0, 'priced_overnights': 0.0, 'accommodation_value': 0.0})
            entry['total_overnights'] += float(overnights_block[country_mask].sum())
            entry['priced_overnights'] += float(
                overnights_block[priced_mask & (country_block == country_id)].sum())
            entry['accommodation_value'] += float(np.nansum(value_block[country_mask]))
    overnights_band = None; overnights_ds = None
    country_band = None; country_ds = None
    value_band = None; value_ds = None

    rows = []
    for country_id, entry in totals.items():
        coverage = entry['priced_overnights'] / entry['total_overnights'] \
            if entry['total_overnights'] > 0 else np.nan
        rows.append({'iso3_r250_id': country_id, 'total_overnights': entry['total_overnights'],
                     'priced_overnights': entry['priced_overnights'],
                     'accommodation_value': entry['accommodation_value'],
                     'price_coverage_share': coverage})
    country_df = pd.DataFrame(rows).sort_values('price_coverage_share')
    country_df.to_csv(p.accommodation_table_path, index=False)
    low = country_df[country_df['price_coverage_share'] < 0.5]
    if not low.empty:
        hb.log('recreation: %d countries hold hotel-price coverage under half their overnight '
               'stays, so their accommodation value is a partial sum' % len(low))
    return True


def air_travel_value(p):
    """International arrivals by air by origin region, priced at region-to-region airfares of 2019, and
    the shares of arrivals by air and for personal purposes. The fares are the author's survey of
    September 2026 times recreation_airfare_2019_factor; the staged matrix's own 2019 column uses a
    jet-fuel index instead and is not read. This task makes no network request."""
    publish_inputs(p)
    p.air_travel_table_path = os.path.join(p.cur_dir, 'air_travel_spending_by_country.csv')
    p.recreation_personal_share_path = os.path.join(p.cur_dir, 'personal_share_by_country.csv')
    if not p.run_this:
        return
    if hb.path_all_exist([p.air_travel_table_path, p.recreation_personal_share_path]):
        # A table without the arrivals year was made before the year limit, so it is rebuilt.
        if 'arrivals_year' in hb.df_read(p.air_travel_table_path).columns:
            return True
    arrivals = rf.clean_unwto_arrivals_by_region(
        read_unwto_arrivals_sheet(p.recreation_unwto_path))
    crosswalk = pd.read_csv(str(p.get_path(p.recreation_region_crosswalk_path)))[
        ['iso3_r250_id', 'unwto_region']]
    airfare = pd.read_csv(str(p.get_path(p.recreation_airfare_matrix_path)))[
        ['origin_region', 'destination_region', 'average_fare_usd_current']]
    airfare['predicted_fare_2019_usd'] = airfare['average_fare_usd_current'] * float(p.recreation_airfare_2019_factor)
    shares = {label: rf.travel_shares(read_unwto_arrivals_sheet(p.recreation_unwto_path, sheet_name), label, crosswalk,
                                      int(p.gep_base_year), int(p.recreation_max_year_distance))
              for label, sheet_name in (('Air', 'Inbound Tourism-Transport'), ('Personal', 'Inbound Tourism-Purpose'))}
    country_df = rf.air_travel_value_by_country(arrivals, crosswalk, airfare,
                                                int(p.gep_base_year), shares['Air'],
                                                int(p.recreation_max_year_distance))
    country_df.to_csv(p.air_travel_table_path, index=False)
    shares['Personal'].to_csv(p.recreation_personal_share_path, index=False)
    hb.log('recreation: arrivals-by-region data usable for %d countries; share by air measured in %d, personal share in %d'
           % (len(country_df), (shares['Air']['share_basis'] == 'measured').sum(),
              (shares['Personal']['share_basis'] == 'measured').sum()))
    return True


def gep_calculation(p):
    """GEP valuation for recreation: four components, each in its own column, and their sum.

    recreation_gep follows the write-up: ground travel from home, ground travel from lodging,
    accommodation and air travel. The last two are spending times the personal-travel share times
    recreation_nature_share, and the spending stays beside them. A country's total sums the
    components that can be estimated. components_estimated and components_missing say which
    those are, so a partial total is never read as a complete one.

    The per-channel conventions follow the source's aggregation: a country with no fuel-cost
    data gets a missing travel value rather than a free-travel zero, and one with a fuel price and
    no high-quality site gets a zero; a country with no UNWTO
    overnights in any year gets missing tourist and accommodation channels, never zeros; a
    country without arrivals-by-region data gets a missing air channel. The tourist flow
    prices each person-night at the daily share of the annual participation rate (a/365).
    """
    publish_inputs(p)
    service_results, already_done = utilities.begin_gep_calculation(p, 'recreation')
    if not p.run_this:
        return p
    # A table without the component columns holds ground travel only, so it is rebuilt.
    if already_done and 'components_missing' in hb.df_read(service_results['gep_by_country_base_year']).columns:
        return
    attrs = utilities.collapse_countries_to_r250(p.df_countries)
    missing_overnights = pd.read_csv(p.recreation_missing_overnights_path)['iso3_r250_id']
    df = rf.country_ground_travel(
        attrs['iso3_r250_id'], pd.read_csv(p.daily_recreation_site_table_path), pd.read_csv(p.tourist_recreation_site_table_path),
        pd.read_csv(p.daily_recreation_missing_cost_path), pd.read_csv(p.tourist_recreation_missing_cost_path),
        missing_overnights)

    accommodation = pd.read_csv(p.accommodation_table_path).rename(
        columns={'accommodation_value': 'accommodation_spending'})[
        ['iso3_r250_id', 'accommodation_spending', 'price_coverage_share']]
    df = df.merge(accommodation, on='iso3_r250_id', how='left')
    # Stays with no price anywhere sum to zero in the table and are unknown, not free.
    df.loc[df['iso3_r250_id'].isin(missing_overnights) | (df['price_coverage_share'] == 0),
           ['accommodation_spending', 'price_coverage_share']] = np.nan

    air_travel = pd.read_csv(p.air_travel_table_path)[
        ['iso3_r250_id', 'air_travel_spending', 'air_share', 'air_share_basis', 'arrivals_coverage_share']]
    df = df.merge(air_travel, on='iso3_r250_id', how='left')
    personal = pd.read_csv(p.recreation_personal_share_path).rename(
        columns={'share': 'personal_share', 'share_basis': 'personal_share_basis'})
    df = df.merge(personal, on='iso3_r250_id', how='left')
    df = rf.attribute_to_nature(df, float(p.recreation_nature_share))
    df['year'] = int(p.gep_base_year)

    attr_cols = ['iso3_r250_id', 'iso3_r250_label', 'iso3_r250_name',
                 'continent', 'region_un', 'region_wb', 'income_grp', 'subregion']
    keep_cols = attr_cols + ['year', 'daily_visits', 'daily_value', 'tourist_visits',
                             'tourist_value', 'accommodation_value', 'price_coverage_share',
                             'air_travel_value', 'arrivals_coverage_share', 'recreation_gep',
                             'components_estimated', 'components_missing', 'accommodation_spending',
                             'air_travel_spending', 'personal_share', 'personal_share_basis', 'air_share',
                             'air_share_basis']
    df_gep = rf.sum_available_components(attrs[attr_cols].merge(df, how='left', on='iso3_r250_id'))[keep_cols]
    hb.df_write(df_gep, service_results['gep_by_country_base_year'])

    map_df = (p.df_countries[['ee_r264_id', 'iso3_r250_id']]
              .merge(df_gep[['iso3_r250_id', 'recreation_gep']], how='left', on='iso3_r250_id'))
    gdf = hb.df_merge(p.gdf_countries_simplified, map_df,
                      how='outer', left_on='ee_r264_id', right_on='ee_r264_id')
    gdf.to_file(service_results['gep_by_country_base_year'].replace('.csv', '.gpkg'),
                driver='GPKG')

    total = df_gep['recreation_gep'].sum()
    hb.log('Total recreation GEP for base year %s: %s over %d countries, %d of them with all four components '
           '(ground travel from home %s, from lodging %s, accommodation %s, air travel %s)'
           % (p.gep_base_year, f'{total:,.2f}',
              int(df_gep['recreation_gep'].notna().sum()), int((df_gep['components_estimated'] == 4).sum()),
              f"{df_gep['daily_value'].sum():,.0f}", f"{df_gep['tourist_value'].sum():,.0f}",
              f"{df_gep['accommodation_value'].sum():,.0f}",
              f"{df_gep['air_travel_value'].sum():,.0f}"))
    return total


def gep_load_results(p):
    """Load GEP results from a PRIOR calculation run so the report renders without
    recomputing. Fails loudly if absent (run run_recreation.py first)."""
    publish_inputs(p)
    result_path = os.path.join(p.intermediate_dir, 'gep_calculation', 'gep_by_country_base_year.csv')
    if not p.run_this:
        return p
    if not hb.path_exists(result_path):
        raise FileNotFoundError(
            f'recreation GEP results not found at {result_path}. '
            f'Run the calculation first (run_recreation.py), then re-run results.')
    p.results.setdefault('recreation', {})
    p.results['recreation']['gep_by_country_base_year'] = result_path


def gep_results_distribution(p):
    """Copy this service's registered results into the output directory. Shared implementation
    in utilities, which converts every raster it copies into a POG."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.distribute_results(p, 'recreation')


def gep_result(p):
    """Render the results report(s). Shared implementation in utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.render_service_results(p)
