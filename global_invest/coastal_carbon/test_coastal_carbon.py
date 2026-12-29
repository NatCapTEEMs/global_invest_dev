"""Unit tests for coastal_carbon: the science pinned on hand-built inputs.

Synthetic data only (the whole calculation needs the coastal source data). Every pure function in
coastal_carbon_functions is checked here on arrays and frames small enough that the expected
value is written out in the comment beside it.

Two contracts get their own tests because they are where the reported number comes from:
the marine surface is valued on `_EEZ` rows only (the service's open question -- see
`test_eez_only_is_a_strict_subset_of_all_rows`), and the r264 correspondence is collapsed to
its canonical row per country before the join, so a split country is counted once (see
global_invest/utilities.py).
"""
import os
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import hazelbean as hb
import numpy as np
import pandas as pd
import pytest
import rasterio
import rasterio.transform
from pyproj import Geod
from shapely.geometry import box

from global_invest.coastal_carbon import coastal_carbon_functions as ccf
from global_invest.coastal_carbon import coastal_carbon_tasks as cct

ID = 'eemarine_r566_id'
# The configured soil depth over the depth the soil products report: 30 of 100 cm.
SOIL_DEPTH_SHARE = 30 / 100


# ---------------------------------------------------------------------------
# Per-pixel density: mangrove
# ---------------------------------------------------------------------------

def test_mangrove_agb_follows_the_hamilton_friess_latitude_regression():
    lat = np.array([0.0, 40.0, 50.0])
    d = ccf.calculate_mangrove_density_array(lat, SOIL_DEPTH_SHARE)
    # AGB (t/ha) = -6.4305 x |lat| + 271.747, then x 0.48 to carbon.
    assert d['agb_c_mg_per_ha'][0] == pytest.approx(271.747 * 0.48)          # 130.43856
    assert d['agb_c_mg_per_ha'][1] == pytest.approx(14.527 * 0.48)           # 6.97296
    # The regression goes negative past ~42.3 deg; the floor keeps biomass at zero, not below.
    assert d['agb_c_mg_per_ha'][2] == 0.0
    assert d['bgb_c_mg_per_ha'][2] == 0.0


def test_mangrove_bgb_ratio_uses_the_ipcc_zone_the_precipitation_puts_the_pixel_in():
    lat = np.array([10.0, 10.0, 30.0])
    precip = np.array([3000.0, 1000.0, 3000.0])
    agb_t = -6.4305 * 10.0 + 271.747                                          # 207.442
    d = ccf.calculate_mangrove_density_array(lat, SOIL_DEPTH_SHARE, precipitation_arr=precip)
    assert d['bgb_c_mg_per_ha'][0] == pytest.approx(agb_t * 0.49 * 0.39)      # tropical wet
    assert d['bgb_c_mg_per_ha'][1] == pytest.approx(agb_t * 0.29 * 0.39)      # tropical dry
    # Past 23.5 deg the pixel is subtropical whatever the rain does.
    agb_t_30 = -6.4305 * 30.0 + 271.747
    assert d['bgb_c_mg_per_ha'][2] == pytest.approx(agb_t_30 * 0.96 * 0.39)

    # With no precipitation raster the whole tropics take the wet ratio.
    dry_free = ccf.calculate_mangrove_density_array(lat, SOIL_DEPTH_SHARE)
    assert dry_free['bgb_c_mg_per_ha'][1] == pytest.approx(agb_t * 0.49 * 0.39)


def test_mangrove_soc_raster_is_scaled_from_one_metre_to_the_configured_depth():
    lat = np.array([5.0, 5.0])
    d = ccf.calculate_mangrove_density_array(lat, SOIL_DEPTH_SHARE, soc_arr=np.array([500.0, 0.0]))
    assert d['soil_c_mg_per_ha'][0] == pytest.approx(150.0)              # 500 x 30/100
    assert d['soil_c_mg_per_ha'][1] == 0.0
    assert d['total_c_mg_per_ha'][0] == pytest.approx(
        d['agb_c_mg_per_ha'][0] + d['bgb_c_mg_per_ha'][0] + 150.0)


def test_mangrove_soc_fallback_steps_down_away_from_the_equator():
    lat = np.array([5.0, 12.0, 17.0, 22.0, 40.0])
    soc = ccf.calculate_mangrove_density_array(lat, SOIL_DEPTH_SHARE)['soil_c_mg_per_ha']
    # The 1 m bands 400, 375, 350, 300 and 250 Mg C/ha, at 30 of 100 cm.
    assert soc == pytest.approx([120.0, 112.5, 105.0, 90.0, 75.0])


def test_the_soil_share_scales_soil_alone():
    lat = np.array([5.0, 30.0])
    at_30 = ccf.calculate_mangrove_density_array(lat, 0.3, soc_arr=np.array([400.0, 200.0]))
    at_20 = ccf.calculate_mangrove_density_array(lat, 0.2, soc_arr=np.array([400.0, 200.0]))
    # Moving from 20 to 30 cm multiplies soil by 1.5 and leaves both biomass pools as they were.
    assert at_30['soil_c_mg_per_ha'] == pytest.approx(at_20['soil_c_mg_per_ha'] * 1.5)
    assert (at_30['agb_c_mg_per_ha'] == at_20['agb_c_mg_per_ha']).all()
    assert (at_30['bgb_c_mg_per_ha'] == at_20['bgb_c_mg_per_ha']).all()
    with pytest.raises(ValueError, match='soil_depth_share == 1.0'):
        ccf.calculate_salt_marsh_density_array(lat, 0.3, soc_arr=np.array([80.0, 90.0]))


# ---------------------------------------------------------------------------
# Per-pixel density: salt marsh
# ---------------------------------------------------------------------------

def test_salt_marsh_biomass_takes_the_tropical_boost_and_the_root_ratio():
    d = ccf.calculate_salt_marsh_density_array(
        np.array([10.0, 30.0]), soil_depth_share=1.0, soc_arr=np.array([70.0, 80.0]))
    # Tropical: 5 t/ha x 1.2 = 6 -> AGB C 2.7, BGB 6 x 2.5 = 15 t/ha -> C 6.15.
    assert d['agb_c_mg_per_ha'][0] == pytest.approx(6.0 * 0.45)
    assert d['bgb_c_mg_per_ha'][0] == pytest.approx(6.0 * 2.5 * 0.41)
    # Beyond 25 deg the boost is gone: 5 t/ha -> AGB C 2.25, BGB C 5.125.
    assert d['agb_c_mg_per_ha'][1] == pytest.approx(5.0 * 0.45)
    assert d['bgb_c_mg_per_ha'][1] == pytest.approx(5.0 * 2.5 * 0.41)


def test_salt_marsh_density_requires_maxwell_native_30cm_and_preserves_zero_vs_nan():
    lat = np.array([10.0, 30.0, 50.0])
    with pytest.raises(ValueError, match='required'):
        ccf.calculate_salt_marsh_density_array(lat, soil_depth_share=1.0, soc_arr=None)
    with pytest.raises(ValueError, match='soil_depth_share == 1.0'):
        ccf.calculate_salt_marsh_density_array(lat, soil_depth_share=0.3, soc_arr=np.array([80.0, 90.0, 100.0]))
    with pytest.raises(ValueError, match='shape'):
        ccf.calculate_salt_marsh_density_array(lat, soil_depth_share=1.0, soc_arr=np.array([80.0]))
    for bad in (np.array([50.0, -1.0, 80.0]), np.array([50.0, np.inf, 80.0])):
        with pytest.raises(ValueError):
            ccf.calculate_salt_marsh_density_array(lat, soil_depth_share=1.0, soc_arr=bad)
    d = ccf.calculate_salt_marsh_density_array(
        lat, soil_depth_share=1.0, soc_arr=np.array([0.0, 90.0, np.nan]))
    assert d['soil_c_mg_per_ha'][0] == 0.0
    assert d['soil_c_mg_per_ha'][1] == pytest.approx(90.0)
    assert np.isnan(d['soil_c_mg_per_ha'][2])


# ---------------------------------------------------------------------------
# One density for every mapped pixel: seagrass
# ---------------------------------------------------------------------------

def test_seagrass_densities_split_the_biomass_and_add_the_soil():
    d = ccf.seagrass_pool_densities(1.55, 0.3, 24.2)
    assert d['agb_c_mg_per_ha'] == pytest.approx(0.465)              # 1.55 x 0.3
    assert d['bgb_c_mg_per_ha'] == pytest.approx(1.085)              # 1.55 x 0.7
    assert d['soil_c_mg_per_ha'] == 24.2                             # top 30 cm, not scaled
    assert d['total_c_mg_per_ha'] == pytest.approx(25.75)


# ---------------------------------------------------------------------------
# Per-pixel stock accumulated per region
# ---------------------------------------------------------------------------

def _constant_density(latitude_arr, **_):
    """1 / 2 / 3 Mg C/ha per pool, so the block arithmetic is readable by hand."""
    ones = np.ones_like(np.asarray(latitude_arr, dtype=np.float64))
    return {'agb_c_mg_per_ha': ones * 1.0, 'bgb_c_mg_per_ha': ones * 2.0,
            'soil_c_mg_per_ha': ones * 3.0, 'total_c_mg_per_ha': ones * 99.0}


def test_pixel_stock_sums_counts_only_masked_pixels_inside_a_region_with_area():
    mask = np.array([[1, 1, 0], [1, 0, 1]])
    region = np.array([[1, 2, 1], [0, 1, 2]])
    ha = np.array([[10.0, 20.0, 30.0], [40.0, 0.0, 50.0]])
    sums = ccf.pixel_stock_sums(mask, region, ha, np.zeros((2, 3)), _constant_density,
                                n_region_ids=3)
    # Counted: (0,0) 10 ha in region 1; (0,1) 20 ha and (1,2) 50 ha in region 2.
    # Dropped: (0,2) unmasked, (1,0) region 0 = outside, (1,1) unmasked and zero-area.
    assert sums['agb'].tolist() == [0.0, 10.0, 70.0]
    assert sums['bgb'].tolist() == [0.0, 20.0, 140.0]
    assert sums['soil'].tolist() == [0.0, 30.0, 210.0]
    # The total is the three pools added, never the density function's own total column, so
    # it cannot drift away from the pools it is reported beside.
    assert sums['total'].tolist() == [0.0, 60.0, 420.0]


def test_pixel_stock_sums_treats_nodata_soil_as_zero_rather_than_poisoning_the_region():
    def nan_soil_density(latitude_arr, **_):
        d = _constant_density(latitude_arr)
        d['soil_c_mg_per_ha'] = np.array([[np.nan, 3.0]])
        return d

    sums = ccf.pixel_stock_sums(np.array([[1, 1]]), np.array([[1, 1]]),
                                np.array([[10.0, 10.0]]), np.zeros((1, 2)),
                                nan_soil_density, n_region_ids=2)
    assert sums['soil'][1] == 30.0                     # only the non-nodata pixel
    assert sums['agb'][1] == 20.0                      # biomass at the nodata pixel still counts
    assert sums['total'][1] == 20.0 + 40.0 + 30.0


def test_stock_by_region_frame_keeps_the_given_region_order_and_names_the_ecosystem():
    sums = {'agb': np.array([0.0, 1.0, 2.0, 3.0]), 'bgb': np.array([0.0, 10.0, 20.0, 30.0]),
            'soil': np.array([0.0, 100.0, 200.0, 300.0]),
            'total': np.array([0.0, 111.0, 222.0, 333.0])}
    df = ccf.stock_by_region_frame([3, 1], sums, 'mangrove', ID)
    assert df[ID].tolist() == [3, 1]
    assert list(df.columns) == [ID] + ccf.stock_columns('mangrove')
    assert df['mangrove_total_c_stock_mg'].tolist() == [333.0, 111.0]


def test_stock_and_value_column_names_are_one_convention():
    assert ccf.stock_columns('seagrass') == [
        'seagrass_agb_c_total_mg', 'seagrass_bgb_c_total_mg',
        'seagrass_soil_c_total_mg', 'seagrass_total_c_stock_mg']
    mapping = ccf.stock_to_value_columns('seagrass')
    assert list(mapping.values()) == [
        'seagrass_agb_storage_value', 'seagrass_bgb_storage_value',
        'seagrass_soil_storage_value', 'seagrass_storage_value']
    # The ecosystem total drops the pool word: that is the column gep_calculation sums.
    assert mapping['seagrass_total_c_stock_mg'] == 'seagrass_storage_value'


# ---------------------------------------------------------------------------
# Habitat extent on the marine surface
# ---------------------------------------------------------------------------

def _regions(ids=(1, 2, 3)):
    return gpd.GeoDataFrame(
        {ID: list(ids), 'eemarine_r566_label': [f'R{i}_EEZ' for i in ids],
         'geometry': [box(i - 1, 0, i, 1) for i in ids]}, crs='EPSG:4326')


def test_intersect_features_with_regions_clips_each_piece_to_its_region():
    regions = _regions()
    features = gpd.GeoDataFrame(
        {'GENUS': ['Zostera', 'Posidonia'],
         'geometry': [box(0.5, 0, 1.5, 1), box(50, 50, 51, 51)]}, crs='EPSG:4326')

    pieces = ccf.intersect_features_with_regions(features, regions, desc='test')
    # The straddling polygon is split into a piece per region; region 3 is empty and the far
    # polygon reaches nothing.
    assert sorted(pieces[ID].tolist()) == [1, 2]
    assert set(pieces['GENUS']) == {'Zostera'}
    # Each piece is clipped to its own region, so neither carries the other region's half.
    assert sorted(g.bounds for g in pieces.geometry) == [(0.5, 0.0, 1.0, 1.0),
                                                        (1.0, 0.0, 1.5, 1.0)]


def test_intersect_features_with_regions_raises_when_nothing_intersects():
    far_away = gpd.GeoDataFrame({'geometry': [box(50, 50, 51, 51)]}, crs='EPSG:4326')
    with pytest.raises(ValueError, match='No intersections found'):
        ccf.intersect_features_with_regions(far_away, _regions(), desc='nothing')


def test_add_equal_area_ha_measures_in_the_equal_area_projection():
    gdf = gpd.GeoDataFrame({'id': [1]}, geometry=[box(0, 0, 1, 1)], crs='EPSG:4326')
    out = ccf.add_equal_area_ha(gdf)
    assert out.crs.to_epsg() == 6933
    # A 1x1 degree cell on the equator is ~12,308 km2 = ~1.2308 million ha.
    assert out['area_ha'].iloc[0] == pytest.approx(1_230_846, rel=1e-4)
    assert out['area_ha'].iloc[0] == out['area_m2'].iloc[0] / 10000.0


def test_area_by_region_right_keeps_empty_regions_at_zero_and_left_drops_them():
    regions = _regions()
    pieces = gpd.GeoDataFrame(
        {ID: [1, 1, 2], 'area_ha': [3.0, 4.0, 10.0],
         'geometry': [box(0, 0, 1, 1)] * 3}, crs='EPSG:4326')

    keep_all = ccf.area_by_region(pieces, regions, ID, how='right')
    assert keep_all[ID].tolist() == [1, 2, 3]
    assert keep_all['area_ha'].tolist() == [7.0, 10.0, 0.0]     # region 3 has no habitat
    assert keep_all.crs == regions.crs
    # The geometry came in on the region-id merge, so it belongs to the region on its row.
    assert keep_all.loc[keep_all[ID] == 3, 'geometry'].iloc[0].equals(box(2, 0, 3, 1))

    only_reached = ccf.area_by_region(pieces, regions, ID, how='left')
    assert only_reached[ID].tolist() == [1, 2]


def test_seagrass_stock_by_region_is_the_area_times_each_density():
    area = pd.DataFrame({ID: [1, 2, 3], 'area_ha': [2.0, 10.0, 0.0]})
    df = ccf.seagrass_stock_by_region(area, ID, ccf.seagrass_pool_densities(1.55, 0.3, 24.2))
    row = df.set_index(ID)
    assert row.loc[1, 'seagrass_agb_c_total_mg'] == pytest.approx(0.93)          # 2 x 0.465
    assert row.loc[2, 'seagrass_soil_c_total_mg'] == pytest.approx(242.0)        # 10 x 24.2
    assert row.loc[2, 'seagrass_total_c_stock_mg'] == pytest.approx(257.5)       # 10 x 25.75
    assert row.loc[3, 'seagrass_total_c_stock_mg'] == 0.0      # a region with no seagrass stays
    assert list(df.columns) == [ID] + ccf.stock_columns('seagrass')


def test_presence_area_by_zone_counts_a_shared_pixel_in_each_zone_and_once_as_overlap():
    presence = np.array([[1, 1, 0], [1, 0, 1]], dtype=bool)
    masks = {7: np.array([[1, 1, 0], [0, 0, 0]], dtype=bool),
             9: np.array([[0, 1, 1], [0, 0, 1]], dtype=bool),
             4: np.array([[0, 0, 1], [0, 1, 0]], dtype=bool)}       # holds only absent pixels
    row_area = np.array([[10.0], [20.0]])
    out = ccf.presence_area_by_zone(presence, masks, row_area)
    # Zone 7 holds (0,0) and (0,1); zone 9 holds (0,1) and (1,2). (0,1) is in both.
    assert out['area_ha'] == {7: 20.0, 9: 30.0}
    assert out['shared_ha'] == {7: 10.0, 9: 10.0}
    assert out['presence_ha'] == 60.0                # (1,0), 20 ha, is present and in no zone
    assert out['unique_ha'] == 40.0
    assert out['overlap_counted_ha'] == 10.0         # the zone totals, 50, less unique_ha
    assert sum(out['area_ha'].values()) == out['unique_ha'] + out['overlap_counted_ha']


def _row_ha(top, cell, n_rows):
    """Hectares per cell of n_rows rows of square cells below latitude top, as the seagrass pass computes them."""
    return hb.get_area_of_pixel_column_from_center_lats(cell, top - cell * (np.arange(n_rows) + 0.5)) / 10_000.0


def test_the_row_area_is_the_ellipsoid_area_pyproj_measures():
    geod = Geod(ellps='WGS84')
    cell = 0.000089831528412                         # the GlobalSeagrass pixel, about 10 m
    for top in (72.338455221235890, 30.0, 1e-4, -45.123):
        rows = _row_ha(top, cell, 3)
        for k, hectares in enumerate(rows):
            upper, lower = top - k * cell, top - (k + 1) * cell
            m2, _ = geod.polygon_area_perimeter([0, cell, cell, 0], [upper, upper, lower, lower])
            # Measured worst case over these rows 1.4e-9, rounding in a difference of two large
            # cumulative areas; the sign is random, so it averages out over a tile.
            assert hectares == pytest.approx(abs(m2) / 10_000.0, rel=5e-9)


def _seagrass_fixture(tmp_path):
    """An 8 x 8 presence tile of 0.001 degree cells over (0, 0)-(0.008, 0.008), and four regions.

    A covers columns 0-3 and B columns 3.0-8 in x, so column 3 lies in both. C covers part of
    pixel (7, 7) but not its centre. D lies off the tile.
    """
    tiles = tmp_path / 'tiles'
    tiles.mkdir()
    presence = np.zeros((8, 8), dtype='uint8')
    for row, col in ((0, 3), (1, 4), (7, 7), (5, 0)):
        presence[row, col] = 1
    with rasterio.open(tiles / 'tile_a.tif', 'w', driver='GTiff', width=8, height=8, count=1,
                       dtype='uint8', nodata=0, crs='EPSG:4326',
                       transform=rasterio.transform.from_origin(0.0, 0.008, 0.001, 0.001)) as dst:
        dst.write(presence, 1)
    regions = gpd.GeoDataFrame(
        {ID: [1.0, 2.0, 3.0, 4.0], 'eemarine_r566_label': ['A_EEZ', 'B_EEZ', 'C', 'D_EEZ'],
         'geometry': [box(0.0, 0.0, 0.004, 0.008), box(0.003, 0.0, 0.008, 0.008),
                      box(0.0076, 0.0, 0.008, 0.001), box(5, 5, 6, 6)]}, crs='EPSG:4326')
    regions.to_file(tmp_path / 'regions.gpkg', driver='GPKG')
    return str(tiles), regions


@pytest.mark.parametrize('window', [8, 4])
def test_seagrass_tile_pass_assigns_by_centre_and_reports_the_overlap(tmp_path, monkeypatch, window):
    # At 4 the tile is four windows, A and B each cover two of them whole, and only the windows a
    # boundary crosses are burned. At 8 every region is burned. The answer must not move.
    monkeypatch.setattr(cct, 'SEAGRASS_WINDOW_PIXELS', window)
    tiles, regions = _seagrass_fixture(tmp_path)
    area, shared, diagnostic = cct._seagrass_tile_area(os.path.join(tiles, 'tile_a.tif'), regions, ID)

    row_ha = _row_ha(0.008, 0.001, 8)
    assert area[1] == pytest.approx(row_ha[0] + row_ha[5])                # A: (0,3) and (5,0)
    assert area[2] == pytest.approx(row_ha[0] + row_ha[1] + row_ha[7])    # B: (0,3), (1,4), (7,7)
    assert 3 not in area                 # C reaches into (7,7) but does not hold its centre
    assert 4 not in area
    assert shared[1] == pytest.approx(row_ha[0]) and shared[2] == pytest.approx(row_ha[0])
    assert diagnostic['positive_pixels'] == 4
    assert diagnostic['presence_ha'] == pytest.approx(row_ha[[0, 1, 5, 7]].sum())
    assert diagnostic['unique_ha'] == pytest.approx(diagnostic['presence_ha'])
    assert diagnostic['overlap_counted_ha'] == pytest.approx(row_ha[0])


def test_seagrass_area_task_writes_every_region_and_leaves_no_partial_file(tmp_path):
    tiles, _ = _seagrass_fixture(tmp_path)
    p = SimpleNamespace(run_this=True, cur_dir=str(tmp_path), input_dir=str(tmp_path / 'input'),
                        get_path=lambda *a, **k: '/resolved/' + '/'.join(a),
                        df_countries=pd.DataFrame(), seagrass_extent_dir_path=tiles,
                        gep_regions_input_path=str(tmp_path / 'regions.gpkg'), gep_regions_id_col=ID)
    cct.seagrass_area_within_countries(p)

    area = pd.read_csv(tmp_path / 'seagrass_area_by_countries2019.csv').set_index(ID)
    row_ha = _row_ha(0.008, 0.001, 8)
    assert sorted(area.index) == [1, 2, 3, 4]                  # every region, zero included
    assert area.loc[2, 'area_ha'] == pytest.approx(row_ha[0] + row_ha[1] + row_ha[7])
    assert area.loc[2, 'overlap_ha'] == pytest.approx(row_ha[0])
    assert area.loc[3, 'area_ha'] == 0.0 and area.loc[4, 'area_ha'] == 0.0
    tiles_table = pd.read_csv(tmp_path / 'seagrass_tiles2019.csv')
    assert tiles_table['tile'].tolist() == ['tile_a.tif']
    assert not [name for name in os.listdir(tmp_path) if '_partial' in name]


# ---------------------------------------------------------------------------
# Physical stock -> GEP
# ---------------------------------------------------------------------------

def test_rental_price_for_year_reads_the_base_year_row_not_the_first_row():
    prices = pd.DataFrame({'year': [2018, 2019, 2020], 'rental scc r2%': [12.0, 13.19, 14.0]})
    assert ccf.rental_price_for_year(prices, 2019, 'rental scc r2%') == 13.19
    with pytest.raises(IndexError):
        ccf.rental_price_for_year(prices, 1999, 'rental scc r2%')


def test_apply_rental_price_prices_every_pool_and_records_what_it_used():
    stock = pd.DataFrame({ID: [1, 2],
                          'mangrove_agb_c_total_mg': [10.0, 0.0],
                          'mangrove_bgb_c_total_mg': [20.0, 0.0],
                          'mangrove_soil_c_total_mg': [30.0, 0.0],
                          'mangrove_total_c_stock_mg': [60.0, 0.0]})
    out = ccf.apply_rental_price(stock, ccf.stock_to_value_columns('mangrove'), 13.19, 2019,
                                 'rental scc r2%')
    assert out['mangrove_agb_storage_value'].tolist() == [10.0 * 13.19, 0.0]
    assert out['mangrove_storage_value'].tolist() == [60.0 * 13.19, 0.0]
    # The value equals the pools priced separately, so the total cannot drift from its parts.
    assert out['mangrove_storage_value'][0] == pytest.approx(
        out['mangrove_agb_storage_value'][0] + out['mangrove_bgb_storage_value'][0]
        + out['mangrove_soil_storage_value'][0])
    assert out['year'].tolist() == [2019, 2019]
    assert out['rental scc r2%'].tolist() == [13.19, 13.19]
    assert 'mangrove_agb_storage_value' not in stock.columns      # the input frame is untouched


def _area_frame(ecosystem, ids, areas):
    return pd.DataFrame({ID: ids, 'area_ha': areas})


def _stock_frame(ecosystem, ids, totals):
    agb, bgb, soil, total = ccf.stock_columns(ecosystem)
    return pd.DataFrame({ID: ids, agb: totals, bgb: totals, soil: totals,
                         total: [t * 3 for t in totals]})


def test_combine_ecosystem_areas_and_stocks_adds_the_two_totals_across_habitats():
    regions = pd.DataFrame({ID: [1, 2], 'eemarine_r566_label': ['A_EEZ', 'B_EEZ']})
    df = ccf.combine_ecosystem_areas_and_stocks(
        area_frames={'mangrove': _area_frame('mangrove', [1], [10.0]),
                     'salt_marsh': _area_frame('salt_marsh', [1, 2], [4.0, 6.0]),
                     'seagrass': _area_frame('seagrass', [1, 2], [1.0, 0.0])},
        stock_frames={'mangrove': _stock_frame('mangrove', [1], [100.0]),
                      'salt_marsh': _stock_frame('salt_marsh', [1, 2], [10.0, 20.0]),
                      'seagrass': _stock_frame('seagrass', [1, 2], [1.0, 2.0])},
        df_regions=regions, id_col=ID)

    row1 = df.set_index(ID).loc[1]
    row2 = df.set_index(ID).loc[2]
    assert row1['total_coastal_carbon_area_ha'] == 15.0            # 10 + 4 + 1
    assert row1['total_carbon_stock_mg'] == 333.0                  # (100 + 10 + 1) x 3
    # Region 2 is absent from the mangrove tables: zero mangrove, not a dropped region.
    assert row2['mangrove_area_ha'] == 0.0
    assert row2['mangrove_total_c_stock_mg'] == 0.0
    assert row2['total_coastal_carbon_area_ha'] == 6.0
    assert row2['eemarine_r566_label'] == 'B_EEZ'                  # region attributes joined


def test_combine_ecosystem_areas_and_stocks_without_seagrass_reports_zero_not_missing():
    regions = pd.DataFrame({ID: [1]})
    df = ccf.combine_ecosystem_areas_and_stocks(
        area_frames={'mangrove': _area_frame('mangrove', [1], [10.0]),
                     'salt_marsh': _area_frame('salt_marsh', [1], [4.0])},
        stock_frames={'mangrove': _stock_frame('mangrove', [1], [100.0]),
                      'salt_marsh': _stock_frame('salt_marsh', [1], [10.0])},
        df_regions=regions, id_col=ID)

    # A tree built with include_seagrass=False still writes every seagrass column, at zero, so
    # the combined table has one shape whatever the run included.
    assert df['seagrass_area_ha'].tolist() == [0]
    for col in ccf.stock_columns('seagrass'):
        assert df[col].tolist() == [0]
    assert df['total_coastal_carbon_area_ha'].tolist() == [14.0]
    assert df['total_carbon_stock_mg'].tolist() == [330.0]


def test_storage_value_frame_prices_the_base_year_and_drops_regions_with_no_habitat():
    areas = pd.DataFrame({ID: [1, 2, 3],
                          'mangrove_area_ha': [5.0, 3.0, 0.0],
                          'salt_marsh_area_ha': [3.0, 0.0, 0.0],
                          'seagrass_area_ha': [2.0, 2.0, 0.0],
                          'total_coastal_carbon_area_ha': [10.0, 5.0, 0.0]})
    prices = pd.DataFrame({'year': [2018, 2019], 'rental scc r2%': [12.0, 13.19]})
    value_frames = {
        'mangrove': pd.DataFrame({ID: [1, 2, 3], 'mangrove_storage_value': [100.0, 50.0, 7.0]}),
        'salt_marsh': pd.DataFrame({ID: [1], 'salt_marsh_storage_value': [30.0]}),
        'seagrass': pd.DataFrame({ID: [1, 2], 'seagrass_storage_value': [20.0, 5.0]}),
    }
    df = ccf.coastal_carbon_storage_value_frame(areas, prices, value_frames, ID, 2019)

    assert df[ID].tolist() == [1, 2]                 # region 3 has no coastal habitat at all
    assert df['rental scc r2%'].tolist() == [13.19, 13.19]
    assert df['coastal_carbon_storage_value'].tolist() == [150.0, 55.0]
    # Region 2 is missing from the salt marsh table: no value there, not NaN swallowing the sum.
    assert df.set_index(ID).loc[2, 'salt_marsh_storage_value'] == 0.0


# ---------------------------------------------------------------------------
# Marine surface -> one row per country
# ---------------------------------------------------------------------------

def _r566_frame():
    """A marine surface holding EEZ rows and the land/territorial rows for the same coasts."""
    return pd.DataFrame({
        'eemarine_r566_label': ['CHN_EEZ', 'NLD_EEZ', 'CHN_LAND', 'NLD_TERRITORIAL'],
        'iso3_r250_label': ['CHN', 'NLD', 'CHN', 'NLD'],
        'coastal_carbon_storage_value': [200.0, 20.0, 150.0, 5.0],
    })


def test_eez_only_is_a_strict_subset_of_all_rows():
    """The service's open question, pinned as arithmetic rather than prose.

    The r566 surface carries a country's coast more than once: an `_EEZ` row plus land and
    territorial rows over the same habitat. Valuing every row therefore returns a strictly
    larger total than valuing the EEZ rows, and the gap is exactly the non-EEZ rows: the
    EEZ-only figure the module writes and the all-rows figure the r566 table sums to are two
    different numbers, not a number and a rounding error.
    """
    df_r566 = _r566_frame()
    eez = ccf.eez_storage_value_by_iso3(df_r566)

    assert eez['iso3_r250_label'].tolist() == ['CHN', 'NLD']
    assert eez['value'].sum() == 220.0                         # 200 + 20
    all_rows_total = df_r566['coastal_carbon_storage_value'].sum()
    assert all_rows_total == 375.0
    assert all_rows_total - eez['value'].sum() == 155.0        # exactly the non-EEZ rows
    assert 'coastal_carbon_storage_value' not in eez.columns   # renamed to the 'value' contract


def test_collapse_to_iso3_r250_counts_a_split_country_once_and_zeroes_the_absent():
    # CHN is split across two r264 sub-regions; only the canonical row (ee_r264_label ==
    # iso3_r250_label) may carry the country's value, or the sum doubles it.
    df_r264 = pd.DataFrame({
        'ee_r264_label': ['CHN', 'CHN_x', 'NLD', 'BOL'],
        'iso3_r250_label': ['CHN', 'CHN', 'NLD', 'BOL'],
        'iso3_r250_name': ['China', 'China', 'Netherlands', 'Bolivia'],
    })
    out = ccf.collapse_to_iso3_r250(ccf.eez_storage_value_by_iso3(_r566_frame()), df_r264)

    assert out['iso3_r250_label'].tolist() == ['BOL', 'CHN', 'NLD']
    assert out.set_index('iso3_r250_label')['value'].to_dict() == {
        'BOL': 0.0, 'CHN': 200.0, 'NLD': 20.0}       # landlocked BOL is zero, not dropped
    assert out.set_index('iso3_r250_label').loc['CHN', 'iso3_r250_name'] == 'China'


# ---------------------------------------------------------------------------
# End to end: the gep_calculation task on synthetic inputs
# ---------------------------------------------------------------------------

def test_gep_calculation_eez_only_and_one_row_per_country(tmp_path):
    # r566 combined-area frame: CHN and NLD EEZ rows, plus a CHN land row that must be EXCLUDED
    # (only *_EEZ rows are valued) and would double CHN if it leaked through.
    pd.DataFrame({
        ID: [1, 2, 3],
        'eemarine_r566_label': ['CHN_EEZ', 'NLD_EEZ', 'CHN_LAND'],
        'iso3_r250_label': ['CHN', 'NLD', 'CHN'],
        'mangrove_area_ha': [5.0, 0.5, 5.0],
        'salt_marsh_area_ha': [3.0, 0.3, 3.0],
        'seagrass_area_ha': [2.0, 0.2, 2.0],
        'mangrove_total_c_stock_mg': [50.0, 5.0, 50.0],
        'salt_marsh_total_c_stock_mg': [30.0, 3.0, 30.0],
        'seagrass_total_c_stock_mg': [20.0, 2.0, 20.0],
        'total_coastal_carbon_area_ha': [10.0, 1.0, 10.0],
    }).to_csv(tmp_path / 'combined_areas.csv', index=False)

    pd.DataFrame({'year': [2019], 'p': [2.0]}).to_excel(tmp_path / 'carbon_prices.xlsx', index=False)

    # The storage_value tasks own stock x price and gep_calculation merges their totals.
    # Values here = the fixture stocks x price 2.0.
    for eco, stocks in (('mangrove', [50.0, 5.0, 50.0]), ('salt_marsh', [30.0, 3.0, 30.0]),
                        ('seagrass', [20.0, 2.0, 20.0])):
        pd.DataFrame({ID: [1, 2, 3],
                      f'{eco}_storage_value': [v * 2.0 for v in stocks]
                      }).to_csv(tmp_path / f'{eco}_storage_value.csv', index=False)

    # r264 correspondence: CHN split into two r264 rows (canonical row = ee_r264_label == 'CHN');
    # without the canonical filter the join would duplicate CHN and the sum would double it.
    pd.DataFrame({
        'ee_r264_label': ['CHN', 'CHN_x', 'NLD'],
        'iso3_r250_label': ['CHN', 'CHN', 'NLD'],
        'iso3_r250_name': ['China', 'China', 'Netherlands'],
        'continent': ['Asia', 'Asia', 'Europe'],
    }).to_csv(tmp_path / 'ee_r264_correspondence.csv', index=False)

    gpd.GeoDataFrame({ID: [1, 2, 3],
                      'geometry': [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)]},
                     crs='EPSG:4326').to_file(str(tmp_path / 'marine.gpkg'), driver='GPKG')

    sm_stock = tmp_path / 'salt_marsh_carbon_stock_by_countries2019.csv'
    (tmp_path / 'salt_marsh_carbon_stock_by_countries2019.csv.signature.json').write_text(
        '{"signature": {"algorithm_tag": "test"}}'
    )
    p = SimpleNamespace(run_this=True, cur_dir=str(tmp_path), results={},
                        input_dir=str(tmp_path / 'input'),
                        get_path=lambda *a, **k: '/resolved/' + '/'.join(a),
                        df_countries=pd.read_csv(tmp_path / 'ee_r264_correspondence.csv'),
                        mangrove_storage_value_path=str(tmp_path / 'mangrove_storage_value.csv'),
                        salt_marsh_carbon_stock_path=str(sm_stock),
                        salt_marsh_storage_value_path=str(tmp_path / 'salt_marsh_storage_value.csv'),
                        seagrass_storage_value_path=str(tmp_path / 'seagrass_storage_value.csv'),
                        combined_area_path=str(tmp_path / 'combined_areas.csv'),
                        gep_price_input_path=str(tmp_path / 'carbon_prices.xlsx'), gep_price_convention='p',
                        gep_regions_input_path=str(tmp_path / 'marine.gpkg'),
                        df_countries_csv_path=str(tmp_path / 'ee_r264_correspondence.csv'))

    total = cct.gep_calculation(p)

    # CHN EEZ = (50+30+20)*2 = 200, NLD EEZ = (5+3+2)*2 = 20. Land row excluded, split country
    # counted once -> 220 (not 400 via the duplicate r264 join, not 420 via the land leak).
    assert total == 220.0
    # The written table carries the service-named column every other service writes, so the
    # account reads coastal carbon the same way it reads the rest.
    out = pd.read_csv(tmp_path / 'gep_by_country_base_year.csv').set_index('iso3_r250_label')
    assert out.loc['CHN', 'coastal_carbon_gep'] == 200.0
    assert out.loc['NLD', 'coastal_carbon_gep'] == 20.0
    assert (out['coastal_carbon_gep'].index.value_counts() == 1).all()   # one row per iso3 country
    assert list(out.reset_index().columns[-4:]) == [
        'year', 'coastal_carbon_gep',
        'coastal_carbon_gep_all_biomass_plus_covered_soil',
        'coastal_carbon_complete',
    ]

    # Stage-1 r566 detail written for csv + map gpkg (per-region values, never summed downstream).
    r566 = pd.read_csv(tmp_path / 'gep_by_country_base_year_r566.csv')
    assert r566.loc[r566['eemarine_r566_label'] == 'CHN_EEZ', 'coastal_carbon_storage_value'].item() == 200.0
    # The same frame valued on every row would be 420: the EEZ filter is what makes it 220.
    assert r566['coastal_carbon_storage_value'].sum() == 420.0


def test_a_named_raster_that_is_missing_stops_the_run_and_an_empty_path_does_not(tmp_path):
    p = SimpleNamespace(cur_dir=str(tmp_path))
    for no_raster in ('', None):
        assert cct._aligned_density_input(p, no_raster, 'aligned.tif', 'Rainfall') is None
    with pytest.raises(FileNotFoundError, match='Rainfall: .*absent.tif'):
        cct._aligned_density_input(p, str(tmp_path / 'absent.tif'), 'aligned.tif', 'Rainfall')


def test_a_missing_koppen_map_stops_the_mangrove_task_before_any_burn(tmp_path, monkeypatch):
    monkeypatch.setattr(cct, 'publish_inputs', lambda p: p)
    burned = []
    monkeypatch.setattr(cct, '_build_country_id_raster_if_needed', burned.append)
    p = SimpleNamespace(cur_dir=str(tmp_path), run_this=1, mangrove_soc_path='',
                        mangrove_koppen_path=str(tmp_path / 'absent_beck.tif'))
    with pytest.raises(FileNotFoundError, match='Köppen-Geiger'):
        cct.mangrove_carbon_stock(p)
    assert burned == []


def test_habitat_without_an_input_value_is_measured_in_counted_hectares():
    """Cells: missing and counted (10 ha x 0.5), has a value, missing with no habitat, missing
    outside every region."""
    missing = ccf.habitat_ha_without_input(
        np.array([[0.5, 1.0, 0.0, 1.0]]), np.array([[1, 1, 1, 0]]), np.full((1, 4), 10.0),
        np.array([[np.nan, 2500.0, np.nan, np.nan]]))
    assert missing == 5.0


def test_salt_marsh_soil_is_configured_as_latitude_values_and_mangrove_uses_beck_v3(tmp_path):
    from global_invest import utilities
    p = SimpleNamespace(input_dir=str(tmp_path / 'input'), get_path=lambda *a, **k: '/resolved/' + '/'.join(a))
    utilities.hydrate_es_parameters(p, 'coastal_carbon', log=lambda *a: None)
    assert not hasattr(p, 'salt_marsh_soc_path')
    assert not hasattr(p, 'precipitation_path')
    assert p.mangrove_koppen_path.endswith('Beck_Koppen_Geiger_V3/1991_2020/koppen_geiger_0p00833333.tif')


def test_mangrove_bgb_uses_beck_v3_code_groups_proxies_and_latitude_fallback():
    # Cover every mapped group (1-3 -> 0.49; 4,5,6,7,9 -> 0.29; 11,12,14,15 -> 0.96),
    # project proxies (8, 26 -> 0.96), NoData (0), and unmapped nonzero codes (10, 30).
    codes = np.array([1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 14, 15, 8, 26, 0, 0, 10, 30], dtype=np.uint8)
    lats = np.array([30, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 25, 10, 25], dtype=float)
    expected_ratios = np.array([
        0.49, 0.49, 0.49,
        0.29, 0.29, 0.29, 0.29, 0.29,
        0.96, 0.96, 0.96, 0.96,
        0.96, 0.96,
        0.49, 0.96, 0.49, 0.96,
    ])
    baseline = ccf.calculate_mangrove_density_array(lats, SOIL_DEPTH_SHARE)
    # Also pass legacy precipitation_arr to verify Beck koppen_arr takes priority with no hidden substitution.
    actual = ccf.calculate_mangrove_density_array(
        lats, SOIL_DEPTH_SHARE, precipitation_arr=np.full_like(lats, 500.0), koppen_arr=codes)
    np.testing.assert_array_equal(actual['agb_c_mg_per_ha'], baseline['agb_c_mg_per_ha'])
    np.testing.assert_array_equal(actual['soil_c_mg_per_ha'], baseline['soil_c_mg_per_ha'])
    expected_bgb_c = (actual['agb_c_mg_per_ha'] / ccf.MANGROVE_AGB_TO_C) * expected_ratios * ccf.MANGROVE_BGB_TO_C
    np.testing.assert_allclose(actual['bgb_c_mg_per_ha'], expected_bgb_c)


def test_sample_beck_classes_handles_5km_boundary_cosine_latitude_and_antimeridian():
    transform = rasterio.transform.from_origin(-180, 90, 1 / 120, 1 / 120)
    with rasterio.io.MemoryFile() as mem, mem.open(
            driver='GTiff', width=43200, height=21600, count=1, dtype='uint8',
            crs='EPSG:4326', nodata=0, transform=transform, tiled=True, sparse_ok=True) as grid:
        # Equator row 10800: code 4 at col 0, code 1 at col 1.
        grid.write(np.array([[4, 1]], dtype='uint8'), 1,
                   window=rasterio.windows.Window(0, 10800, 2, 1))
        # High-latitude row 3600 (lat ~ 60 deg N, cos(60) = 0.5): 6 cells east = ~2.78 km < 5 km.
        grid.write(np.array([[15]], dtype='uint8'), 1,
                   window=rasterio.windows.Window(100, 3600, 1, 1))
        lon, lat = transform * (
            np.array([0.5, 1.5, 2.5, 7.5, 43199.5, 106.5]),
            np.array([10800.5, 10800.5, 10800.5, 10800.5, 10800.5, 3600.5]),
        )
        codes, filled = cct._sample_beck_classes(grid, lon, lat)
        np.testing.assert_array_equal(codes, [4, 1, 1, 0, 4, 15])
        np.testing.assert_array_equal(filled, [False, False, True, False, True, True])


def test_gep_calculation_invalidates_stale_r566_and_keeps_non_eez_countries_at_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(cct, 'publish_inputs', lambda p: (setattr(p, 'results', {}) or p))
    pd.DataFrame({
        ID: [1, 2],
        'eemarine_r566_label': ['CHN_EEZ', 'NLD_EEZ'],
        'iso3_r250_label': ['CHN', 'NLD'],
        'mangrove_area_ha': [10.0, 0.0], 'salt_marsh_area_ha': [0.0, 0.0], 'seagrass_area_ha': [0.0, 0.0],
        'mangrove_total_c_stock_mg': [50.0, 0.0], 'salt_marsh_total_c_stock_mg': [0.0, 0.0],
        'seagrass_total_c_stock_mg': [0.0, 0.0], 'total_coastal_carbon_area_ha': [10.0, 0.0],
    }).to_csv(tmp_path / 'combined_areas.csv', index=False)
    pd.DataFrame({'year': [2019], 'p': [13.185088586933462]}).to_excel(
        tmp_path / 'carbon_prices.xlsx', index=False)
    for eco, vals in (('mangrove', [100.0, 0.0]), ('salt_marsh', [0.0, 0.0]), ('seagrass', [0.0, 0.0])):
        pd.DataFrame({ID: [1, 2], f'{eco}_storage_value': vals}).to_csv(
            tmp_path / f'{eco}_storage_value.csv', index=False)
    # Include CHE (landlocked, no EEZ row) alongside CHN and NLD (zero stock).
    pd.DataFrame({
        'ee_r264_label': ['CHN', 'NLD', 'CHE'],
        'iso3_r250_label': ['CHN', 'NLD', 'CHE'],
        'iso3_r250_name': ['China', 'Netherlands', 'Switzerland'],
        'continent': ['Asia', 'Europe', 'Europe'],
    }).to_csv(tmp_path / 'ee_r264_correspondence.csv', index=False)
    gpd.GeoDataFrame({ID: [1, 2], 'geometry': [box(0, 0, 1, 1), box(1, 0, 2, 1)]},
                     crs='EPSG:4326').to_file(str(tmp_path / 'marine.gpkg'), driver='GPKG')

    sm_stock = tmp_path / 'salt_marsh_carbon_stock_by_countries2019.csv'
    (tmp_path / 'salt_marsh_carbon_stock_by_countries2019.csv.signature.json').write_text(
        '{"signature": {"algorithm_tag": "test"}}'
    )
    p = SimpleNamespace(
        run_this=True, cur_dir=str(tmp_path), results={}, input_dir=str(tmp_path / 'input'),
        gep_base_year=2019, gep_regions_id_col=ID,
        mangrove_storage_value_path=str(tmp_path / 'mangrove_storage_value.csv'),
        salt_marsh_carbon_stock_path=str(sm_stock),
        salt_marsh_storage_value_path=str(tmp_path / 'salt_marsh_storage_value.csv'),
        seagrass_storage_value_path=str(tmp_path / 'seagrass_storage_value.csv'),
        combined_area_path=str(tmp_path / 'combined_areas.csv'),
        gep_price_input_path=str(tmp_path / 'carbon_prices.xlsx'), gep_price_convention='p',
        gep_regions_input_path=str(tmp_path / 'marine.gpkg'),
        df_countries_csv_path=str(tmp_path / 'ee_r264_correspondence.csv'),
    )
    first_total = cct.gep_calculation(p)
    assert first_total == pytest.approx(100.0)
    out1 = pd.read_csv(tmp_path / 'gep_by_country_base_year.csv').set_index('iso3_r250_label')
    assert len(out1) == 3
    assert out1.loc['CHE', 'coastal_carbon_gep'] == 0.0  # non-EEZ country retained at zero, not dropped

    # Mutate upstream mangrove_storage_value (changes size/mtime in light_inputs): r566 MUST recompute.
    pd.DataFrame({ID: [1, 2], 'mangrove_storage_value': [80.0, 0.0]}).to_csv(
        tmp_path / 'mangrove_storage_value.csv', index=False)
    second_total = cct.gep_calculation(p)
    assert second_total == pytest.approx(80.0)
    r566 = pd.read_csv(tmp_path / 'gep_by_country_base_year_r566.csv')
    assert r566.loc[r566['eemarine_r566_label'] == 'CHN_EEZ', 'coastal_carbon_storage_value'].item() == pytest.approx(80.0)


def test_es_config_and_parameters_rows_hydrate_coastal_carbon(tmp_path):
    from global_invest import utilities
    p = SimpleNamespace()
    p.input_dir = str(tmp_path / 'input')
    p.get_path = lambda *a, **k: '/resolved/' + '/'.join(a)
    utilities.hydrate_es_config(p, 'coastal_carbon', log=lambda *a: None)
    assert p.gep_base_year == 2019
    # The marine surface, not the land one: the aggregation key the whole module runs on.
    assert p.gep_regions_id_col == 'eemarine_r566_id'
    assert p.gep_regions_input_path.endswith('eemarine_r566_correspondence.gpkg')
    utilities.hydrate_es_parameters(p, 'coastal_carbon', log=lambda *a: None)
    assert p.mangrove_vector_path.endswith('gmw_v3_2019_vec.shp')
    # Soil to 30 cm of the 1 m the soil products report, and the GlobalSeagrass extent with its
    # uniform densities.
    assert (p.coastal_carbon_soil_depth_cm, p.coastal_carbon_soil_source_depth_cm) == (30, 100)
    assert p.seagrass_extent_dir_path.endswith('global_invest/coastal_carbon/GlobalSeagrass2019_2020')
    assert p.seagrass_extent_md5 == '2046bf6c62d85f4d57e678bf6ef1cd07'
    assert p.seagrass_extent_source_url == 'https://doi.org/10.5281/zenodo.18612240'
    assert (p.seagrass_biomass_c_mg_per_ha, p.seagrass_agb_fraction, p.seagrass_soil_c_mg_per_ha) \
        == (1.55, 0.3, 24.2)
    assert not hasattr(p, 'seagrass_vector_path')


def test_exact_tile_coverage_handles_full_partial_overlap_and_invalid_orientation():
    tr = rasterio.transform.from_origin(0.0, 2.0, 1.0, 1.0)
    gdf = gpd.GeoDataFrame(
        geometry=[
            box(0.0, 1.0, 1.0, 2.0),
            box(1.0, 1.0, 1.5, 2.0), box(1.0, 1.0, 1.5, 2.0),
            box(0.0, 0.5, 0.5, 1.0), box(0.5, 0.0, 1.0, 0.5),
            box(5.0, 5.0, 6.0, 6.0),
        ], crs='EPSG:4326')
    cov = ccf.exact_tile_coverage(gdf.geometry.to_numpy(), gdf.sindex, tr, n_rows=2, n_cols=2)
    assert cov[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert cov[0, 1] == pytest.approx(0.5, abs=1e-6)
    assert cov[1, 0] == pytest.approx(0.5, abs=1e-6)
    assert cov[1, 1] == 0.0
    for bad_tr in (
        rasterio.transform.Affine(1.0, 0.1, 0.0, 0.0, -1.0, 2.0),
        rasterio.transform.Affine(-1.0, 0.0, 2.0, 0.0, -1.0, 2.0),
        rasterio.transform.Affine(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    ):
        with pytest.raises(ValueError, match='north-up'):
            ccf.exact_tile_coverage(gdf.geometry.to_numpy(), gdf.sindex, bad_tr, n_rows=2, n_cols=2)


def test_covering_window_bounds_includes_fractional_far_edge_and_clips_to_raster():
    tr = rasterio.transform.from_origin(0.0, 10.0, 1.0, 1.0)
    # Fractional bounds (0.8, 7.9, 1.2, 9.2) span cols [0..2) and rows [0..3) -> 2x3 pixels.
    win = ccf.covering_window_bounds((0.8, 7.9, 1.2, 9.2), tr, height=10, width=10)
    assert win == (0, 0, 2, 3)
    # Bounds extending outside raster clip safely to raster dimensions.
    assert ccf.covering_window_bounds((-2.0, -1.0, 1.1, 12.0), tr, height=10, width=10) == (0, 0, 2, 10)
    assert ccf.covering_window_bounds((12.0, 1.0, 13.0, 2.0), tr, height=10, width=10) is None


def test_exact_parent_cell_soil_partition_non_nesting_sliver_zero_and_nan():
    # Non-nesting 0.4-wide subpixels: left 0.4 has 100.0, middle 0.4 has valid 0.0, right 0.2 has NaN.
    cell_marsh = box(0.0, 0.0, 1.0, 1.0)
    mtr = rasterio.transform.from_origin(0.0, 1.0, 0.4, 1.0)
    marr = np.array([[100.0, 0.0, np.nan]], dtype=np.float32)
    sup_ha, unsup_ha, soil_mg = ccf.exact_parent_cell_soil_partition(cell_marsh, 10.0, marr, mtr)
    assert sup_ha == pytest.approx(8.0, abs=1e-6)
    assert unsup_ha == pytest.approx(2.0, abs=1e-6)
    assert soil_mg == pytest.approx(400.0, abs=1e-6)

    # Tiny real unsupported sliver (1e-4 of cell) must remain unsupported, not snapped to 0.
    sliver_tr = rasterio.transform.from_origin(0.0, 1.0, 0.9999, 1.0)
    sup2, unsup2, _ = ccf.exact_parent_cell_soil_partition(cell_marsh, 10.0, np.array([[50.0]], dtype=np.float32), sliver_tr)
    assert unsup2 == pytest.approx(0.001, abs=1e-6) and sup2 < 10.0


def test_strict_series_sum_and_end_to_end_missing_soil_propagation():
    assert np.isnan(ccf.strict_series_sum(pd.Series([10.0, np.nan])))
    assert np.isnan(ccf.strict_series_sum(pd.Series([np.nan, np.nan])))
    assert ccf.strict_series_sum(pd.Series([10.0, 5.0])) == pytest.approx(15.0)

    sums = {
        'target_ha': np.array([0.0, 10.0, 10.0, 0.0]),
        'supported_soil_ha': np.array([0.0, 0.0, 10.0, 0.0]),
        'unsupported_soil_ha': np.array([0.0, 10.0, 0.0, 0.0]),
        'agb': np.array([0.0, 20.0, 20.0, 0.0]),
        'bgb': np.array([0.0, 50.0, 50.0, 0.0]),
        'soil_covered': np.array([0.0, 0.0, 900.0, 0.0]),
    }
    sm_stock = ccf.salt_marsh_stock_by_region_frame([1, 2, 3], sums, ID)
    mg_stock = pd.DataFrame({ID: [1, 2, 3], 'mangrove_agb_c_total_mg': [10.0, 10.0, 0.0],
                             'mangrove_bgb_c_total_mg': [5.0, 5.0, 0.0], 'mangrove_soil_c_total_mg': [85.0, 85.0, 0.0],
                             'mangrove_total_c_stock_mg': [100.0, 100.0, 0.0]})
    sg_stock = pd.DataFrame({ID: [1, 2, 3], 'seagrass_agb_c_total_mg': [0.0, 0.0, 0.0],
                             'seagrass_bgb_c_total_mg': [0.0, 0.0, 0.0], 'seagrass_soil_c_total_mg': [0.0, 0.0, 0.0],
                             'seagrass_total_c_stock_mg': [0.0, 0.0, 0.0]})
    area_frames = {
        'mangrove': pd.DataFrame({ID: [1, 2, 3], 'area_ha': [5.0, 5.0, 0.0]}),
        'salt_marsh': pd.DataFrame({ID: [1, 2, 3], 'area_ha': [10.0, 10.0, 0.0]}),
        'seagrass': pd.DataFrame({ID: [1, 2, 3], 'area_ha': [0.0, 0.0, 0.0]}),
    }
    df_regions = pd.DataFrame({
        ID: [1, 2, 3],
        'eemarine_r566_label': ['BHS_EEZ', 'USA_EEZ', 'LND_EEZ'],
        'iso3_r250_label': ['BHS', 'USA', 'LND'],
    })
    df_comb = ccf.combine_ecosystem_areas_and_stocks(
        area_frames, {'mangrove': mg_stock, 'salt_marsh': sm_stock, 'seagrass': sg_stock}, df_regions, ID)
    df_price = pd.DataFrame({'year': [2019], 'rental scc r2%': [10.0]})
    sm_map = dict(ccf.stock_to_value_columns('salt_marsh'))
    sm_map['salt_marsh_total_c_all_biomass_plus_covered_soil_mg'] = 'salt_marsh_storage_value_all_biomass_plus_covered_soil'
    val_frames = {
        'mangrove': ccf.apply_rental_price(mg_stock, ccf.stock_to_value_columns('mangrove'), 10.0, 2019, 'rental scc r2%'),
        'salt_marsh': ccf.apply_rental_price(sm_stock, sm_map, 10.0, 2019, 'rental scc r2%'),
        'seagrass': ccf.apply_rental_price(sg_stock, ccf.stock_to_value_columns('seagrass'), 10.0, 2019, 'rental scc r2%'),
    }
    df_gep = ccf.coastal_carbon_storage_value_frame(df_comb, df_price, val_frames, ID, 2019)
    df_r264 = pd.DataFrame({'ee_r264_label': ['BHS', 'USA', 'LND'], 'iso3_r250_label': ['BHS', 'USA', 'LND']})
    eez = ccf.eez_storage_value_by_iso3(df_gep)
    out = ccf.collapse_to_iso3_r250(eez, df_r264, positive_area_iso3=['BHS', 'USA']).set_index('iso3_r250_label')
    assert np.isnan(out.loc['BHS', 'value']) and bool(out.loc['BHS', 'coastal_carbon_complete']) is False
    assert out.loc['BHS', 'coastal_carbon_storage_value_all_biomass_plus_covered_soil'] == pytest.approx(1700.0)
    assert out.loc['USA', 'value'] == pytest.approx(10700.0) and bool(out.loc['USA', 'coastal_carbon_complete']) is True
    assert out.loc['LND', 'value'] == 0.0 and bool(out.loc['LND', 'coastal_carbon_complete']) is True
    with pytest.raises(ValueError, match='omitted'):
        ccf.collapse_to_iso3_r250(eez, df_r264, positive_area_iso3=['BHS', 'USA', 'CUB'])


def _build_synthetic_maxwell_archives(tmp_dir, tile_specs):
    """Build tiny synthetic pred0_aoa.zip and GRID.zip for antimeridian validation tests."""
    import hashlib
    import zipfile
    from rasterio.transform import from_origin

    grid_rows = []
    tif_paths = []
    for spec in tile_specs:
        name = spec['name']
        suffix = name.replace('tidal_marsh_', '')
        member = f'pred0_aoa/pred0_aoa_{suffix}.tif'
        tif_file = Path(os.path.join(tmp_dir, f'{suffix}.tif'))
        res = spec.get('res', 0.00027)
        dtype = spec.get('dtype', 'float32')
        nodata = spec.get('nodata', np.nan)
        arr = spec['arr'].astype(dtype)
        tr = from_origin(spec['raster_left'], spec['raster_top'], res, res)
        with rasterio.open(
            tif_file, 'w', driver='GTiff', height=arr.shape[0], width=arr.shape[1],
            count=1, dtype=dtype, crs='EPSG:4326', transform=tr, nodata=nodata,
        ) as dst:
            dst.write(arr, 1)
        tif_paths.append((member, tif_file))
        grid_rows.append({'Name': name, 'geometry': box(*spec['grid_bounds'])})

    pred_zip = Path(os.path.join(tmp_dir, 'pred0_aoa.zip'))
    with zipfile.ZipFile(pred_zip, 'w') as zf:
        for member, tif_file in tif_paths:
            zf.write(tif_file, arcname=member)

    grid_dir = Path(os.path.join(tmp_dir, 'GRID'))
    grid_dir.mkdir(exist_ok=True)
    gpd.GeoDataFrame(grid_rows, crs='EPSG:4326').to_file(os.path.join(grid_dir, 'TidalMarsh_Exports.shp'))
    grid_zip = Path(os.path.join(tmp_dir, 'GRID.zip'))
    with zipfile.ZipFile(grid_zip, 'w') as zf:
        for p in sorted(grid_dir.iterdir()):
            zf.write(p, arcname=f'GRID/{p.name}')

    def _md5(p):
        return hashlib.md5(p.read_bytes()).hexdigest()

    return str(pred_zip), str(grid_zip), _md5(pred_zip), _md5(grid_zip)


def test_maxwell_antimeridian_wrap_validation_and_rejection(tmp_path):
    res = 0.00027
    arr = np.full((10, 10), 100.0, dtype=np.float32)
    span = 10 * res  # 0.0027 deg

    # Positive case: 170E tile with tiny overhang + 180W tile wrapped at +180..+180+span
    d_ok = tmp_path / 'ok'
    d_ok.mkdir()
    pz, gz, pm, gm = _build_synthetic_maxwell_archives(d_ok, [
        {
            'name': 'tidal_marsh_170E_50N',
            'raster_left': 180.0 - span + 0.0001, 'raster_top': 50.0 + span,
            'grid_bounds': (180.0 - span, 50.0, 180.0, 50.0 + span), 'arr': arr, 'res': res,
        },
        {
            'name': 'tidal_marsh_180W_50N',
            'raster_left': 180.0 - 0.0001, 'raster_top': 50.0 + span,
            'grid_bounds': (-180.0, 50.0, -180.0 + span, 50.0 + span), 'arr': arr, 'res': res,
        },
    ])
    tgdf = cct._validate_maxwell_v2_archive(pz, gz, pm, gm)
    by_name = tgdf.set_index('name')
    assert by_name.loc['tidal_marsh_170E_50N', 'lon_shift'] == 0.0
    assert by_name.loc['tidal_marsh_180W_50N', 'lon_shift'] == -360.0
    b_180w = by_name.loc['tidal_marsh_180W_50N', 'footprint'].bounds
    assert b_180w[0] == pytest.approx(-180.0)
    assert b_180w[2] == pytest.approx(-180.0 + span - 0.0001)
    assert by_name.loc['tidal_marsh_170E_50N', 'footprint'].bounds[2] == pytest.approx(180.0)

    # Negative 1: unrelated non-antimeridian offset (+0.01 deg) MUST fail
    d_bad_off = tmp_path / 'bad_off'
    d_bad_off.mkdir()
    pz, gz, pm, gm = _build_synthetic_maxwell_archives(d_bad_off, [{
        'name': 'tidal_marsh_170E_50N',
        'raster_left': 170.01, 'raster_top': 50.0 + span,
        'grid_bounds': (170.0, 50.0, 170.0 + span, 50.0 + span), 'arr': arr, 'res': res,
    }])
    with pytest.raises(ValueError, match='Strict tile-bounds mismatch'):
        cct._validate_maxwell_v2_archive(pz, gz, pm, gm)

    # Negative 2: wrapped tile with residual >1e-3 deg error after -360 shift MUST fail
    d_bad_wrap = tmp_path / 'bad_wrap'
    d_bad_wrap.mkdir()
    pz, gz, pm, gm = _build_synthetic_maxwell_archives(d_bad_wrap, [{
        'name': 'tidal_marsh_180W_50N',
        'raster_left': 180.01, 'raster_top': 50.0 + span,
        'grid_bounds': (-180.0, 50.0, -180.0 + span, 50.0 + span), 'arr': arr, 'res': res,
    }])
    with pytest.raises(ValueError, match='Strict tile-bounds mismatch'):
        cct._validate_maxwell_v2_archive(pz, gz, pm, gm)

    # Negative 3: genuine overlapping tiles MUST fail duplicate/overlap guard
    d_ov = tmp_path / 'overlap'
    d_ov.mkdir()
    pz, gz, pm, gm = _build_synthetic_maxwell_archives(d_ov, [
        {
            'name': 'tidal_marsh_10E_50N',
            'raster_left': 10.0, 'raster_top': 50.0 + span,
            'grid_bounds': (10.0, 50.0, 10.0 + span, 50.0 + span), 'arr': arr, 'res': res,
        },
        {
            'name': 'tidal_marsh_10E_50N_b',
            'raster_left': 10.0 + span / 2.0, 'raster_top': 50.0 + span,
            'grid_bounds': (10.0 + span / 2.0, 50.0, 10.0 + 1.5 * span, 50.0 + span), 'arr': arr, 'res': res,
        },
    ])
    with pytest.raises(ValueError, match='Positive overlap area'):
        cct._validate_maxwell_v2_archive(pz, gz, pm, gm)

    # Negative 4: bad metadata (int16 dtype) MUST fail
    d_meta = tmp_path / 'bad_meta'
    d_meta.mkdir()
    pz, gz, pm, gm = _build_synthetic_maxwell_archives(d_meta, [{
        'name': 'tidal_marsh_10E_50N',
        'raster_left': 10.0, 'raster_top': 50.0 + span,
        'grid_bounds': (10.0, 50.0, 10.0 + span, 50.0 + span),
        'arr': np.ones((10, 10), dtype=np.int16), 'res': res, 'dtype': 'int16', 'nodata': -9999,
    }])
    with pytest.raises(ValueError, match='Invalid CRS, orientation, square res, dtype, or nodata'):
        cct._validate_maxwell_v2_archive(pz, gz, pm, gm)


def test_maxwell_antimeridian_pixel_window_mapping_and_conservation(tmp_path):
    """Verify -360 shifted Affine maps [-180, -170] polygons to exact pixel columns with area conservation."""
    res = 0.00027
    # 10x10 tile wrapped at [180.0 - 0.5*res, 180.0 + 9.5*res]; after -360 shift: [-180.0 - 0.5*res, -180.0 + 9.5*res]
    arr = np.full((10, 10), 200.0, dtype=np.float32)
    arr[:, :5] = 100.0  # west 5 cols = 100 Mg C/ha, east 5 cols = 200 Mg C/ha
    arr[0, 5] = np.nan  # one missing pixel in east half
    pz, gz, pm, gm = _build_synthetic_maxwell_archives(tmp_path, [{
        'name': 'tidal_marsh_180W_50N',
        'raster_left': 180.0 - 0.5 * res, 'raster_top': 50.0 + 10 * res,
        'grid_bounds': (-180.0, 50.0, -180.0 + 9.5 * res, 50.0 + 10 * res),
        'arr': arr, 'res': res,
    }])
    tgdf = cct._validate_maxwell_v2_archive(pz, gz, pm, gm)
    row = tgdf.iloc[0]
    lon_shift = float(row['lon_shift'])
    assert lon_shift == -360.0

    # Query a polygon strictly inside cols 1..4 (west half, all 100.0) and a polygon spanning cols 4..6 (mixed 100, 200, NaN)
    with rasterio.open(row['vsi']) as t_src:
        t_tr = rasterio.Affine(
            t_src.transform.a, t_src.transform.b, t_src.transform.c + lon_shift,
            t_src.transform.d, t_src.transform.e, t_src.transform.f,
        )
        # Polygon in west half: [-180.0 + 0.5*res, -180.0 + 3.5*res] x [50.0 + 5*res, 50.0 + 8*res] -> cols 1..3
        poly_west = box(-180.0 + 0.5 * res, 50.0 + 5 * res, -180.0 + 3.5 * res, 50.0 + 8 * res)
        wb = ccf.covering_window_bounds(poly_west.bounds, t_tr, t_src.height, t_src.width)
        mwin = rasterio.windows.Window(*wb)
        marr = t_src.read(1, window=mwin)
        wtr_m = t_src.window_transform(mwin)
        mtr = rasterio.Affine(wtr_m.a, wtr_m.b, wtr_m.c + lon_shift, wtr_m.d, wtr_m.e, wtr_m.f)
        s_ha, u_ha, s_mg = ccf.exact_parent_cell_soil_partition(poly_west, 9.0, marr, mtr)
        assert s_ha == pytest.approx(9.0, abs=1e-12)
        assert u_ha == pytest.approx(0.0, abs=1e-12)
        assert s_mg == pytest.approx(900.0, abs=1e-9)

        # Polygon on row 0 spanning cols 4 (100.0) and 5 (NaN): 50% supported (100.0), 50% unsupported
        poly_mix = box(-180.0 + 3.5 * res, 50.0 + 9 * res, -180.0 + 5.5 * res, 50.0 + 10 * res)
        wb2 = ccf.covering_window_bounds(poly_mix.bounds, t_tr, t_src.height, t_src.width)
        mwin2 = rasterio.windows.Window(*wb2)
        marr2 = t_src.read(1, window=mwin2)
        wtr_m2 = t_src.window_transform(mwin2)
        mtr2 = rasterio.Affine(wtr_m2.a, wtr_m2.b, wtr_m2.c + lon_shift, wtr_m2.d, wtr_m2.e, wtr_m2.f)
        s_ha2, u_ha2, s_mg2 = ccf.exact_parent_cell_soil_partition(poly_mix, 4.0, marr2, mtr2)
        assert s_ha2 == pytest.approx(2.0, abs=1e-12)
        assert u_ha2 == pytest.approx(2.0, abs=1e-12)
        assert s_ha2 + u_ha2 == pytest.approx(4.0, abs=1e-12)
        assert s_mg2 == pytest.approx(200.0, abs=1e-9)


def test_salt_marsh_area_identity_region15_float64_roundoff_passes():
    """Observed v4 region 15 residual (4.8e-9 ha, 5.85e-15 rel) passes tight float64 bound."""
    rid = 15
    target = 820212.6604178678
    sup = 800000.0
    unsup = 20212.6604178726
    sums = {
        'target_ha': {rid: target},
        'supported_soil_ha': {rid: sup},
        'unsupported_soil_ha': {rid: unsup},
        'agb': {rid: 100.0},
        'bgb': {rid: 200.0},
        'soil_covered': {rid: 300.0},
    }
    df = ccf.salt_marsh_stock_by_region_frame([rid], sums, ID)
    assert len(df) == 1
    assert bool(df.loc[0, 'salt_marsh_soil_complete']) is False
    assert np.isnan(df.loc[0, 'salt_marsh_soil_c_total_mg'])


def test_salt_marsh_area_identity_one_square_meter_error_fails():
    """A 1e-4 ha (1 m^2) mismatch fails loudly (would be missed by blind 1e-9 * target_ha)."""
    rid = 15
    target = 820212.6604178678
    sums = {
        'target_ha': {rid: target},
        'supported_soil_ha': {rid: target - 1e-4},
        'unsupported_soil_ha': {rid: 0.0},
        'agb': {rid: 100.0},
        'bgb': {rid: 200.0},
        'soil_covered': {rid: 300.0},
    }
    with pytest.raises(ValueError, match='Area identity failed'):
        ccf.salt_marsh_stock_by_region_frame([rid], sums, ID)


def test_salt_marsh_small_real_unsupported_sliver_stays_missing_not_zero():
    """Even 0.01 ha (one 10 m pixel) unsupported in an 820,212 ha region stays NaN, never zero."""
    rid = 15
    target = 820212.66
    unsup = 0.01
    sup = target - unsup
    sums = {
        'target_ha': {rid: target},
        'supported_soil_ha': {rid: sup},
        'unsupported_soil_ha': {rid: unsup},
        'agb': {rid: 100.0},
        'bgb': {rid: 200.0},
        'soil_covered': {rid: 300.0},
    }
    df = ccf.salt_marsh_stock_by_region_frame([rid], sums, ID)
    assert bool(df.loc[0, 'salt_marsh_soil_complete']) is False
    assert np.isnan(df.loc[0, 'salt_marsh_soil_c_total_mg'])
    assert np.isnan(df.loc[0, 'salt_marsh_total_c_stock_mg'])


def test_salt_marsh_raster_reference_allclose_tight_tolerance():
    """Tightened rtol=1e-12, atol=1e-9 catches a 1.0 ha mismatch that default rtol=1e-5 hides."""
    ref = np.array([0.0, 820212.66], dtype=np.float64)
    broken = np.array([0.0, 820211.66], dtype=np.float64)
    assert np.allclose(broken, ref, atol=1e-6)
    assert not np.allclose(broken, ref, rtol=1e-12, atol=1e-9)
