"""pollination_zone_sector_values on tiny real rasters: world prices, annual CPI, coffee blend, native zones."""
import glob
import os
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

import hazelbean as hb
from global_invest.pollination import pollination_functions as pf
from global_invest.pollination import pollination_tasks as pt

WIDTH, HEIGHT = 4, 6
TRANSFORM = from_origin(0.0, 3.0, 1.0, 1.0)          # lon 0..4, lat 3..-3, 1 degree cells
CPI = {2019: 255.7, 2020: 258.8, 2023: 305.1}         # the archived annual table's rounded values
PRICE_YEARS = [2017, 2018, 2019, 2020, 2021]          # centre 2019
PRICES = {515: 1000.0, 656: 3000.0, 15: 200.0, 888: 50.0}
DEPENDENCE = {515: 0.65, 15: 0.0, 888: 0.1}
CROPS = {  # crop: (item code, sector or None, has raster)
    'apple': (515, 'V_F', True), 'coffee': (656, 'PFB', True), 'wheat': (15, 'WHT', True),
    'nopricecrop': (999, None, True), 'norastercrop': (515, None, False),
    'nocodecrop': (None, None, True), 'unmapped': (888, None, True)}


def _write(path, array, dtype='float32', nodata=None):
    profile = dict(driver='GTiff', width=WIDTH, height=HEIGHT, count=1, dtype=dtype, crs='EPSG:4326',
                   transform=TRANSFORM, nodata=nodata)
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(np.asarray(array, dtype=dtype), 1)


def _production(seed):
    rng = np.random.default_rng(seed)
    arr = rng.uniform(0, 10, (HEIGHT, WIDTH))
    arr[0, 0] = np.nan              # nodata and negatives contribute nothing
    arr[1, 1] = -3.0
    return arr.astype('float32')          # what the raster stores, and so what the task reads


@pytest.fixture
def fixture(tmp_path):
    base = tmp_path / 'base'
    prod_dir = base / 'production_2020'
    prod_dir.mkdir(parents=True)
    other_year = base / 'production_2023'
    other_year.mkdir()
    production = {}
    for seed, (name, (_, _, has_raster)) in enumerate(CROPS.items()):
        if has_raster:
            production[name] = _production(seed)
            _write(prod_dir / ('production_%s_2020.tif' % name), production[name])
            _write(other_year / ('production_%s_2023.tif' % name), production[name] * np.float32(2))
    pd.DataFrame({'cropgrids_2024': list(CROPS), 'item_code_fao': [c[0] for c in CROPS.values()]}).to_csv(
        base / 'crosswalk.csv', index=False)
    pd.DataFrame({'cropgrids_label': [n for n, c in CROPS.items() if c[1]],
                  'gtapv7_label': [c[1].lower() for c in CROPS.values() if c[1]]}).to_csv(base / 'corr.csv', index=False)
    prices_dir = base / 'global_invest' / 'pollination' / 'fao' / 'median_prices'
    prices_dir.mkdir(parents=True)
    pd.DataFrame({'agg_level': ['world'] * len(PRICES) + ['country'], 'item_code_fao': list(PRICES) + [515],
                  'price_median_usd_tonne': list(PRICES.values()) + [9e9]}).to_parquet(
        prices_dir / 'price_median_usd_tonne_2017_2021.parquet')
    pd.DataFrame({'item_code_fao': [515, 15, 888, 656, 656], 'poll_dep': [0.65, 0.0, 0.1, 0.25, 0.65]}).to_parquet(
        base / 'dependence.parquet')
    pd.DataFrame({'area_code_m49': [76, 704, 9999], 'year': ['2021_2025'] * 3,
                  'prop_arabica': [1.0, 0.0, 0.5], 'prop_robusta': [0.0, 1.0, 0.5]}).to_csv(base / 'coffee.csv', index=False)
    country = np.zeros((HEIGHT, WIDTH), dtype='int32')
    country[:, :2], country[:3, 2:] = 76, 704           # bottom-right cells have no country: fallback
    _write(base / 'country.tif', country, dtype='int32')
    pd.DataFrame({'year': list(CPI), 'cpi_u': list(CPI.values())}).to_csv(base / 'cpi.csv', index=False)
    # Two native zones; the bottom row lies outside both.
    gpd.GeoDataFrame({'ee_r50_aez18_id': [101, 202], 'aez18_id': [1, 2], 'gtapv7_r50_label': ['aaa', 'bbb']},
                     geometry=[box(0, -2, 2, 3), box(2, -2, 4, 3)], crs='EPSG:4326').to_file(base / 'zones.gpkg')
    pd.DataFrame({'ee_r50_aez18_id': [101, 202], 'aez18_id': [1, 2], 'gtapv7_r50_label': ['aaa', 'bbb']}).to_csv(
        base / 'zones.csv', index=False)
    p = SimpleNamespace(
        run_this=1, cur_dir=str(tmp_path / 'task'), get_path=lambda ref: os.path.join(str(base), ref),
        pollination_zone_sector_production_dir=str(prod_dir), pollination_zone_sector_production_year=2020,
        pollination_zone_sector_dollar_year=2023, pollination_zone_sector_cpi_path=str(base / 'cpi.csv'),
        pollination_crosswalk_fao_cropgrids_path=str(base / 'crosswalk.csv'), pollination_price_years=PRICE_YEARS,
        pollination_dependence_table_path=str(base / 'dependence.parquet'),
        pollination_coffee_split_path=str(base / 'coffee.csv'),
        pollination_cropgrids_country_raster_path=str(base / 'country.tif'),
        pollination_blend_coffee_dependence=True, pollination_crop_sector_correspondence_path=str(base / 'corr.csv'),
        pollination_zone_labels_path=str(base / 'zones.csv'), region_boundary_path=str(base / 'zones.gpkg'),
        pollination_shock_id_col='ee_r50_aez18_id', pollination_shock_endw_col='aez18_id',
        pollination_shock_reg_col='gtapv7_r50_label', pollination_shock_endw_format='AEZ%d')
    os.makedirs(p.cur_dir)
    return SimpleNamespace(p=p, base=base, production=production, country=country)


@pytest.fixture(autouse=True)
def no_hydration(monkeypatch):
    monkeypatch.setattr(pt, 'publish_inputs', lambda p: p)
    monkeypatch.setattr(pt, 'ZONE_SECTOR_ROWS_PER_BLOCK', 4)     # exercise more than one row block


def _expected(fx, year_factor=1.0):
    """The archived arithmetic written out independently: tonnes x world price x CPI ratio x dependence x area."""
    deflator = CPI[2023] / CPI[2019]
    lats = 3.0 - (np.arange(HEIGHT) + 0.5)
    area = np.asarray(hb.get_area_of_pixel_column_from_center_lats(1.0, lats)) / 1e6
    zone = np.zeros((HEIGHT, WIDTH), dtype=int)
    zone[:5, :2], zone[:5, 2:] = 101, 202
    blend = {76: 0.25, 704: 0.65}
    rows = {}
    for name in ('apple', 'coffee', 'wheat'):
        code, sector, _ = CROPS[name]
        prod = np.nan_to_num((fx.production[name] * np.float32(year_factor)).astype('float64'), nan=0.0).clip(min=0)
        if name == 'coffee':
            dep = np.vectorize(lambda c: blend.get(c, 0.45))(fx.country)
        else:
            dep = np.full(prod.shape, DEPENDENCE[code])
        for zid, endw, reg in ((101, 'AEZ1', 'AAA'), (202, 'AEZ2', 'BBB')):
            m = zone == zid
            crop_usd = (prod * PRICES[code] * deflator * area[:, None])[m].sum()
            poll_usd = (prod * PRICES[code] * deflator * dep * area[:, None])[m].sum()
            key = (endw, sector, reg)
            c, q = rows.get(key, (0.0, 0.0))
            rows[key] = (c + crop_usd, q + poll_usd)
    return rows


def _table(p):
    return pd.read_csv(p.pollination_zone_sector_values_path, encoding='utf-8-sig')


def test_values_match_the_archived_arithmetic_by_zone_and_sector(fixture):
    assert pt.pollination_zone_sector_values(fixture.p)
    out = _table(fixture.p)
    assert list(out.columns) == ['ENDW', 'ACTS', 'REG', 'poll_usd_base_unweighted', 'crop_usd_base']
    expected = _expected(fixture)
    got = {(r.ENDW, r.ACTS, r.REG): (r.crop_usd_base, r.poll_usd_base_unweighted) for r in out.itertuples()}
    assert set(got) == set(expected)                     # all sectors kept, WHT included at zero dependence
    for key, (crop_usd, poll_usd) in expected.items():
        assert got[key][0] == pytest.approx(crop_usd, rel=1e-12)
        assert got[key][1] == pytest.approx(poll_usd, rel=1e-12, abs=1e-9)
    # The country row's 9e9 price is never used, and the world price is.
    inv = pd.read_csv(fixture.p.pollination_zone_sector_crop_inventory_path, encoding='utf-8-sig')
    apple = inv.set_index('crop').loc['apple']
    assert apple.price_usd_per_tonne == pytest.approx(1000.0 * CPI[2023] / CPI[2019])
    assert fixture.p.pollination_zone_sector_values_path.endswith('pollination_zone_sector_values_native_2023usd.csv')


def test_the_annual_cpi_ratio_is_not_the_shared_monthly_series(fixture):
    assert pt._annual_cpi_ratio(fixture.p.pollination_zone_sector_cpi_path, 2019, 2023) == CPI[2023] / CPI[2019]
    cpi = pd.DataFrame({'year': [2019], 'cpi_u': [255.7]})
    cpi.to_csv(fixture.base / 'short_cpi.csv', index=False)
    with pytest.raises(ValueError, match='no usable CPI for 2023'):
        pt._annual_cpi_ratio(str(fixture.base / 'short_cpi.csv'), 2019, 2023)


def test_the_production_year_selects_its_own_rasters(fixture):
    fixture.p.pollination_zone_sector_production_dir = str(fixture.base / 'production_2023')
    fixture.p.pollination_zone_sector_production_year = 2023
    pt.pollination_zone_sector_values(fixture.p)
    out = _table(fixture.p)
    expected = _expected(fixture, year_factor=2.0)
    for r in out.itertuples():
        assert r.crop_usd_base == pytest.approx(expected[(r.ENDW, r.ACTS, r.REG)][0], rel=1e-12)


def test_every_crop_is_inventoried_with_its_reason(fixture):
    pt.pollination_zone_sector_values(fixture.p)
    inv = pd.read_csv(fixture.p.pollination_zone_sector_crop_inventory_path, encoding='utf-8-sig').set_index('crop')
    assert sorted(inv.index) == sorted(CROPS)
    assert set(inv.index[inv.included]) == {'apple', 'coffee', 'wheat'}
    # Crops outside the correspondence are listed and left out, whatever else they lack.
    for name in ('nopricecrop', 'norastercrop', 'nocodecrop', 'unmapped'):
        assert inv.loc[name, 'reason'] == 'not in the crop-sector correspondence'
    assert inv.loc['coffee', 'dependence'] == 'country blend'
    out = _table(fixture.p)
    assert inv.loc[inv.included, 'crop_usd'].sum() == pytest.approx(out.crop_usd_base.sum(), rel=1e-12)
    # The bottom row lies outside both zones: its value is reported, not tabled.
    assert (inv.loc[inv.included, 'crop_usd_outside_zones'] > 0).all()


def test_misaligned_grids_and_unknown_zones_are_refused(fixture, tmp_path):
    with rasterio.open(fixture.p.pollination_cropgrids_country_raster_path) as src:
        country = src.read(1)
    shifted = fixture.base / 'country_shifted.tif'
    profile = dict(driver='GTiff', width=WIDTH, height=HEIGHT, count=1, dtype='int32', crs='EPSG:4326',
                   transform=from_origin(0.5, 3.0, 1.0, 1.0))
    with rasterio.open(shifted, 'w', **profile) as dst:
        dst.write(country, 1)
    fixture.p.pollination_cropgrids_country_raster_path = str(shifted)
    with pytest.raises(ValueError, match='country raster is not on the production grid'):
        pt.pollination_zone_sector_values(fixture.p)

    fixture.p.pollination_cropgrids_country_raster_path = str(fixture.base / 'country.tif')
    pd.DataFrame({'ee_r50_aez18_id': [101], 'aez18_id': [1], 'gtapv7_r50_label': ['aaa']}).to_csv(
        fixture.base / 'zones.csv', index=False)
    with pytest.raises(ValueError, match='absent from the zone labels'):
        pt.pollination_zone_sector_values(fixture.p)
    assert not os.path.exists(fixture.p.pollination_zone_sector_values_path)


def test_a_crop_raster_off_the_grid_is_refused(fixture):
    path = os.path.join(fixture.p.pollination_zone_sector_production_dir, 'production_wheat_2020.tif')
    with rasterio.open(path, 'w', driver='GTiff', width=WIDTH, height=HEIGHT, count=1, dtype='float32',
                       crs='EPSG:4326', transform=from_origin(0.0, 3.0, 1.0, 0.5)) as dst:
        dst.write(np.ones((HEIGHT, WIDTH), dtype='float32'), 1)
    with pytest.raises(ValueError, match='not on the production grid'):
        pt.pollination_zone_sector_values(fixture.p)


def test_reuse_needs_identical_input_content_and_both_outputs(fixture, monkeypatch):
    pt.pollination_zone_sector_values(fixture.p)
    first = _table(fixture.p)
    calls = []
    real = pt.world_prices_by_item
    monkeypatch.setattr(pt, 'world_prices_by_item', lambda df: calls.append(1) or real(df))
    pt.pollination_zone_sector_values(fixture.p)
    assert calls == []                                    # same inputs: reused, nothing recomputed

    # Same size and path, different bytes: the price changes and the table follows.
    prices_path = fixture.p.get_path(pt.median_prices_ref_path(PRICE_YEARS))
    prices = pd.read_parquet(prices_path)
    prices.loc[prices.item_code_fao.eq(515), 'price_median_usd_tonne'] = 2000.0
    prices.to_parquet(prices_path)
    pt.pollination_zone_sector_values(fixture.p)
    assert calls == [1]
    second = _table(fixture.p)
    v_f = lambda t: t[t.ACTS.eq('V_F')].crop_usd_base.sum()
    assert v_f(second) == pytest.approx(2 * v_f(first), rel=1e-12)

    # A missing inventory forces a recompute: one output alone is never reused.
    os.remove(fixture.p.pollination_zone_sector_crop_inventory_path)
    pt.pollination_zone_sector_values(fixture.p)
    assert calls == [1, 1]
    assert os.path.exists(fixture.p.pollination_zone_sector_crop_inventory_path)


def test_skipped_task_only_publishes_paths(fixture):
    fixture.p.run_this = 0
    assert pt.pollination_zone_sector_values(fixture.p) is None
    assert fixture.p.pollination_zone_sector_values_path.endswith('_native_2023usd.csv')
    assert not os.path.exists(fixture.p.pollination_zone_sector_values_path)


def _map(fixture, crop_name, sector):
    corr = pd.read_csv(fixture.p.pollination_crop_sector_correspondence_path)
    corr = pd.concat([corr, pd.DataFrame({'cropgrids_label': [crop_name], 'gtapv7_label': [sector]})])
    corr.to_csv(fixture.p.pollination_crop_sector_correspondence_path, index=False)


@pytest.mark.parametrize('crop_name, reason', [
    ('nopricecrop', 'no usable world median price'), ('norastercrop', 'no production raster for 2020'),
    ('nocodecrop', 'no FAO item code'), ('absentcrop', 'not in the crosswalk')])
def test_a_mapped_crop_that_cannot_be_valued_is_refused(fixture, crop_name, reason):
    _map(fixture, crop_name, 'v_f')
    with pytest.raises(ValueError, match='%s: %s' % (crop_name, reason)):
        pt.pollination_zone_sector_values(fixture.p)
    assert not os.path.exists(fixture.p.pollination_zone_sector_values_path)


def test_blank_or_conflicting_mappings_are_refused(fixture):
    _map(fixture, 'unmapped', None)
    with pytest.raises(ValueError, match='blank crops or sectors'):
        pt.pollination_zone_sector_values(fixture.p)
    corr = pd.read_csv(fixture.p.pollination_crop_sector_correspondence_path).dropna()
    corr.to_csv(fixture.p.pollination_crop_sector_correspondence_path, index=False)
    _map(fixture, 'apple', 'osd')
    with pytest.raises(ValueError, match='more than one sector'):
        pt.pollination_zone_sector_values(fixture.p)


def test_conflicting_crosswalk_codes_are_refused(fixture):
    crosswalk = pd.read_csv(fixture.p.pollination_crosswalk_fao_cropgrids_path)
    crosswalk = pd.concat([crosswalk, pd.DataFrame({'cropgrids_2024': ['apple'], 'item_code_fao': [15]})])
    crosswalk.to_csv(fixture.p.pollination_crosswalk_fao_cropgrids_path, index=False)
    with pytest.raises(ValueError, match='conflicting item codes'):
        pt.pollination_zone_sector_values(fixture.p)


def test_a_dependence_outside_the_unit_interval_is_refused(fixture):
    pd.DataFrame({'item_code_fao': [515, 15, 888, 656, 656], 'poll_dep': [1.2, 0.0, 0.1, 0.25, 0.65]}).to_parquet(
        fixture.p.pollination_dependence_table_path)
    with pytest.raises(ValueError, match=r'apple: dependence outside \[0, 1\]'):
        pt.pollination_zone_sector_values(fixture.p)


@pytest.mark.parametrize('crs, transform', [
    ('EPSG:3857', from_origin(0.0, 3.0, 1.0, 1.0)),
    ('EPSG:4326', rasterio.Affine(1.0, 0.2, 0.0, 0.0, -1.0, 3.0)),       # rotated
    ('EPSG:4326', rasterio.Affine(1.0, 0.0, 0.0, 0.0, 1.0, -3.0))])      # south-up
def test_a_grid_the_zones_and_areas_cannot_describe_is_refused(fixture, crs, transform):
    for path in glob.glob(os.path.join(fixture.p.pollination_zone_sector_production_dir, '*.tif')):
        with rasterio.open(path) as src:
            data = src.read(1)
        with rasterio.open(path, 'w', driver='GTiff', width=WIDTH, height=HEIGHT, count=1, dtype='float32',
                           crs=crs, transform=transform) as dst:
            dst.write(data, 1)
    with pytest.raises(ValueError, match='unrotated north-up EPSG:4326'):
        pt.pollination_zone_sector_values(fixture.p)
    assert not os.path.exists(fixture.p.pollination_zone_sector_values_path)


def test_a_changed_endw_format_recomputes_rather_than_reusing(fixture):
    pt.pollination_zone_sector_values(fixture.p)
    assert set(_table(fixture.p).ENDW) == {'AEZ1', 'AEZ2'}
    fixture.p.pollination_shock_endw_format = 'ZONE%d'
    pt.pollination_zone_sector_values(fixture.p)
    assert set(_table(fixture.p).ENDW) == {'ZONE1', 'ZONE2'}     # recomputed, not the AEZ table reused


def test_a_changed_region_column_recomputes_rather_than_reusing(fixture, monkeypatch):
    pt.pollination_zone_sector_values(fixture.p)
    calls = []
    real = pt.world_prices_by_item
    monkeypatch.setattr(pt, 'world_prices_by_item', lambda df: calls.append(1) or real(df))
    labels = pd.read_csv(fixture.p.pollination_zone_labels_path)
    labels.assign(region=['aaa', 'bbb']).to_csv(fixture.p.pollination_zone_labels_path, index=False)
    gdf = gpd.read_file(fixture.p.region_boundary_path)
    gdf.assign(region=['aaa', 'bbb']).to_file(fixture.p.region_boundary_path)
    pt.pollination_zone_sector_values(fixture.p)
    assert calls == [1]                                    # the input bytes moved: recomputed
    calls.clear()
    fixture.p.pollination_shock_reg_col = 'region'
    pt.pollination_zone_sector_values(fixture.p)
    assert calls == [1]                                    # only the setting moved: recomputed
