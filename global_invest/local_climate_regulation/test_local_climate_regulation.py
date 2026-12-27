"""Unit tests for local_climate_regulation.

Two groups. The imported-final group checks the author's delivered tables in base data (the
city-level kwh x price identity, the December 2025 city sum, the July final's parse and total).
The written-method group checks the raster method on synthetic arrays and on tiny rasters placed
so that each named mistake changes the answer: the wrong CDD branch, the reversed temperature
difference, the wrong energy or price unit, the wrong population alignment, and a missing country
read as zero. Nothing here is a result for the account.
"""
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from global_invest import utilities
from global_invest.local_climate_regulation import local_climate_regulation_functions as lc
from global_invest.local_climate_regulation import local_climate_regulation_tasks as lt


def _base_data_project():
    """A bare ProjectFlow, only for its base_data_dir.

    The anchors are inputs, so a test finds them the way a run does rather than by walking
    directories of its own.
    """
    import tempfile
    import hazelbean as hb
    return hb.ProjectFlow(project_dir=os.path.join(tempfile.mkdtemp(), 'anchors'))


REFERENCE_DIR = utilities.service_data_dir(_base_data_project(), 'local_climate_regulation')


def roxon_reference_c(temperature_c):
    """Roxon et al. (2020) written out separately in scalar Fahrenheit arithmetic, for comparison."""
    f = temperature_c * 1.8 + 32.0
    if f < 60.0:
        return 0.0
    below = 1.07e-18 * math.pow(f, 10.96)
    above = 29.58 * f - 1905.0
    t = min(max((f - 69.0) / 2.0, 0.0), 1.0)
    w = t * t * (3.0 - 2.0 * t)
    return max((1.0 - w) * below + w * above, 0.0) * 5.0 / 9.0


# ---------------------------------------------------------------- imported final (unchanged)

def test_city_savings_identity_and_the_lineage_sum():
    merged = pd.read_csv(os.path.join(REFERENCE_DIR, 'ITA_all_urban_valuations.csv'))
    ita_sum = lc.city_savings_identity(merged)          # raises if kwh x price breaks
    dec = pd.read_csv(os.path.join(REFERENCE_DIR, 'local_climate_regulation_gep_12_19_25.csv'))
    dec.columns = [c.strip() for c in dec.columns]
    dec_ita = lc.parse_dollar_column(dec.loc[dec['iso3_r250_label'] == 'ITA',
                                             'local_climate_regulation']).iloc[0]
    assert np.isclose(ita_sum, dec_ita, rtol=1e-6)      # the Dec 2025 version IS the city sum


def test_current_final_parses_to_the_known_totals():
    final = pd.read_csv(os.path.join(REFERENCE_DIR, 'local_climate_regulation_gep.csv'))
    final.columns = [c.strip() for c in final.columns]
    values = lc.parse_dollar_column(final['local_climate_regulation'])
    assert values.notna().sum() == 174
    assert values.sum() == 14_188_882_295          # the author's delivered final, the account value


def test_es_config_and_parameters_rows_hydrate_local_climate_regulation(tmp_path):
    p = SimpleNamespace()
    p.input_dir = str(tmp_path / 'input')
    p.get_path = lambda *a, **k: '/resolved/' + '/'.join(a)
    utilities.hydrate_es_config(p, 'local_climate_regulation', log=lambda *a: None)
    assert p.gep_base_year == 2019
    utilities.hydrate_es_parameters(p, 'local_climate_regulation', log=lambda *a: None)
    assert p.local_climate_regulation_final_path.endswith('local_climate_regulation_gep.csv')
    # The shipped basis stays the imported final until a validated written-method table exists.
    # The approved written-method choices are rows: the observed energy series with its reported
    # zeros, the zero-excluded fit as a diagnostic only, the price column and its cents unit.
    assert p.local_climate_regulation_account_basis == 'imported_final'
    assert getattr(p, 'local_climate_regulation_mc_kwh_per_person_cdd', None) is None
    assert p.local_climate_regulation_mc_energy_column == 'cooling_percap_2019'
    assert p.local_climate_regulation_mc_zero_diagnostic is True
    assert p.local_climate_regulation_electricity_price_column == 'Price'
    assert p.local_climate_regulation_electricity_price_unit == 'usd_cents_per_kwh'
    assert p.local_climate_regulation_population_file_template.format(iso3_lower='ita') == \
        'ita_pop_2019_CN_100m_R2025A_v1.tif'
    assert getattr(p, 'local_climate_regulation_electricity_price_fallback', None) is None
    assert p.local_climate_regulation_mc_intercept is True
    assert p.local_climate_regulation_electricity_price_year == 2019


def test_city_savings_sum_to_one_row_per_country():
    city = pd.DataFrame({
        'iso3_r250_id': [250, 250, 276],
        'kwh_diff': [100.0, 50.0, 10.0],
        'price_usd_per_kwh': [0.2, 0.2, 0.3],
        'total_savings_usd': [20.0, 10.0, 3.0],
    })
    out = lc.city_savings_by_country(city).set_index('iso3_r250_id')
    assert out.loc[250, 'local_climate_regulation_gep'] == 30.0
    assert out.loc[276, 'local_climate_regulation_gep'] == 3.0


def test_a_city_file_that_has_drifted_fails_rather_than_summing():
    """The savings column must stay the product of the two beside it, or the file has changed
    under us and its total means something else."""
    city = pd.DataFrame({
        'iso3_r250_id': [250],
        'kwh_diff': [100.0], 'price_usd_per_kwh': [0.2], 'total_savings_usd': [999.0],
    })
    with pytest.raises(ValueError, match='kwh'):
        lc.city_savings_by_country(city)


def test_cas_names_resolve_uniquely_and_the_typo_alias_holds():
    countries = pd.DataFrame({
        'iso3_r250_id': [384, 688, 250],
        'iso3_r250_name': ["Côte d'lvoire", 'Kosovo', 'France'],
    })
    cas = pd.DataFrame({'COUNTRY': ["Côte d'Ivoire", 'France'],
                        'total_usd': [10.0, 20.0], 'total_kwh': [1.0, 2.0]})
    out = lc.cas_cooling_by_country(cas, countries)
    assert out.set_index('iso3_r250_id')['local_climate_regulation_gep'].to_dict() == \
        {384: 10.0, 250: 20.0}
    with pytest.raises(ValueError):
        lc.cas_cooling_by_country(pd.DataFrame({'COUNTRY': ['Atlantis'],
                                                'total_usd': [1.0], 'total_kwh': [1.0]}),
                                  countries)


def test_the_adopted_cas_workbook_totals_what_the_entry_says():
    path = os.path.expanduser('~/Files/base_data/global_invest/cas_submission_2026_09/'
                              'coolling_effect/02_Country_Results/country_cooling_service_review.xlsx')
    if not os.path.exists(path):
        pytest.skip('the CAS cooling workbook is not on this machine')
    cas = pd.read_excel(path, sheet_name='2019 Results')
    assert len(cas) == 168
    assert cas['total_usd'].sum() == pytest.approx(557_728_392_574.80, abs=1.0)


# ---------------------------------------------------------------- written method: equation

def test_roxon_branches_match_the_written_celsius_equations():
    # Below the 60 F floor: zero.
    assert lc.roxon_monthly_cdd_c(15.5) == 0.0
    # Power-law branch (64.4 F), against the written 5.94e-19 x (1.8T + 32)^10.96, whose
    # coefficient is 1.07e-18 x 5/9 rounded to three figures.
    assert lc.roxon_monthly_cdd_c(18.0) == pytest.approx(5.94e-19 * (1.8 * 18 + 32) ** 10.96, rel=1e-3)
    # Linear branch (77 F), against the written 29.58 T - 532.47.
    assert lc.roxon_monthly_cdd_c(25.0) == pytest.approx(29.58 * 25 - 532.47, abs=0.01)
    # A wrong branch is far off: the linear formula at 18 C or the power law at 25 C.
    assert abs(lc.roxon_monthly_cdd_c(18.0) - (29.58 * 18 - 532.47)) > 5
    assert abs(lc.roxon_monthly_cdd_c(25.0) - 5.94e-19 * (1.8 * 25 + 32) ** 10.96) > 5
    # At the 70 F break the smoothstep weight is one half.
    break_c = (70.0 - 32.0) / 1.8
    half = 0.5 * (1.07e-18 * 70 ** 10.96 + 29.58 * 70 - 1905) * 5 / 9
    assert lc.roxon_monthly_cdd_c(break_c) == pytest.approx(half, rel=1e-12)
    # A missing temperature is missing, not cold.
    assert np.isnan(lc.roxon_monthly_cdd_c(np.nan))


def test_roxon_equals_the_scalar_reference_and_never_decreases():
    grid = np.linspace(-40.0, 45.0, 8501)
    vectorized = lc.roxon_monthly_cdd_c(grid)
    reference = np.array([roxon_reference_c(t) for t in grid])
    assert np.allclose(vectorized, reference, rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(vectorized) >= -1e-12)


# ---------------------------------------------------------------- written method: one area-month

def test_cooling_is_hottest_pixel_minus_each_pixel_weighted_by_people():
    temperature = np.array([30.0, 28.0, 25.0])
    population = np.array([10.0, 20.0, 30.0])
    out = lc.urban_area_month_cooling(temperature, population, np.ones(3, bool))
    # All three on the linear branch, so each difference is 29.58 x the temperature gap.
    assert out['t_max_c'] == 30.0
    assert out['cdd_person_reduction'] == pytest.approx(29.58 * (20 * 2 + 30 * 5), rel=1e-12)
    assert out['cdd_person_reduction'] > 0          # a reversed difference would be negative
    assert out['population'] == 60.0


def test_a_pixel_without_temperature_is_uncovered_not_valued_at_the_hottest_pixel():
    temperature = np.array([30.0, np.nan, 25.0])
    population = np.array([10.0, 1000.0, 30.0])
    out = lc.urban_area_month_cooling(temperature, population, np.ones(3, bool))
    assert out['cdd_person_reduction'] == pytest.approx(29.58 * 30 * 5, rel=1e-12)
    assert out['population'] == 1040.0
    assert out['population_with_temperature'] == 40.0


def test_an_area_with_no_temperature_has_no_value():
    out = lc.urban_area_month_cooling(np.array([np.nan]), np.array([5.0]), np.array([True]))
    assert np.isnan(out['cdd_person_reduction']) and out['population'] == 5.0


def test_kelvin_temperatures_are_refused():
    with pytest.raises(ValueError, match='Celsius'):
        lc.validate_temperature_c(np.array([290.0, 300.0]), 'synthetic')


# ---------------------------------------------------------------- written method: gradient

def test_gradient_slope_with_and_without_intercept():
    table = pd.DataFrame({'cdd': [0.0, 100.0, 200.0, 300.0, np.nan],
                          'kwh': [5.0, 205.0, 405.0, 605.0, 7.0]})
    fit = lc.fit_cooling_gradient(table, 'kwh', 'cdd', True)
    assert fit['m_c'] == pytest.approx(2.0) and fit['intercept_kwh'] == pytest.approx(5.0)
    assert fit['n'] == 4 and fit['dropped'] == 1 and fit['r_squared'] == pytest.approx(1.0)
    through_origin = lc.fit_cooling_gradient(table, 'kwh', 'cdd', False)
    assert through_origin['m_c'] != pytest.approx(2.0)
    with pytest.raises(ValueError, match='true or false'):
        lc.fit_cooling_gradient(table, 'kwh', 'cdd', 'yes')


def test_gradient_keeps_reported_zeros_as_data():
    table = pd.DataFrame({'cdd': [100.0, 200.0, 300.0, 400.0], 'kwh': [0.0, 200.0, 0.0, 400.0]})
    fit = lc.fit_cooling_gradient(table, 'kwh', 'cdd', True)
    assert fit['zeros'] == 2 and fit['n'] == 4


def test_annual_cdd_needs_all_twelve_months():
    rows = [{'iso3_r250_label': 'AAA', 'month': m, 'temperature_c': 25.0} for m in range(1, 13)]
    rows += [{'iso3_r250_label': 'BBB', 'month': m, 'temperature_c': 25.0} for m in range(1, 12)]
    out = lc.annual_cdd_by_country(pd.DataFrame(rows)).set_index('iso3_r250_label')
    assert out.loc['AAA', 'annual_cdd'] == pytest.approx(12 * (29.58 * 25 - 532.47), abs=0.2)
    assert np.isnan(out.loc['BBB', 'annual_cdd'])


# ---------------------------------------------------------------- written method: country table

def _urban_month(label_by_area, reduction_by_area, population=100.0):
    rows = []
    for area, label in label_by_area.items():
        for month in range(1, 13):
            rows.append({'urban_area_id': area, 'iso3_r250_label': label, 'month': month,
                         'cdd_person_reduction': reduction_by_area[area],
                         'population': population, 'population_with_temperature': population})
    return pd.DataFrame(rows)


def test_country_value_is_mc_times_cdd_people_times_price_and_statuses_stay_apart():
    urban = _urban_month({'a1': 'AAA', 'a2': 'AAA', 'b1': 'BBB', 'c1': 'CCC', 'd1': 'DDD'},
                         {'a1': 10.0, 'a2': 5.0, 'b1': 0.0, 'c1': 7.0, 'd1': np.nan})
    prices = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB', 'DDD', 'EEE'],
                           'price_usd_per_kwh': [0.2, 0.1, 0.1, 0.1]})
    countries = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE']})
    out = lc.written_method_gep_by_country(urban, 1.5, prices, countries).set_index('iso3_r250_label')
    assert out.loc['AAA', 'cooling_kwh'] == pytest.approx(1.5 * 12 * 15.0)
    assert out.loc['AAA', 'local_climate_regulation_gep'] == pytest.approx(1.5 * 12 * 15.0 * 0.2)
    assert out.loc['AAA', 'urban_population'] == pytest.approx(200.0)
    assert out.loc['BBB', 'local_climate_regulation_gep'] == 0.0
    assert out.loc['BBB', 'local_climate_regulation_status'] == lc.STATUS_COMPUTED_ZERO
    assert np.isnan(out.loc['CCC', 'local_climate_regulation_gep'])
    assert out.loc['CCC', 'local_climate_regulation_status'] == lc.STATUS_MISSING_PRICE
    assert out.loc['DDD', 'local_climate_regulation_status'] == lc.STATUS_NO_VALUED_PIXEL
    assert np.isnan(out.loc['EEE', 'local_climate_regulation_gep'])
    assert out.loc['EEE', 'local_climate_regulation_status'] == lc.STATUS_NO_URBAN_AREA


def test_unit_mistakes_are_refused():
    urban = _urban_month({'a1': 'AAA'}, {'a1': 1.0})
    countries = pd.DataFrame({'iso3_r250_label': ['AAA']})
    # A high price is a price: 1.238 USD per kWh is a real 2019 value (VEN, 123.8 cents).
    high = pd.DataFrame({'iso3_r250_label': ['AAA'], 'price_usd_per_kwh': [1.238]})
    assert lc.written_method_gep_by_country(urban, 1.0, high, countries)['local_climate_regulation_gep'].iloc[0] == \
        pytest.approx(12 * 1.0 * 1.238)
    for bad_price in (0.0, -0.1, np.inf):
        with pytest.raises(ValueError, match='finite positive'):
            lc.written_method_gep_by_country(
                urban, 1.0, pd.DataFrame({'iso3_r250_label': ['AAA'], 'price_usd_per_kwh': [bad_price]}), countries)
    dollars = pd.DataFrame({'iso3_r250_label': ['AAA'], 'price_usd_per_kwh': [0.12]})
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match='m_c'):
            lc.written_method_gep_by_country(urban, bad, dollars, countries)


def test_incomplete_months_and_unknown_countries_are_refused():
    countries = pd.DataFrame({'iso3_r250_label': ['AAA']})
    prices = pd.DataFrame({'iso3_r250_label': ['AAA'], 'price_usd_per_kwh': [0.1]})
    urban = _urban_month({'a1': 'AAA'}, {'a1': 1.0})
    with pytest.raises(ValueError, match='one row per month'):
        lc.written_method_gep_by_country(urban.iloc[:11], 1.0, prices, countries)
    with pytest.raises(ValueError, match='outside the account'):
        lc.written_method_gep_by_country(_urban_month({'z': 'ZZZ'}, {'z': 1.0}), 1.0, prices, countries)


def test_price_workbook_reads_cents_and_applies_a_fallback_only_when_given(tmp_path):
    path = str(tmp_path / 'prices.xlsx')
    pd.DataFrame({'Economy ISO3': ['AAA', 'BBB', 'BBB'], 'Year': [2019.0, 2014.0, 2019.0],
                  'Price': [12.0, 10.0, np.nan]}).to_excel(path, sheet_name='WB_price_data', index=False)
    plain = lt.read_electricity_prices(path, 'WB_price_data', 2019, None, 'Price', 'usd_cents_per_kwh')
    plain = plain.set_index('iso3_r250_label')
    assert plain.loc['AAA', 'price_usd_per_kwh'] == pytest.approx(0.12)
    assert 'BBB' not in plain.index
    filled = lt.read_electricity_prices(path, 'WB_price_data', 2019, {'year': 2014, 'factor': 1.078386481},
                                        'Price', 'usd_cents_per_kwh').set_index('iso3_r250_label')
    assert filled.loc['BBB', 'price_usd_per_kwh'] == pytest.approx(0.10 * 1.078386481)
    assert filled.loc['BBB', 'price_source'].startswith('2014')
    # No unit stated in this workbook: the configured unit is used and the basis says so.
    assert (filled['price_unit_basis'] == 'configured only; the workbook declares no unit').all()


def test_cents_read_as_dollars_or_a_wrong_column_are_refused(tmp_path):
    # Laid out as the held World Bank workbook: the unit is a note in an unnamed column.
    path = str(tmp_path / 'prices.xlsx')
    pd.DataFrame({'Economy ISO3': ['AAA', 'VEN'], 'Year': [2019.0, 2019.0], 'Price': [12.0, 123.8],
                  'Unnamed: 4': [None, None], 'Unnamed: 5': ['Nominal USD cents per kWh', None]}).to_excel(
        path, sheet_name='WB_price_data', index=False)
    prices = lt.read_electricity_prices(path, 'WB_price_data', 2019, None, 'Price', 'usd_cents_per_kwh')
    prices = prices.set_index('iso3_r250_label')
    assert prices.loc['VEN', 'price_usd_per_kwh'] == pytest.approx(1.238)      # accepted, divided once
    assert prices.loc['AAA', 'price_usd_per_kwh'] == pytest.approx(0.12)
    assert (prices['price_unit_basis'] == 'declared in the workbook').all()
    with pytest.raises(ValueError, match='contradicts'):
        lt.read_electricity_prices(path, 'WB_price_data', 2019, None, 'Price', 'usd_per_kwh')
    with pytest.raises(ValueError, match='no column'):
        lt.read_electricity_prices(path, 'WB_price_data', 2019, None, 'Price (Nominal USD cents per kWh)',
                                   'usd_cents_per_kwh')
    with pytest.raises(ValueError, match='price unit'):
        lt.read_electricity_prices(path, 'WB_price_data', 2019, None, 'Price', 'cents')


def test_duplicate_or_impossible_months_are_refused():
    rows = [{'iso3_r250_label': 'AAA', 'month': m, 'temperature_c': 25.0} for m in range(1, 13)]
    with pytest.raises(ValueError, match='repeat a country and month'):
        lc.annual_cdd_by_country(pd.DataFrame(rows + [rows[6]]))
    with pytest.raises(ValueError, match='outside 1 to 12'):
        lc.annual_cdd_by_country(pd.DataFrame(rows + [{'iso3_r250_label': 'BBB', 'month': 13, 'temperature_c': 25.0}]))


def test_rank_deficient_or_infinite_fits_are_refused():
    flat = pd.DataFrame({'cdd': [100.0, 100.0, 100.0, 100.0], 'kwh': [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match='rank 1 of 2'):
        lc.fit_cooling_gradient(flat, 'kwh', 'cdd', True)
    infinite = pd.DataFrame({'cdd': [100.0, 200.0, np.inf, 400.0], 'kwh': [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match='infinite'):
        lc.fit_cooling_gradient(infinite, 'kwh', 'cdd', True)


def test_the_zero_diagnostic_sits_beside_the_main_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    months = [{'iso3_r250_label': c, 'month': m, 'temperature_c': t}
              for c, t in (('AAA', 22.0), ('BBB', 24.0), ('CCC', 26.0), ('DDD', 28.0), ('EEE', 30.0))
              for m in range(1, 13)]
    temperature_path = str(tmp_path / 'country_month.csv')
    pd.DataFrame(months).to_csv(temperature_path, index=False)
    energy_path = str(tmp_path / 'energy.csv')
    pd.DataFrame({'iso3': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'ZZZ'],
                  'cooling_percap_2019': [10.0, 0.0, 30.0, 40.0, 50.0, 9.0]}).to_csv(energy_path, index=False)
    p = SimpleNamespace(run_this=1, cur_dir=str(tmp_path), local_climate_regulation_account_basis='written_method',
                        local_climate_regulation_mc_energy_path=energy_path,
                        local_climate_regulation_mc_energy_column='cooling_percap_2019',
                        local_climate_regulation_mc_intercept=True, local_climate_regulation_mc_zero_diagnostic=True,
                        lcr_country_month_temperature_path=temperature_path)
    lt.cooling_gradient(p)
    record = json.loads(open(p.lcr_cooling_gradient_path, encoding='utf-8').read())
    assert record['n'] == 5 and record['zeros'] == 1 and 'BBB' in record['countries']
    assert record['diagnostic_without_reported_zeros']['n'] == 4
    assert 'BBB' not in record['diagnostic_without_reported_zeros']['countries']
    assert record['m_c'] != pytest.approx(record['diagnostic_without_reported_zeros']['m_c'])
    assert record['energy_countries_without_temperature'] == ['ZZZ']


# ---------------------------------------------------------------- written method: tiny rasters

TEMPERATURE_GT = (10.0, 0.1, 0.0, 50.0, 0.0, -0.1)
# The population grid is offset so that each population pixel CENTRE lies in the next temperature
# column, while its corner lies in the same one: a corner-based lookup picks the wrong pixel.
POPULATION_GT = (10.07, 0.1, 0.0, 49.97, 0.0, -0.1)


def _temperature(row, col, month):
    return 19.0 + 1.1 * row + 0.7 * col + 0.3 * month


def _write_raster(path, array, geotransform, nodata):
    from osgeo import gdal, osr
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    raster = gdal.GetDriverByName('GTiff').Create(path, array.shape[1], array.shape[0], 1, gdal.GDT_Float32)
    raster.SetGeoTransform(geotransform)
    raster.SetProjection(srs.ExportToWkt())
    raster.GetRasterBand(1).WriteArray(array)
    if nodata is not None:
        raster.GetRasterBand(1).SetNoDataValue(nodata)
    raster.FlushCache()
    raster = None


def _write_urban_areas(path, boxes):
    from osgeo import ogr, osr
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    source = ogr.GetDriverByName('GPKG').CreateDataSource(path)
    layer = source.CreateLayer('urban', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('SMOD_ID', ogr.OFTString))
    layer.CreateField(ogr.FieldDefn('ISO', ogr.OFTString))
    for area_id, iso, (x0, x1, y0, y1) in boxes:
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField('SMOD_ID', area_id)
        feature.SetField('ISO', iso)
        feature.SetGeometry(ogr.CreateGeometryFromWkt(
            'POLYGON ((%r %r, %r %r, %r %r, %r %r, %r %r))' % (x0, y0, x1, y0, x1, y1, x0, y1, x0, y0)))
        layer.CreateFeature(feature)
    source = None


def _tiny_inputs(tmp_path, kelvin=False):
    temperature_paths = []
    for month in range(1, 13):
        array = np.array([[_temperature(r, c, month) for c in range(6)] for r in range(6)])
        array[2, 3] = -273.15          # the author's missing-cell marker
        if kelvin:
            array = array + 273.15
        path = str(tmp_path / ('tmean_2019_%02d.tif' % month))
        _write_raster(path, array, TEMPERATURE_GT, None)
        temperature_paths.append(path)
    population = np.array([[1.0 + 5 * r + c for c in range(5)] for r in range(5)])
    population[0, 0] = -1.0
    population_path = str(tmp_path / 'population.tif')
    _write_raster(population_path, population, POPULATION_GT, -1.0)
    urban_path = str(tmp_path / 'urban.gpkg')
    _write_urban_areas(urban_path, [
        ('A', 'aaa', (10.07, 10.37, 49.67, 49.97)),   # population rows 0-2, cols 0-2
        ('B', 'BBB', (10.37, 10.57, 49.57, 49.77)),   # population rows 2-3, cols 3-4
        ('C', 'CCC', (20.0, 21.0, 10.0, 11.0)),       # off both grids
    ])
    return urban_path, population_path, temperature_paths, population


def _expected_area_month(population, rows, cols, month):
    """The same quantity by plain loops: temperature at (r, c + 1), missing cell (2, 3)."""
    temps, people = [], []
    for r in rows:
        for c in cols:
            t = None if (r, c + 1) == (2, 3) else _temperature(r, c + 1, month)
            temps.append(t)
            people.append(population[r, c] if population[r, c] >= 0 else None)
    t_max = max(t for t in temps if t is not None)
    total = 0.0
    for t, n in zip(temps, people):
        if t is not None and n is not None:
            total += n * (roxon_reference_c(t_max) - roxon_reference_c(t))
    return t_max, total


def test_tiny_rasters_give_the_loop_answer_and_keep_every_person(tmp_path):
    urban_path, population_path, temperature_paths, population = _tiny_inputs(tmp_path)
    out = lt.calculate_cooling_by_urban_area(urban_path, 'urban', 'SMOD_ID', 'ISO', population_path,
                                             temperature_paths, str(tmp_path / 'out.csv'))
    assert len(out) == 36
    by = out.set_index(['urban_area_id', 'month'])
    for month in (1, 7, 12):
        t_max, total = _expected_area_month(population, range(3), range(3), month)
        assert by.loc[('A', month), 't_max_c'] == pytest.approx(t_max, abs=1e-5)
        assert by.loc[('A', month), 'cdd_person_reduction'] == pytest.approx(total, rel=1e-5)
        t_max, total = _expected_area_month(population, range(2, 4), range(3, 5), month)
        assert by.loc[('B', month), 'cdd_person_reduction'] == pytest.approx(total, rel=1e-5)
    # Every person inside is counted; the one pixel on the missing temperature cell is uncovered.
    people_a = sum(population[r, c] for r in range(3) for c in range(3) if population[r, c] >= 0)
    assert by.loc[('A', 1), 'population'] == people_a
    assert by.loc[('A', 1), 'population_with_temperature'] == people_a - population[2, 2]
    assert by.loc[('A', 1), 'pixels'] == 9
    assert by.loc[('C', 1), 'pixels'] == 0 and np.isnan(by.loc[('C', 1), 'cdd_person_reduction'])
    assert set(out['iso3_r250_label']) == {'AAA', 'BBB', 'CCC'}


def test_tiny_rasters_in_kelvin_are_refused(tmp_path):
    urban_path, population_path, temperature_paths, _ = _tiny_inputs(tmp_path, kelvin=True)
    with pytest.raises(ValueError, match='Celsius'):
        lt.calculate_cooling_by_urban_area(urban_path, 'urban', 'SMOD_ID', 'ISO', population_path,
                                           temperature_paths, str(tmp_path / 'out.csv'))


def _task_project(tmp_path, urban_path, population_path, temperature_dir):
    return SimpleNamespace(
        run_this=1, cur_dir=str(tmp_path / 'task'), get_path=lambda path, **k: path,
        local_climate_regulation_account_basis='written_method',
        local_climate_regulation_urban_areas_path=urban_path,
        local_climate_regulation_urban_areas_layer='urban',
        local_climate_regulation_urban_id_field='SMOD_ID',
        local_climate_regulation_urban_country_field='ISO',
        local_climate_regulation_population_path=population_path,
        local_climate_regulation_temperature_dir=temperature_dir,
        local_climate_regulation_temperature_file_template='tmean_2019_{month:02d}.tif')


def test_overlapping_urban_polygons_keep_method_support_and_report_repeated_population(tmp_path):
    urban_path, population_path, temperature_paths, population = _tiny_inputs(tmp_path)
    overlap_path = str(tmp_path / 'overlap.gpkg')
    _write_urban_areas(overlap_path, [
        ('A', 'AAA', (10.07, 10.37, 49.67, 49.97)),   # population rows 0-2, cols 0-2
        ('D', 'AAA', (10.27, 10.47, 49.67, 49.87)),   # rows 1-2, cols 2-3: shares col 2 with A
    ])
    overlapping = lt.calculate_cooling_by_urban_area(
        overlap_path, 'urban', 'SMOD_ID', 'ISO', population_path,
        temperature_paths, str(tmp_path / 'out.csv'))
    jan = overlapping[overlapping['month'] == 1].set_index('urban_area_id')
    assert jan.loc['D', 'overlap_pixels_with_prior_areas'] == 2
    shared_values = population[[1, 2], 2]
    positive = np.isfinite(shared_values) & (shared_values > 0)
    assert jan.loc['D', 'overlap_positive_population_pixels'] == int(positive.sum())
    assert jan.loc['D', 'overlap_population_assignments'] == pytest.approx(shared_values[positive].sum())
    for area, rr, cc in [('A', (0, 1, 2), (0, 1, 2)), ('D', (1, 2), (2, 3))]:
        t_max, reduction = _expected_area_month(population, rr, cc, 1)
        assert jan.loc[area, 't_max_c'] == pytest.approx(t_max, abs=1e-5)
        assert jan.loc[area, 'cdd_person_reduction'] == pytest.approx(reduction, rel=1e-5)
    # Control: the same two areas sharing only an edge are valued, each with its whole support.
    touching_path = str(tmp_path / 'touching.gpkg')
    _write_urban_areas(touching_path, [
        ('A', 'AAA', (10.07, 10.37, 49.67, 49.97)),   # cols 0-2
        ('D', 'AAA', (10.37, 10.57, 49.67, 49.87)),   # cols 3-4, rows 1-2
    ])
    out = lt.calculate_cooling_by_urban_area(touching_path, 'urban', 'SMOD_ID', 'ISO', population_path,
                                             temperature_paths, str(tmp_path / 'out2.csv'))
    january = out[out['month'] == 1].set_index('urban_area_id')
    assert january.loc['A', 'pixels'] == 9 and january.loc['D', 'pixels'] == 4
    union = {(r, c) for r in range(3) for c in range(3)} | {(r, c) for r in (1, 2) for c in (3, 4)}
    people = sum(population[r, c] for r, c in union if population[r, c] >= 0)
    assert january['population'].sum() == pytest.approx(people)
    t_max, total = _expected_area_month(population, (1, 2), (3, 4), 1)
    assert january.loc['D', 't_max_c'] == pytest.approx(t_max, abs=1e-5)
    assert january.loc['D', 'cdd_person_reduction'] == pytest.approx(total, rel=1e-5)


def test_per_country_population_rasters_and_the_country_filter(tmp_path):
    urban_path, population_path, temperature_paths, population = _tiny_inputs(tmp_path)
    out = lt.calculate_cooling_by_urban_area(urban_path, 'urban', 'SMOD_ID', 'ISO', {'AAA': population_path},
                                             temperature_paths, str(tmp_path / 'out.csv'), countries=['AAA'])
    assert set(out['urban_area_id']) == {'A'} and len(out) == 12
    with pytest.raises(FileNotFoundError, match='BBB'):
        lt.calculate_cooling_by_urban_area(urban_path, 'urban', 'SMOD_ID', 'ISO', {'AAA': population_path},
                                           temperature_paths, str(tmp_path / 'out2.csv'), countries=['AAA', 'BBB'])


def test_a_table_made_by_other_code_is_not_reused(tmp_path, monkeypatch):
    urban_path, population_path, temperature_paths, _ = _tiny_inputs(tmp_path)
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    p = _task_project(tmp_path, urban_path, population_path, str(tmp_path))
    os.makedirs(p.cur_dir)
    lt.cooling_by_urban_area(p)
    monkeypatch.setattr(lt, 'code_fingerprint', lambda: {'functions': 'edited'})
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in code'):
        lt.cooling_by_urban_area(p)


def test_the_country_task_reuses_only_what_its_signature_matches(tmp_path, monkeypatch):
    from osgeo import ogr, osr
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    countries_path = str(tmp_path / 'countries.gpkg')
    source = ogr.GetDriverByName('GPKG').CreateDataSource(countries_path)
    layer = source.CreateLayer('countries', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('iso3_r250_label', ogr.OFTString))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField('iso3_r250_label', 'AAA')
    feature.SetGeometry(ogr.CreateGeometryFromWkt('POLYGON ((10.0 50.0, 10.3 50.0, 10.3 49.9, 10.0 49.9, 10.0 50.0))'))
    layer.CreateFeature(feature)
    source = None
    p = SimpleNamespace(run_this=1, cur_dir=str(tmp_path / 'task'), get_path=lambda path, **k: path,
                        local_climate_regulation_account_basis='written_method',
                        local_climate_regulation_temperature_dir=str(tmp_path),
                        local_climate_regulation_temperature_file_template='tmean_2019_{month:02d}.tif',
                        gdf_countries_vector_path=countries_path)
    os.makedirs(p.cur_dir)
    lt.country_month_temperature(p)
    first = open(p.lcr_country_month_temperature_path, encoding='utf-8').read()
    signature_path = os.path.join(p.cur_dir, 'country_month_temperature_signature.json')
    recorded = json.loads(open(signature_path, encoding='utf-8').read())
    assert 'code' not in recorded and recorded['settings']['code'] == lt.code_fingerprint()
    # Same code and inputs: the table is reused, not recomputed.
    compute = lt.calculate_country_month_temperature
    monkeypatch.setattr(lt, 'calculate_country_month_temperature', lambda *a: pytest.fail('recomputed'))
    lt.country_month_temperature(p)
    assert open(p.lcr_country_month_temperature_path, encoding='utf-8').read() == first
    # Other code: refused, naming the code.
    monkeypatch.setattr(lt, 'code_fingerprint', lambda: {'functions': 'edited'})
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in code'):
        lt.country_month_temperature(p)
    # A changed input is refused too, with the code back as it was.
    monkeypatch.undo()
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    assert lt.calculate_country_month_temperature is compute
    os.utime(temperature_paths[6], (1, 1))
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in temperature_07'):
        lt.country_month_temperature(p)


def test_the_raster_task_reuses_only_what_its_signature_matches(tmp_path, monkeypatch):
    urban_path, population_path, temperature_paths, _ = _tiny_inputs(tmp_path)
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    p = _task_project(tmp_path, urban_path, population_path, str(tmp_path))
    os.makedirs(p.cur_dir)
    lt.cooling_by_urban_area(p)
    first = open(p.lcr_cooling_by_urban_area_month_path, encoding='utf-8').read()
    lt.cooling_by_urban_area(p)                              # same inputs: reused
    assert open(p.lcr_cooling_by_urban_area_month_path, encoding='utf-8').read() == first
    os.utime(temperature_paths[6], (1, 1))                   # July's raster is now another file
    with pytest.raises(ValueError, match='cannot be reused'):
        lt.cooling_by_urban_area(p)


def test_the_imported_basis_does_no_raster_work(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    p = SimpleNamespace(run_this=1, cur_dir=str(tmp_path), local_climate_regulation_account_basis='imported_final')
    lt.cooling_by_urban_area(p)
    lt.country_month_temperature(p)
    lt.cooling_gradient(p)
    assert os.listdir(str(tmp_path)) == []
    p.local_climate_regulation_account_basis = 'something_else'
    with pytest.raises(ValueError, match='account_basis'):
        lt.cooling_by_urban_area(p)


def test_the_gradient_task_refuses_to_choose_a_basis(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    p = SimpleNamespace(run_this=1, cur_dir=str(tmp_path), local_climate_regulation_account_basis='written_method',
                        local_climate_regulation_mc_intercept=True)
    with pytest.raises(ValueError, match='local_climate_regulation_mc_energy_column'):
        lt.cooling_gradient(p)
    p.local_climate_regulation_mc_kwh_per_person_cdd = 1.25
    lt.cooling_gradient(p)
    record = json.loads(open(p.lcr_cooling_gradient_path, encoding='utf-8').read())
    assert record['m_c'] == 1.25 and record['source'].startswith('es_parameters')


def test_the_gradient_reuses_only_what_its_signature_matches(tmp_path, monkeypatch):
    """H6: cooling_gradient.json is reused only when its coefficient settings and inputs are unchanged."""
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    months = [{'iso3_r250_label': c, 'month': m, 'temperature_c': t}
              for c, t in (('AAA', 22.0), ('BBB', 24.0), ('CCC', 26.0), ('DDD', 28.0)) for m in range(1, 13)]
    temperature_path = os.path.join(str(tmp_path), 'country_month.csv')
    pd.DataFrame(months).to_csv(temperature_path, index=False)
    energy_path = os.path.join(str(tmp_path), 'energy.csv')
    pd.DataFrame({'iso3': ['AAA', 'BBB', 'CCC', 'DDD'],
                  'cooling_percap_2019': [10.0, 20.0, 35.0, 40.0]}).to_csv(energy_path, index=False)

    def project(cur_dir, **kw):
        os.makedirs(cur_dir, exist_ok=True)
        return SimpleNamespace(run_this=1, cur_dir=cur_dir, local_climate_regulation_account_basis='written_method',
                               local_climate_regulation_mc_energy_path=energy_path,
                               local_climate_regulation_mc_energy_column='cooling_percap_2019',
                               local_climate_regulation_mc_intercept=True,
                               lcr_country_month_temperature_path=temperature_path, **kw)

    p = project(os.path.join(str(tmp_path), 'fit'))
    lt.cooling_gradient(p)
    first = open(p.lcr_cooling_gradient_path, encoding='utf-8').read()
    assert os.path.exists(os.path.join(p.cur_dir, 'cooling_gradient_signature.json'))
    # Same settings and inputs: reused, the fit is not run again.
    fit = lc.fit_cooling_gradient
    monkeypatch.setattr(lc, 'fit_cooling_gradient', lambda *a, **k: pytest.fail('refitted'))
    lt.cooling_gradient(p)
    assert open(p.lcr_cooling_gradient_path, encoding='utf-8').read() == first
    monkeypatch.setattr(lc, 'fit_cooling_gradient', fit)
    # A changed coefficient setting is refused, never silently reused or overwritten.
    p.local_climate_regulation_mc_intercept = False
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in intercept'):
        lt.cooling_gradient(p)
    p.local_climate_regulation_mc_intercept = True
    p.local_climate_regulation_mc_excluded_countries = ['DDD']
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in excluded_countries'):
        lt.cooling_gradient(p)
    del p.local_climate_regulation_mc_excluded_countries
    # A given m_c in place of the fit is a changed setting too.
    p.local_climate_regulation_mc_kwh_per_person_cdd = 1.25
    with pytest.raises(ValueError, match='cannot be reused'):
        lt.cooling_gradient(p)
    del p.local_climate_regulation_mc_kwh_per_person_cdd
    # Changed input contents are refused (the energy table here, the temperature table is fingerprinted the same way).
    pd.DataFrame({'iso3': ['AAA', 'BBB', 'CCC', 'DDD'],
                  'cooling_percap_2019': [10.0, 20.0, 35.0, 41.0]}).to_csv(energy_path, index=False)
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in energy'):
        lt.cooling_gradient(p)
    # Other code is refused.
    q = project(os.path.join(str(tmp_path), 'code'))
    lt.cooling_gradient(q)
    monkeypatch.setattr(lt, 'code_fingerprint', lambda: {'functions': 'edited'})
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in code'):
        lt.cooling_gradient(q)
    monkeypatch.undo()
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    # An output with no signature (made before this guard) is refused, not trusted.
    r = project(os.path.join(str(tmp_path), 'old'))
    with open(os.path.join(r.cur_dir, 'cooling_gradient.json'), 'w') as f:
        f.write('{"m_c": 9.0, "source": "old"}')
    with pytest.raises(ValueError, match='carry no signature'):
        lt.cooling_gradient(r)
    # A given m_c is reused when unchanged and refused when changed.
    s = project(os.path.join(str(tmp_path), 'given'), local_climate_regulation_mc_kwh_per_person_cdd=1.25)
    lt.cooling_gradient(s)
    lt.cooling_gradient(s)
    s.local_climate_regulation_mc_kwh_per_person_cdd = 1.5
    with pytest.raises(ValueError, match='cannot be reused: the signature changed in m_c_given'):
        lt.cooling_gradient(s)


def test_country_temperature_is_the_pixel_mean_over_each_country(tmp_path):
    from osgeo import ogr, osr
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    path = str(tmp_path / 'countries.gpkg')
    source = ogr.GetDriverByName('GPKG').CreateDataSource(path)
    layer = source.CreateLayer('countries', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('iso3_r250_label', ogr.OFTString))
    # Two r264 parts of one r250 country: the mean must pool their pixels, not average the parts.
    for x0, x1 in ((10.0, 10.1), (10.1, 10.3)):
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField('iso3_r250_label', 'AAA')
        feature.SetGeometry(ogr.CreateGeometryFromWkt(
            'POLYGON ((%r 50.0, %r 50.0, %r 49.9, %r 49.9, %r 50.0))' % (x0, x1, x1, x0, x0)))
        layer.CreateFeature(feature)
    source = None
    out = lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c.csv'))
    january = out[out['month'] == 1].iloc[0]
    assert january['pixels'] == 3
    assert january['temperature_c'] == pytest.approx(np.mean([_temperature(0, c, 1) for c in range(3)]), abs=1e-5)


def test_country_temperature_checks_only_country_cells_and_reports_the_rest(tmp_path):
    from osgeo import ogr, osr
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    path = str(tmp_path / 'countries.gpkg')
    source = ogr.GetDriverByName('GPKG').CreateDataSource(path)
    layer = source.CreateLayer('countries', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('iso3_r250_label', ogr.OFTString))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField('iso3_r250_label', 'AAA')       # rows 2-3, cols 2-4, as in the marker test below
    feature.SetGeometry(ogr.CreateGeometryFromWkt('POLYGON ((10.2 49.8, 10.5 49.8, 10.5 49.6, 10.2 49.6, 10.2 49.8))'))
    layer.CreateFeature(feature)
    source = None
    january = np.array([[_temperature(r, c, 1) for c in range(6)] for r in range(6)])
    january[2, 3] = -273.15
    january[5, 5] = -93.57                          # the held January value, on a cell no country uses
    _write_raster(temperature_paths[0], january, TEMPERATURE_GT, None)
    out = lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c.csv'))
    cells = [(r, c) for r in (2, 3) for c in (2, 3, 4) if (r, c) != (2, 3)]
    row = out[out['month'] == 1].iloc[0]
    assert row['pixels'] == 5                       # the cold cell is not counted, and nothing else changed
    assert row['temperature_c'] == pytest.approx(np.mean([_temperature(r, c, 1) for r, c in cells]), abs=1e-5)
    report = json.loads(open(lt.range_report_path(str(tmp_path / 'c.csv')), encoding='utf-8').read())
    assert report['1']['cells_outside_range_outside_every_country'] == 1
    assert report['1']['their_min_c'] == pytest.approx(-93.57, abs=1e-4)
    assert report['1']['coldest_country_cell_country'] == 'AAA'
    assert report['7']['cells_outside_range_outside_every_country'] == 0
    # The same value on a cell the country uses still stops the step: the unit check is kept.
    january[3, 2] = -93.57
    _write_raster(temperature_paths[0], january, TEMPERATURE_GT, None)
    with pytest.raises(ValueError, match='month 1 holds temperatures from -93.57'):
        lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c2.csv'))


def test_country_temperature_leaves_out_the_absolute_zero_marker(tmp_path):
    from osgeo import ogr, osr
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)   # cell (2, 3) holds -273.15
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    path = str(tmp_path / 'countries.gpkg')
    source = ogr.GetDriverByName('GPKG').CreateDataSource(path)
    layer = source.CreateLayer('countries', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('iso3_r250_label', ogr.OFTString))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField('iso3_r250_label', 'AAA')       # rows 2-3, cols 2-4: six cells, one marked missing
    feature.SetGeometry(ogr.CreateGeometryFromWkt('POLYGON ((10.2 49.8, 10.5 49.8, 10.5 49.6, 10.2 49.6, 10.2 49.8))'))
    layer.CreateFeature(feature)
    source = None
    out = lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c.csv'))
    july = out[out['month'] == 7].iloc[0]
    cells = [(r, c) for r in (2, 3) for c in (2, 3, 4) if (r, c) != (2, 3)]
    assert july['pixels'] == 5
    assert july['temperature_c'] == pytest.approx(np.mean([_temperature(r, c, 7) for r, c in cells]), abs=1e-5)


# ------------------------------------------------- low used cells below the range, CDD invariance

def _one_country(tmp_path, polygon='POLYGON ((10.2 49.8, 10.5 49.8, 10.5 49.6, 10.2 49.6, 10.2 49.8))'):
    from osgeo import ogr, osr
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    path = str(tmp_path / 'countries.gpkg')
    source = ogr.GetDriverByName('GPKG').CreateDataSource(path)
    layer = source.CreateLayer('countries', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('iso3_r250_label', ogr.OFTString))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField('iso3_r250_label', 'AAA')       # rows 2-3, cols 2-4, one cell (2, 3) marked missing
    feature.SetGeometry(ogr.CreateGeometryFromWkt(polygon))
    layer.CreateFeature(feature)
    source = None
    return path


def test_a_low_used_cell_passes_only_when_the_country_cdd_is_invariant(tmp_path):
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)
    path = _one_country(tmp_path)
    march = np.full((6, 6), -40.0)                  # a cold country-month: Roxon CDD is 0 everywhere in it
    march[2, 3] = -273.15
    march[3, 2] = -90.21                            # the held March value, on a cell the country uses
    _write_raster(temperature_paths[2], march, TEMPERATURE_GT, None)
    out = lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c.csv'))
    row = out[out['month'] == 3].iloc[0]
    assert row['pixels'] == 5                       # the cell is kept, not filtered
    assert row['temperature_c'] == pytest.approx((4 * -40.0 - 90.21) / 5, abs=1e-5)
    report = json.loads(open(lt.range_report_path(str(tmp_path / 'c.csv')), encoding='utf-8').read())
    check = report['3']['used_cells_below_range_cdd_invariant']['AAA']
    assert check['invariant'] and check['cells'] == 1 and check['cdd'] == 0.0 and check['cdd_if_replaced_high'] == 0.0
    assert check['mean_if_replaced_high_c'] == pytest.approx((4 * -40.0 + 60.0) / 5, abs=1e-5)
    assert report['1']['used_cells_below_range_cdd_invariant'] == {}


def test_a_low_used_cell_that_could_change_the_cdd_still_stops(tmp_path):
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)
    path = _one_country(tmp_path)
    march = np.full((6, 6), 10.0)                   # below the 15.56 C floor, but one cell at 60 C lifts the mean above it
    march[2, 3] = -273.15
    march[3, 2] = -90.21
    _write_raster(temperature_paths[2], march, TEMPERATURE_GT, None)
    assert lc.low_cells_cdd_invariance(4 * 10.0 - 90.21, 5, -90.21, 1)['cdd_if_replaced_high'] > 0
    with pytest.raises(ValueError, match=r'month 3 holds temperatures from -90.21 to 10.00.*AAA.*CDD is not the same'):
        lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c.csv'))


def test_a_hot_used_cell_still_stops_whatever_the_cdd(tmp_path):
    _, _, temperature_paths, _ = _tiny_inputs(tmp_path)
    path = _one_country(tmp_path)
    march = np.full((6, 6), -40.0)
    march[2, 3] = -273.15
    march[3, 2] = 60.5                              # above the range: never allowed
    _write_raster(temperature_paths[2], march, TEMPERATURE_GT, None)
    with pytest.raises(ValueError, match='month 3 holds temperatures from -40.00 to 60.50'):
        lt.calculate_country_month_temperature(path, temperature_paths, str(tmp_path / 'c.csv'))


def test_a_low_cell_in_an_urban_area_still_stops(tmp_path):
    urban_path, population_path, temperature_paths, _ = _tiny_inputs(tmp_path)
    march = np.array([[_temperature(r, c, 3) for c in range(6)] for r in range(6)])
    march[2, 3] = -273.15
    march[1, 1] = -90.21                            # inside urban area A: zero country CDD proves nothing here
    _write_raster(temperature_paths[2], march, TEMPERATURE_GT, None)
    with pytest.raises(ValueError, match='A month 3 holds temperatures from -90.21'):
        lt.calculate_cooling_by_urban_area(urban_path, 'urban', 'SMOD_ID', 'ISO', population_path,
                                           temperature_paths, str(tmp_path / 'out.csv'))


def _mapped_inputs(tmp_path):
    """Tiny inputs where area A carries a non-account source label (XCA) mapped to AAA."""
    urban_path, population_path, temperature_paths, population = _tiny_inputs(tmp_path)
    mapped_path = str(tmp_path / 'mapped.gpkg')
    _write_urban_areas(mapped_path, [
        ('A', 'XCA', (10.07, 10.37, 49.67, 49.97)),
        ('B', 'BBB', (10.37, 10.57, 49.57, 49.77)),
    ])
    correspondence_path = str(tmp_path / 'mapping.csv')
    pd.DataFrame({'urban_id': ['A'], 'original_iso': ['XCA'], 'account_iso': ['AAA'],
                  'account_id': ['1'], 'country': ['Aland'], 'basis': ['test']}).to_csv(correspondence_path, index=False)
    return mapped_path, population_path, temperature_paths, population, correspondence_path


def test_the_correspondence_relabels_aggregation_and_population_but_keeps_the_source(tmp_path):
    mapped_path, population_path, temperature_paths, population, correspondence_path = _mapped_inputs(tmp_path)
    mapping = lt.read_urban_country_correspondence(correspondence_path)
    out = lt.calculate_cooling_by_urban_area(mapped_path, 'urban', 'SMOD_ID', 'ISO',
                                             {'AAA': population_path, 'BBB': population_path},
                                             temperature_paths, str(tmp_path / 'out.csv'), correspondence=mapping)
    assert len(out) == 24 and not out.duplicated(['urban_area_id', 'month']).any()
    by = out.set_index(['urban_area_id', 'month'])
    assert by.loc[('A', 1), 'iso3_r250_label'] == 'AAA' and by.loc[('A', 1), 'source_country_label'] == 'XCA'
    assert by.loc[('B', 1), 'iso3_r250_label'] == 'BBB' and by.loc[('B', 1), 'source_country_label'] == 'BBB'
    t_max, total = _expected_area_month(population, range(3), range(3), 7)   # same polygon, same answer
    assert by.loc[('A', 7), 'cdd_person_reduction'] == pytest.approx(total, rel=1e-5)
    assert 'XCA' not in set(out['iso3_r250_label'])
    only = lt.calculate_cooling_by_urban_area(mapped_path, 'urban', 'SMOD_ID', 'ISO', {'AAA': population_path},
                                              temperature_paths, str(tmp_path / 'out2.csv'), countries=['AAA'],
                                              correspondence=mapping)
    assert set(only['urban_area_id']) == {'A'}


def test_the_correspondence_guards(tmp_path):
    mapped_path, population_path, temperature_paths, _, correspondence_path = _mapped_inputs(tmp_path)
    with pytest.raises(ValueError, match='no account country'):      # XCA area left unmapped
        lt.urban_geometries(mapped_path, 'urban', 'SMOD_ID', 'ISO', None, {'Z': ('XCA', 'AAA')})
    with pytest.raises(ValueError, match='not the CCC'):              # stated source label differs
        lt.urban_geometries(mapped_path, 'urban', 'SMOD_ID', 'ISO', None, {'A': ('CCC', 'AAA')})
    unknown = str(tmp_path / 'unknown.csv')
    pd.DataFrame({'urban_id': ['A', 'Q'], 'original_iso': ['XCA', 'XCA'], 'account_iso': ['AAA', 'AAA']}).to_csv(unknown, index=False)
    with pytest.raises(ValueError, match=r"not found .*\['Q'\]"):
        lt.urban_geometries(mapped_path, 'urban', 'SMOD_ID', 'ISO', None, lt.read_urban_country_correspondence(unknown))
    for bad in ({'urban_id': ['A', 'A'], 'original_iso': ['XCA'] * 2, 'account_iso': ['AAA', 'BBB']},
                {'urban_id': ['A'], 'original_iso': ['XCA'], 'account_iso': ['']},
                {'urban_id': ['A'], 'original_iso': ['XCA'], 'account_iso': ['XCA']}):
        path = str(tmp_path / 'bad.csv')
        pd.DataFrame(bad).to_csv(path, index=False)
        with pytest.raises(ValueError):
            lt.read_urban_country_correspondence(path)


def test_the_raster_task_refuses_a_table_made_with_another_correspondence(tmp_path, monkeypatch):
    mapped_path, population_path, temperature_paths, _, correspondence_path = _mapped_inputs(tmp_path)
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    p = _task_project(tmp_path, mapped_path, population_path, str(tmp_path))
    p.local_climate_regulation_urban_country_correspondence_path = correspondence_path
    os.makedirs(p.cur_dir)
    lt.cooling_by_urban_area(p)
    table = pd.read_csv(p.lcr_cooling_by_urban_area_month_path)
    assert set(table['iso3_r250_label']) == {'AAA', 'BBB'}
    lt.cooling_by_urban_area(p)                                  # same mapping: reused
    pd.DataFrame({'urban_id': ['A'], 'original_iso': ['XCA'], 'account_iso': ['BBB']}).to_csv(correspondence_path, index=False)
    with pytest.raises(ValueError, match='cannot be reused'):
        lt.cooling_by_urban_area(p)


# ---------------------------------------------------------------- C2 changed logic

def test_coverage_limited_countries_leave_the_fit_and_are_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, 'publish_inputs', lambda p: p)
    months = [{'iso3_r250_label': c, 'month': m, 'temperature_c': t}
              for c, t in (('AAA', 22.0), ('BBB', 24.0), ('CCC', 26.0), ('DDD', 28.0), ('EEE', 30.0))
              for m in range(1, 13)]
    temperature_path = str(tmp_path / 'country_month.csv')
    pd.DataFrame(months).to_csv(temperature_path, index=False)
    energy_path = str(tmp_path / 'energy.csv')
    pd.DataFrame({'iso3': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE'],
                  'cooling_percap_2019': [10.0, 0.0, 30.0, 40.0, 500.0]}).to_csv(energy_path, index=False)
    p = SimpleNamespace(run_this=1, cur_dir=str(tmp_path), local_climate_regulation_account_basis='written_method',
                        local_climate_regulation_mc_energy_path=energy_path,
                        local_climate_regulation_mc_energy_column='cooling_percap_2019',
                        local_climate_regulation_mc_intercept=True, local_climate_regulation_mc_zero_diagnostic=True,
                        local_climate_regulation_mc_excluded_countries=['eee', 'PYF'],
                        lcr_country_month_temperature_path=temperature_path)
    lt.cooling_gradient(p)
    record = json.loads(open(p.lcr_cooling_gradient_path, encoding='utf-8').read())
    assert record['n'] == 4 and 'EEE' not in record['countries']
    assert record['diagnostic_without_reported_zeros']['n'] == 3
    assert record['excluded_from_fit_coverage_limited'] == ['EEE', 'PYF']
    assert record['excluded_from_fit_present'] == ['EEE']


def test_withheld_countries_have_no_value_and_their_own_status():
    urban = _urban_month({'a1': 'AAA', 'm1': 'MDG'}, {'a1': 10.0, 'm1': 5.0})
    prices = pd.DataFrame({'iso3_r250_label': ['AAA', 'MDG'], 'price_usd_per_kwh': [0.2, 0.1]})
    countries = pd.DataFrame({'iso3_r250_label': ['AAA', 'MDG']})
    out = lc.written_method_gep_by_country(urban, 1.5, prices, countries, withheld_countries=['mdg']).set_index('iso3_r250_label')
    assert out.loc['MDG', 'local_climate_regulation_status'] == lc.STATUS_WITHHELD_SOURCE_QUALITY
    assert np.isnan(out.loc['MDG', 'local_climate_regulation_gep'])
    assert out.loc['MDG', 'cdd_person_reduction'] == pytest.approx(60.0)   # physical diagnostic kept
    assert out.loc['AAA', 'local_climate_regulation_status'] == lc.STATUS_COMPUTED


def test_overlap_check_compares_window_neighbours_only_and_across_rasters_never(tmp_path):
    urban_path, population_path, temperature_paths, population = _tiny_inputs(tmp_path)
    # Same footprint, different country rasters: not the same population pixels, so no overlap.
    two_path = str(tmp_path / 'two.gpkg')
    _write_urban_areas(two_path, [('A', 'AAA', (10.07, 10.37, 49.67, 49.97)), ('E', 'EEE', (10.07, 10.37, 49.67, 49.97))])
    other = str(tmp_path / 'population_e.tif')
    import shutil
    shutil.copy(population_path, other)
    out = lt.calculate_cooling_by_urban_area(two_path, 'urban', 'SMOD_ID', 'ISO', {'AAA': population_path, 'EEE': other},
                                             temperature_paths, str(tmp_path / 'out.csv'))
    january = out[out['month'] == 1].set_index('urban_area_id')
    assert january.loc['A', 'pixels'] == january.loc['E', 'pixels'] == 9
    # Envelopes intersect, pixels do not: an L-shaped pair stays valued.
    from osgeo import ogr, osr
    l_path = str(tmp_path / 'l.gpkg')
    srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
    source = ogr.GetDriverByName('GPKG').CreateDataSource(l_path)
    layer = source.CreateLayer('urban', srs=srs, geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn('SMOD_ID', ogr.OFTString)); layer.CreateField(ogr.FieldDefn('ISO', ogr.OFTString))
    for area_id, wkt in (('L', 'POLYGON ((10.07 49.97, 10.37 49.97, 10.37 49.87, 10.17 49.87, 10.17 49.67, 10.07 49.67, 10.07 49.97))'),
                         ('Q', 'POLYGON ((10.17 49.87, 10.37 49.87, 10.37 49.67, 10.17 49.67, 10.17 49.87))')):
        feature = ogr.Feature(layer.GetLayerDefn()); feature.SetField('SMOD_ID', area_id); feature.SetField('ISO', 'AAA')
        feature.SetGeometry(ogr.CreateGeometryFromWkt(wkt)); layer.CreateFeature(feature)
    source = None
    out = lt.calculate_cooling_by_urban_area(l_path, 'urban', 'SMOD_ID', 'ISO', population_path,
                                             temperature_paths, str(tmp_path / 'out_l.csv'))
    january = out[out['month'] == 1].set_index('urban_area_id')
    assert january.loc['L', 'pixels'] == 5 and january.loc['Q', 'pixels'] == 4


def test_eleven_finite_months_never_make_an_annual_value():
    urban = _urban_month({'a1': 'AAA', 'a2': 'AAA', 'b1': 'BBB'}, {'a1': 10.0, 'a2': 5.0, 'b1': 3.0})
    urban.loc[(urban['urban_area_id'] == 'a2') & (urban['month'] == 7), 'cdd_person_reduction'] = np.nan
    urban.loc[(urban['urban_area_id'] == 'b1') & (urban['month'] == 2), 'cdd_person_reduction'] = np.nan
    prices = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB'], 'price_usd_per_kwh': [0.2, 0.1]})
    out = lc.written_method_gep_by_country(urban, 1.5, prices, pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB']})).set_index('iso3_r250_label')
    assert out.loc['AAA', 'local_climate_regulation_status'] == lc.STATUS_PARTIAL_COVERAGE
    assert out.loc['AAA', 'cdd_person_reduction'] == pytest.approx(12 * 10.0)        # a2's 11 months never enter
    assert out.loc['AAA', 'urban_areas_incomplete'] == 1
    assert out.loc['BBB', 'local_climate_regulation_status'] == lc.STATUS_NO_VALUED_PIXEL   # its only area is incomplete
    assert np.isnan(out.loc['BBB', 'local_climate_regulation_gep'])


def test_all_population_nodata_is_missing_but_a_valid_zero_is_zero():
    temperature = np.array([[25.0, 30.0], [28.0, 26.0]])
    inside = np.ones((2, 2), bool)
    missing = lc.urban_area_month_cooling(temperature, np.full((2, 2), np.nan), inside)
    assert np.isnan(missing['population']) and np.isnan(missing['cdd_person_reduction']) and missing['valid_population_pixels'] == 0
    zero = lc.urban_area_month_cooling(temperature, np.zeros((2, 2)), inside)
    assert zero['population'] == 0.0 and zero['cdd_person_reduction'] == 0.0 and zero['valid_population_pixels'] == 4
    urban = _urban_month({'m1': 'MMM', 'z1': 'ZZZ'}, {'m1': np.nan, 'z1': 0.0}, population=0.0)
    urban.loc[urban['urban_area_id'] == 'm1', 'population'] = np.nan
    prices = pd.DataFrame({'iso3_r250_label': ['MMM', 'ZZZ'], 'price_usd_per_kwh': [0.1, 0.1]})
    out = lc.written_method_gep_by_country(urban, 1.5, prices, pd.DataFrame({'iso3_r250_label': ['MMM', 'ZZZ']})).set_index('iso3_r250_label')
    assert out.loc['MMM', 'local_climate_regulation_status'] == lc.STATUS_NO_VALUED_PIXEL
    assert out.loc['MMM', 'urban_areas_population_missing'] == 1
    assert out.loc['ZZZ', 'local_climate_regulation_status'] == lc.STATUS_COMPUTED_ZERO


def test_written_task_preserves_source_exclusions(monkeypatch):
    """The standard task must not turn missing population or exclusions into values."""
    import io
    urban = _urban_month({'a': 'AAA', 'b': 'BBB', 'c': 'CCC'},
                         {'a': 1., 'b': 1., 'c': 1.})
    prices = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB', 'CCC'],
                          'price_usd_per_kwh': [.2, .2, .2], 'price_source': ['test'] * 3})
    p = SimpleNamespace(lcr_cooling_by_urban_area_month_path='monthly',
        lcr_cooling_gradient_path='gradient', local_climate_regulation_coverage_ledger_path='coverage',
        local_climate_regulation_withheld_countries='BBB',
        local_climate_regulation_missing_population_countries='',
        local_climate_regulation_electricity_price_path='prices',
        local_climate_regulation_electricity_price_sheet='prices',
        local_climate_regulation_electricity_price_year=2019,
        local_climate_regulation_electricity_price_column='Price',
        local_climate_regulation_electricity_price_unit='usd_per_kwh',
        local_climate_regulation_final_path='author')
    monkeypatch.setattr(lt, 'open', lambda path, **kwargs: io.StringIO(json.dumps(
        {'m_c': 1.} if path == 'gradient' else {'without_population_file': ['CCC']})), raising=False)
    monkeypatch.setattr(lt.hb, 'df_read', lambda path: urban.copy())
    monkeypatch.setattr(lt, 'read_electricity_prices', lambda *args: prices)
    monkeypatch.setattr(lc, 'local_climate_gep_by_country', lambda data, countries:
        countries.assign(local_climate_regulation_gep=1.))
    out = lt.written_method_gep(p, prices[['iso3_r250_label']]).set_index('iso3_r250_label')
    assert out.loc['AAA', 'local_climate_regulation_gep'] == pytest.approx(2.4)
    assert pd.isna(out.loc['BBB', 'local_climate_regulation_gep'])
    assert out.loc['CCC', 'local_climate_regulation_status'] == 'missing_population_input'
    assert pd.isna(out.loc['CCC', 'local_climate_regulation_gep'])
    assert lt.country_codes(' pyf; MDG ') == ['MDG', 'PYF']
