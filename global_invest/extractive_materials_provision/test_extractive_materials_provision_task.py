"""Integration tests for extractive_materials_provision's gep_calculation task.

The task runs end to end on five synthetic countries: two World Bank CSVs as published (wide, with
a byte-order mark) go through the reshape, the year selection, the valuation, the country join, the
published country table, the annual totals and the map. Only the configuration hydration and the
country-path lookup are replaced, by a stand-in that points the task at a tiny correspondence CSV
and a tiny boundary file written for the test. Valuation, joins and filters run as shipped.
"""
import os
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from global_invest import utilities
from global_invest.extractive_materials_provision import extractive_materials_provision_functions as em
from global_invest.extractive_materials_provision import extractive_materials_provision_tasks as em_tasks

GEP = 'extractive_materials_provision_gep'

# EEE is split in r264: EEX is a sub-region of EEE, the way r264 splits large countries.
COUNTRIES = pd.DataFrame({
    'ee_r264_id': [1, 2, 3, 4, 5, 6],
    'iso3_r250_id': [1, 2, 3, 4, 5, 5],
    'ee_r264_label': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'EEX'],
    'iso3_r250_label': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'EEE'],
    'ee_r264_name': ['Aa', 'Bb', 'Cc', 'Dd', 'Ee', 'Ee east'],
    'iso3_r250_name': ['Aa', 'Bb', 'Cc', 'Dd', 'Ee', 'Ee'],
    'continent': ['Asia', 'Asia', 'Europe', 'Europe', 'Africa', 'Africa'],
    'region_un': ['Asia', 'Asia', 'Europe', 'Europe', 'Africa', 'Africa'],
    'region_wb': ['South Asia'] * 2 + ['Europe & Central Asia'] * 2 + ['Sub-Saharan Africa'] * 2,
    'income_grp': ['5. Low income'] * 6,
    'subregion': ['Southern Asia'] * 2 + ['Western Europe'] * 2 + ['Eastern Africa'] * 2,
})
CANONICAL = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE']


def write_world_bank_csv(path, indicator, rows):
    """A wide World Bank indicator CSV with its byte-order mark. `rows` maps a country code to
    {year: value}; WLD is an aggregate the country list does not carry."""
    years = ['1960', '2018', '2019']
    records = []
    for code, values in rows.items():
        record = {'Country Name': code.title(), 'Country Code': code,
                  'Indicator Name': indicator, 'Indicator Code': indicator}
        record.update({y: values.get(int(y), np.nan) for y in years})
        records.append(record)
    pd.DataFrame(records).to_csv(path, index=False, encoding='utf-8-sig')


RENT = {'AAA': {2018: 1.0, 2019: 10.0}, 'BBB': {2019: 0.0}, 'CCC': {}, 'EEE': {2019: 5.0},
        'WLD': {2019: 3.0}}
GDP = {'AAA': {2018: 900.0, 2019: 1000.0}, 'BBB': {}, 'CCC': {2019: 500.0},
       'EEE': {2019: 200.0}, 'WLD': {2019: 1.0e6}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A ProjectFlow stand-in whose task inputs are files written in tmp_path."""
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    p = SimpleNamespace(run_this=1, gep_base_year=2019, results={})
    p.cur_dir = str(tmp_path / 'gep_calculation')
    os.makedirs(p.cur_dir)
    p.gep_attribution_input_path = str(inputs / 'mineral_rents.csv')
    p.gep_quantity_input_path = str(inputs / 'gdp_current_usd.csv')
    p.df_countries_csv_path = str(inputs / 'ee_r264_correspondence.csv')
    p.gdf_countries_vector_simplified_path = str(inputs / 'ee_r264_simplified.gpkg')
    write_world_bank_csv(p.gep_attribution_input_path, 'NY.GDP.MINR.RT.ZS', RENT)
    write_world_bank_csv(p.gep_quantity_input_path, 'NY.GDP.MKTP.CD', GDP)
    COUNTRIES.to_csv(p.df_countries_csv_path, index=False)
    gpd.GeoDataFrame({'ee_r264_id': COUNTRIES['ee_r264_id'], 'ee_r264_label': COUNTRIES['ee_r264_label']},
                     geometry=[box(i, 0, i + 1, 1) for i in range(len(COUNTRIES))],
                     crs='EPSG:4326').to_file(p.gdf_countries_vector_simplified_path, driver='GPKG')

    def country_paths(p, simplified='30sec'):
        p.df_countries = pd.read_csv(p.df_countries_csv_path)
        p.gdf_countries_simplified = p.gdf_countries_vector_simplified_path

    monkeypatch.setattr(utilities, 'hydrate_es_config', lambda *a, **k: None)
    monkeypatch.setattr(utilities, 'hydrate_es_parameters', lambda *a, **k: None)
    monkeypatch.setattr(utilities, 'initialize_country_paths', country_paths)
    return p


def outputs(p):
    r = p.results['extractive_materials_provision']
    return {'base': r['gep_by_country_base_year'], 'by_year': r['gep_by_year'],
            'year': r['gep_by_country_year'], 'mineral': r['gep_by_country_year_mineral'],
            'xlsx': os.path.splitext(r['gep_by_year'])[0] + '.xlsx',
            'gpkg': os.path.splitext(r['gep_by_country_base_year'])[0] + '.gpkg'}


def signature_path(p):
    return os.path.join(p.cur_dir, em_tasks.MINERAL_RENT_SIGNATURE)


def base_table(p):
    df = pd.read_csv(outputs(p)['base'], encoding='utf-8-sig')
    return df.set_index('iso3_r250_label')[GEP]


def file_bytes(p):
    return {k: open(v, 'rb').read() for k, v in outputs(p).items()}


def count_valuations(monkeypatch):
    calls = []
    real = em.mineral_rent_gep

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(em, 'mineral_rent_gep', spy)
    return calls


def test_the_task_publishes_one_row_per_country_from_the_csv_base_year(project):
    em_tasks.gep_calculation(project)
    table = base_table(project)
    assert sorted(table.index) == CANONICAL                       # the country list, nothing else
    assert table['AAA'] == pytest.approx(100.0)                   # 10% of 1000, full rent
    assert table['BBB'] == 0.0                                    # reported zero, GDP missing
    assert np.isnan(table['CCC'])                                 # rent missing
    assert np.isnan(table['DDD'])                                 # absent from the source
    assert table['EEE'] == pytest.approx(10.0)
    assert table.sum() == pytest.approx(110.0)                    # WLD never joins
    # write_gep_by_country gives a country the source never mentions (DDD) the table's single
    # year, so every published row, DDD included, belongs to 2019.
    published = pd.read_csv(outputs(project)['base'], encoding='utf-8-sig').set_index('iso3_r250_label')
    assert published['year'].notna().all()
    assert set(published['year']) == {2019}
    assert published.loc['DDD', 'year'] == 2019


def test_a_year_no_country_reports_is_missing_not_zero(project):
    em_tasks.gep_calculation(project)
    by_year = pd.read_csv(outputs(project)['by_year']).set_index('year')['Value']
    assert np.isnan(by_year.loc[1960])
    assert by_year.loc[2018] == pytest.approx(9.0)
    assert by_year.loc[2019] == pytest.approx(110.0)


def test_the_map_carries_the_published_value_of_each_country(project):
    """Every r264 polygon, including EEX, the sub-region of split EEE, shows its own country's
    published value, while the published table holds EEE once."""
    em_tasks.gep_calculation(project)
    table = base_table(project)
    assert list(table.index).count('EEE') == 1
    gdf = gpd.read_file(outputs(project)['gpkg'])
    assert sorted(gdf['ee_r264_id']) == sorted(COUNTRIES['ee_r264_id'])
    assert gdf.set_index('ee_r264_id').loc[6, GEP] == pytest.approx(10.0)
    for _, row in gdf.iterrows():
        label = COUNTRIES.set_index('ee_r264_id').loc[row['ee_r264_id'], 'iso3_r250_label']
        expected = table[label]
        if np.isnan(expected):
            assert pd.isna(row[GEP]), label
        else:
            assert row[GEP] == pytest.approx(expected), label


def test_outputs_from_the_discounted_method_are_never_reused(project, monkeypatch):
    """Every output of a 0.49 run, beside the signature name that run used, is recomputed: nothing
    records that those outputs match the full-rent method."""
    with monkeypatch.context() as m:
        m.setattr(em_tasks, 'MINERAL_RENT_GEP_FACTOR', 0.49)
        em_tasks.gep_calculation(project)
    assert base_table(project)['AAA'] == pytest.approx(49.0)
    os.rename(signature_path(project), os.path.join(project.cur_dir, 'run_signature.json'))
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls
    assert base_table(project)['AAA'] == pytest.approx(100.0)
    gdf = gpd.read_file(outputs(project)['gpkg']).set_index('ee_r264_id')
    assert gdf.loc[1, GEP] == pytest.approx(100.0)


def test_a_signature_recording_the_old_factor_forces_a_recompute(project, monkeypatch):
    em_tasks.gep_calculation(project)
    import json
    old = json.load(open(signature_path(project)))
    old['settings']['mineral_rent_factor'] = 0.49
    json.dump(old, open(signature_path(project), 'w'))
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls


def test_unchanged_inputs_reuse_every_output_untouched(project, monkeypatch):
    em_tasks.gep_calculation(project)
    before = file_bytes(project)
    calls = count_valuations(monkeypatch)
    project.results = {}
    em_tasks.gep_calculation(project)
    assert not calls
    assert file_bytes(project) == before


def test_a_missing_map_alone_forces_a_recompute(project, monkeypatch):
    em_tasks.gep_calculation(project)
    os.remove(outputs(project)['gpkg'])
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls
    assert os.path.exists(outputs(project)['gpkg'])


def test_a_changed_input_recomputes(project, monkeypatch):
    em_tasks.gep_calculation(project)
    write_world_bank_csv(project.gep_quantity_input_path, 'NY.GDP.MKTP.CD',
                         dict(GDP, AAA={2018: 900.0, 2019: 2000.0}))
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls
    assert base_table(project)['AAA'] == pytest.approx(200.0)


def test_a_changed_country_list_recomputes(project, monkeypatch):
    em_tasks.gep_calculation(project)
    COUNTRIES.assign(income_grp='4. Lower middle income').to_csv(project.df_countries_csv_path, index=False)
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls


def test_a_changed_base_year_recomputes_table_and_map(project, monkeypatch):
    em_tasks.gep_calculation(project)
    project.gep_base_year = 2018
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls
    table = base_table(project)
    assert table['AAA'] == pytest.approx(9.0)
    assert table.drop('AAA').isna().all()
    gdf = gpd.read_file(outputs(project)['gpkg']).set_index('ee_r264_id')
    assert gdf.loc[1, GEP] == pytest.approx(9.0)


def test_a_run_interrupted_at_the_map_leaves_no_signature(project, monkeypatch):
    """The signature claims every output matches it, so it is written after the map and the old
    one is gone as soon as the recompute starts. A failure at the map leaves outputs that the next
    run recomputes, even when nothing else changed."""
    em_tasks.gep_calculation(project)
    write_world_bank_csv(project.gep_quantity_input_path, 'NY.GDP.MKTP.CD',
                         dict(GDP, AAA={2018: 900.0, 2019: 2000.0}))

    def map_write_fails(self, *a, **k):
        raise RuntimeError('map write interrupted')
    with monkeypatch.context() as m:
        m.setattr(gpd.GeoDataFrame, 'to_file', map_write_fails)
        with pytest.raises(RuntimeError, match='map write interrupted'):
            em_tasks.gep_calculation(project)
    assert not os.path.exists(signature_path(project))
    calls = count_valuations(monkeypatch)
    em_tasks.gep_calculation(project)
    assert calls
    assert os.path.exists(signature_path(project))
    gdf = gpd.read_file(outputs(project)['gpkg']).set_index('ee_r264_id')
    assert gdf.loc[1, GEP] == pytest.approx(200.0)
