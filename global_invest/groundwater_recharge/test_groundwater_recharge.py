"""Portable regression tests for groundwater input validation, mapping and cache reuse.

Full-data reproduction and independent spatial checks are recorded separately. These tests
use only synthetic tables and temporary files, so they run in a normal repository checkout.
"""

from itertools import product
from pathlib import Path
import os

import numpy as np
import pandas as pd
import pytest

from global_invest.groundwater_recharge import groundwater_recharge_functions as gr
from global_invest.groundwater_recharge import groundwater_recharge_tasks as tasks


class _DummyProject:
    def __init__(self, cur_dir, df_countries, **attrs):
        self.cur_dir = str(cur_dir)
        self.df_countries = df_countries
        self.gdf_countries_simplified = None
        self.run_this = True
        self.gep_base_year = 2019
        self.results = {}
        for k, v in attrs.items():
            setattr(self, k, v)

    def get_path(self, p):
        return str(p)


def _canonical_250_countries():
    """Synthetic account fixture, independent of private research files."""
    labels = ['USA', 'IND', 'CAN', 'XKX']
    labels += [''.join(x) for x in product('ABCDEFGHIJKLMNOPQRSTUVWXYZ', repeat=3)
               if ''.join(x) not in labels][:246]
    names = {'USA': 'United States of America', 'IND': 'India', 'CAN': 'Canada', 'XKX': 'Kosovo'}
    df = pd.DataFrame({'iso3_r250_id': range(1, 251), 'iso3_r250_label': labels,
                       'iso3_r250_name': [names.get(x, 'Fixture ' + x) for x in labels]})
    df['ee_r264_id'] = df['iso3_r250_id']
    df['ee_r264_label'] = df['iso3_r250_label']
    return df


def test_municipal_rejects_substantive_gw_over_demand_and_allows_tiny_tol():
    loc = pd.DataFrame({'urban_id': [1], 'country_id': [840]})
    gep = pd.DataFrame({'urban_id': [1], 'extra_cost_2019usd_year': [10.0]})
    rch = pd.DataFrame({'urban_id': [1], 'city_recharge_m3': [2.0]})

    # Exact negative fixture: demand=1, GW=2, recharge=2, base=10 MUST fail closed
    sup_bad = pd.DataFrame({'urban_id': [1], 'demand_m3_year': [1.0], 'groundwater_m3_year': [2.0]})
    with pytest.raises(ValueError, match='exceeds demand_m3_year'):
        gr.municipal_recharge_attribution(loc, sup_bad, gep, rch, iso3n_to_iso3={840: 'USA'})

    # Tiny floating-point tolerance (1e-7 relative) is accepted and bounded to share <= 1.0
    sup_tol = pd.DataFrame({'urban_id': [1], 'demand_m3_year': [1.0], 'groundwater_m3_year': [1.0 + 1e-7]})
    city_ok, ctry_ok = gr.municipal_recharge_attribution(loc, sup_tol, gep, rch, iso3n_to_iso3={840: 'USA'})
    assert float(city_ok['recharge_water_share'].iloc[0]) == pytest.approx(1.0)
    assert float(ctry_ok['gep_municipal_recharge_usd'].iloc[0]) == pytest.approx(10.0)


def test_municipal_rejects_unmapped_kosovo_and_accepts_verified_city_lookup():
    # Exact mapping fixture: source country_id=412 with canonical XKX=383 MUST raise, not drop
    loc = pd.DataFrame({'urban_id': [94], 'country_id': [412]})
    sup = pd.DataFrame({'urban_id': [94], 'demand_m3_year': [100.0], 'groundwater_m3_year': [50.0]})
    gep = pd.DataFrame({'urban_id': [94], 'extra_cost_2019usd_year': [1000.0]})
    rch = pd.DataFrame({'urban_id': [94], 'city_recharge_m3': [25.0]})
    with pytest.raises(ValueError, match='Unmapped municipal source cities'):
        gr.municipal_recharge_attribution(loc, sup, gep, rch, iso3n_to_iso3={383: 'XKX'})

    # Portable positive mapping control and a mapped city with missing supply/cost.
    loc_two = pd.DataFrame({'urban_id': [94, 95], 'country_id': [412, 412]})
    lookup = pd.DataFrame({'urban_id': [94, 95], 'iso3': ['XKX', 'XKX']})
    city, country = gr.municipal_recharge_attribution(
        loc_two, sup, gep, rch, city_country_lookup_df=lookup, valid_iso3_set={'XKX'})
    assert len(city) == 2
    assert set(city['iso3_r250_label']) == {'XKX'}
    assert city.set_index('urban_id').loc[94, 'municipal_gep_recharge_usd'] == pytest.approx(250.0)
    assert pd.isna(city.set_index('urban_id').loc[95, 'municipal_gep_recharge_usd'])
    assert country.iloc[0]['gep_municipal_recharge_usd'] == pytest.approx(250.0)


def test_headline_all_250_countries_have_explicit_nonnull_notes():
    ctry250 = _canonical_250_countries()
    # Supply only 2 countries in recharge -> 248 absent countries MUST still have explicit non-null notes
    rch = pd.DataFrame({'iso3_r250_label': ['USA', 'IND'], 'l_mean_mm': [100.0, 200.0]})
    wdw = pd.DataFrame({'iso3_r250_label': ['USA'], 'gw_wdw_bil_m3': [10.0]})
    px = pd.DataFrame({'iso3_r250_label': ['USA'], 'electricity_usd_per_kwh': [0.12]})
    out = gr.groundwater_gep(rch, wdw, px, pump_efficiency=0.5, countries_df=ctry250)
    assert len(out) == 250
    assert not out['note'].isna().any()
    out_idx = out.set_index('iso3_r250_label')
    assert out_idx.loc['USA', 'note'] == ''
    assert 'no withdrawal figure' in out_idx.loc['IND', 'note']
    assert 'no recharge estimate' in out_idx.loc['CAN', 'note']


def test_invalid_eta_withdrawal_and_malformed_recharge_preserve_prior_output(tmp_path, monkeypatch):
    ctry250 = _canonical_250_countries()
    monkeypatch.setattr(tasks, 'publish_inputs', lambda p: p)

    cur_dir = Path(os.path.join(tmp_path, 'gw_out'))
    cur_dir.mkdir()
    prior_csv = Path(os.path.join(cur_dir, 'gep_by_country_base_year.csv'))
    prior_csv.write_text('SENTINEL_PRIOR_OUTPUT\n', encoding='utf-8')

    rch_ok = Path(os.path.join(tmp_path, 'rch_ok.csv'))
    pd.DataFrame({'iso3_r250_label': ['USA'], 'l_mean_mm': [100.0]}).to_csv(rch_ok, index=False)
    rch_bad = Path(os.path.join(tmp_path, 'rch_bad.csv'))
    pd.DataFrame({'iso3_r250_label': ['USA'], 'l_mean_mm': ['not_a_number']}).to_csv(rch_bad, index=False)

    wdw_ok = Path(os.path.join(tmp_path, 'wdw_ok.csv'))
    pd.DataFrame({'Area': ['United States of America'], 'Year': [2019], 'Value': [10.0]}).to_csv(wdw_ok, index=False)
    wdw_neg = Path(os.path.join(tmp_path, 'wdw_neg.csv'))
    pd.DataFrame({'Area': ['United States of America'], 'Year': [2019], 'Value': [-5.0]}).to_csv(wdw_neg, index=False)

    px_ok = Path(os.path.join(tmp_path, 'wb.xlsx'))
    with pd.ExcelWriter(px_ok) as xw:
        pd.DataFrame({'Economy ISO3': ['USA'], 'Year': [2019], 'Price': [12.0]}).to_excel(xw, sheet_name='WB_price_data', index=False)
    ref_ok = Path(os.path.join(tmp_path, 'ref.csv'))
    pd.DataFrame({'iso3_r250_label': ['USA'], 'ground_water_gep': [1.0]}).to_csv(ref_ok, index=False)

    base_kwargs = dict(
        groundwater_recharge_l_values_input_path=str(rch_ok),
        groundwater_recharge_withdrawal_input_path=str(wdw_ok),
        groundwater_recharge_withdrawal_year=2019,
        groundwater_recharge_electricity_price_input_path=str(px_ok),
        groundwater_recharge_electricity_price_year=2019,
        groundwater_recharge_pump_efficiency=0.5,
        groundwater_recharge_reference_path=str(ref_ok),
    )

    # 1. Invalid pump_efficiency (0.0 and 1.5)
    for bad_eta in (0.0, 1.5, np.nan):
        p = _DummyProject(cur_dir, ctry250, **{**base_kwargs, 'groundwater_recharge_pump_efficiency': bad_eta})
        with pytest.raises(ValueError, match='pump_efficiency'):
            tasks.gep_calculation(p)
        assert prior_csv.read_text(encoding='utf-8') == 'SENTINEL_PRIOR_OUTPUT\n'

    # 2. Malformed recharge string
    p = _DummyProject(cur_dir, ctry250, **{**base_kwargs, 'groundwater_recharge_l_values_input_path': str(rch_bad)})
    with pytest.raises(ValueError, match='Malformed non-numeric'):
        tasks.gep_calculation(p)
    assert prior_csv.read_text(encoding='utf-8') == 'SENTINEL_PRIOR_OUTPUT\n'

    # 3. Negative withdrawal
    p = _DummyProject(cur_dir, ctry250, **{**base_kwargs, 'groundwater_recharge_withdrawal_input_path': str(wdw_neg)})
    with pytest.raises(ValueError, match='Negative values'):
        tasks.gep_calculation(p)
    assert prior_csv.read_text(encoding='utf-8') == 'SENTINEL_PRIOR_OUTPUT\n'


def test_cache_fingerprint_includes_code_and_country_mapping_and_no_unused_constant(tmp_path):
    assert not hasattr(gr, 'ACCEPTED_2026_12_RECHARGE_SHA256')
    f1 = Path(os.path.join(tmp_path, 'in1.csv'))
    f1.write_text('a,b\n1,2\n', encoding='utf-8')
    c1 = _canonical_250_countries()
    c2 = c1.copy()
    c2.loc[0, 'iso3_r250_name'] = 'Modified Country Name'

    fp1 = tasks._input_fingerprint({'y': 2019}, {'in1': str(f1)}, c1, extra_mappings={'m': {'A': 'AAA'}})
    fp2 = tasks._input_fingerprint({'y': 2019}, {'in1': str(f1)}, c2, extra_mappings={'m': {'A': 'AAA'}})
    fp3 = tasks._input_fingerprint({'y': 2019}, {'in1': str(f1)}, c1, extra_mappings={'m': {'A': 'BBB'}})
    assert 'functions_py' in fp1['files'] and 'tasks_py' in fp1['files']
    assert fp1['mapping_sha256'] != fp2['mapping_sha256']
    assert fp1['mapping_sha256'] != fp3['mapping_sha256']
