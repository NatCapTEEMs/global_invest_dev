"""Unit tests for renewable_energy_provision's valuation.

Every pipeline step is pinned on a hand-built table small enough that the expected number is
written out in the assertion: the IRENA aggregation, the two unit conversions, the levelized-cost
fallback order, the margin with its floor, and the missing-versus-zero rule of the country tables.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from global_invest.renewable_energy_provision import renewable_energy_provision_functions as rf


def _generation(rows):
    """An IRENA-shaped table from (ISO3, region, sub-region, resource, technology, year, GWh)."""
    return pd.DataFrame(rows, columns=['ISO3 code', 'Region', 'Sub-region', 'Group Technology',
                                       'Technology', 'Year', 'Electricity Generation (GWh)'])


def _lcoe(rows):
    return pd.DataFrame(rows, columns=['country', 'Technology', 'LCOE_usd_2019_per_kwh'])


def _price(rows):
    return pd.DataFrame(rows, columns=['Economy ISO3', 'Year', 'Price'])


def _wind(iso3, region, subregion, gwh=1.0, technology='Onshore wind energy', year=2019):
    return (iso3, region, subregion, 'Wind energy', technology, year, gwh)


def test_generation_sums_producer_types_and_keeps_subtechnologies_apart():
    df = _generation([
        _wind('DEU', 'Europe', 'Western Europe', 30.0), _wind('DEU', 'Europe', 'Western Europe', 70.0),
        _wind('DEU', 'Europe', 'Western Europe', 5.0, 'Offshore wind energy'),
        _wind('DEU', 'Europe', 'Western Europe', 999.0, year=2018),
        ('DEU', 'Europe', 'Western Europe', 'Fossil fuels', 'Coal', 2019, 500.0)])
    out = rf.generation_by_subtechnology(df, 2019).set_index('Technology')
    assert out['Electricity Generation (GWh)'].to_dict() == {
        'Onshore wind energy': 100.0, 'Offshore wind energy': 5.0}


def test_price_and_cost_reach_the_same_unit():
    """8 US cents per kWh and 0.08 USD per kWh are one number: 80,000 USD per GWh."""
    priced = rf.price_in_usd_per_gwh(_price([('AAA', 2019, 8.0), ('AAA', 2018, 5.0)]), 2019)
    assert priced['P_electricity_USD_per_GWh'].tolist() == [80000.0]
    assert 0.08 * rf.USD_PER_KWH_TO_USD_PER_GWH == 80000.0


def test_the_levelized_cost_fallback_takes_the_first_source_that_exists():
    df = _generation([
        _wind('DEU', 'Europe', 'Western Europe'), _wind('ESP', 'Europe', 'Southern Europe'),
        _wind('FRA', 'Europe', 'Western Europe'), _wind('POL', 'Europe', 'Eastern Europe'),
        _wind('CHN', 'Asia', 'Eastern Asia'), _wind('TUR', 'Asia', 'Western Asia'),
        _wind('SAU', 'Asia', 'Western Asia'), _wind('KEN', 'Africa', 'Sub-Saharan Africa'),
        _wind('RUS', 'Europe', 'Eastern Europe')])
    table = _lcoe([('Germany', 'Onshore wind energy', 0.06), ('Spain', 'Onshore wind energy', 0.05),
                   ('France', 'Onshore wind energy', 0.10), ('China', 'Onshore wind energy', 0.04),
                   ('Turkey', 'Onshore wind energy', 0.08), ('global', 'Onshore wind energy', 0.03),
                   ('Europe', 'Offshore wind energy', 0.12), ('Germany', 'Offshore wind energy', 0.11)])
    out = rf.lcoe_by_country(df, table).set_index(['Technology', 'ISO3 code'])
    cost, source = out['LCOE_USD_per_GWh'].round(6), out['lcoe_source']

    onshore = 'Onshore wind energy'
    assert (cost[onshore, 'DEU'], source[onshore, 'DEU']) == (60000.0, 'own country')
    # The median of 0.05, 0.06 and 0.10, not their mean.
    assert (cost[onshore, 'POL'], source[onshore, 'POL']) == (60000.0, 'median of 3 listed in Europe')
    # Russia is Eurasia in IRENA's grouping, so it takes Turkey's cost and not Europe's.
    assert (cost[onshore, 'RUS'], source[onshore, 'RUS']) == (80000.0, 'median of 1 listed in Eurasia')
    # The Middle East lists nobody, so its next region answers: Other Asia, which is China alone.
    assert (cost[onshore, 'SAU'], source[onshore, 'SAU']) == (40000.0, 'median of 1 listed in Other Asia')
    assert (cost[onshore, 'KEN'], source[onshore, 'KEN']) == (30000.0, 'global row')
    # A regional row beats the median of listed countries, and a country's own row beats both.
    offshore = 'Offshore wind energy'
    assert (cost[offshore, 'FRA'], source[offshore, 'FRA']) == (120000.0, 'Europe regional row')
    assert cost[offshore, 'DEU'] == 110000.0
    assert source[offshore, 'KEN'] == 'median of all rows'     # no global row for this one


def test_an_unknown_name_in_the_cost_table_stops_the_run():
    with pytest.raises(ValueError, match='Atlantis'):
        rf.lcoe_by_country(_generation([_wind('DEU', 'Europe', 'Western Europe')]),
                           _lcoe([('Atlantis', 'Onshore wind energy', 0.05)]))


def test_the_margin_is_floored_at_zero_and_a_missing_input_stays_missing():
    out = rf.renewable_energy_gep(pd.Series([100.0, 100.0, 100.0, np.nan]),
                                  pd.Series([80000.0, 50000.0, np.nan, 80000.0]),
                                  pd.Series([60000.0, 60000.0, 60000.0, 60000.0]))
    assert out.iloc[0] == 2000000.0      # 100 GWh x 20,000 USD per GWh
    assert out.iloc[1] == 0.0            # the cost is above the price
    assert out.iloc[2:].isna().all()     # no price, or no generation


def _valued():
    generation = _generation([
        _wind('DEU', 'Europe', 'Western Europe', 75.0),
        _wind('DEU', 'Europe', 'Western Europe', 25.0, 'Offshore wind energy'),
        _wind('FRA', 'Europe', 'Western Europe', 10.0),    # priced below its cost
        _wind('ESP', 'Europe', 'Southern Europe', 10.0),   # no price
        _wind('ITA', 'Europe', 'Southern Europe', 0.0),    # reports zero generation
        ('FRA', 'Europe', 'Western Europe', 'Geothermal energy', 'Geothermal energy', 2019, 2.0)])
    table = _lcoe([('global', 'Onshore wind energy', 0.06), ('global', 'Offshore wind energy', 0.10),
                   ('global', 'Geothermal energy', 0.04)])
    prices = _price([('DEU', 2019, 10.0), ('FRA', 2019, 5.0), ('ITA', 2019, 10.0)])
    return rf.valued_generation(generation, prices, table, 2019)


def test_a_resource_is_valued_at_its_generation_weighted_cost():
    """75 GWh at 0.06 and 25 GWh at 0.10 average 0.07, against a price of 0.10: 100 GWh x 30,000."""
    row = _valued().set_index(['Resource', 'iso3_r250_label']).loc[('Wind energy', 'DEU')]
    assert row['LCOE_USD_per_GWh'] == pytest.approx(70000.0)
    assert row['nat_contrib'] == pytest.approx(0.3)
    assert row['renewable_energy_provision_gep'] == pytest.approx(3000000.0)


def test_zero_and_missing_are_different_answers():
    wind = _valued().query("Resource == 'Wind energy'").set_index('iso3_r250_label')
    assert wind.loc['FRA', 'renewable_energy_provision_gep'] == 0.0
    assert wind.loc['FRA', 'nat_contrib_unfloored'] == pytest.approx(-0.2)
    assert np.isnan(wind.loc['ESP', 'renewable_energy_provision_gep'])
    assert wind.loc['ESP', 'energy_prod_GWh'] == 10.0        # still a producer
    assert np.isnan(wind.loc['ITA', 'renewable_energy_provision_gep'])


def test_a_technology_the_cost_table_does_not_carry_stops_the_run():
    """The author's code drops such a sub-technology from the weighted cost and keeps its output."""
    with pytest.raises(ValueError, match='Offshore wind energy'):
        rf.valued_generation(
            _generation([_wind('DEU', 'Europe', 'Western Europe', 5.0, 'Offshore wind energy')]),
            _price([('DEU', 2019, 10.0)]), _lcoe([('global', 'Onshore wind energy', 0.06)]), 2019)


def test_the_country_sum_keeps_an_unvalued_country_missing():
    total = rf.value_by_country(_valued()).set_index('iso3_r250_label')['renewable_energy_provision_gep']
    assert total['FRA'] == pytest.approx(20000.0)     # zero wind plus 2 GWh x 10,000
    assert np.isnan(total['ESP'])


def test_the_published_table_lists_every_country_once():
    """r264 splits large countries, and only the canonical row of each may carry its value."""
    from global_invest.renewable_energy_provision import renewable_energy_provision_tasks as rt
    p = SimpleNamespace(gep_base_year=2019, df_countries=pd.DataFrame({
        'ee_r264_id': [1, 2, 3, 4], 'iso3_r250_id': [1, 1, 2, 3],
        'ee_r264_label': ['CHN', 'CHN_HKG1', 'DEU', 'ATA'],
        'iso3_r250_label': ['CHN', 'CHN', 'DEU', 'ATA'],
        'ee_r264_name': ['China', 'China part', 'Germany', 'Antarctica'],
        'iso3_r250_name': ['China', 'China', 'Germany', 'Antarctica']}))
    values = pd.DataFrame({'iso3_r250_label': ['CHN', 'DEU'],
                           'renewable_energy_provision_gep': [5.0, 0.0]})
    table = rt.published_table(p, values).set_index('iso3_r250_label')
    assert len(table) == 3
    assert table['renewable_energy_provision_gep']['CHN'] == 5.0
    assert table['renewable_energy_provision_gep']['DEU'] == 0.0
    assert np.isnan(table['renewable_energy_provision_gep']['ATA'])
    with pytest.raises(ValueError):
        rt.published_table(p, pd.DataFrame({'iso3_r250_label': ['ZZZ'],
                                            'renewable_energy_provision_gep': [1.0]}))


def test_another_base_year_or_country_table_stops_the_reuse(tmp_path):
    """The generation and price files hold every year, so only the signature knows which year the
    tables on disk are for. Nothing is calculated."""
    from global_invest import utilities
    from global_invest.renewable_energy_provision import renewable_energy_provision_tasks as rt
    p = SimpleNamespace(gep_base_year=2019, renewable_energy_provision_lcoe_source='a note')
    for name in ('gep_quantity_input_path', 'gep_price_input_path', 'df_countries_csv_path',
                 'gdf_countries_vector_simplified_path', 'renewable_energy_provision_lcoe_input_path'):
        (tmp_path / name).write_text(name)
        setattr(p, name, str(tmp_path / name))
    output, signature_path = tmp_path / 'table.csv', str(tmp_path / 'run_signature.json')
    output.write_text('made for 2019')
    utilities.write_outputs_signature(rt.gep_calculation_signature(p), signature_path)

    def reason():
        return utilities.outputs_reuse_reason([str(output)], rt.gep_calculation_signature(p),
                                              signature_path)

    assert reason() is None
    p.renewable_energy_provision_lcoe_source = 'the same note, reworded'
    assert reason() is None
    p.gep_base_year = 2018
    assert 'gep_base_year' in reason()
    p.gep_base_year = 2019
    (tmp_path / 'df_countries_csv_path').write_text('another country list')
    assert 'df_countries_csv_path' in reason()


def test_the_settings_resolve_and_the_project_receives_the_cost_table(tmp_path):
    """The path the task takes: both settings files and the cost table seed into input/."""
    from global_invest import utilities
    from global_invest.renewable_energy_provision import renewable_energy_provision_tasks as rt
    p = SimpleNamespace(input_dir=str(tmp_path / 'input'))
    p.get_path = lambda ref, **k: str(tmp_path / 'input' / ref)
    quiet = {'log': lambda *a: None}
    utilities.hydrate_es_config(p, 'renewable_energy_provision', **quiet)
    utilities.seed_input_template(p, rt.LCOE_TABLE_REF_PATH, **quiet)
    utilities.hydrate_es_parameters(p, 'renewable_energy_provision', **quiet)
    assert p.gep_base_year == 2019
    df = pd.read_csv(p.renewable_energy_provision_lcoe_input_path)
    assert len(df) == 47
    assert set(df['country']) <= (set(rf.LCOE_COUNTRY_ISO3) | rf.LCOE_REGION_LABELS
                                  | {rf.LCOE_GLOBAL_LABEL})
