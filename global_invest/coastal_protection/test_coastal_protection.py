"""Unit tests for coastal_protection's valuation steps.

Each function is pinned on a hand-built table small enough that the expected number is written
out in the assertion: the source reader's clean-up, the two component aggregations with their
split-country handling, the combination, and the country join. The task module's workbook
reader is pinned on a workbook written into tmp_path. The coral deflation is a scalar from the
shared utilities.usd_deflation_factor, pinned in global_invest_tests/test_currency_conversion.py.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from global_invest.coastal_protection import coastal_protection_functions as cpf
from global_invest.coastal_protection import coastal_protection_tasks as cpt


def _configured_base_data_path(parameter):
    """The base_data file an es_parameters row names, found the way the task finds it."""
    import tempfile
    import hazelbean as hb
    params = pd.read_csv(os.path.join(os.path.dirname(cpf.__file__), '..', 'input_template',
                                      'es_parameters.csv'), encoding='utf-8-sig')
    value = params.loc[params['parameter'] == parameter, 'value'].iloc[0]
    project = hb.ProjectFlow(project_dir=os.path.join(tempfile.mkdtemp(), 'anchors'))
    return os.path.join(project.base_data_dir, value)

# The r264 correspondence, with AAA split into two sub-regions that share the country's NAME.
# The coral table is keyed on name, so both rows match it; the mangrove table is keyed on label,
# so each row matches its own sub-region.
COUNTRIES = pd.DataFrame({
    'ee_r264_id': [1, 2, 3, 4],
    'iso3_r250_id': [10, 20, 30, 10],
    'ee_r264_label': ['AAA', 'BBB', 'CCC', 'Z01'],
    'iso3_r250_label': ['AAA', 'BBB', 'CCC', 'AAA'],
    'ee_r264_name': ['Aaaland', 'Bbbland', 'Cccland', 'Aaaland'],
    'iso3_r250_name': ['Aaaland', 'Bbbland', 'Cccland', 'Aaaland'],
    'continent': ['Africa', 'Asia', 'Europe', 'Africa'],
    'region_un': ['Africa', 'Asia', 'Europe', 'Africa'],
    'region_wb': ['SSA', 'EAP', 'ECA', 'SSA'],
    'income_grp': ['5. Low income', '3. Upper middle income', '1. High income: OECD', '5. Low income'],
    'subregion': ['Western Africa', 'Eastern Asia', 'Western Europe', 'Western Africa'],
})

def test_mangrove_value_is_computed_from_area_and_price_not_read():
    """The workbook publishes a finished value, but it also carries what that value is made of.
    Computing it is what would let a disagreement with the published column surface."""
    raw = pd.DataFrame({
        'countrycode': ['AAA', 'BBB', 'CCC'],
        'countryname': ['Aaaland', 'Bbbland', 'Cccland'],
        'mangrove_ha': [10.0, 20.0, np.nan],
        'value_per_ha_2019': [10.0, 10.0, 10.0],
        'annual_value_2019': [100.0, 199.0, 50.0],
        'year': [2019.0, 2019.0, 2019.0],
    })
    out = cpf.clean_mangrove_values(raw).set_index('ee_r264_label')
    assert out.loc['AAA', 'Value'] == 100.0
    assert out.loc['BBB', 'Value'] == 200.0          # ours, not the published 199
    assert out.loc['BBB', 'Value_published'] == 199.0
    assert pd.isna(out.loc['CCC', 'Value'])          # no area is not no protection
    assert out['year'].dtype.kind == 'i'


def test_mangrove_gep_sums_a_split_country_into_one_row():
    mangrove = pd.DataFrame({
        'ee_r264_label': ['AAA', 'Z01', 'BBB', 'ZZZ'],
        'year': [2019, 2019, 2019, 2019],
        'Value': [100.0, 40.0, 250.0, 999.0],
    })
    out = cpf.mangrove_gep_by_country(COUNTRIES, mangrove).set_index('iso3_r250_label')
    assert out.loc['AAA', 'coastal_protection_gep_mangrove'] == 140.0   # 100 + 40, one row
    assert out.loc['BBB', 'coastal_protection_gep_mangrove'] == 250.0
    assert 'ZZZ' not in out.index          # not in the correspondence, dropped by the inner join
    assert len(out) == 2                   # CCC has no mangrove row at all


def test_coral_reef_gep_deflates_to_the_base_year_and_counts_a_split_country_once():
    coral = pd.DataFrame({
        'ee_r264_name': ['Aaaland', 'Bbbland'],
        'coral_reef_value': [100.0, 50.0],
        'year': [2011, 2011],
    })
    out = cpf.coral_reef_gep_by_country(COUNTRIES, coral, 1.21, base_year=2019)

    assert out['year'].unique().tolist() == [2019]        # the 2011 rows do not survive
    values = out.set_index('iso3_r250_label')['coastal_protection_gep_coral_reef']
    # Aaaland matches both AAA and its sub-region Z01; the de-duplication leaves one row. The
    # factor is a scalar, so every country shares it.
    assert np.isclose(values.loc['AAA'], 121.0)           # 100 x 1.21
    assert np.isclose(values.loc['BBB'], 60.5)            # 50 x 1.21
    assert len(out) == 2


def test_coral_values_are_summed_from_study_units_and_a_zero_sum_country_is_dropped():
    """Units sum to their country, a missing unit beside a valued one leaves the measured sum,
    a country whose units sum to zero is dropped as the authors' country table drops it, and a
    country whose units all carry no value stays missing."""
    units = pd.DataFrame({
        cpf.CORAL_REEF_UNIT_COUNTRY_COLUMN: ['Aaaland', 'Aaaland', 'Aaaland', 'Bbbland', 'Bbbland',
                                             'Cccland'],
        cpf.CORAL_REEF_UNIT_VALUE_COLUMN: [100.0, 25.0, np.nan, 0.0, 0.0, np.nan],
    })
    out = cpf.coral_reef_values_from_study_units(units).set_index('ee_r264_name')

    assert out.loc['Aaaland', 'coral_reef_value'] == 125.0
    assert 'Bbbland' not in out.index                       # zero sum: no row, so missing
    assert np.isnan(out.loc['Cccland', 'coral_reef_value'])  # no value is not zero
    assert out['year'].tolist() == [cpf.CORAL_REEF_VALUE_YEAR] * 2


def test_a_valued_coral_name_the_correspondence_does_not_spell_is_refused():
    """The coral table joins on name, so a valued name the correspondence spells differently
    would drop the country without a trace."""
    coral = pd.DataFrame({'ee_r264_name': ['Aaaland', 'Nowhereland'],
                          'coral_reef_value': [100.0, 5.0], 'year': [2011, 2011]})
    with pytest.raises(ValueError, match='Nowhereland'):
        cpf.coral_reef_gep_by_country(COUNTRIES, coral, 1.0)


def test_combine_coastal_components_adds_them_and_keeps_a_country_present_in_only_one():
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB'], 'year': [2019, 2019],
                             'coastal_protection_gep_mangrove': [140.0, 250.0]})
    coral = pd.DataFrame({'iso3_r250_label': ['AAA', 'CCC'], 'year': [2019, 2019],
                          'coastal_protection_gep_coral_reef': [121.0, 7.0]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')

    assert out.loc['AAA', 'coastal_protection_gep'] == 261.0     # both components
    assert out.loc['BBB', 'coastal_protection_gep'] == 250.0     # mangrove only, coral missing
    assert np.isnan(out.loc['BBB', 'coastal_protection_gep_coral_reef'])
    assert out.loc['CCC', 'coastal_protection_gep'] == 7.0       # coral only, mangrove missing
    assert np.isnan(out.loc['CCC', 'coastal_protection_gep_mangrove'])
    assert out['Value'].tolist() == out['coastal_protection_gep'].tolist()


def test_combine_coastal_components_reports_a_known_component_beside_a_missing_one():
    """A country whose coral component arrives missing keeps its measured mangrove component as
    the known-component total -- an explicit lower bound -- while the both-components column
    stays missing and the coverage label names the one component the total covers."""
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                             'coastal_protection_gep_mangrove': [140.0]})
    coral = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                          'coastal_protection_gep_coral_reef': [np.nan]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')

    assert out.loc['AAA', 'coastal_protection_gep'] == 140.0
    assert out.loc['AAA', 'coastal_protection_gep_mangrove'] == 140.0
    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_both_components'])
    assert out.loc['AAA', cpf.COVERAGE_COLUMN] == 'mangrove protection only'


def test_attach_country_attributes_gives_one_row_per_country():
    gep = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB'], 'year': [2019, 2019],
                        'coastal_protection_gep': [261.0, 250.0]})
    out = cpf.attach_country_attributes(gep, COUNTRIES)

    # AAA has two r264 rows; joining against the correspondence uncollapsed would give three rows.
    assert len(out) == 2
    assert out.set_index('iso3_r250_label').loc['AAA', 'ee_r264_id'] == 1
    assert out.set_index('iso3_r250_label').loc['BBB', 'continent'] == 'Asia'
    assert 'geometry' not in out.columns


def test_the_currency_years_that_define_the_deflator_span_are_pinned():
    # The coral table is 2011 USD and the service reports 2019; the shared CPI factor spans them.
    assert cpf.CORAL_REEF_VALUE_YEAR == 2011
    assert cpf.COASTAL_PROTECTION_BASE_YEAR == 2019


def test_task_reader_cleans_the_mangrove_workbook(tmp_path):
    path = str(tmp_path / 'mangroves.xlsx')
    pd.DataFrame({'countrycode': ['AAA'], 'countryname': ['Aaaland'],
                  'mangrove_ha': [10.0], 'value_per_ha_2019': [10.0],
                  'annual_value_2019': [100.0], 'year': [2019.0]}).to_excel(
        path, sheet_name=cpt.SOURCE_SHEET_NAME, index=False)
    out = cpt.read_mangrove_values(path)
    assert out['ee_r264_label'].tolist() == ['AAA']
    assert out['Value'].tolist() == [100.0]
    assert out['year'].dtype.kind == 'i'


def test_es_config_row_hydrates_coastal_protection(tmp_path):
    from global_invest import utilities
    p = SimpleNamespace()
    p.input_dir = str(tmp_path / 'input')
    p.get_path = lambda *a, **k: '/resolved/' + '/'.join(a)
    utilities.hydrate_es_config(p, 'coastal_protection', log=lambda *a: None)
    assert p.gep_base_year == cpf.COASTAL_PROTECTION_BASE_YEAR
    assert p.gep_quantity_input_path.endswith('data_mangroves_2019.xlsx')


def test_unrated_positive_area_sums_to_missing_not_zero():
    """Positive mangrove area with no rate is an unknown value, and the per-country sum must say
    so rather than publish 0.0: 27 real countries in the source, with 1,529,289 ha between them,
    are in this shape."""
    df_raw = pd.DataFrame({
        'countrycode': ['AAA', 'AAA'], 'year': [2019, 2019],
        'mangrove_ha': [100.0, 50.0], 'value_per_ha_2019': [np.nan, np.nan],
        'annual_value_2019': [np.nan, np.nan]})
    cleaned = cpf.clean_mangrove_values(df_raw)
    out = cpf.mangrove_gep_by_country(COUNTRIES, cleaned).set_index('iso3_r250_label')

    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_mangrove'])


def test_zero_area_is_a_measured_zero_even_with_no_rate():
    """Zero habitat earns zero whatever a hectare would have been worth, so 0 x missing is a
    measured zero, not an unknown (landlocked rows arrive exactly like this)."""
    df_raw = pd.DataFrame({
        'countrycode': ['AAA'], 'year': [2019],
        'mangrove_ha': [0.0], 'value_per_ha_2019': [np.nan], 'annual_value_2019': [np.nan]})
    cleaned = cpf.clean_mangrove_values(df_raw)
    out = cpf.mangrove_gep_by_country(COUNTRIES, cleaned).set_index('iso3_r250_label')

    assert out.loc['AAA', 'coastal_protection_gep_mangrove'] == 0.0


def test_missing_area_stays_missing():
    """A row with no area at all (the source's Taiwan row) is an unknown, not a zero."""
    df_raw = pd.DataFrame({
        'countrycode': ['AAA'], 'year': [2019],
        'mangrove_ha': [np.nan], 'value_per_ha_2019': [np.nan], 'annual_value_2019': [np.nan]})
    cleaned = cpf.clean_mangrove_values(df_raw)
    out = cpf.mangrove_gep_by_country(COUNTRIES, cleaned).set_index('iso3_r250_label')

    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_mangrove'])


def test_partial_observation_sums_the_measured_rows_alone_and_is_not_complete():
    """A split country with one rated and one unrated sub-region keeps the measured part: the
    sum is a lower bound carried by min_count=1, not a missing value -- and through the
    combine the both-components column stays missing and the label calls the mangrove
    component partial. No real country is in this shape today; the rule is pinned so one can
    be."""
    df_raw = pd.DataFrame({
        'countrycode': ['AAA', 'Z01'], 'year': [2019, 2019],
        'mangrove_ha': [100.0, 50.0], 'value_per_ha_2019': [2.0, np.nan],
        'annual_value_2019': [np.nan, np.nan]})
    cleaned = cpf.clean_mangrove_values(df_raw)
    mang = cpf.mangrove_gep_by_country(COUNTRIES, cleaned)
    assert mang.set_index('iso3_r250_label').loc['AAA', 'coastal_protection_gep_mangrove'] == 200.0

    coral = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                          'coastal_protection_gep_coral_reef': [7.0]})
    out = cpf.combine_coastal_components(mang, coral).set_index('iso3_r250_label')
    assert out.loc['AAA', 'coastal_protection_gep'] == 207.0
    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_both_components'])
    assert out.loc['AAA', cpf.COVERAGE_COLUMN] == 'partial mangrove and coral protection'


def test_a_missing_area_row_blocks_the_both_components_total():
    """A country with one measured row and one no-area row is partially observed: the known
    components stand, the both-components column does not."""
    df_raw = pd.DataFrame({
        'countrycode': ['AAA', 'Z01'], 'year': [2019, 2019],
        'mangrove_ha': [100.0, np.nan], 'value_per_ha_2019': [2.0, np.nan],
        'annual_value_2019': [np.nan, np.nan]})
    cleaned = cpf.clean_mangrove_values(df_raw)
    mang = cpf.mangrove_gep_by_country(COUNTRIES, cleaned)
    coral = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                          'coastal_protection_gep_coral_reef': [7.0]})
    out = cpf.combine_coastal_components(mang, coral).set_index('iso3_r250_label')
    assert out.loc['AAA', 'coastal_protection_gep'] == 207.0
    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_both_components'])
    assert out.loc['AAA', cpf.COVERAGE_COLUMN] == 'partial mangrove and coral protection'


def test_combine_distinguishes_every_observation_case():
    """One frame per observation case: both measured, coral absent, mangrove unknown, nothing
    measured, a reported zero mangrove with coral absent, and reported zeros in both -- the two
    totals, the component columns and the coverage label separate them."""
    mangrove = pd.DataFrame({
        'iso3_r250_label': ['A', 'B', 'C', 'D', 'E', 'F'], 'year': [2019] * 6,
        'coastal_protection_gep_mangrove': [10.0, 5.0, np.nan, np.nan, 0.0, 0.0]})
    coral = pd.DataFrame({
        'iso3_r250_label': ['A', 'C', 'F'], 'year': [2019] * 3,
        'coastal_protection_gep_coral_reef': [7.0, 3.0, 0.0]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')
    both, label = 'coastal_protection_gep_both_components', cpf.COVERAGE_COLUMN

    assert out.loc['A', 'coastal_protection_gep'] == 17.0
    assert out.loc['A', both] == 17.0
    assert out.loc['A', label] == 'mangrove and coral protection'
    assert out.loc['B', 'coastal_protection_gep'] == 5.0          # coral absent beside measured
    assert np.isnan(out.loc['B', 'coastal_protection_gep_coral_reef'])
    assert np.isnan(out.loc['B', both])
    assert out.loc['B', label] == 'mangrove protection only'
    assert out.loc['C', 'coastal_protection_gep'] == 3.0          # known-component lower bound
    assert np.isnan(out.loc['C', 'coastal_protection_gep_mangrove'])
    assert np.isnan(out.loc['C', both])
    assert out.loc['C', label] == 'coral protection only'
    assert np.isnan(out.loc['D', 'coastal_protection_gep'])       # nothing measured
    assert np.isnan(out.loc['D', both])
    assert pd.isna(out.loc['D', label])
    assert out.loc['E', 'coastal_protection_gep'] == 0.0          # reported zero, coral absent
    assert out.loc['E', 'coastal_protection_gep_mangrove'] == 0.0
    assert np.isnan(out.loc['E', both])
    assert out.loc['E', label] == 'mangrove protection only'
    assert out.loc['F', 'coastal_protection_gep'] == 0.0          # reported zeros in both
    assert out.loc['F', both] == 0.0
    assert out.loc['F', label] == 'mangrove and coral protection'


def test_a_carried_missing_coral_row_is_unknown_not_absent():
    """A coral row whose value the table carries as missing is an unknown, not an absence:
    the component stays missing, the total is the measured mangrove alone (a lower bound), the
    both-components column stays missing and the label names the mangrove component alone."""
    coral_raw = pd.DataFrame({'ee_r264_name': ['Aaaland'], 'coral_reef_value': [np.nan],
                              'year': [2010]})
    coral = cpf.coral_reef_gep_by_country(COUNTRIES, coral_raw, 1.1, base_year=2019)
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                             'coastal_protection_gep_mangrove': [140.0],
                             'mangrove_fully_measured': [True]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')
    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_coral_reef'])
    assert out.loc['AAA', 'coastal_protection_gep'] == 140.0
    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_both_components'])
    assert out.loc['AAA', cpf.COVERAGE_COLUMN] == 'mangrove protection only'


def test_partial_coral_observation_keeps_the_measured_sum_and_is_labelled_partial():
    """One valued and one missing coral row for the same country: the measured sum stands, the
    both-components column does not, and the label calls the coral component partial (no real
    country is in this shape today; the table is clean)."""
    coral_raw = pd.DataFrame({'ee_r264_name': ['Aaaland', 'Aaaland'],
                              'coral_reef_value': [100.0, np.nan], 'year': [2010, 2010]})
    coral = cpf.coral_reef_gep_by_country(COUNTRIES, coral_raw, 1.0, base_year=2019)
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                             'coastal_protection_gep_mangrove': [140.0],
                             'mangrove_fully_measured': [True]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')
    assert out.loc['AAA', 'coastal_protection_gep_coral_reef'] == 100.0
    assert out.loc['AAA', 'coastal_protection_gep'] == 240.0
    assert np.isnan(out.loc['AAA', 'coastal_protection_gep_both_components'])
    assert out.loc['AAA', cpf.COVERAGE_COLUMN] == 'mangrove and partial coral protection'


def test_an_excluded_country_is_missing_with_or_without_coral_and_a_true_zero_stays_zero():
    """The mangrove source removed some countries from its analysis and its processing writes
    them zero area. Listed, their mangrove component is missing in every shape they arrive in:
    a zero row beside coral (EGY, 'coral protection only'), a zero row with no coral (GNB,
    nothing known and no label), and no mangrove row beside coral (COK). An unlisted zero-area
    country stays a measured zero."""
    mangrove = pd.DataFrame({
        'iso3_r250_label': ['EGY', 'GNB', 'ZRO'], 'year': [2019] * 3,
        'coastal_protection_gep_mangrove': [0.0, 0.0, 0.0],
        'mangrove_fully_measured': [True] * 3})
    coral = pd.DataFrame({
        'iso3_r250_label': ['EGY', 'COK'], 'year': [2019, 2019],
        'coastal_protection_gep_coral_reef': [7.0, 3.0],
        'coral_fully_measured': [True, True]})
    out = cpf.combine_coastal_components(
        mangrove, coral, mangrove_excluded_labels=['EGY', 'GNB', 'COK']).set_index('iso3_r250_label')

    assert np.isnan(out.loc['EGY', 'coastal_protection_gep_mangrove'])
    assert out.loc['EGY', 'coastal_protection_gep_coral_reef'] == 7.0
    assert out.loc['EGY', 'coastal_protection_gep'] == 7.0          # known-component lower bound
    assert np.isnan(out.loc['EGY', 'coastal_protection_gep_both_components'])
    assert out.loc['EGY', cpf.COVERAGE_COLUMN] == 'coral protection only'
    for column in ['coastal_protection_gep_mangrove', 'coastal_protection_gep_coral_reef',
                   'coastal_protection_gep', 'coastal_protection_gep_both_components']:
        assert np.isnan(out.loc['GNB', column]), column            # nothing known, not $0
    assert pd.isna(out.loc['GNB', cpf.COVERAGE_COLUMN])
    assert np.isnan(out.loc['COK', 'coastal_protection_gep_mangrove'])
    assert out.loc['COK', 'coastal_protection_gep'] == 3.0
    assert np.isnan(out.loc['COK', 'coastal_protection_gep_both_components'])
    assert out.loc['COK', cpf.COVERAGE_COLUMN] == 'coral protection only'
    assert out.loc['ZRO', 'coastal_protection_gep'] == 0.0           # unlisted: measured zero
    assert out.loc['ZRO', 'coastal_protection_gep_mangrove'] == 0.0
    assert out.loc['ZRO', cpf.COVERAGE_COLUMN] == 'mangrove protection only'


def test_an_exclusion_list_naming_a_valued_country_is_refused():
    """A list written for another table version must fail, not blank a measured value."""
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                             'coastal_protection_gep_mangrove': [140.0]})
    coral = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                          'coastal_protection_gep_coral_reef': [1.0]})
    with pytest.raises(ValueError, match='positive value'):
        cpf.combine_coastal_components(mangrove, coral, mangrove_excluded_labels=['AAA'])


def test_the_staged_exclusion_list_is_the_reports_six_geospatial_errors():
    """The six countries Building Coastal Resilience with Mangroves (World Bank 2024, Appendix 1,
    Data Cleaning items 3 and 4) removed for a bug in the geospatial analysis. The 18 removed for
    holding under 100 ha (items 1 and 2) are a setting of their own."""
    path = _configured_base_data_path('coastal_protection_mangrove_excluded_path')
    if not os.path.exists(path):
        pytest.skip('the mangrove exclusion list is not staged on this machine')
    listed = pd.read_csv(path, encoding='utf-8-sig')
    assert sorted(listed['iso3_r250_label']) == ['COD', 'EGY', 'GNB', 'HKG', 'IRN', 'VCT']
    assert sorted(listed['data_cleaning_item'].unique()) == [3, 4]


def test_the_small_area_exclusions_are_the_reports_18_and_cost_no_known_value():
    """The 18 countries the same appendix removed for holding under 100 ha (items 1 and 2) were not
    estimated: their zero mangrove row becomes missing and a coral value beside it stays."""
    params = pd.read_csv(os.path.join(os.path.dirname(cpf.__file__), '..', 'input_template',
                                      'es_parameters.csv'), encoding='utf-8-sig')
    value = params.loc[params['parameter'] == 'coastal_protection_mangrove_small_area_excluded', 'value']
    listed = json.loads(value.iloc[0])
    assert listed == ['ABW', 'AIA', 'ASM', 'BHR', 'BMU', 'BRB', 'COK', 'COM', 'DMA', 'GUM', 'KNA', 'MAF',
                      'MDV', 'MHL', 'STP', 'TUV', 'VGB', 'WLF']
    mangrove = pd.DataFrame({'iso3_r250_label': ['ABW', 'MDV', 'AUT'], 'year': [2019] * 3,
                             'coastal_protection_gep_mangrove': [0.0] * 3, 'mangrove_fully_measured': [True] * 3})
    coral = pd.DataFrame({'iso3_r250_label': ['MDV'], 'year': [2019],
                          'coastal_protection_gep_coral_reef': [7.0], 'coral_fully_measured': [True]})
    out = cpf.combine_coastal_components(
        mangrove, coral, mangrove_excluded_labels=listed).set_index('iso3_r250_label')
    assert out['coastal_protection_gep_mangrove'].isna().to_dict() == {'ABW': True, 'MDV': True, 'AUT': False}
    assert np.isnan(out.loc['ABW', 'coastal_protection_gep']) and pd.isna(out.loc['ABW', cpf.COVERAGE_COLUMN])
    assert out.loc['MDV', 'coastal_protection_gep'] == 7.0
    assert out.loc['MDV', cpf.COVERAGE_COLUMN] == 'coral protection only'
    assert out['coastal_protection_gep_both_components'].isna().all()
    assert out.loc['AUT', 'coastal_protection_gep'] == 0.0


def test_annual_cpi_deflation_factor_computes_ratio_and_guards_inputs():
    """annual_cpi_deflation_factor returns to_year/from_year from year,cpi_u and refuses bad input."""
    cpi = pd.DataFrame({'year': [2011, 2019], 'cpi_u': [200.0, 250.0]})
    assert np.isclose(cpf.annual_cpi_deflation_factor(cpi, 2011, 2019), 1.25)
    with pytest.raises(KeyError):
        cpf.annual_cpi_deflation_factor(cpi, 2010, 2019)
    with pytest.raises(KeyError):
        cpf.annual_cpi_deflation_factor(cpi.rename(columns={'cpi_u': 'CPIAUCSL'}), 2011, 2019)
    with pytest.raises(ValueError):
        cpf.annual_cpi_deflation_factor(pd.DataFrame({'year': [2011, 2011], 'cpi_u': [200.0, 250.0]}), 2011, 2019)


def test_coral_study_units_select_bcd50_never_fall_back_to_bc_and_preserve_missing():
    """When both BC_USD11 and BCD50_USD1 are present, aggregation uses BCD50_USD1 only,
    preserves NaN/zero-sum countries as missing, and raises KeyError if BCD50_USD1 is absent."""
    units = pd.DataFrame({
        cpf.CORAL_REEF_UNIT_COUNTRY_COLUMN: ['Alpha', 'Alpha', 'Beta', 'Gamma', 'Delta'],
        'BC_USD11': [1000.0, 500.0, 200.0, 300.0, 400.0],
        'BCD50_USD1': [100.0, 25.0, 0.0, np.nan, 40.0],
    })
    assert cpf.CORAL_REEF_UNIT_VALUE_COLUMN == 'BCD50_USD1'
    out = cpf.coral_reef_values_from_study_units(units).set_index('ee_r264_name')
    assert sorted(out.index) == ['Alpha', 'Delta', 'Gamma']
    assert 'Beta' not in out.index
    assert np.isclose(out.loc['Alpha', 'coral_reef_value'], 125.0)
    assert np.isclose(out.loc['Delta', 'coral_reef_value'], 40.0)
    assert pd.isna(out.loc['Gamma', 'coral_reef_value'])
    assert (out['year'] == cpf.CORAL_REEF_VALUE_YEAR).all()

    with pytest.raises(KeyError, match='BCD50_USD1'):
        cpf.coral_reef_values_from_study_units(units.drop(columns=['BCD50_USD1']))


def test_coral_cpi_factor_applies_once_without_touching_mangroves():
    """coral_reef_gep_by_country scales BCD50_USD1 by deflation_factor once; mangroves stay unscaled."""
    gdf = pd.DataFrame({'iso3_r250_label': ['AAA'], 'ee_r264_name': ['Alpha']})
    units = pd.DataFrame({
        cpf.CORAL_REEF_UNIT_COUNTRY_COLUMN: ['Alpha'],
        'BC_USD11': [999.0],
        'BCD50_USD1': [200.0],
    })
    coral_2011 = cpf.coral_reef_values_from_study_units(units)
    coral_2019 = cpf.coral_reef_gep_by_country(gdf, coral_2011, deflation_factor=1.25, base_year=2019)
    mangrove_2019 = pd.DataFrame({
        'iso3_r250_label': ['AAA'], 'year': [2019], 'coastal_protection_gep_mangrove': [500.0]
    })
    combined = cpf.combine_coastal_components(mangrove_2019, coral_2019).set_index('iso3_r250_label')
    assert np.isclose(combined.loc['AAA', 'coastal_protection_gep_coral_reef'], 250.0)
    assert np.isclose(combined.loc['AAA', 'coastal_protection_gep_mangrove'], 500.0)
    assert np.isclose(combined.loc['AAA', 'coastal_protection_gep'], 750.0)


def test_the_staged_study_units_legacy_bc_reproduce_sheet1_anchor():
    """Historical regression check: grouping BC_USD11 directly in the test reproduces legacy
    Sheet1 in all 80 countries without adding a legacy API knob to production code."""
    path = _configured_base_data_path('coastal_protection_coral_reef_path')
    if not os.path.exists(path):
        pytest.skip('the coral-reef workbook is not staged on this machine')
    units = pd.read_excel(path, sheet_name=cpt.CORAL_REEF_UNIT_SHEET_NAME, engine='openpyxl')
    authors = pd.read_excel(path, sheet_name=cpt.SOURCE_SHEET_NAME, engine='openpyxl').set_index('ee_r264_name')
    legacy = units.groupby(cpf.CORAL_REEF_UNIT_COUNTRY_COLUMN)['BC_USD11'].sum(min_count=1)
    legacy = legacy[legacy != 0]

    assert len(units) == 2529
    assert sorted(legacy.index) == sorted(authors.index) and len(legacy) == 80
    assert np.allclose(legacy.loc[authors.index], authors['coral_reef_value'], rtol=0, atol=1e-6)
    assert np.isclose(legacy.sum(), 5174939304.06, rtol=0, atol=0.01)
    assert 'BCD50_USD1' in units.columns


def test_coverage_label_names_both_one_or_neither_component():
    assert cpf.coverage_label('mangrove', 'coral') == cpf.BOTH_COMPONENTS_LABEL
    assert cpf.coverage_label(None, 'coral') == 'coral protection only'
    assert cpf.coverage_label('mangrove', np.nan) == 'mangrove protection only'
    assert cpf.coverage_label('partial mangrove', 'coral') == 'partial mangrove and coral protection'
    assert cpf.coverage_label(np.nan, None) is None


def test_an_absent_partner_stays_missing_and_known_values_pass_through_unchanged():
    """A country one table leaves out keeps that component missing: the coral table lists 80
    countries and leaves out some that have reefs, so absence is not zero protection. Measured
    values, including reported zeros, reach the output exactly as they arrived."""
    mangrove = pd.DataFrame({'iso3_r250_label': ['BTH', 'MNG', 'ZRO'], 'year': [2019] * 3,
                             'coastal_protection_gep_mangrove': [10.5, 250.25, 0.0]})
    coral = pd.DataFrame({'iso3_r250_label': ['BTH', 'COR'], 'year': [2019] * 2,
                          'coastal_protection_gep_coral_reef': [7.25, 3.5]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')

    assert out.loc['BTH', 'coastal_protection_gep_mangrove'] == 10.5
    assert out.loc['BTH', 'coastal_protection_gep_coral_reef'] == 7.25
    assert out.loc['MNG', 'coastal_protection_gep_mangrove'] == 250.25
    assert np.isnan(out.loc['MNG', 'coastal_protection_gep_coral_reef'])   # absent, not 0
    assert np.isnan(out.loc['COR', 'coastal_protection_gep_mangrove'])     # absent, not 0
    assert out.loc['COR', 'coastal_protection_gep_coral_reef'] == 3.5
    assert out.loc['ZRO', 'coastal_protection_gep_mangrove'] == 0.0        # reported zero
    assert np.isnan(out.loc['ZRO', 'coastal_protection_gep_coral_reef'])
    assert out[cpf.COVERAGE_COLUMN].to_dict() == {
        'BTH': 'mangrove and coral protection', 'MNG': 'mangrove protection only',
        'COR': 'coral protection only', 'ZRO': 'mangrove protection only'}


def test_the_coverage_label_survives_the_published_table_writer(tmp_path):
    """The label is a supporting column, so the shared column selection keeps it and the
    country-list writer carries it. A country the service never produced (CCC) and one with
    nothing measured get a missing label beside missing values, and reported zeros and missing
    components read back as written."""
    from global_invest import utilities
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA', 'BBB'], 'year': [2019] * 2,
                             'coastal_protection_gep_mangrove': [0.0, np.nan]})
    coral = pd.DataFrame({'iso3_r250_label': ['AAA'], 'year': [2019],
                          'coastal_protection_gep_coral_reef': [0.0]})
    df = cpf.attach_country_attributes(cpf.combine_coastal_components(mangrove, coral), COUNTRIES)
    df = df.drop(columns=['Value'])
    columns = utilities.published_country_columns(df, 'coastal_protection')
    assert cpf.COVERAGE_COLUMN in columns

    p = SimpleNamespace(df_countries=COUNTRIES)
    path = utilities.write_gep_by_country(p, df[columns], str(tmp_path / 'gep.csv'),
                                          log=lambda *a: None)
    out = pd.read_csv(path).set_index('iso3_r250_label')
    assert out.loc['AAA', cpf.COVERAGE_COLUMN] == 'mangrove and coral protection'
    assert out.loc['AAA', 'coastal_protection_gep_mangrove'] == 0.0
    assert out.loc['AAA', 'coastal_protection_gep_both_components'] == 0.0
    for country in ['BBB', 'CCC']:
        assert pd.isna(out.loc[country, cpf.COVERAGE_COLUMN]), country
        assert np.isnan(out.loc[country, 'coastal_protection_gep']), country


def test_normalize_coverage_column_writes_sql_null_not_text_none_to_gpkg(tmp_path):
    """Empty coverage labels after hb.df_merge serialize as SQL NULL in GeoPackage, not text 'None'."""
    import sqlite3
    import geopandas as gpd
    import hazelbean as hb
    from shapely.geometry import Point

    left = gpd.GeoDataFrame(
        {'ee_r264_id': [1, 2, 3], 'geometry': [Point(0, 0), Point(1, 1), Point(2, 2)]},
        crs='EPSG:4326',
    )
    right = pd.DataFrame({
        'ee_r264_id': [1, 2],
        cpf.COVERAGE_COLUMN: ['coral protection only', None],
    })
    merged = cpf.normalize_coverage_column(hb.df_merge(left, right, how='outer', on='ee_r264_id'))
    gpkg_path = tmp_path / 'coverage_null_check.gpkg'
    merged.to_file(gpkg_path, driver='GPKG')

    con = sqlite3.connect(gpkg_path)
    try:
        table = [
            r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'gpkg_%' AND name NOT LIKE 'rtree_%' AND name NOT LIKE 'sqlite_%'"
            )
        ][0]
        rows = con.execute(
            f'SELECT ee_r264_id, {cpf.COVERAGE_COLUMN}, typeof({cpf.COVERAGE_COLUMN}) '
            f'FROM "{table}" ORDER BY ee_r264_id'
        ).fetchall()
    finally:
        con.close()

    assert rows == [
        (1, 'coral protection only', 'text'),
        (2, None, 'null'),
        (3, None, 'null'),
    ]


# ---- Coral exposure growth: PWT11 real capital stock, with real GDP for the listed fallbacks ----

def a_growth_table(**overrides):
    rows = {'AAA': (1.2, cpf.CORAL_GROWTH_CAPITAL_SOURCE),
            'PRI': (0.9091221083004379, cpf.CORAL_GROWTH_REAL_GDP_SOURCE),
            'KIR': (np.nan, cpf.CORAL_GROWTH_MISSING_SOURCE)}
    rows.update(overrides)
    return pd.DataFrame({'iso3_r250_label': list(rows), 'source_year': 2011, 'target_year': 2019,
                         'growth_ratio': [r for r, _ in rows.values()],
                         'growth_source': [s for _, s in rows.values()]})


def test_growth_ratios_validate_and_keep_a_missing_ratio_missing():
    g = cpf.coral_exposure_growth_ratios(a_growth_table(), 2011, 2019, ['CUB', 'PRI']).set_index('iso3_r250_label')
    assert g.loc['AAA', 'growth_ratio'] == 1.2
    assert g.loc['PRI', 'growth_ratio'] < 1.0                      # Puerto Rico declined
    assert np.isnan(g.loc['KIR', 'growth_ratio'])                  # never 1 or 0


@pytest.mark.parametrize('table, message', [
    (pd.concat([a_growth_table(), a_growth_table().iloc[[0]]]), 'repeats countries'),
    (a_growth_table().assign(source_year=2010), 'not for 2011 to 2019'),
    (a_growth_table(AAA=(1.2, 'nominal GDP')), 'sources outside'),
    (a_growth_table(AAA=(1.2, cpf.CORAL_GROWTH_REAL_GDP_SOURCE)), 'outside the fallback list'),
    (a_growth_table(AAA=(0.0, cpf.CORAL_GROWTH_CAPITAL_SOURCE)), 'not finite and positive'),
    (a_growth_table(AAA=(np.inf, cpf.CORAL_GROWTH_CAPITAL_SOURCE)), 'not finite and positive'),
    (a_growth_table(KIR=(1.0, cpf.CORAL_GROWTH_MISSING_SOURCE)), 'carry a ratio'),
])
def test_growth_ratios_refuse_a_table_that_is_not_one_valid_ratio_per_country(table, message):
    with pytest.raises(ValueError, match=message):
        cpf.coral_exposure_growth_ratios(table, 2011, 2019, ['CUB', 'PRI'])


def test_growth_scales_after_the_cpi_factor_once_and_leaves_mangroves_unchanged():
    gdf = pd.DataFrame({'iso3_r250_label': ['AAA', 'PRI', 'KIR'], 'ee_r264_name': ['Alpha', 'Prico', 'Kiri']})
    units = pd.DataFrame({cpf.CORAL_REEF_UNIT_COUNTRY_COLUMN: ['Alpha', 'Prico', 'Kiri'],
                          'BCD50_USD1': [200.0, 100.0, 40.0]})
    coral = cpf.coral_reef_gep_by_country(gdf, cpf.coral_reef_values_from_study_units(units),
                                          deflation_factor=1.25, base_year=2019)
    growth = cpf.coral_exposure_growth_ratios(a_growth_table(), 2011, 2019, ['CUB', 'PRI'])
    coral = cpf.apply_coral_exposure_growth(coral, growth)
    mangrove = pd.DataFrame({'iso3_r250_label': ['AAA', 'KIR'], 'year': [2019, 2019],
                             'coastal_protection_gep_mangrove': [50.0, 7.0]})
    out = cpf.combine_coastal_components(mangrove, coral).set_index('iso3_r250_label')
    assert out.loc['AAA', 'coral_reef_value_before_growth'] == pytest.approx(250.0)   # 200 x 1.25, once
    assert out.loc['AAA', 'coastal_protection_gep_coral_reef'] == pytest.approx(300.0)  # x 1.2
    assert out.loc['PRI', 'coastal_protection_gep_coral_reef'] == pytest.approx(125.0 * 0.9091221083004379)
    assert out.loc['AAA', 'coastal_protection_gep_mangrove'] == 50.0
    # KIR has no ratio: its coral is missing with a reason, its mangrove stands alone.
    assert np.isnan(out.loc['KIR', 'coastal_protection_gep_coral_reef'])
    assert out.loc['KIR', 'coral_reef_value_before_growth'] == pytest.approx(50.0)
    assert out.loc['KIR', 'coral_exposure_growth_missing_reason'] == cpf.CORAL_GROWTH_MISSING_REASON
    assert out.loc['KIR', 'coastal_protection_gep'] == 7.0
    assert out.loc['KIR', cpf.COVERAGE_COLUMN] == 'mangrove protection only'
    assert np.isnan(out.loc['KIR', 'coastal_protection_gep_both_components'])
    assert pd.isna(out.loc['AAA', 'coral_exposure_growth_missing_reason'])


def test_a_coral_only_country_without_a_ratio_has_no_total():
    coral = pd.DataFrame({'iso3_r250_label': ['KIR'], 'year': [2019], 'coastal_protection_gep_coral_reef': [50.0]})
    growth = cpf.coral_exposure_growth_ratios(a_growth_table(), 2011, 2019, ['CUB', 'PRI'])
    out = cpf.combine_coastal_components(
        pd.DataFrame({'iso3_r250_label': pd.Series(dtype=str), 'year': pd.Series(dtype=int),
                      'coastal_protection_gep_mangrove': pd.Series(dtype=float)}),
        cpf.apply_coral_exposure_growth(coral, growth)).set_index('iso3_r250_label')
    assert np.isnan(out.loc['KIR', 'coastal_protection_gep'])
    assert pd.isna(out.loc['KIR', cpf.COVERAGE_COLUMN])


def test_a_valued_coral_country_with_no_growth_row_is_refused():
    coral = pd.DataFrame({'iso3_r250_label': ['ZZZ'], 'year': [2019], 'coastal_protection_gep_coral_reef': [5.0]})
    growth = cpf.coral_exposure_growth_ratios(a_growth_table(), 2011, 2019, ['CUB', 'PRI'])
    with pytest.raises(ValueError, match='no row in the growth table'):
        cpf.apply_coral_exposure_growth(coral, growth)


def test_the_staged_growth_table_is_the_verified_80_country_table():
    """The staged ratios: 54 capital-stock, Cuba and Puerto Rico on real GDP, 24 missing."""
    path = (os.environ.get('COASTAL_GROWTH_TEST_INPUT_PATH')
            or _configured_base_data_path('coastal_protection_coral_growth_input_path'))
    g = cpf.coral_exposure_growth_ratios(pd.read_csv(path), 2011, 2019, ['CUB', 'PRI']).set_index('iso3_r250_label')
    assert len(g) == 80
    assert g['growth_source'].value_counts().to_dict() == {
        cpf.CORAL_GROWTH_CAPITAL_SOURCE: 54, cpf.CORAL_GROWTH_MISSING_SOURCE: 24, cpf.CORAL_GROWTH_REAL_GDP_SOURCE: 2}
    assert g.loc['CUB', 'growth_ratio'] == pytest.approx(1.166848394171056, rel=1e-12)
    assert g.loc['PRI', 'growth_ratio'] == pytest.approx(0.9091221083004379, rel=1e-12)


# ---- The task: the table and map are reused only when method and inputs match ----

@pytest.fixture
def coastal_project(tmp_path, monkeypatch):
    import geopandas as gpd
    from shapely.geometry import box
    from global_invest import utilities
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    countries = pd.DataFrame({
        'ee_r264_id': [1, 2, 3], 'iso3_r250_id': [1, 2, 3],
        'ee_r264_label': ['AAA', 'PRI', 'KIR'], 'iso3_r250_label': ['AAA', 'PRI', 'KIR'],
        'ee_r264_name': ['Alpha', 'Prico', 'Kiri'], 'iso3_r250_name': ['Alpha', 'Prico', 'Kiri'],
        'continent': ['Asia'] * 3, 'region_un': ['Asia'] * 3, 'region_wb': ['EAP'] * 3,
        'income_grp': ['3. Upper middle income'] * 3, 'subregion': ['Eastern Asia'] * 3})
    gdf = gpd.GeoDataFrame(countries, geometry=[box(i, 0, i + 1, 1) for i in range(3)], crs='EPSG:4326')
    p = SimpleNamespace(run_this=1, results={}, cur_dir=str(tmp_path / 'gep_calculation'))
    os.makedirs(p.cur_dir)
    p.get_path = lambda path, *a, **k: path
    p.gdf_countries_vector_path = str(inputs / 'countries.gpkg')
    p.gdf_countries_vector_simplified_path = str(inputs / 'countries_simplified.gpkg')
    gdf.to_file(p.gdf_countries_vector_path, driver='GPKG')
    gdf[['ee_r264_id', 'geometry']].to_file(p.gdf_countries_vector_simplified_path, driver='GPKG')
    p.gep_quantity_input_path = str(inputs / 'mangroves.xlsx')
    pd.DataFrame({'countrycode': ['AAA', 'KIR'], 'year': [2019, 2019], 'mangrove_ha': [10.0, 1.0],
                  'value_per_ha_2019': [5.0, 7.0], 'annual_value_2019': [50.0, 7.0]}).to_excel(
        p.gep_quantity_input_path, sheet_name=cpt.SOURCE_SHEET_NAME, index=False)
    p.coastal_protection_coral_reef_path = str(inputs / 'coral.xlsx')
    pd.DataFrame({cpf.CORAL_REEF_UNIT_COUNTRY_COLUMN: ['Alpha', 'Prico', 'Kiri'], 'BC_USD11': [9.0] * 3,
                  'BCD50_USD1': [200.0, 100.0, 40.0]}).to_excel(
        p.coastal_protection_coral_reef_path, sheet_name=cpt.CORAL_REEF_UNIT_SHEET_NAME, index=False)
    p.coastal_protection_us_cpi_input_path = str(inputs / 'cpi.csv')
    pd.DataFrame({'year': [2011, 2019], 'cpi_u': [100.0, 125.0]}).to_csv(p.coastal_protection_us_cpi_input_path, index=False)
    p.coastal_protection_mangrove_excluded_path = str(inputs / 'excluded.csv')
    pd.DataFrame({'iso3_r250_label': []}).to_csv(p.coastal_protection_mangrove_excluded_path, index=False)
    p.coastal_protection_mangrove_small_area_excluded = []
    p.coastal_protection_coral_growth_input_path = str(inputs / 'growth.csv')
    a_growth_table().to_csv(p.coastal_protection_coral_growth_input_path, index=False)
    p.coastal_protection_coral_growth_real_gdp_fallback_labels = ['CUB', 'PRI']

    def country_paths(p, simplified='30sec'):
        p.df_countries = countries.copy()
    monkeypatch.setattr(utilities, 'hydrate_es_config', lambda *a, **k: None)
    monkeypatch.setattr(utilities, 'hydrate_es_parameters', lambda *a, **k: None)
    monkeypatch.setattr(utilities, 'initialize_country_paths', country_paths)
    return p


def _outputs(p):
    table = os.path.join(p.cur_dir, 'gep_by_country_base_year.csv')
    return table, table.replace('.csv', '.gpkg'), os.path.join(p.cur_dir, cpt.COASTAL_PROTECTION_SIGNATURE)


def _count_growth_calls(monkeypatch):
    calls, real = [], cpf.apply_coral_exposure_growth
    monkeypatch.setattr(cpf, 'apply_coral_exposure_growth', lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_the_task_publishes_growth_adjusted_coral_and_keeps_missing_coverage(coastal_project):
    cpt.gep_calculation(coastal_project)
    table = pd.read_csv(_outputs(coastal_project)[0], encoding='utf-8-sig').set_index('iso3_r250_label')
    assert table.loc['AAA', 'coastal_protection_gep'] == pytest.approx(350.0)          # 50 + 200 x 1.25 x 1.2
    assert table.loc['PRI', 'coastal_protection_gep'] == pytest.approx(125.0 * 0.9091221083004379)
    assert table.loc['KIR', 'coastal_protection_gep'] == pytest.approx(7.0)            # mangrove only
    assert table.loc['KIR', 'coral_exposure_growth_missing_reason'] == cpf.CORAL_GROWTH_MISSING_REASON
    assert os.path.exists(_outputs(coastal_project)[2])


def test_outputs_without_the_growth_signature_are_recomputed(coastal_project, monkeypatch):
    """A table and map from the CPI-only method carry no signature and are never reused."""
    cpt.gep_calculation(coastal_project)
    os.remove(_outputs(coastal_project)[2])
    calls = _count_growth_calls(monkeypatch)
    cpt.gep_calculation(coastal_project)
    assert calls


def test_unchanged_method_and_inputs_reuse_the_table_and_map(coastal_project, monkeypatch):
    cpt.gep_calculation(coastal_project)
    before = [open(f, 'rb').read() for f in _outputs(coastal_project)]
    calls = _count_growth_calls(monkeypatch)
    cpt.gep_calculation(coastal_project)
    assert not calls
    assert [open(f, 'rb').read() for f in _outputs(coastal_project)] == before


def test_a_changed_growth_table_recomputes(coastal_project, monkeypatch):
    cpt.gep_calculation(coastal_project)
    a_growth_table(AAA=(1.5, cpf.CORAL_GROWTH_CAPITAL_SOURCE)).to_csv(
        coastal_project.coastal_protection_coral_growth_input_path, index=False)
    calls = _count_growth_calls(monkeypatch)
    cpt.gep_calculation(coastal_project)
    assert calls
    table = pd.read_csv(_outputs(coastal_project)[0], encoding='utf-8-sig').set_index('iso3_r250_label')
    assert table.loc['AAA', 'coastal_protection_gep'] == pytest.approx(50.0 + 250.0 * 1.5)


def test_growth_map_carries_country_value_to_each_split_polygon(coastal_project):
    """A split map polygon inherits the country value without doubling the country table."""
    import geopandas as gpd
    from shapely.geometry import box
    p = coastal_project
    countries = gpd.read_file(p.gdf_countries_vector_path)
    extra = countries.loc[countries['iso3_r250_label'] == 'AAA'].copy()
    extra['ee_r264_id'] = 4
    extra['ee_r264_label'] = 'Z01'
    extra['geometry'] = [box(3, 0, 4, 1)]
    expanded = gpd.GeoDataFrame(pd.concat([countries, extra], ignore_index=True), crs=countries.crs)
    expanded.to_file(p.gdf_countries_vector_path, driver='GPKG')
    expanded[['ee_r264_id', 'geometry']].to_file(p.gdf_countries_vector_simplified_path, driver='GPKG')
    cpt.gep_calculation(p)
    table = pd.read_csv(_outputs(p)[0], encoding='utf-8-sig')
    mapped = gpd.read_file(_outputs(p)[1]).set_index('ee_r264_id')
    assert table['iso3_r250_label'].eq('AAA').sum() == 1
    assert mapped.loc[1, 'coastal_protection_gep'] == pytest.approx(350.0)
    assert mapped.loc[4, 'coastal_protection_gep'] == pytest.approx(350.0)
    assert len(mapped) == 4
