"""Unit tests for livestock_provision.

Every function the task calls is pinned on a hand-built table small enough that the expected
number is written out in the assertion: the CWoN reshape, revenue x rental rate with its
missing-not-zero rule, the product-rent check, the country join and the GLEAM feed-share lambda.
The staged CWoN tables are checked against the figure they give. The FAOSTAT helpers tested
further down are the shared utilities crop_provision uses.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from global_invest import utilities
from global_invest.livestock_provision import livestock_provision_functions as lp
from global_invest.livestock_provision import livestock_provision_tasks as lpt

# The identifier columns collapse_countries_to_r250 keeps, with one split country: r264 carries
# AAA twice (the canonical row plus a sub-region Z01) and the collapse must keep only AAA.
COUNTRIES = pd.DataFrame({
    'ee_r264_id': [1, 2, 3],
    'iso3_r250_id': [10, 20, 10],
    'ee_r264_label': ['AAA', 'BBB', 'Z01'],
    'iso3_r250_label': ['AAA', 'BBB', 'AAA'],
    'ee_r264_name': ['Aaaland', 'Bbbland', 'Aaaland North'],
    'iso3_r250_name': ['Aaaland', 'Bbbland', 'Aaaland'],
    'continent': ['Africa', 'Asia', 'Africa'],
    'region_un': ['Africa', 'Asia', 'Africa'],
    'region_wb': ['SSA', 'EAP', 'SSA'],
    'income_grp': ['5. Low income', '3. Upper middle income', '5. Low income'],
    'subregion': ['Western Africa', 'Eastern Asia', 'Western Africa'],
})


def _raw_faostat_frame():
    """Four FAOSTAT rows: one selected by item code, one by item name, one aggregate area, and
    one whose element is not gross production value. The year columns are the file's full
    Y1961..Y2022 span with a flag column beside each, because the melt reads all of them."""
    years = range(utilities.FAOSTAT_FIRST_YEAR, utilities.FAOSTAT_LAST_YEAR + 1)
    frame = pd.DataFrame({
        'Area Code': [1, 1, 2, 223],
        'Area Code (M49)': ["'010", "'010", "'020", "'223"],
        'Area': ['Aaaland', 'Aaaland', 'World', 'Turkiye'],
        'Item Code': [1017, 882, 1017, 1017],
        'Item': ['Meat of goat', 'Raw milk of cattle', 'Meat of goat', 'Meat of goat'],
        'Element Code': [57, 57, 57, 152],
        'Element': ['Gross Production Value'] * 4,
        'Unit': ['1000 USD', '1000 USD', '1000 USD', '1000 USD'],
    })
    year_columns = {}
    for year in years:
        year_columns[f'Y{year}'] = [0.0] * 4
        year_columns[f'Y{year}F'] = ['A'] * 4
    year_columns['Y1961'] = [1.0, 2.0, 3.0, 4.0]
    year_columns['Y2022'] = [5.0, 6.0, 7.0, 8.0]
    return pd.concat([frame, pd.DataFrame(year_columns)], axis=1)


def test_clean_crop_values_selects_items_by_code_or_by_name():
    out = utilities.clean_faostat_values(_raw_faostat_frame(), items=[1017, 'Raw milk of cattle'],
                                         value_column='livestock_provision_gep',
                             aggregate_areas=['World'])

    # Both Aaaland rows selected: one by code 1017, one by name. 'World' is an aggregate area
    # and area 223's row is element 152.
    assert set(out['country']) == {'Aaaland'}
    assert sorted(out['crop_code'].unique().tolist()) == [882, 1017]
    assert not [c for c in out.columns if c.endswith('F')]      # flag columns dropped
    n_years = utilities.FAOSTAT_LAST_YEAR - utilities.FAOSTAT_FIRST_YEAR + 1
    assert len(out) == 2 * n_years
    values = out.set_index(['crop_code', 'year'])['livestock_provision_gep']
    assert values.loc[(1017, 1961)] == 1.0
    assert values.loc[(882, 2022)] == 6.0
    assert values.loc[(1017, 1990)] == 0.0


def test_clean_crop_values_drops_an_item_matched_by_neither_code_nor_name():
    out = utilities.clean_faostat_values(_raw_faostat_frame(), items=[1017], value_column='livestock_provision_gep', aggregate_areas=['World'])
    assert out['crop_code'].unique().tolist() == [1017]


def test_clean_crop_values_renames_area_223_to_turkey():
    raw = _raw_faostat_frame()
    raw.loc[3, 'Element Code'] = utilities.FAOSTAT_GROSS_PRODUCTION_VALUE_ELEMENT
    out = utilities.clean_faostat_values(raw, items=[1017], value_column='livestock_provision_gep', aggregate_areas=['World'])
    assert set(out.loc[out['area_code'] == 223, 'country']) == {'Turkey'}


def test_build_rental_rate_lookup_keys_each_decade_by_its_first_year():
    raw = pd.DataFrame({
        'Order': [1, 2],
        'FAO': [1.0, 2.0],
        'ISO3': ['AAA', 'BBB'],
        'Country/territory': ['Aaaland', 'Bbbland'],
        '1961-1970': [0.30, 0.40],
        '2011-2020': [0.35, 0.45],
    })
    out = utilities.build_rental_rate_lookup(raw)
    assert sorted(out['year'].unique().tolist()) == [1961, 2011]
    assert out['FAO'].dtype.kind == 'i'
    # ISO3 is not a decade column, so it melts in and then falls out with the unparseable start.
    assert len(out) == 4
    rates = out.set_index(['FAO', 'year'])['rental_rate']
    assert rates.loc[(1, 1961)] == 0.30
    assert rates.loc[(2, 2011)] == 0.45


def test_merge_crop_with_coefs_applies_the_decade_in_force_and_leaves_uncovered_countries_missing():
    values = pd.DataFrame({
        'area_code': [1, 1, 1, 2],
        'year': [1960, 1961, 2015, 2015],
        'livestock_provision_gep': [100.0, 100.0, 200.0, 500.0],
    })
    coefs = pd.DataFrame({'FAO': [1, 1], 'year': [1961, 2011], 'rental_rate': [0.30, 0.35]})

    out = utilities.apply_rental_rates(values, coefs, 'livestock_provision_gep').set_index(['area_code', 'year'])['livestock_provision_gep']
    assert np.isnan(out.loc[(1, 1960)])          # before the first decade: no rate in force
    assert out.loc[(1, 1961)] == 30.0            # 100 x 0.30
    assert out.loc[(1, 2015)] == 70.0            # 200 x 0.35, the 2011-2020 decade
    assert pd.isna(out.loc[(2, 2015)])           # country absent from the CWoN table




def test_group_crops_then_group_countries_sum_to_the_same_total():
    item_rows = pd.DataFrame({
        'iso3_r250_id': [10, 10, 20, 10],
        'iso3_r250_label': ['AAA', 'AAA', 'BBB', 'AAA'],
        'year': [2019, 2019, 2019, 2018],
        'livestock_provision_gep': [30.0, 15.0, 40.0, 1.0],
    })
    by_country = utilities.sum_items_to_country_year(item_rows, 'livestock_provision_gep')
    per_country = by_country.set_index(['iso3_r250_id', 'year'])['livestock_provision_gep']
    assert per_country.loc[(10, 2019)] == 45.0        # two items summed
    assert per_country.loc[(20, 2019)] == 40.0
    assert per_country.loc[(10, 2018)] == 1.0

    by_year = utilities.sum_countries_to_year(by_country, 'livestock_provision_gep').set_index('year')['livestock_provision_gep']
    assert by_year.loc[2019] == 85.0
    assert by_year.loc[2018] == 1.0


def test_a_country_with_no_valued_item_is_missing_not_zero():
    # Antigua-like: gross value but no rental rate, so no item carries a value. A bare sum
    # would publish such countries as zeros. They are missing.
    item_rows = pd.DataFrame({
        'iso3_r250_id': [10, 10, 30, 30, 40],
        'year': [2019] * 5,
        'livestock_provision_gep': [30.0, np.nan, np.nan, np.nan, 0.0],
        'gross_production_value': [300.0, 50.0, 80.0, np.nan, 10.0],
    })
    by_country = utilities.sum_items_to_country_year(item_rows, 'livestock_provision_gep')
    per_country = by_country.set_index('iso3_r250_id')['livestock_provision_gep']
    assert per_country.loc[10] == 30.0
    assert pd.isna(per_country.loc[30])            # no valued item: missing, not zero
    assert per_country.loc[40] == 0.0              # a valued zero stays a zero


def test_the_feed_share_applies_to_gross_value_the_rental_rate_never_touched():
    # The feed share needs no rental rate, so a country without one keeps its feed-share value
    # when the caller passes the gross summed over every item.
    df_country_year = pd.DataFrame({
        'iso3_r250_id': [1, 2], 'year': [2019, 2019],
        'gross_production_value': [1000.0, np.nan],     # rent-valued gross only
        'gross_production_value_all': [1000.0, 400.0],  # every item's gross
        'livestock_provision_gep': [120.0, np.nan],
    })
    df_lambda = pd.DataFrame({'iso3_r250_id': [1, 2], 'lambda': [0.9, 0.5]})
    out = lp.feed_share_gep(df_country_year, df_lambda,
                            gross_column='gross_production_value_all').set_index('iso3_r250_id')
    assert out.loc[1, 'livestock_provision_gep_feed_share'] == pytest.approx(900.0)
    assert out.loc[2, 'livestock_provision_gep_feed_share'] == pytest.approx(200.0)
    assert pd.isna(out.loc[2, 'livestock_provision_gep'])


def test_normalize_m49_codes_unquotes_casts_and_maps_successors():
    df = pd.DataFrame({'area_code_M49': ["'156", "'159", "'891", "'076"], 'value': [1, 2, 3, 4]})
    out = utilities.normalize_m49_codes(df)
    assert list(out['area_code_M49']) == [156, 156, 688, 76]
    assert list(df['area_code_M49']) == ["'156", "'159", "'891", "'076"]   # input untouched


def test_every_successor_maps_to_a_different_live_code():
    """A successor mapping that pointed at itself, or at another dissolved state, would leave
    production stranded."""
    for dissolved, successor in utilities.M49_SUCCESSORS.items():
        assert dissolved != successor
        assert successor not in utilities.M49_SUCCESSORS


def test_feed_lambda_is_ecosystem_share_of_total_intake():
    rows = []
    # Two species rows for AAA: eco feed 6 (4 grass + 2 residues), total 10.
    rows.append({'iso3_r250_id': 1, 'iso3_r250_label': 'AAA', 'By-products': 0.0, 'Crop residues': 2.0,
                 'Fodder crop': 0.0, 'Grass and leaves': 1.0, 'Grains': 3.0, 'Oil seed cakes': 1.0,
                 'Other edible': 0.0, 'Other non-edible': 0.0})
    rows.append({'iso3_r250_id': 1, 'iso3_r250_label': 'AAA', 'By-products': 0.0, 'Crop residues': 0.0,
                 'Fodder crop': 0.0, 'Grass and leaves': 3.0, 'Grains': 0.0, 'Oil seed cakes': 0.0,
                 'Other edible': 0.0, 'Other non-edible': 0.0})
    # BBB: all feed from grass, lambda 1.
    rows.append({'iso3_r250_id': 2, 'iso3_r250_label': 'BBB', 'By-products': 0.0, 'Crop residues': 0.0,
                 'Fodder crop': 0.0, 'Grass and leaves': 5.0, 'Grains': 0.0, 'Oil seed cakes': 0.0,
                 'Other edible': 0.0, 'Other non-edible': 0.0})
    out = lp.feed_lambda_by_country(pd.DataFrame(rows)).set_index('iso3_r250_label')['lambda']
    assert out['AAA'] == 0.6
    assert out['BBB'] == 1.0


def test_the_feed_category_lists_are_pinned():
    assert lp.GLEAM_ECOSYSTEM_FEED_COLS == ("By-products", "Crop residues", "Fodder crop", "Grass and leaves")
    assert len(lp.GLEAM_TOTAL_FEED_COLS) == 8




def test_es_config_row_hydrates_livestock_provision(tmp_path):
    from global_invest import utilities
    p = SimpleNamespace()
    p.input_dir = str(tmp_path / 'input')
    p.get_path = lambda *a, **k: '/resolved/' + '/'.join(a)
    utilities.hydrate_es_config(p, 'livestock_provision', log=lambda *a: None)
    assert p.gep_base_year == 2019


def test_dashboard_categories_give_an_upper_bound_not_an_estimate():
    """A frame missing denominator-only categories, as one ruminant species' dashboard table is
    (no "other" categories), yields a share that is too high. The flag must say so. The union over
    species carries all eight."""
    full = pd.DataFrame([{'iso3_r250_id': 1, 'iso3_r250_label': 'AAA',
                          'By-products': 0.0, 'Crop residues': 2.0, 'Fodder crop': 0.0,
                          'Grass and leaves': 4.0, 'Grains': 3.0, 'Oil seed cakes': 1.0,
                          'Other edible': 5.0, 'Other non-edible': 5.0}])
    dashboard = full.drop(columns=['Other edible', 'Other non-edible'])

    complete = lp.feed_lambda_by_country(full).iloc[0]
    bounded = lp.feed_lambda_by_country(dashboard).iloc[0]

    assert complete['lambda'] == 0.3                     # 6 of 20
    assert bounded['lambda'] == 0.6                      # 6 of 10, the two others absent
    assert bounded['lambda'] > complete['lambda']        # biased upward, hence a bound
    assert bool(complete['lambda_is_upper_bound']) is False
    assert bool(bounded['lambda_is_upper_bound']) is True


def test_missing_an_ecosystem_category_raises_rather_than_understating():
    """An absent numerator category cannot be bounded in either direction."""
    df = pd.DataFrame([{'iso3_r250_id': 1, 'iso3_r250_label': 'AAA', 'By-products': 1.0,
                        'Crop residues': 1.0, 'Grains': 1.0}])       # no Fodder crop, no Grass
    with pytest.raises(ValueError, match='numerator'):
        lp.feed_lambda_by_country(df)


def test_the_two_species_layouts_together_cover_all_eight_categories():
    """The dashboard shows a different subset per species. Ruminants carry fodder crop and no
    "other" categories; chickens and pigs carry the two "other" categories and no fodder crop.
    Neither alone is the full set, and their union is, which is why a harvest across species
    yields an estimate rather than a bound."""
    ruminant = set(lp.GLEAM_RUMINANT_FEED_COLS)
    monogastric = set(lp.GLEAM_MONOGASTRIC_FEED_COLS)
    assert ruminant | monogastric == set(lp.GLEAM_TOTAL_FEED_COLS)
    assert ruminant != set(lp.GLEAM_TOTAL_FEED_COLS)
    assert monogastric != set(lp.GLEAM_TOTAL_FEED_COLS)
    assert {'Other edible', 'Other non-edible'} <= monogastric
    assert 'Fodder crop' in ruminant and 'Fodder crop' not in monogastric


def test_the_harvested_dashboard_table_gives_an_estimate_not_a_bound():
    """The file harvested from the dashboard carries all eight categories, so the share it
    yields is flagged as an estimate."""
    # Located the way a run locates it, from the base-data root rather than from one machine's
    # layout. A literal path passes here and silently skips everywhere else, which reads as a
    # green test on a machine where nothing was checked.
    import os
    import hazelbean as hb
    # A bare ProjectFlow only resolves its dirs (creates nothing); its base_data_dir is
    # the same root a run uses. hb.config path globals are deprecated and never read.
    root = hb.ProjectFlow().base_data_dir
    reference = os.path.join('global_invest', 'livestock_provision', 'gleam3_dmi_dashboard.psv')
    path = os.path.join(root, reference) if os.path.exists(os.path.join(root, reference)) else None
    if path is None:
        import pytest
        pytest.skip('the harvested dashboard table is not in this machine\'s base data')
    raw = pd.read_csv(path, sep='|')
    assert set(lp.GLEAM_TOTAL_FEED_COLS) <= set(raw.columns)
    countries = pd.DataFrame({'iso3_r250_label': ['FRA'], 'iso3_r250_id': [250]})
    cleaned, _ = lp.clean_gleam_dashboard_intake(raw, countries)
    out = lp.feed_lambda_by_country(cleaned)
    assert bool(out['lambda_is_upper_bound'].iloc[0]) is False
    assert 0.0 <= out['lambda'].iloc[0] <= 1.0


def test_feed_share_attribution_runs_beside_the_rental_rate_not_instead_of_it():
    # The account's headline is the authors' method, CWoN revenue times the CWoN land rental rate.
    # The GLEAM feed share is a diagnostic written beside it from the same run, never in its
    # place, so the headline column must come through untouched.
    df_country_year = pd.DataFrame({
        'iso3_r250_id': [1, 2, 3],
        'year': [2019, 2019, 2019],
        'gross_production_value': [1000.0, 2000.0, 500.0],
        'livestock_provision_gep': [120.0, 240.0, 60.0],       # the rental-rate attribution
    })
    df_lambda = pd.DataFrame({
        'iso3_r250_id': [1, 2], 'lambda': [0.9, 0.5], 'lambda_is_upper_bound': [False, False]})

    out = lp.feed_share_gep(df_country_year, df_lambda).set_index('iso3_r250_id')

    assert out.loc[1, 'livestock_provision_gep_feed_share'] == pytest.approx(900.0)
    assert out.loc[2, 'livestock_provision_gep_feed_share'] == pytest.approx(1000.0)
    # The rental-rate column is untouched, so a reader can see both attributions side by side.
    assert out.loc[1, 'livestock_provision_gep'] == pytest.approx(120.0)
    # A country GLEAM does not model gets no feed-share value rather than a zero one, which would
    # say ecosystems contributed nothing to its livestock.
    assert pd.isna(out.loc[3, 'livestock_provision_gep_feed_share'])
    assert out.loc[3, 'livestock_provision_gep'] == pytest.approx(60.0)



def test_the_feed_share_reproduces_the_reference_lambda():
    """Condition 12 for this service. The reference repository commits no output -- two scripts with
    hardcoded D: paths and no data -- so there is no table to stage. What it does commit is the
    formula, in `lambda.py`, and that is short enough to state here and recompute from the same
    staged GLEAM file. Recomputing it is a check; quoting agreement would not be.

    Their lambda is the share of dry-matter intake that ecosystems grew rather than people:
    by-products, crop residues, fodder crop and grass and leaves, over that plus grains, oil seed
    cakes and the two other categories.
    """
    import os
    gleam_path = os.path.join(
        os.path.expanduser('~'), 'Files', 'base_data', 'global_invest', 'livestock_provision',
        'gleam3_dmi_dashboard.psv')
    run_path = os.path.join(
        os.path.expanduser('~'), 'Files', 'global_invest', 'projects', 'gep_livestock_provision',
        'intermediate', 'gep_calculation', 'gep_by_country_year.csv')
    if not (os.path.exists(gleam_path) and os.path.exists(run_path)):
        pytest.skip('the GLEAM table or a livestock run is not on this machine')

    ecosystem = ['By-products', 'Crop residues', 'Fodder crop', 'Grass and leaves']
    everything = ecosystem + ['Grains', 'Oil seed cakes', 'Other edible', 'Other non-edible']
    raw = pd.read_csv(gleam_path, sep='|')
    theirs = raw.groupby('country_code', dropna=False)[everything].sum().reset_index()
    theirs['reference_lambda'] = theirs[ecosystem].sum(axis=1) / theirs[everything].sum(axis=1)

    run = pd.read_csv(run_path)
    ours = run[run['year'] == 2019][['iso3_r250_label', 'feed_share']].dropna()
    joined = ours.merge(theirs[['country_code', 'reference_lambda']],
                        left_on='iso3_r250_label', right_on='country_code', how='inner')
    assert len(joined) > 150
    assert (joined['feed_share'] - joined['reference_lambda']).abs().max() < 1e-12


def _cwon_wide(rows, years, extra=None):
    frame = pd.DataFrame({'countrycode': [r[0] for r in rows], 'countryname': [r[0] for r in rows],
                          'series': ['s'] * len(rows)})
    for c, column in (extra or {}).items():
        frame[c] = column
    for i, year in enumerate(years):
        frame['YR%d' % year] = [r[1][i] for r in rows]
    return frame


def test_a_cwon_table_reshapes_to_one_row_per_country_and_year():
    wide = _cwon_wide([('AAA', [1.0, 2.0]), ('BBB', [np.nan, 4.0])], [2018, 2019])
    out = lp.cwon_series_long(wide, 'livestock_revenue').set_index(['countrycode', 'year'])
    assert out.loc[('AAA', 2019), 'livestock_revenue'] == 2.0
    assert pd.isna(out.loc[('BBB', 2018), 'livestock_revenue'])
    assert len(out) == 4


def test_the_reader_takes_the_world_banks_two_dots_as_missing(tmp_path):
    path = tmp_path / 'land_rental_rates.xlsx'
    pd.DataFrame({'countrycode': ['AAA', 'BBB'], 'countryname': ['A', 'B'], 'series': ['s', 's'],
                  'YR2019': [0.25, '..']}).to_excel(path, index=False)
    out = lpt.read_cwon_table(str(path), 'rental_rate').set_index('countrycode')
    assert out.loc['AAA', 'rental_rate'] == 0.25
    assert pd.isna(out.loc['BBB', 'rental_rate'])


def test_rent_is_revenue_times_rate_and_missing_when_either_is_missing():
    revenue = pd.DataFrame({'countrycode': ['AAA', 'BBB', 'CCC', 'DDD'], 'year': 2019,
                            'livestock_revenue': [100.0, np.nan, 50.0, 0.0]})
    rate = pd.DataFrame({'countrycode': ['AAA', 'BBB', 'DDD', 'EEE'], 'year': 2019,
                         'rental_rate': [0.2, 0.3, 0.4, 0.5]})
    out = lp.cwon_livestock_rent(revenue, rate).set_index('countrycode')['livestock_provision_gep']
    assert out['AAA'] == pytest.approx(20.0)
    assert pd.isna(out['BBB']) and pd.isna(out['CCC']) and pd.isna(out['EEE'])
    assert out['DDD'] == 0.0


def test_a_repeated_country_year_in_a_cwon_table_raises():
    revenue = pd.DataFrame({'countrycode': ['AAA', 'AAA'], 'year': 2019, 'livestock_revenue': [1.0, 2.0]})
    rate = pd.DataFrame({'countrycode': ['AAA'], 'year': 2019, 'rental_rate': [0.2]})
    with pytest.raises(ValueError):
        lp.cwon_livestock_rent(revenue, rate)


def test_the_product_rent_check_sums_products_and_keeps_all_missing_missing():
    rent = pd.DataFrame({'countrycode': ['AAA', 'BBB'], 'year': 2019,
                         'livestock_provision_gep': [30.0, np.nan]})
    products = pd.DataFrame({'countrycode': ['AAA', 'AAA', 'BBB'], 'itemcode': [1, 2, 1],
                             'item': ['milk', 'meat', 'milk'], 'year': 2019,
                             'product_rent': [10.0, 20.0, np.nan]})
    out = lp.product_rent_check(rent, products).set_index('countrycode')
    assert out.loc['AAA', 'product_rent_sum'] == 30.0 and out.loc['AAA', 'difference'] == 0.0
    assert pd.isna(out.loc['BBB', 'product_rent_sum'])


def test_cwon_codes_join_the_r250_list_once_and_an_unknown_code_is_kept():
    rent = pd.DataFrame({'countrycode': ['AAA', 'CHI'], 'year': 2019,
                         'livestock_provision_gep': [5.0, 1.0]})
    out = lp.attach_countries(rent, COUNTRIES)
    assert len(out) == 2
    assert out.loc[out['countrycode'] == 'AAA', 'iso3_r250_id'].tolist() == [10]
    assert pd.isna(out.loc[out['countrycode'] == 'CHI', 'iso3_r250_id']).all()


def test_the_staged_cwon_tables_give_the_2019_rent_and_agree_with_the_product_rents():
    import os, tempfile, hazelbean as hb
    base = os.path.join(utilities.service_data_dir(
        hb.ProjectFlow(project_dir=os.path.join(tempfile.mkdtemp(), 'anchors')),
        'livestock_provision'), 'cwon')
    revenue = lpt.read_cwon_table(os.path.join(base, 'land_pasture_revenue_total.xlsx'), 'livestock_revenue')
    rate = lpt.read_cwon_table(os.path.join(base, 'land_rental_rates.xlsx'), 'rental_rate')
    rent = lp.cwon_livestock_rent(revenue, rate)
    rent_2019 = rent[rent['year'] == 2019]['livestock_provision_gep']
    assert np.isclose(rent_2019.sum(), 92876485554.5402, rtol=0, atol=0.01)
    assert int((rent_2019 > 0).sum()) == 189 and int((rent_2019 == 0).sum()) == 0
    products = lpt.read_cwon_table(os.path.join(base, 'land_pasture_rent_cd.xlsx'), 'product_rent')
    check = lp.product_rent_check(rent, products)
    check = check[check['year'] == 2019]
    assert (check['livestock_provision_gep'].isna() == check['product_rent_sum'].isna()).all()
    assert check['difference'].abs().max() < 1e-5


# The base year's nine meats from FAOSTAT. AAA produces cattle with a price and sheep without one,
# BBB has a price and no rental rate, and 159 is FAO's China aggregate, which is no country.
M49 = {10: 'AAA', 20: 'BBB', 30: 'CCC'}
MEATS = {'944': 'cattle', '1012': 'sheep'}


def _fao_meats(rows):
    return pd.DataFrame(rows, columns=['Area Code (M49)', 'Item Code', 'Element Code', 'Unit', 'Y2019'])


FAO_MEATS = _fao_meats([
    ("'010", 944, 57, '1000 USD', 5.0), ("'010", 944, 152, '1000 Int$', 6.0),
    ("'010", 1012, 152, '1000 Int$', 2.0), ("'010", 1012, 57, '1000 USD', np.nan),
    ("'020", 944, 57, '1000 USD', 1.0), ("'020", 1012, 152, '1000 Int$', 0.0),
    ("'159", 944, 57, '1000 USD', 99.0), ("'010", 1017, 57, '1000 USD', 7.0)])
RATES = pd.DataFrame({'countrycode': ['AAA', 'CCC', 'AAA'], 'year': [2019, 2019, 2018], 'rental_rate': [0.2, 0.5, 0.9]})
PRODUCTS = pd.DataFrame({'countrycode': ['AAA', 'AAA', 'CCC', 'AAA'], 'itemcode': [882, 944, 882, 944],
                         'item': ['milk', 'cattle', 'milk', 'cattle'], 'year': [2019, 2019, 2019, 2000],
                         'product_rent': [100.0, np.nan, 40.0, 3.0]})


def test_fao_meat_values_are_dollars_and_keep_a_producer_without_a_price_as_missing():
    out = lp.fao_meat_values(FAO_MEATS, MEATS, M49, 2019).set_index(['countrycode', 'itemcode'])['gross_production_value']
    assert out[('AAA', 944)] == 5000.0                  # 5 thousand USD
    assert pd.isna(out[('AAA', 1012)])                  # produced, no price: missing, not zero
    assert out[('BBB', 944)] == 1000.0
    assert len(out) == 3                                # no aggregate, no other item, no non-producer


def test_fao_meat_values_refuse_another_unit_and_a_repeated_country_meat():
    with pytest.raises(ValueError, match='1000 USD'):
        lp.fao_meat_values(FAO_MEATS.assign(Unit='USD'), MEATS, M49, 2019)
    with pytest.raises(ValueError, match='two usd values'):
        lp.fao_meat_values(pd.concat([FAO_MEATS, FAO_MEATS.iloc[:1]]), MEATS, M49, 2019)


def test_the_rental_rate_is_applied_once_to_the_meats_and_never_to_cwons_rents():
    meats = lp.fao_meat_values(FAO_MEATS, MEATS, M49, 2019)
    out = lp.product_components(PRODUCTS, meats, RATES, 2019).set_index(['countrycode', 'itemcode'])['product_rent']
    assert out[('AAA', 944)] == pytest.approx(1000.0)   # 5000 x 0.2, the 2019 rate
    assert out[('AAA', 882)] == 100.0 and out[('CCC', 882)] == 40.0
    assert pd.isna(out[('BBB', 944)])                   # a value and no rate
    assert pd.isna(out[('AAA', 1012)])


def test_a_meat_cwon_already_values_is_refused():
    meats = lp.fao_meat_values(FAO_MEATS, MEATS, M49, 2019)
    with pytest.raises(ValueError, match='944'):
        lp.product_components(PRODUCTS.assign(product_rent=1.0), meats, RATES, 2019)


def test_the_meats_add_to_cwons_account_which_stays_beside_the_total():
    components = lp.product_components(PRODUCTS, lp.fao_meat_values(FAO_MEATS, MEATS, M49, 2019), RATES, 2019)
    cwon = pd.DataFrame({'countrycode': ['AAA', 'CCC', 'DDD'], 'year': 2019, 'livestock_revenue': [500.0, 80.0, np.nan],
                         'rental_rate': [0.2, 0.5, np.nan], 'livestock_provision_gep': [100.0, 40.0, np.nan]})
    out = lp.add_meats_to_rent(cwon, components).set_index('countrycode')
    assert out.loc['AAA', 'livestock_provision_gep'] == pytest.approx(1100.0)
    assert out['livestock_provision_gep_cwon'].dropna().to_dict() == {'AAA': 100.0, 'CCC': 40.0}
    assert out.loc['CCC', 'livestock_provision_gep'] == 40.0
    assert pd.isna(out.loc['DDD', 'livestock_provision_gep']) and pd.isna(out.loc['BBB', 'livestock_provision_gep'])
    assert out.loc['AAA', 'meats_without_value'] == 'sheep' and out.loc['BBB', 'meats_without_value'] == 'cattle'
    assert out['meat_coverage'].to_dict() == {
        'AAA': 'some meats valued', 'BBB': 'no meat valued', 'CCC': 'no production of these meats reported',
        'DDD': 'no production of these meats reported'}
    assert (out['year'] == 2019).all()
