# -*- coding: utf-8 -*-
"""Livestock-provision science: livestock production value x the CWoN land rental rate.

The valuation follows the authors' write-up (Livestock_Provision.docx, 26 Oct 2026) and the
agricultural-land framework of The Changing Wealth of Nations 2024: a country's livestock rent is
its total livestock production revenue times its land rental rate, both read for the base year
from the CWoN 2024 reproducibility package. CWoN builds the revenue from the products of its
Table 22 (indigenous meat, whole fresh milk, hides, skins, wool, hair), and the rate is land costs
as a share of the value of production. Revenue is in current US dollars, hence 2019 dollars for a
2019 run, and the rental rate is a dimensionless share, so nothing here converts currency.

From 2001 the package has no value for the nine indigenous meats, so its 2019 revenue is milk,
hides, skins, wool and game. The base year adds those meats from FAOSTAT's gross production value
in current US dollars, at the same rental rate. CWoN's own account is kept beside the total.

The package also ships the rent product by product. Summed by country it must equal revenue x
rate, which `product_rent_check` measures: the companion tables are a check on each other, not a
second estimate.

feed_lambda_by_country computes the ecosystem-provided share of livestock feed from GLEAM 3. It
is applied to the same CWoN revenue as a diagnostic beside the headline, not in its place.

Every function here is a pure transformation over frames, which is what the tests exercise. The
task module reads the CWoN and FAOSTAT tables and passes the frames in.
"""
import pandas as pd

from global_invest import utilities

# FAOSTAT "Gross Production Value (constant 2014-2016 thousand I$)". FAO fills it wherever a country
# produces an item, with or without a price, so it says who the producers are.
FAOSTAT_INTERNATIONAL_VALUE_ELEMENT = 152


def cwon_series_long(df, value_name):
    """A CWoN wide table (one YRyyyy column per year) as one row per country and year.

    Args:
        df (pd.DataFrame): a CWoN table with countrycode and YRyyyy columns, plus itemcode and
            item when it is product-level. Missing values are already NaN.
        value_name (str): the name for the value column.

    Returns:
        pd.DataFrame: countrycode, (itemcode, item,) year and value_name, with integer years.
    """
    keys = [c for c in ('countrycode', 'itemcode', 'item') if c in df.columns]
    years = [c for c in df.columns if str(c).startswith('YR')]
    out = df.melt(id_vars=keys, value_vars=years, var_name='year', value_name=value_name)
    out['year'] = out['year'].str[2:].astype(int)
    out[value_name] = pd.to_numeric(out[value_name], errors='coerce')
    return out


def cwon_livestock_rent(revenue_long, rate_long):
    """Livestock rent per country and year: CWoN revenue times the CWoN land rental rate.

    A country-year missing either input is missing, never zero. A zero comes only from a zero
    product of two present inputs, as the write-up specifies.

    Args:
        revenue_long (pd.DataFrame): countrycode, year, livestock_revenue (current USD).
        rate_long (pd.DataFrame): countrycode, year, rental_rate (share of production value).

    Returns:
        pd.DataFrame: countrycode, year, livestock_revenue, rental_rate and
        livestock_provision_gep, one row per country and year either table carries.
    """
    for frame, name in ((revenue_long, 'revenue'), (rate_long, 'rental-rate')):
        if frame.duplicated(['countrycode', 'year']).any():
            raise ValueError('The CWoN %s table repeats a country and year.' % name)
    out = revenue_long.merge(rate_long, on=['countrycode', 'year'], how='outer')
    out['livestock_provision_gep'] = out['livestock_revenue'] * out['rental_rate']
    return out


def product_rent_check(rent_long, product_rent_long):
    """Revenue x rate against the package's product-level rents summed by country and year.

    Args:
        rent_long (pd.DataFrame): cwon_livestock_rent's output.
        product_rent_long (pd.DataFrame): countrycode, itemcode, item, year, product_rent.

    Returns:
        pd.DataFrame: countrycode, year, livestock_provision_gep, product_rent_sum and their
        difference, for every country-year either side carries. A country-year whose products
        are all missing sums to missing, not zero.
    """
    summed = (product_rent_long.groupby(['countrycode', 'year'])['product_rent']
              .sum(min_count=1).rename('product_rent_sum').reset_index())
    out = rent_long[['countrycode', 'year', 'livestock_provision_gep']].merge(
        summed, on=['countrycode', 'year'], how='outer')
    out['difference'] = out['livestock_provision_gep'] - out['product_rent_sum']
    return out


def fao_meat_values(df_fao, meats, iso3_by_m49, year):
    """FAOSTAT's gross production value of the named meats, per country, in the year's US dollars.

    FAO gives a country's meat in constant international dollars wherever it produces it, and in
    current US dollars only where it has a price. The first says which countries produce a meat, so
    a producer without a dollar value stays in the table with a missing value.

    Args:
        df_fao (pd.DataFrame): the FAOSTAT Value of Production bulk table, wide layout.
        meats (dict): FAO item code -> short name.
        iso3_by_m49 (dict): M49 code -> ISO3. Areas outside it, FAO's aggregates among them, are dropped.
        year (int): the year wanted.

    Returns:
        pd.DataFrame: countrycode, itemcode, item, gross_production_value (USD), one row per
        country and meat it produces.

    Raises:
        ValueError: if the dollar values are not in thousand USD, or a country repeats a meat.
    """
    meats = {int(code): name for code, name in meats.items()}
    df = df_fao[df_fao['Item Code'].isin(list(meats))].copy()
    df['countrycode'] = (df['Area Code (M49)'].astype(str).str.replace("'", '', regex=False)
                         .astype(int).map(iso3_by_m49))
    df = df[df['countrycode'].notna()]
    keys = ['countrycode', 'Item Code']
    is_usd = df['Element Code'] == utilities.FAOSTAT_GROSS_PRODUCTION_VALUE_ELEMENT
    if not (df.loc[is_usd, 'Unit'] == utilities.FAOSTAT_VALUE_UNIT).all():
        raise ValueError('The FAOSTAT current-dollar values are not all in %s.' % utilities.FAOSTAT_VALUE_UNIT)
    columns = {}
    for name, rows in (('usd', df[is_usd]),
                       ('international', df[df['Element Code'] == FAOSTAT_INTERNATIONAL_VALUE_ELEMENT])):
        if rows.duplicated(keys).any():
            raise ValueError('FAOSTAT gives a country two %s values of one meat.' % name)
        columns[name] = pd.to_numeric(rows.set_index(keys)['Y%d' % year], errors='coerce')
    out = pd.DataFrame(columns).rename_axis(['countrycode', 'itemcode']).reset_index()
    out = out[out['usd'].notna() | (out['international'] > 0)]
    out['item'] = out['itemcode'].map(meats)
    out['gross_production_value'] = out['usd'] * utilities.FAOSTAT_THOUSAND_USD
    return out[['countrycode', 'itemcode', 'item', 'gross_production_value']].reset_index(drop=True)


def product_components(product_rent_long, meat_values, rate_long, year):
    """Every product's rent in the year: CWoN's own rows, then the meats at the same rental rate.

    Args:
        product_rent_long (pd.DataFrame): countrycode, itemcode, item, year, product_rent (CWoN).
        meat_values (pd.DataFrame): fao_meat_values' output for the same year.
        rate_long (pd.DataFrame): countrycode, year, rental_rate (CWoN).
        year (int): the year.

    Returns:
        pd.DataFrame: countrycode, itemcode, item, source, gross_production_value, rental_rate,
        product_rent. CWoN rows without a rent are left out and carry no gross value, because the
        package gives these products as rents. A meat missing its value or its rate keeps a
        missing rent.

    Raises:
        ValueError: if CWoN already values one of the meats in the year, which counts it twice.
    """
    cwon = product_rent_long[(product_rent_long['year'] == year) & product_rent_long['product_rent'].notna()]
    twice = sorted(set(cwon['itemcode']) & set(meat_values['itemcode']))
    if twice:
        raise ValueError('CWoN already values items %s in %d, so adding them counts them twice.' % (twice, year))
    rates = rate_long[rate_long['year'] == year].set_index('countrycode')['rental_rate']
    cwon = cwon[['countrycode', 'itemcode', 'item', 'product_rent']].assign(source='CWoN 2024')
    meats = meat_values.assign(source='FAOSTAT')
    out = pd.concat([cwon, meats], ignore_index=True)
    out['rental_rate'] = out['countrycode'].map(rates)
    is_meat = out['source'] == 'FAOSTAT'
    out.loc[is_meat, 'product_rent'] = out['gross_production_value'] * out['rental_rate']
    return out[['countrycode', 'itemcode', 'item', 'source', 'gross_production_value', 'rental_rate',
                'product_rent']].sort_values(['countrycode', 'itemcode'], ignore_index=True)


def add_meats_to_rent(cwon_rent_year, components):
    """The year's livestock rent per country: CWoN's account plus the rent of the added meats.

    CWoN's own account stays beside the total. A country with only one of the two parts carries that
    part, and a country with neither is missing. The coverage columns say what a total leaves out.

    Args:
        cwon_rent_year (pd.DataFrame): cwon_livestock_rent's rows for one year.
        components (pd.DataFrame): product_components' output for the same year.

    Returns:
        pd.DataFrame: cwon_rent_year with livestock_provision_gep as the total,
        livestock_provision_gep_cwon, livestock_provision_gep_added_meats, n_meats_produced,
        n_meats_valued, meats_without_value and meat_coverage.
    """
    meats = components[components['source'] == 'FAOSTAT']
    by_country = meats.groupby('countrycode')
    added = pd.DataFrame({
        'livestock_provision_gep_added_meats': by_country['product_rent'].sum(min_count=1),
        'n_meats_produced': by_country.size(),
        'n_meats_valued': by_country['product_rent'].count(),
        'meats_without_value': meats[meats['product_rent'].isna()].groupby('countrycode')['item'].agg(', '.join),
    }).rename_axis('countrycode').reset_index()
    out = cwon_rent_year.rename(columns={'livestock_provision_gep': 'livestock_provision_gep_cwon'})
    out = out.merge(added, on='countrycode', how='outer')
    out['year'] = out['year'].fillna(cwon_rent_year['year'].iloc[0]).astype(int)
    out['livestock_provision_gep'] = out[
        ['livestock_provision_gep_cwon', 'livestock_provision_gep_added_meats']].sum(axis=1, min_count=1)
    out[['n_meats_produced', 'n_meats_valued']] = out[['n_meats_produced', 'n_meats_valued']].fillna(0).astype(int)
    out['meat_coverage'] = 'some meats valued'
    out.loc[out['n_meats_valued'] == 0, 'meat_coverage'] = 'no meat valued'
    out.loc[out['n_meats_valued'] == out['n_meats_produced'], 'meat_coverage'] = 'all meats valued'
    out.loc[out['n_meats_produced'] == 0, 'meat_coverage'] = 'no production of these meats reported'
    return out


def attach_countries(rent_long, df_countries):
    """Country-year rows carrying the account's r250 identifiers and attributes.

    CWoN keys countries by ISO3, which is the account's iso3_r250_label. The correspondence is
    collapsed to one row per country first, so a split country is not repeated. Every CWoN row is
    kept, so a code the correspondence lacks keeps missing identifiers rather than disappearing.

    Args:
        rent_long (pd.DataFrame): rows keyed by countrycode.
        df_countries (pd.DataFrame): the r264 country correspondence.

    Returns:
        pd.DataFrame: rent_long with the r250 identifiers and attributes joined on.
    """
    countries = utilities.collapse_countries_to_r250(df_countries)
    return countries.merge(rent_long, left_on='iso3_r250_label', right_on='countrycode',
                           how='right')


# The source repo's step-two attribution (lambda.py): lambda = the ecosystem-provided share
# of livestock feed, from GLEAM 3 dry-matter intake by feed category. These category lists
# ARE the method -- the first four are ecosystem-provided, all eight are total intake.
GLEAM_ECOSYSTEM_FEED_COLS = ("By-products", "Crop residues", "Fodder crop", "Grass and leaves")
GLEAM_TOTAL_FEED_COLS = GLEAM_ECOSYSTEM_FEED_COLS + ("Grains", "Oil seed cakes",
                                                     "Other edible", "Other non-edible")
# The public GLEAM 3 dashboard serves ALL EIGHT categories, but its table shows a different
# subset per species: ruminants (buffalo, cattle, goats, sheep) get fodder crop and crop
# residues and no "other" categories, while chickens and pigs get "Other edible" and "Other
# non-edible" and no fodder crop. Harvesting every species and unioning the columns gives the
# full eight, so a share built from the dashboard is an estimate rather than a bound. The
# per-species layouts are recorded in docs/howto_harvest_gleam_intake.md.
GLEAM_RUMINANT_FEED_COLS = GLEAM_ECOSYSTEM_FEED_COLS + ("Grains", "Oil seed cakes")
GLEAM_MONOGASTRIC_FEED_COLS = ("By-products", "Crop residues", "Grains", "Grass and leaves",
                               "Oil seed cakes", "Other edible", "Other non-edible")


def feed_lambda_by_country(gleam_dmi_df):
    """One row per country: lambda, the ecosystem-provided share of total feed intake.

    The denominator is whichever of GLEAM_TOTAL_FEED_COLS the frame actually carries. With all
    eight this is nature's share. A frame missing a denominator-only category gives an upper
    bound, because those categories belong to the denominator alone. A single species' table
    from the public dashboard is such a frame, while the union over species carries all eight.
    The returned `lambda_is_upper_bound` column says which case produced the number, so a
    downstream reader cannot mistake one for the other.

    Args:
        gleam_dmi_df (pd.DataFrame): GLEAM 3 dry-matter intake with iso3_r250_id,
            iso3_r250_label and one column per feed category, any number of rows per country
            (species, production systems).

    Returns:
        pd.DataFrame: iso3_r250_id, iso3_r250_label, lambda, lambda_is_upper_bound.

    Raises:
        ValueError: if a category that feeds the NUMERATOR is missing. Nature's share cannot be
            bounded in either direction without all four.
    """
    eco_cols = [c for c in GLEAM_ECOSYSTEM_FEED_COLS if c in gleam_dmi_df.columns]
    missing_eco = [c for c in GLEAM_ECOSYSTEM_FEED_COLS if c not in gleam_dmi_df.columns]
    if missing_eco:
        raise ValueError(
            f"GLEAM intake is missing ecosystem feed categories {missing_eco}, which are the "
            f"numerator: nature's share cannot be computed or bounded without them.")

    total_cols = [c for c in GLEAM_TOTAL_FEED_COLS if c in gleam_dmi_df.columns]
    missing_total = [c for c in GLEAM_TOTAL_FEED_COLS if c not in total_cols]
    grouped = (gleam_dmi_df.groupby(['iso3_r250_id', 'iso3_r250_label'], dropna=False)[total_cols]
               .sum().reset_index())
    grouped['lambda'] = grouped[eco_cols].sum(axis=1) / grouped[total_cols].sum(axis=1)
    grouped['lambda_is_upper_bound'] = bool(missing_total)
    return grouped[['iso3_r250_id', 'iso3_r250_label', 'lambda', 'lambda_is_upper_bound']]


def clean_gleam_dashboard_intake(df_raw, df_countries):
    """The harvested dashboard table, numeric and keyed to r250 countries.

    Args:
        df_raw (pd.DataFrame): the harvest, carrying country_code and one column per feed
            category, values formatted with thousands separators.
        df_countries (pd.DataFrame): the r264 correspondence, for iso3_r250_id and label.

    Returns:
        tuple: (cleaned frame ready for feed_lambda_by_country, list of country codes that
        matched no r250 country). The unmatched are returned rather than dropped silently,
        because a code that matches nothing is intake leaving the account unannounced.
    """
    import pandas as pd
    df = df_raw.copy()
    feed_columns = [c for c in df.columns if c in GLEAM_TOTAL_FEED_COLS]
    for column in feed_columns:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.replace(',', '', regex=False).str.strip().replace('', None),
            errors='coerce')

    labels = (df_countries[['iso3_r250_label', 'iso3_r250_id']]
              .dropna().drop_duplicates('iso3_r250_label'))
    df = df.merge(labels, how='left', left_on='country_code', right_on='iso3_r250_label')
    unmatched = sorted(df.loc[df['iso3_r250_id'].isna(), 'country_code'].unique().tolist())
    matched = df[df['iso3_r250_id'].notna()]
    return matched[['iso3_r250_id', 'iso3_r250_label'] + feed_columns], unmatched


def feed_share_gep(df_country_year, df_lambda, gross_column='gross_production_value'):
    """Livestock value attributed by the share of feed that ecosystems provided, a diagnostic.

    The account's livestock value is CWoN revenue times the CWoN land rental rate, the authors'
    method. This column applies GLEAM's ecosystem-provided feed share to the same revenue instead
    and is written beside the headline as a diagnostic. It does not replace it.

    Args:
        df_country_year (pd.DataFrame): one row per country and year, carrying iso3_r250_id and
            the gross value column.
        df_lambda (pd.DataFrame): feed_lambda_by_country's output, with iso3_r250_id and lambda.
        gross_column (str): the gross value the share applies to. It needs no rental rate, so a
            caller whose `gross_production_value` keeps only rent-valued rows passes its own.

    Returns:
        pd.DataFrame: df_country_year with feed_share and livestock_provision_gep_feed_share
        added. A country GLEAM does not model keeps a missing share, so its feed-share value is
        missing rather than zero.
    """
    df = df_country_year.merge(
        df_lambda[['iso3_r250_id', 'lambda']].rename(columns={'lambda': 'feed_share'}),
        on='iso3_r250_id', how='left')
    df['livestock_provision_gep_feed_share'] = df[gross_column] * df['feed_share']
    return df
