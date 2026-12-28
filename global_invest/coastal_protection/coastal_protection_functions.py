# -*- coding: utf-8 -*-
"""Coastal-protection science: storm damage avoided by mangroves and by coral reefs.

Two components, each computed here from what its source carries underneath, then combined.

The mangrove component: the CWoN mangrove table carries the protected area in hectares and the
value per hectare beside its own published total, so the value is the product of those two rather
than the published column read through. That reproduces the published total to within 2e-7 and,
unlike reading it, would show us a disagreement if one appeared.

The coral-reef component: the coral workbook carries the 2,529 Beck et al. (2018) coastal study
units beneath the authors' legacy country table, each with its annual expected avoided damage
(BCD50_USD1, 50% damage at 1 m depth, in 2011 USD). The value is summed by country on BCD50_USD1
and never falls back to BC_USD11 (protected built capital, carried in legacy Sheet1). The country
values are carried once from 2011 to the base year by the official unadjusted annual-average BLS
CPI-U ratio (annual_cpi_deflation_factor), then scaled by the growth of the country's exposed
built capital over the same years (apply_coral_exposure_growth), and added.

Every function here is a pure transformation over frames, which is what the tests exercise. The
task module reads the mangrove workbook, the coral study units, the shared US CPI series and the
countries the mangrove source excluded, and passes them in.
"""
import logging

import numpy as np
import pandas as pd
import hazelbean as hb

# The coral-reef benefit table reports 2011 USD, carried to the base year by the shared US CPI
# factor. The values are USD, not local currency, so one factor serves every country.
CORAL_REEF_VALUE_YEAR = 2011
# The year the service reports. Kept beside the coral year because the two define the CPI span
# together, and the mangrove table only carries this year.
COASTAL_PROTECTION_BASE_YEAR = 2019


# The two columns the mangrove value is computed from, and the published total kept beside it
# as the comparison anchor.
MANGROVE_AREA_COLUMN = 'mangrove_ha'
MANGROVE_VALUE_PER_HA_COLUMN = 'value_per_ha_2019'
MANGROVE_PUBLISHED_VALUE_COLUMN = 'annual_value_2019'

# The two study-unit columns the coral value is summed from: the country a unit is attributed
# to, and its annual expected built capital avoided damaged (50% damage at 1 m) in
# CORAL_REEF_VALUE_YEAR USD. Never fall back to BC_USD11 (protected built capital).
CORAL_REEF_UNIT_COUNTRY_COLUMN = 'COUNTRY'
CORAL_REEF_UNIT_VALUE_COLUMN = 'BCD50_USD1'

# The coral benefit is avoided damage to built capital in the coral value year. Carrying it to the
# base year takes the growth of that capital as well as of prices. The growth table holds one ratio
# per country, base year over coral year, from a national real capital stock, or from national real
# GDP for the countries named in the configured fallback list. A country with no ratio keeps its
# coral component missing: no ratio is ever replaced by 1 or 0.
CORAL_GROWTH_COLUMNS = ('iso3_r250_label', 'source_year', 'target_year', 'growth_ratio', 'growth_source')
CORAL_GROWTH_CAPITAL_SOURCE = 'PWT11 rnna'
CORAL_GROWTH_REAL_GDP_SOURCE = 'WorldBank NY.GDP.MKTP.KD'
CORAL_GROWTH_MISSING_SOURCE = 'missing'
CORAL_GROWTH_MISSING_REASON = 'no real capital-stock or approved real-GDP growth ratio for the coral value year to the base year'

# The published column naming what each country's total covers, and the label a country
# carrying both fully measured components gets.
COVERAGE_COLUMN = 'coastal_protection_coverage'
BOTH_COMPONENTS_LABEL = 'mangrove and coral protection'


def clean_mangrove_values(df_raw):
    """The mangrove protection value, computed from area times value per hectare.

    The workbook publishes a finished annual value, but it also carries the two numbers that
    value is made of, so the value is computed here instead of read. A country missing either
    stays empty rather than becoming zero: no area or no price is not no protection. A zero
    area the table reports stays zero even where the rate is missing, because zero habitat earns
    zero whatever a hectare would have been worth. Those zeros are source-reported, not all
    independently measured (see combine_coastal_components).

    Args:
        df_raw (pd.DataFrame): the CWoN mangrove table as shipped, carrying countrycode, year,
            mangrove_ha, value_per_ha_2019 and annual_value_2019.

    Returns:
        pd.DataFrame: ee_r264_label, year, Value (ours) and Value_published (the anchor).
    """
    df = df_raw.rename(columns={'countrycode': 'ee_r264_label'})
    df['year'] = pd.to_numeric(df['year'], errors='coerce').astype(int)
    area = pd.to_numeric(df[MANGROVE_AREA_COLUMN], errors='coerce')
    value_per_ha = pd.to_numeric(df[MANGROVE_VALUE_PER_HA_COLUMN], errors='coerce')
    df['Value'] = area * value_per_ha
    # A reported zero area stays zero whatever the rate column holds (0 x missing must not read
    # as unknown). A missing area stays missing: no quantity is not no protection.
    df.loc[area == 0, 'Value'] = 0.0
    df['Value_published'] = pd.to_numeric(df[MANGROVE_PUBLISHED_VALUE_COLUMN], errors='coerce')
    logging.info(f'Finished cleaning up ({df.shape[0]} rows).')
    return df


def mangrove_gep_by_country(gdf_countries, df_mangrove_value):
    """Mangrove protection value summed to one row per country and year.

    The mangrove table is keyed on ee_r264_label, so a split country arrives as its sub-region
    rows; summing on iso3_r250_label is what puts those back together into one country. Countries
    the correspondence does not carry drop out with the inner join, and rows the correspondence
    matched but that carry no country label are dropped rather than summed into a nameless total.
    A country whose every row carries a missing value sums to missing, not zero (min_count=1);
    a partially measured country sums its measured rows alone. `mangrove_fully_measured` says
    whether every row the country contributed carried a value -- a partially measured country
    keeps its measured sum and its coverage label calls the component partial.

    Args:
        gdf_countries (pd.DataFrame): the r264 country correspondence.
        df_mangrove_value (pd.DataFrame): the cleaned mangrove table, with ee_r264_label,
            year and Value.

    Returns:
        pd.DataFrame: iso3_r250_label, year, coastal_protection_gep_mangrove.
    """
    df = hb.df_merge(gdf_countries, df_mangrove_value, how='inner', on='ee_r264_label')
    df = (df.groupby(['iso3_r250_label', 'year'], as_index=False, dropna=False)
            .agg(Value=('Value', lambda v: v.sum(min_count=1)),
                 mangrove_fully_measured=('Value', lambda v: bool(v.notna().all()))))
    df = df.dropna(subset=['iso3_r250_label'])
    return df.rename(columns={'Value': 'coastal_protection_gep_mangrove'})


def annual_cpi_deflation_factor(cpi_df, from_year, to_year):
    """Annual-average unadjusted US CPI-U ratio turning nominal from_year USD into to_year USD.

    Reads the coastal-protection annual BLS CPI-U table (`year`, `cpi_u`, not seasonally adjusted,
    1982-84=100) without modifying shared utilities.usd_deflation_factor or FRED CPIAUCSL.

    Raises:
        KeyError: if required columns (`year`, `cpi_u`) or requested years are absent.
        ValueError: if duplicate years or non-positive CPI values appear.
    """
    for col in ('year', 'cpi_u'):
        if col not in cpi_df.columns:
            raise KeyError(f'annual CPI table missing required column {col!r}')
    years = pd.to_numeric(cpi_df['year'], errors='raise').astype(int)
    if years.duplicated().any():
        raise ValueError('annual CPI table contains duplicate years')
    series = pd.Series(pd.to_numeric(cpi_df['cpi_u'], errors='raise').to_numpy(), index=years)
    for y in (int(from_year), int(to_year)):
        if y not in series.index:
            raise KeyError(f'annual CPI table missing required year {y}')
    v_from = float(series.loc[int(from_year)])
    v_to = float(series.loc[int(to_year)])
    if not (v_from > 0 and v_to > 0):
        raise ValueError('annual CPI values must be positive')
    return float(v_to / v_from)


def coral_reef_values_from_study_units(df_units):
    """The coral-reef benefit per country, summed from the authors' study units on BCD50_USD1.

    Each row is one Beck et al. (2018) coastal study unit carrying BCD50_USD1 (annual expected
    built capital avoided damaged at 50% damage at 1 m depth, in 2011 USD). Raises KeyError if
    BCD50_USD1 is absent rather than falling back to BC_USD11. A country whose units all carry no
    value sums to missing, not zero (min_count=1). A country whose units sum to exactly zero is
    dropped, keeping its coral component missing rather than zero.

    Args:
        df_units (pd.DataFrame): the study-unit sheet, carrying CORAL_REEF_UNIT_COUNTRY_COLUMN
            and CORAL_REEF_UNIT_VALUE_COLUMN (BCD50_USD1).

    Returns:
        pd.DataFrame: ee_r264_name, coral_reef_value and year (CORAL_REEF_VALUE_YEAR), one row
        per country, the frame coral_reef_gep_by_country takes.

    Raises:
        KeyError: if CORAL_REEF_UNIT_VALUE_COLUMN (BCD50_USD1) is absent from df_units.
    """
    if CORAL_REEF_UNIT_VALUE_COLUMN not in df_units.columns:
        raise KeyError(f'coral study-unit table missing required column {CORAL_REEF_UNIT_VALUE_COLUMN!r}')
    values = (df_units.groupby(CORAL_REEF_UNIT_COUNTRY_COLUMN)[CORAL_REEF_UNIT_VALUE_COLUMN]
              .sum(min_count=1))
    values = values[values != 0]
    return pd.DataFrame({'ee_r264_name': values.index, 'coral_reef_value': values.to_numpy(),
                         'year': CORAL_REEF_VALUE_YEAR})


def coral_reef_gep_by_country(gdf_countries, df_coral_reef_value, deflation_factor,
                              base_year=COASTAL_PROTECTION_BASE_YEAR):
    """Coral-reef protection value carried to the base year, one row per country.

    The coral table is keyed on country NAME, so it is joined to the correspondence on
    ee_r264_name and then de-duplicated on the country/year/value triple, which collapses the
    sub-region rows a split country's name matches. The surviving rows are multiplied by the
    shared US CPI factor and stamped with the base year. The values are USD of the table's own
    year, not local currency, so one factor carries every country. A name carrying a positive
    value that the correspondence does not spell raises, because the join would drop it.

    Args:
        gdf_countries (pd.DataFrame): the r264 country correspondence.
        df_coral_reef_value (pd.DataFrame): the coral table, with ee_r264_name, coral_reef_value
            and year.
        deflation_factor (float): the US CPI factor from the coral table's year to base_year
            (annual_cpi_deflation_factor).
        base_year (int): the year the deflated values are stamped with.

    Returns:
        pd.DataFrame: iso3_r250_label, year, coastal_protection_gep_coral_reef.

    Raises:
        ValueError: if a name with a positive value matches no ee_r264_name.
    """
    unmatched = df_coral_reef_value.loc[
        (df_coral_reef_value['coral_reef_value'] > 0)
        & ~df_coral_reef_value['ee_r264_name'].isin(gdf_countries['ee_r264_name']), 'ee_r264_name']
    if len(unmatched):
        raise ValueError(f'coral countries with a positive value match no ee_r264_name: {sorted(unmatched)}')
    df = hb.df_merge(gdf_countries, df_coral_reef_value, how='inner', on='ee_r264_name')
    df = df.drop_duplicates(subset=['iso3_r250_label', 'year', 'coral_reef_value'])

    df['coral_reef_value'] = df['coral_reef_value'] * deflation_factor
    df['year'] = base_year
    # A value the table carries as missing stays missing: the country keeps a missing
    # component (min_count=1) instead of dropping out. The flag says whether every surviving
    # row carried a value.
    df = (df.groupby(['iso3_r250_label', 'year'], as_index=False, dropna=False)
            .agg(coral_reef_value=('coral_reef_value', lambda v: v.sum(min_count=1)),
                 coral_fully_measured=('coral_reef_value', lambda v: bool(v.notna().all()))))
    return df.rename(columns={'coral_reef_value': 'coastal_protection_gep_coral_reef'})


def coral_exposure_growth_ratios(df_growth, source_year, target_year, real_gdp_fallback_labels):
    """The coral exposure-growth table, validated, one row per country.

    Args:
        df_growth (pd.DataFrame): CORAL_GROWTH_COLUMNS, one row per country.
        source_year (int): the coral value year every row must start from.
        target_year (int): the base year every row must end at.
        real_gdp_fallback_labels (iterable): the only countries allowed a real-GDP ratio.

    Returns:
        pd.DataFrame: iso3_r250_label, growth_ratio (float, missing where the source is
        CORAL_GROWTH_MISSING_SOURCE) and growth_source.

    Raises:
        KeyError: if a required column is absent.
        ValueError: on a duplicated country, a row for other years, an unknown source, a real-GDP
            ratio for a country not in the fallback list, a measured ratio that is not finite and
            positive, or a missing-source row that carries a number.
    """
    absent = [c for c in CORAL_GROWTH_COLUMNS if c not in df_growth.columns]
    if absent:
        raise KeyError(f'coral growth table missing required columns {absent}')
    df = df_growth[list(CORAL_GROWTH_COLUMNS)].copy()
    df['iso3_r250_label'] = df['iso3_r250_label'].astype(str).str.strip().str.upper()
    duplicated = sorted(set(df.loc[df['iso3_r250_label'].duplicated(), 'iso3_r250_label']))
    if duplicated:
        raise ValueError(f'coral growth table repeats countries: {duplicated}')
    years = (pd.to_numeric(df['source_year'], errors='coerce'), pd.to_numeric(df['target_year'], errors='coerce'))
    off_span = df.loc[(years[0] != int(source_year)) | (years[1] != int(target_year)), 'iso3_r250_label']
    if len(off_span):
        raise ValueError(f'coral growth rows not for {source_year} to {target_year}: {sorted(off_span)}')
    df['growth_source'] = df['growth_source'].astype(str).str.strip()
    allowed = {CORAL_GROWTH_CAPITAL_SOURCE, CORAL_GROWTH_REAL_GDP_SOURCE, CORAL_GROWTH_MISSING_SOURCE}
    unknown = sorted(set(df['growth_source']) - allowed)
    if unknown:
        raise ValueError(f'coral growth sources outside {sorted(allowed)}: {unknown}')
    fallback = df.loc[df['growth_source'] == CORAL_GROWTH_REAL_GDP_SOURCE, 'iso3_r250_label']
    not_listed = sorted(set(fallback) - set(real_gdp_fallback_labels))
    if not_listed:
        raise ValueError(f'real-GDP growth used for countries outside the fallback list: {not_listed}')
    ratio = pd.to_numeric(df['growth_ratio'], errors='coerce')
    measured = df['growth_source'] != CORAL_GROWTH_MISSING_SOURCE
    invalid = df.loc[measured & ~(np.isfinite(ratio) & (ratio > 0)), 'iso3_r250_label']
    if len(invalid):
        raise ValueError(f'coral growth ratios not finite and positive: {sorted(invalid)}')
    filled = df.loc[~measured & ratio.notna(), 'iso3_r250_label']
    if len(filled):
        raise ValueError(f'coral growth rows marked missing carry a ratio: {sorted(filled)}')
    df['growth_ratio'] = ratio.where(measured)
    return df[['iso3_r250_label', 'growth_ratio', 'growth_source']]


def apply_coral_exposure_growth(df_coral_reef, df_growth):
    """Coral values in base-year prices scaled by their country's exposure growth ratio.

    Applied after coral_reef_gep_by_country, so the CPI factor has already been applied once and is
    not applied again. The value before growth is kept beside the result. A country whose ratio is
    missing gets a missing coral component and a stated reason, so the combined total leaves its
    coral out while any mangrove value it has stands. A valued coral country with no row in the
    growth table raises, because a table written for another coral version would otherwise drop it
    silently.

    Args:
        df_coral_reef (pd.DataFrame): iso3_r250_label, year, coastal_protection_gep_coral_reef
            (base-year prices), as coral_reef_gep_by_country returns.
        df_growth (pd.DataFrame): coral_exposure_growth_ratios output.

    Returns:
        pd.DataFrame: df_coral_reef with coastal_protection_gep_coral_reef scaled, plus
        coral_reef_value_before_growth, coral_exposure_growth_ratio, coral_exposure_growth_source
        and coral_exposure_growth_missing_reason.

    Raises:
        ValueError: if a valued coral country has no row in the growth table.
    """
    c = 'coastal_protection_gep_coral_reef'
    valued = df_coral_reef.loc[df_coral_reef[c].notna(), 'iso3_r250_label']
    no_row = sorted(set(valued) - set(df_growth['iso3_r250_label']))
    if no_row:
        raise ValueError(f'valued coral countries have no row in the growth table: {no_row}')
    df = df_coral_reef.merge(df_growth, how='left', on='iso3_r250_label')
    df = df.rename(columns={'growth_ratio': 'coral_exposure_growth_ratio',
                            'growth_source': 'coral_exposure_growth_source'})
    df['coral_reef_value_before_growth'] = df[c]
    df[c] = df[c] * df['coral_exposure_growth_ratio']
    df['coral_exposure_growth_missing_reason'] = None
    lost = df['coral_reef_value_before_growth'].notna() & df['coral_exposure_growth_ratio'].isna()
    df.loc[lost, 'coral_exposure_growth_missing_reason'] = CORAL_GROWTH_MISSING_REASON
    return df


def coverage_label(mangrove_part, coral_part):
    """What a country's coastal-protection total covers, from its two component descriptions.

    Args:
        mangrove_part (str or None): 'mangrove', 'partial mangrove', or missing when the
            component carries no value.
        coral_part (str or None): 'coral', 'partial coral', or missing.

    Returns:
        str or None: '<a> and <b> protection' with both, '<a> protection only' with one, and
        None with neither, so the label is missing exactly where the total is.
    """
    present = [part for part in (mangrove_part, coral_part) if isinstance(part, str)]
    if len(present) == 2:
        return f'{present[0]} and {present[1]} protection'
    if len(present) == 1:
        return f'{present[0]} protection only'
    return None


def combine_coastal_components(df_mangrove, df_coral_reef, mangrove_excluded_labels=()):
    """The two components on one row per country and year, two totals and a coverage label.

    The join is outer because the two tables cover different countries. A component ABSENT
    from its table stays missing: the coral table lists 80 countries and leaves out some that
    have reefs (Japan among them), so absence from a table is not evidence of zero protection.
    A component a table carries as MISSING (area with no rate, or no area at all) stays missing
    too. A zero the source table reports (zero mapped mangrove area) is preserved. Those zeros
    are source-reported, not all independently measured: the source's processing writes zero
    area for countries absent from its analysis.

    A country the source removed from its analysis, for a geospatial error or for holding under
    100 ha of mangroves, was not estimated, so its mangrove component is missing whatever its row
    shows. Each listed country must carry no
    positive mangrove value, so a list written for another table version fails instead of
    blanking a measured value.

    coastal_protection_gep is the known-component total: the sum of what is measured, missing
    only where nothing is. COVERAGE_COLUMN names what that total covers ('mangrove and coral
    protection', 'coral protection only', 'mangrove protection only', with 'partial' before a
    component measured on only some of a split country's rows) and is missing where the total
    is. Mangroves and coral reefs are not the only habitats that protect coasts, so even both
    components are not all of nature's coastal protection: the label states which of the two
    modelled components the total covers, not that it is complete.
    coastal_protection_gep_both_components carries the total only where both components are
    fully measured.

    Args:
        df_mangrove (pd.DataFrame): iso3_r250_label, year, coastal_protection_gep_mangrove.
        df_coral_reef (pd.DataFrame): iso3_r250_label, year, coastal_protection_gep_coral_reef.
        mangrove_excluded_labels (iterable): iso3_r250 labels the mangrove source removed from
            its analysis.

    Returns:
        pd.DataFrame: both components, the known-component sum as coastal_protection_gep, the
        both-components sum as coastal_protection_gep_both_components, the coverage label, and
        a Value copy of the known-component sum for the shared reporting templates.

    Raises:
        ValueError: if a listed country carries a positive mangrove value.
    """
    m, c = 'coastal_protection_gep_mangrove', 'coastal_protection_gep_coral_reef'
    excluded = set(mangrove_excluded_labels)
    valued = df_mangrove.loc[df_mangrove['iso3_r250_label'].isin(excluded) & (df_mangrove[m] > 0),
                             'iso3_r250_label']
    if len(valued):
        raise ValueError('listed as excluded from the mangrove analysis but the table carries a '
                         f'positive value: {sorted(set(valued))} -- the list does not match this table')
    df = pd.merge(df_mangrove, df_coral_reef, how='outer', on=['iso3_r250_label', 'year'])
    df.loc[df['iso3_r250_label'].isin(excluded), m] = float('nan')
    df['coastal_protection_gep'] = df[[m, c]].sum(axis=1, min_count=1)
    # Each component described as measured, partly measured (some of a split country's rows
    # carried no value) or missing, then the two descriptions combined into the label.
    parts = {}
    for column, name, flag in ((m, 'mangrove', 'mangrove_fully_measured'),
                               (c, 'coral', 'coral_fully_measured')):
        # A component absent from its table has no flag; only an explicit False marks it partial.
        fully = df[flag].ne(False) if flag in df.columns else pd.Series(True, index=df.index)
        parts[name] = fully.map({True: name, False: 'partial ' + name}).where(df[column].notna())
    df[COVERAGE_COLUMN] = [coverage_label(a, b) for a, b in zip(parts['mangrove'], parts['coral'])]
    df['coastal_protection_gep_both_components'] = df['coastal_protection_gep'].where(
        df[COVERAGE_COLUMN] == BOTH_COMPONENTS_LABEL)
    df = df.drop(columns=['mangrove_fully_measured', 'coral_fully_measured'], errors='ignore')
    df['Value'] = df['coastal_protection_gep']
    return df


def attach_country_attributes(df_gep, gdf_countries):
    """Country rows carrying the correspondence's identifiers and attributes.

    The correspondence is collapsed to one canonical row per country first: joining against r264
    as shipped would repeat each country once per sub-region.

    Args:
        df_gep (pd.DataFrame): one row per country and year, keyed on iso3_r250_label.
        gdf_countries (pd.DataFrame): the r264 country correspondence.

    Returns:
        pd.DataFrame: df_gep with the identifier and attribute columns attached.
    """
    attribute_columns = [
        'ee_r264_id', 'iso3_r250_id', 'ee_r264_label', 'iso3_r250_label', 'ee_r264_name',
        'iso3_r250_name', 'continent', 'region_un', 'region_wb', 'income_grp', 'subregion',
        'area_code_M49', 'area_code', 'country',
    ]
    one_row_per_country = gdf_countries[
        gdf_countries['ee_r264_label'] == gdf_countries['iso3_r250_label']]
    one_row_per_country = one_row_per_country[
        [c for c in one_row_per_country.columns if c in attribute_columns]]
    return pd.merge(df_gep, one_row_per_country, how='left', on='iso3_r250_label')


def normalize_coverage_column(df):
    """Normalize empty or stringified-None coverage labels to SQL-NULL-compatible None.

    hazelbean.df_merge casts Python None in object columns to the literal string 'None', which
    GeoPackage writers then store as text 'None' instead of SQL NULL. Calling this before writing
    the map GeoPackage preserves all non-empty labels, numeric values, and geometry unchanged.
    """
    if COVERAGE_COLUMN in df.columns:
        df = df.copy()
        df[COVERAGE_COLUMN] = df[COVERAGE_COLUMN].replace({'None': None, '': None})
    return df
