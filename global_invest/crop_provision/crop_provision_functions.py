# -*- coding: utf-8 -*-
"""Crop-provision science: FAOSTAT gross production value x the CWoN land rental rate.

At the base year every pair is valued at production tonnes times that year's USD producer price,
the table the pollination chain stages from the crop_benefits chain, at the deepest level that
table resolves (country, subregion, region, world), so crop provision and pollination share one
gross basis (`value_at_production_times_price`). The other basis,
`crop_provision_base_year_value_basis = reported_first`, takes FAOSTAT's reported Value of
Production where there is one and fills only the pairs FAOSTAT reports production for and no
current-USD value (`impute_missing_crop_values`). Other years keep FAOSTAT's reported values under
either basis. Attribution is the Changing Wealth of Nations 2024 land rental rate. The base year
takes CWoN's annual rate for the country (`apply_base_year_annual_rental_rates`). Other years and
the reference column take a per-country share that varies by decade, applied by an as-of merge so
each year takes the rate of the decade it falls in. The result is converted from FAOSTAT's thousand USD to plain USD once, before any grouping, and collapsed onto
the r250 country list.

The subsistence component sits at the bottom of this module, the way the Lynch subsistence value
sits beside the commercial rent in fisheries: same folder, own task, own table, never summed into
the commercial figure. It narrows the same production value by two survey shares, which is what
makes the overlap between the two components exact rather than a matter of judgement.

Every function here is a pure transformation over frames, which is what the tests exercise. The
task module reads the FAOSTAT bulk file and the rental-rate table and passes the frames in.
"""
import numpy as np
import pandas as pd
import hazelbean as hb

from global_invest import utilities


def attach_countries_in_usd(df_crop_value, df_countries, value_column='crop_provision_gep'):
    """Crop-level rows carrying their country's identifiers and attributes, in plain USD.

    The correspondence is collapsed to one row per country first: joining against r264 as shipped
    would repeat a split country's production once per sub-region. The join keeps every FAOSTAT
    row (a row whose M49 code the correspondence does not carry keeps missing identifiers rather
    than disappearing), and the unit conversion happens here, once, before any grouping.

    Args:
        df_crop_value (pd.DataFrame): long crop values with integer area_code_M49 and
            crop_provision_gep in thousand USD.
        df_countries (pd.DataFrame): the r264 country correspondence.

    Returns:
        pd.DataFrame: the crop rows with country identifiers attached and crop_provision_gep
        in USD.
    """
    ee_r264_to_250 = utilities.collapse_countries_to_r250(
        df_countries,
        keep_columns=['area_code_M49', 'area_code', 'country', 'crop_code', 'crop', 'year',
                      'rental_rate', 'Value'])
    df = hb.df_merge(ee_r264_to_250, df_crop_value, how='right',
                     left_on='iso3_r250_id', right_on='area_code_M49')
    df[value_column] = df[value_column] * utilities.FAOSTAT_THOUSAND_USD
    return df


def apply_base_year_annual_rental_rates(df_crop, df_rates, base_year, value_column='crop_provision_gep'):
    """Base-year rows at CWoN's annual rental rate for the country. Other years stay as they are.

    The table has one row per `wb_code` and one `yr<year>` column per year. A country it lists takes
    that rate even where the decade lookup has none. A country it does not list has no rate, so its
    rows go missing, as CWoN's own merge drops them, and no regional or earlier rate stands in.

    Args:
        df_crop (pd.DataFrame): crop rows after attach_countries_in_usd, with iso3_r250_label, year,
            rental_rate, gross_production_value (thousand USD) and value_column (USD).
        df_rates (pd.DataFrame): the annual table, with wb_code and yr<year> columns.
        base_year (int): the year to value at the annual table's rate.
        value_column (str): the rent column.

    Returns:
        pd.DataFrame: the rows, with rental_rate and value_column replaced at the base year.

    Raises:
        ValueError: if the table has no column for the base year or lists a country twice.
    """
    year_column = 'yr%d' % base_year
    if year_column not in df_rates.columns:
        raise ValueError('the annual rental-rate table has no %s column, and its rates are not extrapolated.'
                         % year_column)
    if df_rates['wb_code'].duplicated().any():
        raise ValueError('the annual rental-rate table lists %s more than once.'
                         % sorted(set(df_rates.loc[df_rates['wb_code'].duplicated(), 'wb_code'])))
    rates = df_rates.set_index('wb_code')[year_column].astype(float)
    df = df_crop.copy()
    df['rental_rate'] = pd.to_numeric(df['rental_rate'], errors='coerce')
    at_year = df['year'] == base_year
    df.loc[at_year, 'rental_rate'] = df.loc[at_year, 'iso3_r250_label'].map(rates)
    df.loc[at_year, value_column] = (pd.to_numeric(df.loc[at_year, 'gross_production_value'], errors='coerce')
                                     * df.loc[at_year, 'rental_rate'] * utilities.FAOSTAT_THOUSAND_USD)
    return df


def normalize_m49_series(values):
    """FAOSTAT M49 codes as plain integers, dissolved states mapped to their successor."""
    out = values.astype(str).str.replace("'", '', regex=False).astype(int)
    return out.replace(utilities.M49_SUCCESSORS)


def area_codes_by_m49(df_fao_raw, aggregate_areas):
    """FAO area code per normalized M49 code, from the value file's own area register.

    The rental-rate lookup is keyed on the FAO area code, which the production table does not
    carry, so a filled row takes its code from here. Aggregate areas are dropped first; that is
    what makes China resolve to the account's China row (FAO 351) rather than to the mainland
    component the account drops as an aggregate.

    The successor map folds a dissolved state onto its successor's M49 (Ethiopia PDR's 230 onto
    Ethiopia's 231; Serbia and Montenegro, Sudan (former) and Czechoslovakia likewise), so two
    FAO codes can share one normalized code. The successor's own code is kept, the one whose M49
    already is the normalized code: the dissolved state's code carries no CWoN rental rate, so a
    fill keyed to it is valued and then lost. Row order in the file plays no part.

    Raises:
        ValueError: if a normalized code has several FAO codes and not exactly one of them carries
            that code as its own M49.
    """
    areas = df_fao_raw[~df_fao_raw['Area'].isin(aggregate_areas)]
    areas = areas[['Area Code', 'Area Code (M49)']].drop_duplicates()
    register = pd.DataFrame({
        'area_code': areas['Area Code'].astype(int).to_numpy(),
        'own_m49': areas['Area Code (M49)'].astype(str).str.replace("'", '', regex=False)
                   .astype(int).to_numpy(),
        'm49': normalize_m49_series(areas['Area Code (M49)']).to_numpy()})
    out = {}
    for m49, group in register.groupby('m49'):
        codes = sorted(set(group['area_code']))
        own = sorted(set(group.loc[group['own_m49'] == m49, 'area_code']))
        if len(codes) > 1 and len(own) != 1:
            raise ValueError('M49 %d is shared by FAO area codes %s, and %d of them carry it as '
                             'their own M49, so which one is canonical is ambiguous.'
                             % (m49, codes, len(own)))
        out[int(m49)] = int(codes[0] if len(codes) == 1 else own[0])
    return out


def impute_missing_crop_values(df_crop_value, df_fao_values, year, area_code_by_m49,
                               items, value_column='crop_provision_gep', keep_zero=False):
    """FAOSTAT's missing current-USD values filled from the pollination chain's values table.

    A pair with production and no reported current-USD value is filled rather than treated as
    absent production; India, for example, carries 2019 rice production and no 2019 rice value.
    Why FAOSTAT leaves a value missing is not established here. The fill reads the
    value the pollination chain already computes and stages -- production tonnes times that
    year's producer price in USD, the price falling back country to subregion to region to
    world -- so the two services value a crop one way and this module adds no price code of its
    own. Filled rows arrive in the same thousand-USD unit the FAOSTAT rows carry and say which
    level priced them in value_source, and the rental rate downstream applies to filled and
    read rows alike.

    A production country the value file never names cannot take a rental rate (that lookup is
    keyed on the FAO area code the value file carries), so its rows are left out rather than
    valued without the attribution; the caller's log counts them.

    A pair is filled once, on its canonical FAO code (area_codes_by_m49). A dissolved state's
    empty row shares its successor's normalized M49 but not its code, so it stays empty, and a
    pair whose only row is the dissolved state's arrives as a new row on the successor's code.

    Args:
        df_crop_value (pd.DataFrame): the cleaned long value frame, thousand USD.
        df_fao_values (pd.DataFrame): the staged fao_values table, with area_code_m49, iso3,
            area_fao, item_code_fao, item_fao, year, total_production_tonnes,
            price_source_agg_level and value_usd.
        year (int): the year to fill, the account's base year.
        area_code_by_m49 (dict): normalized M49 code -> FAO area code.
        items (iterable): the items the service values; integers select by FAO item code,
            strings by name, as in clean_faostat_values.
        value_column (str): the value column.
        keep_zero (bool): take a values-table zero as a value. The reported-first fill takes
            positive values only, so a zero there never stands in for a value FAOSTAT left
            missing. value_at_production_times_price keeps zeros, so a source zero stays zero and
            only a missing source value stays missing.

    Returns:
        pd.DataFrame: df_crop_value with the filled rows and a value_source column
        ('faostat', or 'price_<level>' for a filled row).

    Raises:
        ValueError: if the values table carries a country-item pair twice once M49 codes are
            normalized, or a pair would carry more than one filled row.
    """
    df = df_crop_value.copy()
    df['value_source'] = np.where(df[value_column].notna(), 'faostat', None)
    df_m49 = normalize_m49_series(df['area_code_M49'])

    codes = [i for i in items if isinstance(i, int)]
    names = [i for i in items if isinstance(i, str)]
    priced = df_fao_values['value_usd'] >= 0 if keep_zero else df_fao_values['value_usd'] > 0
    values = df_fao_values[(df_fao_values['year'] == year) & priced]
    values = values[values['item_code_fao'].isin(codes) | values['item_fao'].isin(names)].copy()
    values['m49'] = normalize_m49_series(values['area_code_m49'])

    at_year = df['year'] == year
    valued_pairs = set(zip(df_m49[at_year & df[value_column].notna()],
                           df.loc[at_year & df[value_column].notna(), 'crop_code']))
    # A boolean array, not a list: an empty list would select no columns rather than no rows.
    gaps = values[np.array([(m, i) not in valued_pairs
                            for m, i in zip(values['m49'], values['item_code_fao'])], dtype=bool)]
    gaps = gaps[gaps['m49'].isin(area_code_by_m49)].copy()
    gaps[value_column] = gaps['value_usd'] / utilities.FAOSTAT_THOUSAND_USD
    gaps['value_source'] = 'price_' + gaps['price_source_agg_level']
    repeated_gaps = gaps[gaps.duplicated(['m49', 'item_code_fao'], keep=False)]
    if not repeated_gaps.empty:
        raise ValueError('%d values-table rows at %d repeat a country-item pair once M49 codes are '
                         'normalized (M49, item), for example %s.'
                         % (len(repeated_gaps), year, sorted(set(zip(
                             repeated_gaps['m49'], repeated_gaps['item_code_fao'])))[:5]))

    # A pair whose row exists with an empty value is filled in place; a pair with no row at all
    # arrives as a new row carrying the FAO area code the rental lookup needs. Only the row on the
    # pair's canonical code is filled in place: filling a dissolved state's row as well would
    # place one value twice, or alone under a code with no rental rate.
    fill_map = {(m, i): (v, s) for m, i, v, s in zip(
        gaps['m49'], gaps['item_code_fao'], gaps[value_column], gaps['value_source'])}
    filled_pairs = set()
    for position in df.index[at_year & df[value_column].isna()]:
        pair = (df_m49[position], df.at[position, 'crop_code'])
        hit = fill_map.get(pair)
        if hit is not None and df.at[position, 'area_code'] == area_code_by_m49[pair[0]]:
            df.at[position, value_column], df.at[position, 'value_source'] = hit
            filled_pairs.add(pair)

    to_append = gaps[np.array([(m, i) not in filled_pairs
                               for m, i in zip(gaps['m49'], gaps['item_code_fao'])], dtype=bool)]
    new_rows = pd.DataFrame({
        'area_code': to_append['m49'].map(area_code_by_m49).astype(int),
        'area_code_M49': to_append['m49'].astype(int),
        'country': to_append['area_fao'],
        'crop_code': to_append['item_code_fao'],
        'crop': to_append['item_fao'],
        'year': year,
        value_column: to_append[value_column],
        'value_source': to_append['value_source'],
    })
    out = pd.concat([df, new_rows], ignore_index=True)

    # One value per pair: a repeated empty row would otherwise count the same production twice.
    filled = out['value_source'].astype(str).str.startswith('price_')
    keys = pd.DataFrame({'m49': normalize_m49_series(out.loc[filled, 'area_code_M49']),
                         'crop_code': out.loc[filled, 'crop_code']})
    repeated = keys[keys.duplicated(keep=False)]
    if not repeated.empty:
        raise ValueError('%d filled rows at %d repeat a country-item pair (M49, item), for example '
                         '%s.' % (len(repeated), year, sorted(set(map(tuple, repeated.values)))[:5]))
    return out


def value_at_production_times_price(df_crop_value, df_fao_values, year, area_code_by_m49, items,
                                    value_column='crop_provision_gep'):
    """Every pair at the base year valued at production times price, the crop_benefits basis.

    The crop_benefits chain (develop cc5b441, src/crop_benefits/fao/values.py)
    values a crop at FAOSTAT production times that year's USD producer price, resolved country,
    subregion, region and world, and the pollination chain stages that table. Valuing every pair
    that way, rather than at FAOSTAT's reported value where one exists, puts crop provision and
    pollination on one gross basis. The year's reported values are cleared and every
    pair is refilled from the values table, so a pair FAOSTAT reports and the values table cannot
    price keeps its row with a missing value: the keys stay, and the gap shows. A values-table zero
    stays zero. Other years keep FAOSTAT's reported values.

    Args:
        df_crop_value (pd.DataFrame): the cleaned long value frame, thousand USD.
        df_fao_values (pd.DataFrame): the staged fao_values table.
        year (int): the year to value, the account's base year.
        area_code_by_m49 (dict): normalized M49 code -> FAO area code.
        items (iterable): the items the service values, as in impute_missing_crop_values.
        value_column (str): the value column.

    Returns:
        pd.DataFrame: impute_missing_crop_values' output on the cleared year, every valued pair at
        the year carrying value_source 'price_<level>'.
    """
    df = df_crop_value.copy()
    df.loc[df['year'] == year, value_column] = np.nan
    return impute_missing_crop_values(df, df_fao_values, year, area_code_by_m49, items, value_column,
                                      keep_zero=True)


def items_without_group_totals(items, aggregate_items):
    """The commercial item list with every FAOSTAT group total taken out, in every country.

    A group total ("Oilcrops Primary", "Roots and Tubers, Total", "Sugar Crops Primary") adds up
    crops the list also carries, so counting it beside them counts those crops twice. Taking it out
    of the list keeps it out of the reported values and out of the gaps the fill looks for alike,
    and lets the fill value its member crops wherever FAOSTAT reports production without a value.

    Args:
        items (iterable): the configured item names.
        aggregate_items (iterable): the configured group-total names.

    Returns:
        list: the items, in their configured order, without the group totals.
    """
    aggregates = set(aggregate_items)
    return [item for item in items if item not in aggregates]


# =================================================================================================
# Subsistence component: the crops a smallholder household grows and eats rather than sells.
#
# A port of the reference pipeline, step for step, so the library produces its figure rather than
# quoting it. The chain is five stages:
#
#   01  own consumption  = cropland area x smallholder area share x value per hectare x own share
#   03  interpolation    = fill a surveyed country's missing years from a per-country regression
#   04  extrapolation    = fill an unsurveyed country from a global regression on cropland area
#   05  valuation        = x the CWoN land rental rate, then deflated to the base year by CPI
#   00  delivery         = the base-year panel joined onto the account's country list
#
# Reproducing the reference is what makes a disagreement with it worth stating: a disagreement is
# only actionable when both sides run the same numbers. What the reproduction cannot test is an
# error the reference makes that this makes too -- so where one is known, the account publishes its
# own arithmetic and the reference's beside it. `subsistence_own_consumption` computes both in one
# pass for exactly that reason.
# =================================================================================================

# FAO RuLIS stacks four indicators in one export. The one beside this is the share of agricultural
# production SOLD at market -- close to its complement -- so the selection is on the full string.
RULIS_OWN_CONSUMPTION_INDICATOR = (
    'Value of crop used for own consumption, share of total value of crop production (%)')
RULIS_SOLD_AT_MARKET_INDICATOR = (
    'Value of agricultural production sold at the market, share of total value of agricultural '
    'production (%)')
# RuLIS reports each indicator at sixteen disaggregations. The national figure describes the
# country; the rest split it by settlement, household composition or expenditure quintile.
RULIS_NATIONAL = 'National'
RULIS_SETTLEMENT_DISAGGREGATIONS = ('Rural', 'Urban')

# Lowder et al. (2021) tabulate farm size by region four ways; the share of agricultural area is the
# row this needs, and holdings under two hectares are the two columns it sums. The second column
# name carries an en dash, which is what the published table uses.
LOWDER_AREA_SHARE_ROW = 'share of agricultural area (%)'
LOWDER_SMALLHOLDER_COLUMNS = ('< 1 ha', '1–2 ha')

# FAOSTAT's Land Use domain, which carries both areas and the production intensity.
LAND_USE_VALUE_PER_AREA_ELEMENT = 'Value of agricultural production (Int. $) per Area'
LAND_USE_CROPLAND_ITEM = 'Cropland'
# The intensity FAOSTAT publishes is per hectare of agricultural land, not of cropland, which
# is what makes agricultural land the right denominator when deriving the PPP factor below.
LAND_USE_AGRICULTURAL_LAND_ITEM = 'Agricultural land'
PER_AREA_COLUMN = 'Agricultural Production per Area (USD_PPP/ha)'

# The panel's span, and the World Bank income classes the extrapolation is built over.
SUBSISTENCE_FIRST_YEAR = 2004
SUBSISTENCE_LAST_YEAR = 2021
EXTRAPOLATION_INCOME_CLASSES = ('L', 'LM')
EXTRAPOLATION_CANDIDATE_FEATURES = ('Value', 'cropland_ha_1000', 'agricultural_land_ha_1000',
                                    'ag_value_per_area_int_usd')
EXTRAPOLATION_MINIMUM_TRAINING_ROWS = 20
EXTRAPOLATION_FOLDS = 5
COVARIATE_COLUMNS = ('GDP_capita', 'Value', 'cropland_ha_1000', 'agricultural_land_ha_1000',
                     'ag_value_per_area_int_usd', 'smallholder_lt2ha_share_pct',
                     'is_low_income', 'is_lower_middle_income')

# Both survey shares are published as percentages, and FAOSTAT publishes both areas in thousands of
# hectares against an intensity per single hectare. Those three facts are what the reference's
# arithmetic gets wrong, and each conversion is written out at the point it happens rather than
# hidden behind a named constant.

# The reference resolves countries by name and needs one alias to do it.
SUBSISTENCE_COUNTRY_ALIASES = {'United Republic of Tanzania': 'Tanzania, United Republic of'}


def fold_country_name(name):
    """A country name reduced to lowercase ASCII words, for matching one source's spelling to
    another's. Accents, punctuation and ampersands all fall out."""
    import re
    import unicodedata

    if pd.isna(name):
        return ''
    ascii_name = (unicodedata.normalize('NFKD', str(name))
                  .encode('ascii', 'ignore').decode('ascii'))
    return re.sub(r'\s+', ' ',
                  re.sub(r'[^a-z0-9]+', ' ',
                         str(ascii_name).lower().strip().replace('&', ' and '))).strip()


def attach_iso3_by_name(df, df_iso, column='Country'):
    """ISO3 codes joined on the folded country name, filling rather than replacing what is there.

    Args:
        df (pd.DataFrame): rows carrying a country name.
        df_iso (pd.DataFrame): the ISO-3166 table, with `name` and `alpha-3`.
        column (str): the name column to resolve.

    Returns:
        pd.DataFrame: with `alpha-3` filled where it was missing.
    """
    iso = df_iso[['name', 'alpha-3']].copy()
    iso['country_key'] = iso['name'].apply(fold_country_name)
    out = df.copy()
    out['country_key'] = out[column].replace(SUBSISTENCE_COUNTRY_ALIASES).apply(fold_country_name)
    out = pd.merge(out, iso[['country_key', 'alpha-3']], on='country_key', how='left',
                   suffixes=('', '_iso'))
    if 'alpha-3_iso' in out.columns:
        out['alpha-3'] = (out['alpha-3'].combine_first(out['alpha-3_iso'])
                          if 'alpha-3' in out.columns else out['alpha-3_iso'])
        out = out.drop(columns=['alpha-3_iso'])
    return out.drop(columns=['country_key'])


def national_own_consumption_shares(df_rulis):
    """RuLIS rows reduced to the national own-consumption share, one row per country and year.

    A country RuLIS surveyed but never reported nationally keeps its rural and urban figures
    averaged into a national one, which is what keeps Georgia in the panel.
    """
    df = df_rulis.drop(columns=[c for c in df_rulis.columns if 'unnamed' in c.lower()])
    df = df[df['Indicator'] != RULIS_SOLD_AT_MARKET_INDICATOR]
    if df.empty:
        raise NameError(
            'The RuLIS export carries nothing once the sold-at-market indicator is dropped; its '
            'indicators are %s. That indicator is close to this one\'s complement, so reading it '
            'would value the commercial half as subsistence.'
            % sorted(df_rulis['Indicator'].unique()))
    return df


def add_constructed_national_rows(df):
    """A national row for each country that has only rural and urban ones, as their mean."""
    national = df[df['Disaggregation'] == RULIS_NATIONAL]
    without = set(df['Country'].unique()) - set(national['Country'].unique())
    settlement = df[df['Country'].isin(without)
                    & df['Disaggregation'].isin(RULIS_SETTLEMENT_DISAGGREGATIONS)]
    constructed = settlement.groupby(['Country', 'Year', 'Indicator'], as_index=False).agg({
        'Value': 'mean', PER_AREA_COLUMN: 'mean', 'Standard Deviation': 'mean',
        'Number of observations': 'sum', 'Income Classification': 'first'})
    constructed['Disaggregation'] = RULIS_NATIONAL
    return pd.concat([national, constructed], ignore_index=True)


def income_classes_by_country_year(df_wb_hist):
    """The World Bank historical income classification, melted to one row per country and year."""
    df = df_wb_hist.melt(id_vars=['Country'], var_name='Year', value_name='Income Classification')
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df = df.dropna(subset=['Year'])
    df['Year'] = df['Year'].astype(int)
    return df


def production_intensity(df_area_value):
    """Value of agricultural production per hectare, one row per country and year."""
    df = df_area_value.rename(columns={'Area': 'Country'})
    df = df[df['Element'] == LAND_USE_VALUE_PER_AREA_ELEMENT]
    return df[['Country', 'Year', 'Value']].rename(columns={'Value': PER_AREA_COLUMN})


def cropland_area(df_area_value):
    """Cropland area, as FAOSTAT reports it -- in THOUSANDS of hectares, per its Unit column."""
    df = df_area_value.rename(columns={'Area': 'Country'})
    return df[df['Item'] == LAND_USE_CROPLAND_ITEM][['Item', 'Country', 'Year', 'Unit', 'Value']]


def smallholder_area_shares(df_lowder):
    """The share of agricultural area held in farms under two hectares, by region, as a percentage.

    The percentage is left as the source publishes it, because the reference's arithmetic consumes
    it that way and the reference is reproduced before it is corrected.
    """
    kind_column = 'Number or share of farms / agricultural area'
    rows = df_lowder[df_lowder[kind_column] == LOWDER_AREA_SHARE_ROW]
    if rows.empty:
        raise NameError(
            'The Lowder table carries no %r rows; it carries %s. The share of agricultural AREA is '
            'what production is multiplied by, and the share of FARMS sitting beside it in the same '
            'table is about seven times larger.'
            % (LOWDER_AREA_SHARE_ROW, sorted(df_lowder[kind_column].unique())))
    for column in LOWDER_SMALLHOLDER_COLUMNS:
        if column not in rows.columns:
            raise NameError(
                'The Lowder table has no %r column; it carries %s. Both size classes under two '
                'hectares are needed, and dropping one silently halves the component.'
                % (column, list(rows.columns)))
    return rows


def subsistence_own_consumption(df_rulis, df_wb_hist, df_area_value, df_income, df_lowder,
                                df_gross_prod, df_iso):
    """Step 01: own consumption per country and survey year, as the reference computes it.

    The arithmetic on the last line is the reference's, and its units do not agree with the
    sources: FAOSTAT reports cropland in THOUSANDS of hectares against an intensity per SINGLE
    hectare, and the Lowder share is a PERCENTAGE that is never divided by 100. The single /100
    converts only the own-consumption share. The two errors compound to a factor of ten, and this
    reproduces it deliberately -- the `own_con_corrected` column is the same chain with the units
    read as the sources label them.

    Args:
        df_rulis (pd.DataFrame): the FAO RuLIS export.
        df_wb_hist (pd.DataFrame): the World Bank historical income classification.
        df_area_value (pd.DataFrame): the FAOSTAT Land Use extract.
        df_income (pd.DataFrame): the World Bank region and income group table.
        df_lowder (pd.DataFrame): the Lowder et al. (2021) farm-size table.
        df_gross_prod (pd.DataFrame): FAOSTAT gross production value.
        df_iso (pd.DataFrame): the ISO-3166 country table.

    Returns:
        pd.DataFrame: Country, Year, alpha-3, Region, Income group, own_con, own_con_corrected.
    """
    df = pd.merge(national_own_consumption_shares(df_rulis),
                  income_classes_by_country_year(df_wb_hist),
                  how='left', on=['Country', 'Year'])
    df = pd.merge(df, production_intensity(df_area_value), on=['Country', 'Year'], how='left')
    df = add_constructed_national_rows(df)
    df = df.pivot_table(index=['Country', 'Year', PER_AREA_COLUMN], columns='Indicator',
                        values='Value', aggfunc='first').reset_index()
    df = pd.merge(df, cropland_area(df_area_value), on=['Country', 'Year'], how='left')
    df = pd.merge(df, df_income.rename(columns={'Code': 'alpha-3'}), on=['Country'], how='left')
    df = pd.merge(df, smallholder_area_shares(df_lowder), on='Region', how='left')
    df = pd.merge(df, df_gross_prod, on=['Country', 'Year'], how='left')
    df = attach_iso3_by_name(df, df_iso)

    smallholder_percent = sum(pd.to_numeric(df[c], errors='coerce')
                              for c in LOWDER_SMALLHOLDER_COLUMNS)
    own_share_percent = df[RULIS_OWN_CONSUMPTION_INDICATOR]

    # The reference's arithmetic, reproduced.
    df['own_con'] = (df['Value_x'] * smallholder_percent * df[PER_AREA_COLUMN]
                     * own_share_percent / 100.0)
    # The same chain with every unit read as its source labels it: cropland out of thousands of
    # hectares into hectares, and both survey percentages out of 100 into fractions. That is
    # 1000 times larger and 100 times smaller, so ten times the line above.
    df['own_con_corrected'] = (df['Value_x'] * 1000.0
                               * (smallholder_percent / 100.0)
                               * df[PER_AREA_COLUMN]
                               * (own_share_percent / 100.0))
    return df[['Country', 'Year', 'alpha-3', 'Region', 'Income group',
               'own_con', 'own_con_corrected']]


def interpolate_missing_years(df_own, df_gross_prod_usd, df_gdp_per_capita):
    """Step 03: a surveyed country's missing years filled from its own observations.

    Each country is fitted separately on year, GDP per capita and commercial production; a country
    with too few observations to fit falls back to scaling commercial production by its median
    observed ratio.

    The dropna below is the reference's, and it is why eleven countries lose observations they
    had: a country-year missing GDP per capita or commercial production leaves the panel here, and
    an OBSERVED own-consumption value goes with it. Ethiopia has three surveyed years entering this
    step and none leaving it, so every Ethiopian row downstream is a prediction.

    Args:
        df_own (pd.DataFrame): Country, Year, alpha-3, own_con.
        df_gross_prod_usd (pd.DataFrame): Country, Year, Value_gross_prof.
        df_gdp_per_capita (pd.DataFrame): Country, Year, GDP_capita.

    Returns:
        pd.DataFrame: Country, Year, alpha-3, own_con, own_con2.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures

    degree = 1
    features = ['Year', 'GDP_capita', 'Value_gross_prof']

    merged = pd.merge(df_own, df_gross_prod_usd, on=['Year', 'Country'], how='left')
    merged = pd.merge(merged, df_gdp_per_capita, on=['Year', 'Country'], how='left')

    years = pd.DataFrame({'Year': np.arange(SUBSISTENCE_FIRST_YEAR, SUBSISTENCE_LAST_YEAR + 1)})
    complete = df_own[['Country']].dropna().drop_duplicates().merge(years, how='cross')
    df = complete.merge(merged, on=['Country', 'Year'], how='left')
    before = int(df['own_con'].notna().sum())
    df = df.dropna(subset=['Year', 'GDP_capita', 'Value_gross_prof'])
    lost = before - int(df['own_con'].notna().sum())
    if lost:
        hb.log('Interpolation: %d observed own-consumption values left the panel with the rows '
               'that had no GDP per capita or commercial production.' % lost)

    def fit_group(group):
        known = group.dropna(subset=['own_con'])
        if len(known) == 0:
            return group
        if len(known) <= degree:
            ratio = (known['own_con'] / known['Value_gross_prof']).replace(
                [np.inf, -np.inf], np.nan).dropna()
            group['own_con2'] = group['own_con']
            if not ratio.empty:
                missing = group['own_con2'].isna() & group['Value_gross_prof'].notna()
                group.loc[missing, 'own_con2'] = (group.loc[missing, 'Value_gross_prof']
                                                  * ratio.median())
            else:
                group['own_con2'] = group['own_con2'].fillna(known['own_con'].iloc[0])
            return group
        polynomial = PolynomialFeatures(degree=degree, include_bias=False)
        model = LinearRegression().fit(polynomial.fit_transform(known[features].values),
                                       known['own_con'].values)
        group['own_con2'] = group['own_con']
        missing = group['own_con2'].isna()
        predicted = model.predict(polynomial.transform(group[features].values))
        group.loc[missing, 'own_con2'] = predicted[missing.values]
        return group

    out = df.groupby('Country', group_keys=False).apply(fit_group)
    keep = out[(out['own_con2'].notna()) & (out['own_con2'] >= 0)]['Country'].unique()
    out = out[out['Country'].isin(keep) & (out['own_con2'] >= 0)]
    return out[['Country', 'Year', 'alpha-3', 'own_con', 'own_con2']]


def fit_line(x, y):
    """Least-squares intercept and slope, or (None, None) when the fit is not defined."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.nanstd(x) == 0:
        return None, None
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def country_group_folds(countries, max_folds=EXTRAPOLATION_FOLDS):
    """Cross-validation folds that split on country, so a country is never in both sides."""
    groups = sorted(pd.Series(countries).dropna().unique().tolist())
    if len(groups) < 2:
        return []
    k = min(max_folds, len(groups))
    return [set(groups[i::k]) for i in range(k)]


def rank_extrapolation_features(df, feature_columns, target_column='own_con2'):
    """Candidate regressors ranked by absolute correlation, then by cross-validated error."""
    train = df[df[target_column].notna()].dropna(subset=['Country'])
    if len(train) < EXTRAPOLATION_MINIMUM_TRAINING_ROWS:
        raise ValueError('Only %d training rows for the extrapolation, and at least %d are needed.'
                         % (len(train), EXTRAPOLATION_MINIMUM_TRAINING_ROWS))
    rows = []
    for feature in [c for c in feature_columns if c in train.columns and train[c].notna().any()]:
        sub = train[['Country', feature, target_column]].dropna()
        if len(sub) < EXTRAPOLATION_MINIMUM_TRAINING_ROWS:
            continue
        correlation = sub[feature].corr(sub[target_column])
        intercept, slope = fit_line(sub[feature].values, sub[target_column].values)
        if pd.isna(correlation) or intercept is None:
            continue
        errors = []
        for held_out in country_group_folds(sub['Country'].values) or [set()]:
            train_fold = sub[~sub['Country'].isin(held_out)]
            test_fold = sub[sub['Country'].isin(held_out)] if held_out else sub
            if len(train_fold) < 2 or len(test_fold) == 0:
                continue
            fold_intercept, fold_slope = fit_line(train_fold[feature].values,
                                                  train_fold[target_column].values)
            if fold_intercept is None:
                continue
            predicted = np.clip(fold_intercept + fold_slope * test_fold[feature].values, 0, None)
            errors.append(float(np.sqrt(np.mean((test_fold[target_column].values - predicted) ** 2))))
        if not errors:
            continue
        rows.append({'feature': feature, 'abs_pearson_r': float(abs(correlation)),
                     'intercept': intercept, 'slope': slope,
                     'cv_rmse_mean': float(np.mean(errors)), 'n_train_rows': len(sub)})
    if not rows:
        raise ValueError('No candidate regressor had enough non-missing observations.')
    return (pd.DataFrame(rows).sort_values(['abs_pearson_r', 'cv_rmse_mean'],
                                           ascending=[False, True]).reset_index(drop=True))


def extrapolate_to_unsurveyed(df_interpolated, df_wb_hist, df_covariates, df_iso):
    """Step 04: countries no survey reached, filled from a global regression on one covariate.

    This is where the panel stops being survey evidence. The regressor chosen is cropland area,
    which is also the largest term in the formula that produced the target, so the relationship is
    close to circular; and the filled rows outnumber the observed ones by more than twenty-five to
    one. The panel records `own_con_source` per row so a reader can separate them.

    Returns:
        tuple: (panel, chosen feature name).
    """
    income = df_wb_hist.melt(id_vars=['Country'], var_name='Year', value_name='wb_income')
    income = income[income['Year'].str.isdigit()]
    income['Year'] = income['Year'].astype(int)
    income = income[income['Year'].between(SUBSISTENCE_FIRST_YEAR, SUBSISTENCE_LAST_YEAR)]
    income = income[income['wb_income'].isin(EXTRAPOLATION_INCOME_CLASSES)].copy()

    covariates = df_covariates.rename(columns={'name': 'Country'})
    present = [c for c in COVARIATE_COLUMNS if c in covariates.columns]
    covariates = (covariates[['Country', 'Year'] + present]
                  .groupby(['Country', 'Year'], as_index=False)
                  .agg({c: 'mean' for c in present}))

    df = pd.merge(income, df_interpolated, on=['Year', 'Country'], how='left')
    df = pd.merge(df, covariates, on=['Country', 'Year'], how='left')
    df = attach_iso3_by_name(df, df_iso)

    had_own_con = df['own_con'].notna()
    had_own_con2 = df['own_con2'].notna()
    features = [c for c in EXTRAPOLATION_CANDIDATE_FEATURES if c in df.columns]
    ranked = rank_extrapolation_features(df, features)
    best = ranked.iloc[0]['feature']

    train = df[[best, 'own_con2']].dropna()
    intercept, slope = fit_line(train[best].values, train['own_con2'].values)
    predict = df['own_con2'].isna() & df[best].notna()
    df.loc[predict, 'own_con2'] = np.clip(intercept + slope * df.loc[predict, best].values, 0, None)

    df['own_con_source'] = np.where(
        had_own_con, 'observed',
        np.where(had_own_con2, 'interpolated',
                 np.where(df['own_con2'].notna(), 'extrapolated_correlation', 'missing')))
    counts = df['own_con_source'].value_counts().to_dict()
    hb.log('Extrapolation on %r: %s' % (best, counts))
    return df, best


def subsistence_rental_rates(df_coefs):
    """The CWoN table melted to one row per country and decade start, keyed on ISO3.

    The commercial component reads the same workbook keyed on the FAO area code; this component
    joins on ISO3 because the panel it values is keyed that way.
    """
    df = df_coefs.rename(columns={'ISO3': 'alpha-3'})
    melted = df.melt(id_vars=['Order', 'FAO', 'alpha-3', 'Country/territory'],
                     var_name='Decade', value_name='rental_rate')
    melted['Decade_start'] = melted['Decade'].str.extract(r'(\d{4})').astype(int)
    return melted


def apply_subsistence_rental_rate(df_panel, df_coefs):
    """Step 05a: own consumption attributed to land, each year taking its decade's rate."""
    df = pd.merge(df_panel, subsistence_rental_rates(df_coefs), on='alpha-3', how='left')
    df = df[df['Year'] >= df['Decade_start']]
    df = df.sort_values(['alpha-3', 'Year', 'Decade_start']).drop_duplicates(
        ['alpha-3', 'Year'], keep='last')
    df['gep_value'] = df['own_con2'] * df['rental_rate']
    return df


def consumer_price_index(df_cpi, base_year):
    """A CPI index per country with the base year at 100, chained from annual inflation rates."""
    metadata = ['Series Name', 'Series Code', 'Country Name', 'Country Code']
    long = df_cpi.melt(id_vars=metadata, var_name='Year', value_name='Inflation_Rate')
    long['Year'] = pd.to_numeric(long['Year'].str.extract(r'(\d{4})')[0], errors='coerce')
    long = long.dropna(subset=['Year'])
    long['Year'] = long['Year'].astype(int)
    long['Inflation_Rate'] = pd.to_numeric(long['Inflation_Rate'], errors='coerce').fillna(0)

    parts = []
    for _, group in long.groupby('Country Code'):
        if len(group) < 2:
            continue
        group = group.sort_values('Year').reset_index(drop=True)
        group['CPI'] = np.nan
        if group['Inflation_Rate'].sum() == 0:
            group['CPI'] = 100
            parts.append(group)
            continue
        base_rows = group.index[group['Year'] == base_year]
        if len(base_rows) == 0:
            continue
        base = base_rows[0]
        group.loc[base, 'CPI'] = 100
        for i in range(base + 1, len(group)):
            group.loc[i, 'CPI'] = group.loc[i - 1, 'CPI'] * (
                1 + group.loc[i, 'Inflation_Rate'] / 100.0)
        for i in range(base - 1, -1, -1):
            group.loc[i, 'CPI'] = group.loc[i + 1, 'CPI'] / (
                1 + group.loc[i + 1, 'Inflation_Rate'] / 100.0)
        parts.append(group)
    if not parts:
        raise ValueError('No country in the CPI table has a %d row to index on.' % base_year)
    return pd.concat(parts)


def deflate_to_base_year(df_gep, df_cpi, base_year):
    """Step 05b: each year's value restated in base-year money by its own country's CPI."""
    cpi = consumer_price_index(df_cpi, base_year)[['Country Code', 'Year', 'CPI']].rename(
        columns={'Country Code': 'alpha-3'})
    base = cpi[cpi['Year'] == base_year][['alpha-3', 'CPI']].rename(columns={'CPI': 'CPI_base'})
    out = df_gep.merge(cpi, on=['alpha-3', 'Year'], how='left').merge(base, on='alpha-3', how='left')
    out['crop_subsistence_gep'] = out['gep_value'] * (out['CPI_base'] / out['CPI'])
    return out


def subsistence_on_country_list(df_deflated, df_countries, base_year):
    """Step 00: the base-year panel on the account's country list, one row per country.

    The reference joins its panel against the r264 correspondence on a Natural Earth name column
    and delivers 16 of its own 66 valued countries. Collapsing the correspondence to one row per
    country and joining on the ISO3 label keeps every one of them, which is the house rule
    `collapse_countries_to_r250` exists for.
    """
    base = df_deflated[df_deflated['Year'] == base_year]
    countries = utilities.collapse_countries_to_r250(df_countries)
    joined = countries.merge(
        base[['alpha-3', 'own_con', 'own_con2', 'own_con_source', 'rental_rate',
              'crop_subsistence_gep']],
        how='left', left_on='iso3_r250_label', right_on='alpha-3')
    valued_in = int(base['crop_subsistence_gep'].notna().sum())
    valued_out = int(joined['crop_subsistence_gep'].notna().sum())
    if valued_out < valued_in:
        raise ValueError(
            '%d of %d valued countries did not land on the account country list. A country that '
            'does not match is dropped silently and the table still looks complete, which is how '
            'the reference delivers a fifth of its own estimate.'
            % (valued_in - valued_out, valued_in))
    joined['year'] = base_year
    return joined


# The regional median needs enough observations behind it to mean anything. Middle East and North
# Africa has one survey and East Asia and Pacific two, so those fall back to the global median and
# every row records which it used.
SUBSISTENCE_MINIMUM_SURVEYS_PER_REGION = 3


def impute_own_consumption_shares(df_observed, df_income,
                                  minimum_per_region=SUBSISTENCE_MINIMUM_SURVEYS_PER_REGION):
    """An own-consumption share for every country, observed where a survey exists and imputed where
    it does not, with the source of each recorded.

    This is the correction to the reference's extrapolation, and the reason for it is that the two
    approaches impute different things. The reference regresses the own-consumption *level* on
    cropland area across countries, which fills 1,339 of its 1,610 rows -- and cropland area is the
    largest term in the formula that produced the level being fitted, so the fit is close to
    circular and the fitted rows swamp the 49 observed ones. What the survey actually measures is a
    *share*: a ratio of two quantities that move together, bounded between nothing and everything,
    and far more portable across countries than a total is. So the share is what gets imputed here,
    and the country's own cropland, own production intensity and own regional farm-size structure
    supply everything else. An unsurveyed country's estimate is then built from four numbers of
    which three are its own.

    Args:
        df_observed (pd.DataFrame): Country and Value, the observed national shares as percentages.
        df_income (pd.DataFrame): the World Bank table carrying Country and Region.
        minimum_per_region (int): surveys a region needs before its median is used.

    Returns:
        pd.DataFrame: Country, own_consumption_share (a fraction), share_source.
    """
    observed = df_observed.merge(df_income[['Country', 'Region']], on='Country', how='left')
    counts = observed.groupby('Region')['Value'].count()
    medians = observed.groupby('Region')['Value'].median()
    usable = {region: medians[region] for region in medians.index
              if counts[region] >= minimum_per_region}
    global_median = observed['Value'].median()

    rows = []
    for _, row in df_income.iterrows():
        country, region = row['Country'], row.get('Region')
        match = observed[observed['Country'] == country]
        if len(match):
            rows.append((country, match['Value'].iloc[0] / 100.0, 'observed'))
        elif region in usable:
            rows.append((country, usable[region] / 100.0,
                         'regional median (%s, n=%d)' % (region, counts[region])))
        elif pd.notna(global_median):
            rows.append((country, global_median / 100.0, 'global median'))
    out = pd.DataFrame(rows, columns=['Country', 'own_consumption_share', 'share_source'])
    hb.log('Own-consumption shares: %d observed, %d regional median, %d global median.'
           % ((out['share_source'] == 'observed').sum(),
              out['share_source'].str.startswith('regional').sum(),
              (out['share_source'] == 'global median').sum()))
    return out.drop_duplicates('Country')


def low_and_lower_middle_income_countries(df_wb_hist, year):
    """The countries the account estimates subsistence for in a given year.

    The reference restricts its panel to the World Bank's low and lower-middle-income classes and
    that scope is kept, both because subsistence cropping is negligible above it and because
    changing the scope at the same time as the method would leave the two changes confounded.
    """
    long = df_wb_hist.melt(id_vars=['Country'], var_name='Year', value_name='wb_income')
    long = long[long['Year'].str.isdigit()]
    long['Year'] = long['Year'].astype(int)
    in_year = long[(long['Year'] == year) & (long['wb_income'].isin(EXTRAPOLATION_INCOME_CLASSES))]
    return in_year[['Country', 'wb_income']].drop_duplicates('Country')


def subsistence_value_from_shares(df_area_value, df_lowder, df_income, df_wb_hist, df_shares,
                                  year):
    """Subsistence crop production, built for every eligible country from its own structural data.

    Four factors, of which three are the country's own: its cropland area, its production intensity
    and its region's farm-size structure, with only the own-consumption share imputed where no
    survey reached it. Every unit is read as its source labels it -- cropland out of thousands of
    hectares, both survey figures out of percentages.

    Args:
        df_area_value (pd.DataFrame): the FAOSTAT Land Use extract.
        df_lowder (pd.DataFrame): the Lowder et al. (2021) farm-size table.
        df_income (pd.DataFrame): the World Bank region and income group table.
        df_wb_hist (pd.DataFrame): the World Bank historical income classification.
        df_shares (pd.DataFrame): Country, own_consumption_share, share_source.
        year (int): the year to build.

    Returns:
        pd.DataFrame: Country, alpha-3, Year, and own_con with the shares and terms behind it.
    """
    cropland = cropland_area(df_area_value)
    cropland = cropland[cropland['Year'] == year][['Country', 'Value']].rename(
        columns={'Value': 'cropland_1000_ha'})
    intensity = production_intensity(df_area_value)
    intensity = intensity[intensity['Year'] == year][['Country', PER_AREA_COLUMN]]

    rows = smallholder_area_shares(df_lowder)
    smallholder = rows[['Region']].copy()
    smallholder['smallholder_area_share'] = sum(
        pd.to_numeric(rows[c], errors='coerce') for c in LOWDER_SMALLHOLDER_COLUMNS) / 100.0

    df = low_and_lower_middle_income_countries(df_wb_hist, year)
    df = df.merge(df_income[['Country', 'Region', 'Code']].rename(columns={'Code': 'alpha-3'}),
                  on='Country', how='left')
    df = df.merge(smallholder, on='Region', how='left')
    df = df.merge(cropland, on='Country', how='left')
    df = df.merge(intensity, on='Country', how='left')
    df = df.merge(df_shares, on='Country', how='left')

    df['Year'] = year
    df['own_con'] = (df['cropland_1000_ha'] * 1000.0
                     * df['smallholder_area_share']
                     * df[PER_AREA_COLUMN]
                     * df['own_consumption_share'])
    complete = df['own_con'].notna()
    hb.log('Subsistence from shares, %d: %d eligible countries, %d with every term present.'
           % (year, len(df), int(complete.sum())))
    return df[complete].copy()


def agricultural_ppp_factors(df_area_value, df_value_of_production, df_income, year,
                             minimum_per_region=SUBSISTENCE_MINIMUM_SURVEYS_PER_REGION):
    """International dollars per market US dollar of agricultural output, from FAOSTAT itself.

    The account reports 2019 US dollars and takes FAOSTAT's current-year values as already being
    that, which holds for the Value of Production table. It does not hold for the production
    intensity this component multiplies by: FAOSTAT publishes `Value of agricultural production
    (Int. $) per Area` only in international dollars, so there is no current-US$ version to read
    instead, and multiplying by it unconverted puts the estimate in international dollars.

    No external conversion table is needed, because FAOSTAT publishes the same quantity both ways.
    Agricultural land times the intensity is total agricultural output in international dollars;
    the Value of Production table reports that same output in current US dollars. Their ratio is
    the agricultural PPP factor for that country and year, derived from the one source the rest of
    the component already reads. Across 156 countries in 2019 it has a median of 0.995.

    A country FAOSTAT gives no aggregate value for takes its region's median, and failing that the
    global median, recorded the same way the own-consumption share is.

    Args:
        df_area_value (pd.DataFrame): the FAOSTAT Land Use extract.
        df_value_of_production (pd.DataFrame): the FAOSTAT Value of Production bulk.
        df_income (pd.DataFrame): the World Bank table carrying Country and Region.
        year (int): the year to build factors for.
        minimum_per_region (int): countries a region needs before its median is used.

    Returns:
        pd.DataFrame: Country, ppp_factor, ppp_factor_source.
    """
    areas = df_area_value.rename(columns={'Area': 'Country'})
    land = areas[(areas['Item'] == LAND_USE_AGRICULTURAL_LAND_ITEM)
                 & (areas['Element'] == 'Area') & (areas['Year'] == year)]
    land = land[['Country', 'Value']].rename(columns={'Value': 'agricultural_1000_ha'})
    intensity = areas[(areas['Element'] == LAND_USE_VALUE_PER_AREA_ELEMENT)
                      & (areas['Year'] == year)][['Country', 'Value']].rename(
        columns={'Value': 'int_per_ha'})

    value = df_value_of_production
    value = value[(value['Element Code'] == utilities.FAOSTAT_GROSS_PRODUCTION_VALUE_ELEMENT)
                  & (value['Unit'] == utilities.FAOSTAT_VALUE_UNIT)
                  & (value['Item'] == 'Agriculture')]
    column = 'Y%d' % year
    if column not in value.columns:
        raise NameError('The Value of Production bulk has no %s column, so no PPP factor can be '
                        'derived for %d.' % (column, year))
    value = value[['Area', column]].rename(columns={'Area': 'Country', column: 'agricultural_usd'})
    value['agricultural_usd'] = value['agricultural_usd'] * utilities.FAOSTAT_THOUSAND_USD

    df = land.merge(intensity, on='Country').merge(value, on='Country')
    df = df[(df['agricultural_usd'] > 0) & df['int_per_ha'].notna()
            & df['agricultural_1000_ha'].notna()]
    df['ppp_factor'] = (df['agricultural_1000_ha'] * 1000.0 * df['int_per_ha']
                        / df['agricultural_usd'])
    observed = df[['Country', 'ppp_factor']].merge(df_income[['Country', 'Region']],
                                                   on='Country', how='left')
    counts = observed.groupby('Region')['ppp_factor'].count()
    medians = observed.groupby('Region')['ppp_factor'].median()
    usable = {r: medians[r] for r in medians.index if counts[r] >= minimum_per_region}
    global_median = observed['ppp_factor'].median()

    rows = []
    for _, row in df_income.iterrows():
        country, region = row['Country'], row.get('Region')
        match = observed[observed['Country'] == country]
        if len(match):
            rows.append((country, float(match['ppp_factor'].iloc[0]), 'FAOSTAT, this country'))
        elif region in usable:
            rows.append((country, float(usable[region]), 'regional median (%s)' % region))
        elif pd.notna(global_median):
            rows.append((country, float(global_median), 'global median'))
    out = pd.DataFrame(rows, columns=['Country', 'ppp_factor', 'ppp_factor_source'])
    hb.log('Agricultural PPP factors for %d: %d from the country itself, %d regional, %d global.'
           % (year, (out['ppp_factor_source'] == 'FAOSTAT, this country').sum(),
              out['ppp_factor_source'].str.startswith('regional').sum(),
              (out['ppp_factor_source'] == 'global median').sum()))
    return out.drop_duplicates('Country')


# =================================================================================================
# The crop accounts: total, commercial and subsistence.
#
# The crop authors' November 2026 write-up, with the price details of their code
# (github.com/martaszk/gep_own_consumption at a07911e). Total is production x price x rental rate over every crop.
# Subsistence is the part grown on farms under 2 ha and eaten by the household, out of FAOSTAT's
# reported crop value where there is one.
# Commercial is what is left, so the two parts add up to the total and neither is counted twice.
#
# Two price choices set it apart from `value_at_production_times_price`: a country price far above
# the crop's world median is replaced by that median (CWoN's rule), and a missing price takes the
# production-weighted median of the subregion, region or world instead of the plain one.
# =================================================================================================

CROP_YEAR_KEYS = ['iso3', 'item_code_fao', 'year']
# FAOSTAT element codes of the producer price.
PRODUCER_PRICE_USD = 5532
PRODUCER_PRICE_SLC = 5531
# FAOSTAT Value of Production: all crops together, gross production value in current thousand USD.
ALL_CROPS_ITEM = 2041
CURRENT_USD_VALUE = 57
# FAOSTAT's China is the mainland, Hong Kong, Macao and Taiwan together, and each is also an area of its own.
CHINA_AGGREGATE_M49 = 159


def un_regions(df_iso, overrides):
    """The UN region and subregion per ISO3, the intermediate region (Eastern Africa) where there is one.

    Args:
        df_iso (pd.DataFrame): the ISO 3166 table with alpha-3, region, sub-region and intermediate-region.
        overrides (dict): ISO3 -> [subregion, region] where the table gives none (Taiwan).

    Returns:
        pd.DataFrame: iso3, subregion and region.
    """
    df = pd.DataFrame({'iso3': df_iso['alpha-3'],
                       'subregion': df_iso['intermediate-region'].fillna(df_iso['sub-region']),
                       'region': df_iso['region']})
    for iso3, (subregion, region) in overrides.items():
        df.loc[df['iso3'] == iso3, ['subregion', 'region']] = [subregion, region]
    return df


def interpolated_percentile(values, percentile):
    """The percentile as Stata's _pctile computes it, which is what CWoN's outlier rule uses."""
    values = np.sort(np.asarray(values, dtype=float))
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan
    position = len(values) * percentile / 100
    index = int(np.floor(position))
    if position > index or index == 0:
        return values[min(index, len(values) - 1)]
    return (values[index - 1] + values[min(index, len(values) - 1)]) / 2


def faostat_rows_by_iso3(df_raw, iso3_by_m49):
    """FAOSTAT rows with their ISO3, a dissolved state's on its successor. Areas that are no country are dropped.

    The China aggregate goes first. The successor map puts it on the mainland's code, where it would
    stand beside the mainland's own row.
    """
    m49 = df_raw['Area Code (M49)'].astype(str).str.replace("'", '', regex=False).astype(int)
    df = utilities.normalize_m49_codes(df_raw[m49 != CHINA_AGGREGATE_M49], 'Area Code (M49)')
    df['iso3'] = df['Area Code (M49)'].map(iso3_by_m49)
    return df.dropna(subset=['iso3'])


def check_one_row_per_key(df, keys, what):
    """Raise where two rows share a key, naming the first. Neither their sum nor their mean is a source value."""
    duplicated = df[df.duplicated(keys, keep=False)]
    if len(duplicated):
        raise ValueError('%d rows of %s share a key, the first at %s. Say which FAOSTAT area to keep.' % (
            len(duplicated), what, duplicated.iloc[0][keys].to_dict()))


def own_country_prices(df_prices_raw, df_fx, iso3_by_m49, iqr_multiplier, usd_copy_fx_tolerance):
    """Each country's own producer price in USD per tonne, with outliers set to the world median.

    The USD price FAOSTAT reports comes first, then its SLC price at the World Bank's Atlas exchange
    rate. A USD price equal to the SLC price while the two currencies are not at par is a copy and is
    not used. A price at or above the crop and year's median plus `iqr_multiplier` interquartile
    ranges is replaced by that median. A dissolved state's prices go to its successor.

    Args:
        df_prices_raw (pd.DataFrame): the FAOSTAT producer-price bulk, normalized layout.
        df_fx (pd.DataFrame): iso3, year and lcu_per_usd.
        iso3_by_m49 (dict): M49 code -> ISO3.
        iqr_multiplier (float): CWoN uses 1.5.
        usd_copy_fx_tolerance (float): how far from 1 the exchange rate may be for equal USD and SLC
            prices to be believed.

    Returns:
        pd.DataFrame: CROP_YEAR_KEYS, price and price_source, priced rows only.

    Raises:
        ValueError: if a country has two prices for one crop, year and currency.
    """
    df = df_prices_raw[(df_prices_raw['Months'] == 'Annual value') & df_prices_raw['Value'].notna()
                       & df_prices_raw['Element Code'].isin([PRODUCER_PRICE_USD, PRODUCER_PRICE_SLC])]
    df = faostat_rows_by_iso3(df, iso3_by_m49).rename(columns={'Item Code': 'item_code_fao', 'Year': 'year'})
    keys = CROP_YEAR_KEYS + ['Element Code']
    check_one_row_per_key(df, keys, 'the producer prices')
    df = df.set_index(keys)['Value'].unstack('Element Code').reindex(columns=[PRODUCER_PRICE_USD, PRODUCER_PRICE_SLC])
    df = df.where(df > 0).reset_index().merge(df_fx, on=['iso3', 'year'], how='left')
    copy = np.isclose(df[PRODUCER_PRICE_USD], df[PRODUCER_PRICE_SLC], rtol=1e-9) & (
        (df['lcu_per_usd'] - 1).abs() > usd_copy_fx_tolerance)
    usd = df[PRODUCER_PRICE_USD].mask(copy)
    df['price'] = usd.fillna(df[PRODUCER_PRICE_SLC] / df['lcu_per_usd'])
    df['price_source'] = np.where(usd.notna(), 'country', 'country_slc')
    df = df.dropna(subset=['price'])[CROP_YEAR_KEYS + ['price', 'price_source']]
    grouped = df.groupby(['item_code_fao', 'year'])['price']
    median, lower, upper = (grouped.transform(interpolated_percentile, q) for q in (50, 25, 75))
    df['price'] = df['price'].mask(df['price'] >= median + iqr_multiplier * (upper - lower), median)
    return df


def fill_country_price_gaps(df_own, substitutes, year):
    """The year's country prices, gaps filled from a related crop and then from neighbouring years.

    Args:
        df_own (pd.DataFrame): own_country_prices' output, every year.
        substitutes (dict): item code -> item codes whose mean price it takes when it has none.
        year (int): the year wanted.

    Returns:
        pd.DataFrame: one row per iso3 and item_code_fao with price and price_source.
    """
    wide = df_own.pivot(index=['iso3', 'item_code_fao'], columns='year', values='price')
    source = df_own[df_own['year'] == year].set_index(['iso3', 'item_code_fao'])['price_source']
    for item, related in substitutes.items():
        mean = wide[wide.index.isin([int(i) for i in related], level='item_code_fao')].groupby('iso3').mean()
        mean.index = pd.MultiIndex.from_product([mean.index, [int(item)]], names=wide.index.names)
        before = wide.reindex(wide.index.union(mean.index))
        wide = before.fillna(mean)
        taken = wide.index[before[year].isna() & wide[year].notna()]
        source = pd.concat([source, pd.Series('country_related_crop', index=taken)])
    filled = wide.reindex(columns=range(wide.columns.min(), wide.columns.max() + 1)).interpolate(
        axis=1, method='index', limit_area='inside')[year].dropna()
    out = filled.rename('price').to_frame()
    out['price_source'] = source.reindex(out.index).fillna('country_interpolated')
    return out.reset_index()


def weighted_median_by(df, by, value, weight):
    """The smallest value in each group at which the running weight reaches half the group's."""
    rows = df[df[value].notna() & (df[weight] > 0)].sort_values(by + [value])
    grouped = rows.groupby(by)[weight]
    half = rows[grouped.cumsum() >= grouped.transform('sum') / 2]
    return half.groupby(by)[value].first()


def value_crops_at_weighted_prices(df_production, df_own, df_country_prices, df_regions, year):
    """The year's gross value per country and crop, production x price.

    A pair without a country price takes the production-weighted median of its subregion, then its
    region, then the world. Only prices observed in that year are donors, so a filled price never
    prices another country.

    Args:
        df_production (pd.DataFrame): CROP_YEAR_KEYS and total_production_tonnes, the crops valued.
        df_own (pd.DataFrame): own_country_prices' output, the donors.
        df_country_prices (pd.DataFrame): fill_country_price_gaps' output.
        df_regions (pd.DataFrame): iso3, subregion and region.
        year (int): the year to value.

    Returns:
        pd.DataFrame: iso3, item_code_fao, total_production_tonnes, price, price_source and
        gross_value_usd. A pair nothing prices keeps its row with a missing value.
    """
    df = df_production[(df_production['year'] == year) & (df_production['total_production_tonnes'] > 0)]
    df = df[['iso3', 'item_code_fao', 'total_production_tonnes']].merge(df_regions, on='iso3', how='left')
    donors = df.merge(df_own.loc[df_own['year'] == year, ['iso3', 'item_code_fao', 'price']],
                      on=['iso3', 'item_code_fao'])
    df = df.merge(df_country_prices, on=['iso3', 'item_code_fao'], how='left')
    for level, by in (('subregion', ['subregion', 'item_code_fao']), ('region', ['region', 'item_code_fao']),
                      ('world', ['item_code_fao'])):
        median = weighted_median_by(donors, by, 'price', 'total_production_tonnes').rename('level_price')
        df = df.merge(median, left_on=by, right_index=True, how='left')
        take = df['price'].isna() & df['level_price'].notna()
        df.loc[take, 'price_source'] = level
        df['price'] = df['price'].fillna(df.pop('level_price'))
    df['gross_value_usd'] = df['total_production_tonnes'] * df['price']
    return df.drop(columns=['subregion', 'region'])


def reported_crop_value(df_value_raw, iso3_by_m49, year):
    """FAOSTAT's own value of all crops per country in the year, in USD, indexed by ISO3.

    Args:
        df_value_raw (pd.DataFrame): the FAOSTAT Value of Production bulk, wide layout.
        iso3_by_m49 (dict): M49 code -> ISO3.
        year (int): the year wanted.

    Returns:
        pd.Series: the reported values. A country FAOSTAT gives none, or zero, is absent.

    Raises:
        ValueError: if a country has two values.
    """
    column = 'Y%d' % year
    df = df_value_raw[(df_value_raw['Item Code'] == ALL_CROPS_ITEM) & (df_value_raw['Element Code'] == CURRENT_USD_VALUE)
                      & (df_value_raw[column] > 0)]
    df = faostat_rows_by_iso3(df, iso3_by_m49)
    check_one_row_per_key(df, ['iso3'], 'the reported crop values')
    return df.set_index('iso3')[column] * utilities.FAOSTAT_THOUSAND_USD


def total_commercial_and_subsistence(df_crop_values, rental_rates, df_shares, reported_values=None):
    """The three crop accounts per country, at one rental rate.

    Args:
        df_crop_values (pd.DataFrame): value_crops_at_weighted_prices' output.
        rental_rates (pd.Series): the year's CWoN cropland rental rate, indexed by ISO3.
        df_shares (pd.DataFrame): iso3_r250_label, smallholder_share_pct (share of crop value from farms
            under 2 ha) and own_share_pct (share of that the household eats). Only the countries in
            the subsistence scope have a row.
        reported_values (pd.Series): reported_crop_value's output. Given, subsistence starts from it and
            uses the total's gross value only where it has none. Left out, both use the total's.

    Returns:
        pd.DataFrame: one row per country with a rental rate. Outside the subsistence scope the
        subsistence column is missing and commercial equals total.
    """
    gross = df_crop_values.groupby('iso3')['gross_value_usd'].sum(min_count=1)
    df = gross.rename_axis('iso3_r250_label').reset_index()
    df['rental_rate'] = df['iso3_r250_label'].map(rental_rates)
    df = df.dropna(subset=['gross_value_usd', 'rental_rate']).merge(
        df_shares, on='iso3_r250_label', how='left', validate='1:1')
    subsistence_base = df['gross_value_usd']
    if reported_values is not None:
        subsistence_base = df['iso3_r250_label'].map(reported_values).fillna(subsistence_base)
    df['crop_total_gep'] = df['gross_value_usd'] * df['rental_rate']
    df['crop_subsistence_gep'] = (subsistence_base * df['rental_rate'] * df['smallholder_share_pct'] / 100
                                  * df['own_share_pct'] / 100)
    df['crop_commercial_gep'] = df['crop_total_gep'] - df['crop_subsistence_gep'].fillna(0)
    return df
