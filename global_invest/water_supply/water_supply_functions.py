"""The authors' hydropower resource rent, with the value inferred from CWoN wealth beside it,
agricultural-water valuation using the GEP-WaterUse-Agriculture coefficients and crop values,
and municipal water. The municipal value is the authors' final table, imported and checked by `municipal_gep_by_country`. The domestic
valuation at the premium-implied price is kept only as a comparison variant. Provenance is in
the method note and the evidence record, not here.
"""
import numpy as np
import pandas as pd

# The capitalization rate is `water_supply_hydropower_capitalization_rate` in es_parameters. It is
# CWoN's, not the account's discount rate; the method page says why.
HYDROPOWER_HORIZON_YEARS = 100    # the CWoN capitalization horizon
HYDROPOWER_GEP_YEAR = 2019

# The authors' resource rent: the World Bank's CWoN 2024 hydropower valuation workbook, sheet
# Database, revenues (column W) minus total costs (column Y), nominal USD, hydropower rows.
HYDROPOWER_WORKBOOK_SHEET = 'Database'
HYDROPOWER_WORKBOOK_REVENUE = 'Revenues\n(USD nominal)'
HYDROPOWER_WORKBOOK_COST = 'Total costs\n(USD nominal)'
HYDROPOWER_WORKBOOK_COLUMN_POSITIONS = {HYDROPOWER_WORKBOOK_REVENUE: 22,   # W
                                        HYDROPOWER_WORKBOOK_COST: 24}      # Y
# The workbook uses the World Bank's current country names; the CWoN wealth table, whose
# countryname and countrycode map the rest, still carries these three under their earlier names.
HYDROPOWER_WORKBOOK_RENAMES = {'Czechia': 'Czech Republic', 'North Macedonia': 'Macedonia, FYR',
                               'Turkiye': 'Turkey'}

# The authors' public rent table, their repository's CWON_resource_rent_data.csv: the workbook's
# revenues and total costs per country-year in whole dollars, resource_rent their difference.
# It uses the workbook's country names. Where the workbook is staged the two must agree within
# a dollar, the public file's rounding.
HYDROPOWER_PUBLIC_RENT = 'resource_rent'
HYDROPOWER_PUBLIC_WORKBOOK_TOLERANCE_USD = 1.0


def annuity_factor(rate, years=HYDROPOWER_HORIZON_YEARS):
    """Present value of one dollar per year for the horizon: sum of 1/(1+r)^t, t = 1..years."""
    return float(np.sum(1.0 / (1.0 + rate) ** np.arange(1, years + 1)))


def hydropower_rent_from_wealth(wealth_df, capitalization_rate, year=HYDROPOWER_GEP_YEAR):
    """CWoN capitalized hydropower wealth -> the implied constant annual rent per country.

    wealth_df: the CWoN hydro_wealth_cd table (countrycode + YR<year> columns, current USD --
    equal to real 2019 USD in the 2019 base year, and the only variant that covers Venezuela).
    Countries without wealth stay NaN: no data is not zero rent.

    Returns hydropower_gep_wealth_based, every country the wealth table values. It is published
    beside the authors' rent as a comparison (see hydropower_rent_table)."""
    df = wealth_df[['countrycode', f'YR{year}']].rename(
        columns={'countrycode': 'iso3_r250_label',
                 f'YR{year}': 'hydropower_wealth_usd'})
    df['hydropower_gep_wealth_based'] = df['hydropower_wealth_usd'] / annuity_factor(capitalization_rate)
    return df


def _wealth_codes(names, wealth_df, source):
    """Map workbook-style country names to the CWoN wealth table's codes, refusing any it lacks."""
    codes = wealth_df.set_index('countryname')['countrycode']
    names = names.replace(HYDROPOWER_WORKBOOK_RENAMES)
    unmatched = sorted(set(names) - set(codes.index))
    if unmatched:
        raise ValueError(f'{source} countries with no code in the CWoN wealth table: {unmatched}')
    return names.map(codes).values


def hydropower_rent_from_public_table(rent_df, wealth_df, year=HYDROPOWER_GEP_YEAR):
    """The authors' annual hydropower resource rent from their public table, sign kept.

    Args:
        rent_df (pd.DataFrame): the authors' CWON_resource_rent_data table (Country, Year,
            tot_revenue, tot_cost, resource_rent).
        wealth_df (pd.DataFrame): the CWoN wealth table, for its countryname and countrycode.
        year (int): the year to take.

    Returns:
        pd.DataFrame: iso3_r250_label, hydropower_rent_signed_usd and hydropower_rent_status
        (positive, negative, zero, or missing where the rent is not numeric).

    Raises:
        ValueError: if a country has no code in the wealth table or appears twice in the year.
    """
    rows = rent_df[rent_df['Year'] == year]
    codes = _wealth_codes(rows['Country'], wealth_df, 'public rent table')
    if len(set(codes)) != len(codes):
        raise ValueError(f'the public rent table lists a country more than once in {year}')
    out = pd.DataFrame({'iso3_r250_label': codes,
                        'hydropower_rent_signed_usd': pd.to_numeric(rows[HYDROPOWER_PUBLIC_RENT],
                                                                    errors='coerce').values})
    out['hydropower_rent_status'] = np.select(
        [out['hydropower_rent_signed_usd'] > 0, out['hydropower_rent_signed_usd'] < 0,
         out['hydropower_rent_signed_usd'] == 0], ['positive', 'negative', 'zero'], 'missing')
    return out


def hydropower_rent_from_revenue_and_cost(database_df, wealth_df, year=HYDROPOWER_GEP_YEAR):
    """The workbook's annual hydropower resource rent: revenues minus total costs, sign kept.

    It checks the public table where the private workbook is staged. Countries are keyed through
    the CWoN wealth table's own names and codes.

    Args:
        database_df (pd.DataFrame): the workbook's Database sheet as read, header row included.
        wealth_df (pd.DataFrame): the CWoN wealth table, for its countryname and countrycode.
        year (int): the year to take.

    Returns:
        pd.DataFrame: iso3_r250_label and hydropower_rent_workbook_usd (revenues minus total costs,
        missing where a value is not numeric).

    Raises:
        ValueError: if revenues or total costs are not in columns W and Y, or a workbook country
            has no code in the wealth table.
    """
    columns = list(database_df.columns)
    for name, position in HYDROPOWER_WORKBOOK_COLUMN_POSITIONS.items():
        if name not in columns or columns.index(name) != position:
            raise ValueError(f'the workbook does not carry {name!r} in column {position + 1}')
    rows = database_df[(database_df['Year'] == year)
                       & (database_df['Renewable energy asset'] == 'Hydropower')]
    rent = (pd.to_numeric(rows[HYDROPOWER_WORKBOOK_REVENUE], errors='coerce')
            - pd.to_numeric(rows[HYDROPOWER_WORKBOOK_COST], errors='coerce'))
    return pd.DataFrame({'iso3_r250_label': _wealth_codes(rows['Country'], wealth_df, 'workbook'),
                         'hydropower_rent_workbook_usd': rent.values})


def hydropower_rent_table(wealth_df, capitalization_rate, public_rent_df, database_df=None,
                          year=HYDROPOWER_GEP_YEAR):
    """The hydropower table: the authors' resource rent the account reports, and the
    wealth-based value beside it.

    hydropower_gep is the authors' rule applied to their public rent: a negative calculated rent
    counts as zero, and a country the table does not list, or lists without a numeric rent,
    stays missing. hydropower_rent_signed_usd and hydropower_rent_status keep the rent with its
    sign. hydropower_gep_wealth_based is the CWoN-wealth annual value, a comparison. Where the
    private workbook is staged, its revenue minus cost (hydropower_rent_workbook_usd) must match
    the public rent within a dollar in every country either lists.

    Args:
        wealth_df (pd.DataFrame): the CWoN hydro_wealth_cd table.
        capitalization_rate (float): the CWoN capitalization rate.
        public_rent_df (pd.DataFrame): the authors' public CWON_resource_rent_data table.
        database_df (pd.DataFrame or None): the workbook's Database sheet, or None when the
            workbook is not staged.
        year (int): the year to take.

    Returns:
        pd.DataFrame: one row per country in the wealth table.

    Raises:
        ValueError: if the workbook and the public table disagree by more than a dollar.
    """
    out = hydropower_rent_from_wealth(wealth_df, capitalization_rate, year)
    out = out.merge(hydropower_rent_from_public_table(public_rent_df, wealth_df, year),
                    on='iso3_r250_label', how='left', validate='one_to_one')
    out['hydropower_rent_status'] = out['hydropower_rent_status'].fillna("not in the authors' table")
    out['hydropower_gep'] = out['hydropower_rent_signed_usd'].clip(lower=0)   # NaN stays NaN
    if database_df is None:
        out['hydropower_rent_workbook_usd'] = np.nan
        return out
    out = out.merge(hydropower_rent_from_revenue_and_cost(database_df, wealth_df, year),
                    on='iso3_r250_label', how='left', validate='one_to_one')
    public, workbook = out['hydropower_rent_signed_usd'], out['hydropower_rent_workbook_usd']
    listed = public.notna() | workbook.notna()
    apart = listed & ~((public - workbook).abs() <= HYDROPOWER_PUBLIC_WORKBOOK_TOLERANCE_USD)
    if apart.any():
        raise ValueError('the public rent table and the workbook differ by more than $%g in: %s'
                         % (HYDROPOWER_PUBLIC_WORKBOOK_TOLERANCE_USD,
                            sorted(out.loc[apart, 'iso3_r250_label'])))
    return out


def water_supply_gep_by_country(hydropower_df, countries_df):
    """Join the hydropower rent onto the r250 country list by iso3 label, one row per country."""
    columns = ['iso3_r250_label', 'hydropower_gep']
    if 'hydropower_gep_wealth_based' in hydropower_df.columns:
        columns.append('hydropower_gep_wealth_based')
    return countries_df.merge(hydropower_df[columns], on='iso3_r250_label', how='left')


# =============================================================================
# Water-use chain (agriculture / industrial / municipal), in two stages:
# stage one cleans the raw AQUASTAT export into the
# four SDG 6.4.1 efficiency series (US$/m3, wide by country-year); stage two
# joins iso codes on from the withdrawal table's names, merges the two, and
# computes sector GEP = efficiency x withdrawal volume at the survey years.
# Both of the chain's outputs are committed on the drive and replicate: the
# cleaned table bit-exactly, the country-year GEP table to the anchor CSV's own
# 15-significant-digit rounding (max 3e-15 relative).
#
# The drive's PER-COUNTRY outputs are NOT this chain's outputs, and the library
# does not adopt them. The components it reports are computed here from the raw
# AQUASTAT export, by water_use_components_from_chain over script 02's
# country-year table (water_supply_tasks.water_use_components). The committed
# tables stay as comparison anchors, logged beside our values on every run and
# pinned in the test suite. The agriculture table equals 1000 x GEP_total from
# the crop-water valuation (share_20260618/gep_agwater_country_source.csv, a
# separate chain whose scripts are not on the drive), and the all-sector table
# was computed on a newer AQUASTAT vintage with the appendix's deflate-to-2015
# step -- only 3/183 countries reproduce from the staged inputs (median
# committed/computed-at-2019 ratio 0.36, range 0 to 1.25).
# =============================================================================
WATER_USE_YEARS = (2000, 2005, 2010, 2015)   # the AQUASTAT survey years the chain keeps
# The four AQUASTAT series script 01 keeps, renamed to the chain's column names.
WATER_USE_EFFICIENCY_SERIES = {
    'SDG 6.4.1. Water Use Efficiency': 'wue_general_usdpm3',
    'SDG 6.4.1. Irrigated Agriculture Water Use Efficiency': 'wue_irrigation_usdpm3',
    'SDG 6.4.1. Industrial Water Use Efficiency': 'wue_industrial_usdpm3',
    'SDG 6.4.1. Services Water Use Efficiency': 'wue_municipal_usdpm3',
}
# Script 02's name surgery, verbatim: three renames onto the withdrawal table's spellings,
# then iso codes for the names its country map does not carry. The lookup countries keep
# their AQUASTAT names, so their efficiency and withdrawal rows share an iso code but never
# a country name -- the merge leaves them as half-rows with no products (USA, RUS, TUR...).
# The anchor commits that behavior and this pipeline reproduces it.
WATER_USE_COUNTRY_RENAMES = {
    'Cabo Verde': 'Cape Verde',
    "Côte d'Ivoire": "Cote d'Ivoire",
    'Timor-Leste': 'East Timor',
}
WATER_USE_ISO_LOOKUP = {
    'Bolivia (Plurinational State of)': 'BOL',
    'Brunei Darussalam': 'BRN',
    "Democratic People's Republic of Korea": 'PRK',
    'Democratic Republic of the Congo': 'COD',
    'Iran (Islamic Republic of)': 'IRN',
    "Lao People's Democratic Republic": 'LAO',
    'Liechtenstein': 'LIE',
    'Netherlands (Kingdom of the)': 'NLD',
    'Republic of Korea': 'KOR',
    'Republic of Moldova': 'MDA',
    'Russian Federation': 'RUS',
    'Sao Tome and Principe': 'STP',
    'Syrian Arab Republic': 'SYR',
    'Türkiye': 'TUR',
    'United Kingdom of Great Britain and Northern Ireland': 'GBR',
    'United Republic of Tanzania': 'TZA',
    'United States of America': 'USA',
    'Venezuela (Bolivarian Republic of)': 'VEN',
    'Viet Nam': 'VNM',
    # The spellings WATER_USE_COUNTRY_RENAMES produces. That map makes the efficiency and
    # withdrawal tables agree with each other, and the names it settles on are not the ones the
    # r250 list uses, so these six need their iso codes here too.
    'Cape Verde': 'CPV',
    'Congo': 'COG',
    "Cote d'Ivoire": 'CIV',
    'Democratic Republic of Congo': 'COD',
    'East Timor': 'TLS',
    'Eswatini': 'SWZ',
}
WATER_USE_REGIONS_DROPPED = (
    'Australia and New Zealand', 'Central Asia', 'Central and Southern Asia', 'Eastern Asia',
    'Eastern and South-Eastern Asia', 'Europe', 'Europe and Northern America',
    'Land Locked Developing Countries', 'Latin America and the Caribbean',
    'Least Developed Countries', 'Northern Africa', 'Northern Africa and Western Asia',
    'Northern America', 'Oceania', 'Oceania (excluding Australia and New Zealand)',
    'Small Island Developing States', 'South-eastern Asia', 'Southern Asia',
    'Sub-Saharan Africa', 'Western Asia', 'World',
)


def clean_aquastat_water_efficiency(raw_df):
    """Script 01: the raw AQUASTAT export -> the wide country-year efficiency table.

    Args:
        raw_df (pd.DataFrame): the AQUASTAT dissemination export (Variable, Area, Year,
            Value, Unit columns).

    Returns:
        pd.DataFrame: country, year, and the four wue_*_usdpm3 columns -- the US$/m3 rows of
        the four SDG 6.4.1 series pivoted wide.
    """
    df = raw_df[(raw_df['Unit'] == 'US$/m3')
                & raw_df['Variable'].isin(WATER_USE_EFFICIENCY_SERIES)]
    wide = (df.pivot_table(index=['Area', 'Year'], columns='Variable', values='Value',
                           aggfunc='first')
              .rename(columns=WATER_USE_EFFICIENCY_SERIES)
              .rename_axis(index=['country', 'year'], columns=None)
              .reset_index())
    return wide[['country', 'year', 'wue_industrial_usdpm3', 'wue_irrigation_usdpm3',
                 'wue_municipal_usdpm3', 'wue_general_usdpm3']]


def water_use_gep_by_country_year(efficiency_df, withdrawal_df):
    """Script 02: sector GEP per country-year = efficiency (US$/m3) x withdrawal volume (m3).

    Args:
        efficiency_df (pd.DataFrame): clean_aquastat_water_efficiency's output.
        withdrawal_df (pd.DataFrame): the withdrawal table (country, iso_code, year,
            w_agriculture, w_industry, w_munucipal -- the source's spelling, kept).

    Returns:
        pd.DataFrame: the outer merge at the survey years with the three gep_water_* product
        columns, in the anchor's column order.
    """
    wue = efficiency_df.copy()
    wue['country'] = wue['country'].replace(WATER_USE_COUNTRY_RENAMES)
    country_map = withdrawal_df[['iso_code', 'country']].drop_duplicates()
    wue = wue.merge(country_map, on='country', how='left')
    wue['iso_code'] = wue['country'].map(WATER_USE_ISO_LOOKUP).fillna(wue['iso_code'])
    wue = wue[~wue['country'].isin(WATER_USE_REGIONS_DROPPED)]
    df = wue.merge(withdrawal_df, on=['iso_code', 'country', 'year'], how='outer')
    df = df[df['year'].isin(WATER_USE_YEARS)]
    df['gep_water_agricultural'] = df['wue_irrigation_usdpm3'] * df['w_agriculture']
    df['gep_water_industrial'] = df['wue_industrial_usdpm3'] * df['w_industry']
    df['gep_water_municipal'] = df['wue_municipal_usdpm3'] * df['w_munucipal']
    return df[['iso_code', 'country', 'year', 'wue_industrial_usdpm3', 'wue_irrigation_usdpm3',
               'wue_municipal_usdpm3', 'wue_general_usdpm3', 'w_agriculture', 'w_industry',
               'w_munucipal', 'gep_water_agricultural', 'gep_water_industrial',
               'gep_water_municipal']]


def water_use_components_by_country(agriculture_df, all_sector_df, countries_df):
    """The two committed outputs joined onto the r250 country list by label: the agriculture
    component (the sheet's agriculture subgroup) and the all-sector total."""
    df = countries_df.merge(
        agriculture_df[['iso3_r250_label', 'wateruse_ag_gep']].rename(
            columns={'wateruse_ag_gep': 'water_use_agriculture_value_added'}),
        on='iso3_r250_label', how='left')
    df = df.merge(
        all_sector_df[['iso3_r250_label', 'wateruse_gep']].rename(
            columns={'wateruse_gep': 'water_use_all_sector_value_added'}),
        on='iso3_r250_label', how='left')
    return df


def water_use_components_from_chain(gep_by_country_year_df, countries_df):
    """One row per country from OUR calculation: one survey year's agriculture value and
    all-sector sum (the year reporting the most sectors, ties going to the later year), keyed to
    r250 by exact country-name match (iso3_r250_name, then name_long, then
    WATER_USE_ISO_LOOKUP). Unmatched calculation countries keep an empty iso3 so a name drift is
    visible instead of silently dropped."""
    # One row, one year: every sector value in a row comes from the same survey year.
    # `groupby.last()` would not do this, because it takes the last NON-NULL value per column
    # independently and so mixes years within a row (agriculture from 2015, industry from 2010).
    #
    # The row kept is the year reporting the most sectors, ties going to the later year. Latest-
    # year-outright would throw away a complete 2010 for a 2015 carrying one sector; complete-
    # years-only would drop a country like Norway, which reports no agricultural water use in any
    # year.
    sector_cols = ['gep_water_agricultural', 'gep_water_industrial', 'gep_water_municipal']
    sectors_present = gep_by_country_year_df[sector_cols].notna().sum(axis=1)
    ordered = (gep_by_country_year_df.assign(_sectors=sectors_present)
               .sort_values(['_sectors', 'year']))
    latest = ordered.groupby('country', as_index=False).tail(1).drop(columns='_sectors')
    latest['water_use_agriculture_value_added'] = latest['gep_water_agricultural']
    latest['water_use_all_sector_value_added'] = latest[sector_cols].sum(axis=1, min_count=1)
    # The two sectors the account distinguishes, following the authors' split: irrigation, and
    # domestic covering industrial, commercial and residential. Published as their own columns so
    # domestic need not be recovered by subtracting agriculture from the total.
    #
    # These are VALUE ADDED, not a value of water. SDG 6.4.1 is defined as value added over the
    # volume withdrawn, so multiplying the indicator back by the withdrawal returns the value added
    # it was built from. They are named for what they are; the account's figure is a share of them.
    latest['water_use_irrigation_value_added'] = latest['gep_water_agricultural']
    latest['water_use_domestic_value_added'] = latest[
        ['gep_water_industrial', 'gep_water_municipal']].sum(axis=1, min_count=1)
    return _with_country_labels(latest, countries_df)


# The AQUASTAT variables the premium reads, and FAOSTAT's cropland item.
AQUASTAT_IRRIGATED_AREA_CODE = 4313        # Area equipped for irrigation: total, 1000 ha
AQUASTAT_AG_VALUE_ADDED_CODE = 4548        # Agriculture, value added to GDP, current US$
AQUASTAT_IRRIGATED_GVA_SHARE_CODE = 4555   # % of agricultural GVA produced by irrigated agriculture
FAOSTAT_CROPLAND_ITEM_CODE = 6620          # Cropland, element Area, 1000 ha


def cropland_area_from_faostat(land_use_df):
    """FAOSTAT Land Use, long, reduced to the cropland area per country and year.

    Returns m49, Year and cropland_1000ha -- the unit AQUASTAT reports irrigated area in, so the
    two need no conversion between them. M49 is the join key rather than the country name.
    """
    df = land_use_df[(land_use_df['Item Code'] == FAOSTAT_CROPLAND_ITEM_CODE)
                     & (land_use_df['Element'] == 'Area')].copy()
    df['m49'] = df['Area Code (M49)'].astype(str).str.lstrip("'").astype(int)
    return (df.rename(columns={'Value': 'cropland_1000ha'})[['m49', 'Year', 'cropland_1000ha']]
            .dropna(subset=['cropland_1000ha']))


def irrigation_premium_by_country(aquastat_df, cropland_df, year):
    """What an irrigated hectare earns above the same land rainfed, per country.

    This is the quantity that is actually water. A rent is what is left of value added after
    labour and capital are paid, and in crop agriculture that residual is attributed to LAND --
    which rainfed cropland earns too, from soil, climate and terrain. Only the DIFFERENCE is
    attributable to irrigation, so only the difference is carried forward.

    Args:
        aquastat_df (pd.DataFrame): the staged AQUASTAT pull, long, with VariableCode, m49, Year,
            Value.
        cropland_df (pd.DataFrame): FAOSTAT Land Use, with the cropland area in 1000 ha, m49 and
            Year.
        year (int): the account's base year.

    Returns:
        pd.DataFrame: m49, irrigated_area_ha, premium_usd_per_ha and irrigation_premium_usd, one
        row per country that reports every piece at that year.
    """
    wide = (aquastat_df[aquastat_df['Year'] == year]
            .pivot_table(index=['m49'], columns='VariableCode', values='Value', aggfunc='first')
            .reset_index())
    wide.columns = [str(c) for c in wide.columns]
    wide = wide.rename(columns={str(AQUASTAT_IRRIGATED_AREA_CODE): 'irrigated_1000ha',
                                str(AQUASTAT_AG_VALUE_ADDED_CODE): 'ag_value_added_usd',
                                str(AQUASTAT_IRRIGATED_GVA_SHARE_CODE): 'irrigated_gva_percent'})
    needed = ['irrigated_1000ha', 'ag_value_added_usd', 'irrigated_gva_percent']
    missing = [c for c in needed if c not in wide.columns]
    if missing:
        raise ValueError('the AQUASTAT pull has no %s at %d, so the premium cannot be formed'
                         % (', '.join(missing), year))
    wide = wide.dropna(subset=needed)

    cropland = cropland_df[cropland_df['Year'] == year][['m49', 'cropland_1000ha']]
    df = wide.merge(cropland, on='m49', how='inner')
    # A country whose irrigated area is not smaller than its cropland has no rainfed side to
    # compare against, and a share outside [0, 100] is not a share.
    df = df[(df['cropland_1000ha'] > df['irrigated_1000ha'])
            & df['irrigated_gva_percent'].between(0, 100)].copy()

    df['irrigated_area_ha'] = df['irrigated_1000ha'] * 1000.0
    rainfed_area_ha = (df['cropland_1000ha'] - df['irrigated_1000ha']) * 1000.0
    irrigated_va = df['ag_value_added_usd'] * df['irrigated_gva_percent'] / 100.0
    rainfed_va = df['ag_value_added_usd'] * (1 - df['irrigated_gva_percent'] / 100.0)
    df['premium_usd_per_ha'] = (irrigated_va / df['irrigated_area_ha']
                                - rainfed_va / rainfed_area_ha)
    df['irrigation_premium_usd'] = df['premium_usd_per_ha'] * df['irrigated_area_ha']
    return df[['m49', 'irrigated_area_ha', 'premium_usd_per_ha', 'irrigation_premium_usd']]


AQUASTAT_MUNICIPAL_WITHDRAWAL_CODE = 4251   # Municipal water withdrawal, 10^9 m3/year
AQUASTAT_INDUSTRIAL_WITHDRAWAL_CODE = 4252  # Industrial water withdrawal, 10^9 m3/year
AQUASTAT_DESALINATED_CODE = 4264            # Desalinated water produced, 10^9 m3/year


def domestic_withdrawal_by_country(aquastat_df, year):
    """Municipal plus industrial withdrawal per country, in cubic metres, at the account year.

    Withdrawn cubic metres are NOT all ecosystem water, so the priced quantity is
    `domestic_ecosystem_m3`: withdrawal minus desalinated production, floored at zero. Desalinated
    water is manufactured, not provided -- and it is over 100% of domestic withdrawal in Kuwait,
    Qatar and the Maldives, whose ecosystem-provided domestic water is therefore zero. Two
    exclusions are named rather than modelled: water reclaimed from treated wastewater re-prices
    a cubic metre the ecosystem already provided at its first abstraction, and fossil groundwater
    is stock depletion rather than a renewable flow.

    The irrigation premium has no analogue here -- there is no population of industry or
    municipalities operating without water to difference against -- so the domestic value is a
    PRICE of raw water times this quantity.

    Args:
        aquastat_df (pd.DataFrame): the staged AQUASTAT withdrawal pull, long, with VariableCode,
            m49, Year, Value in 10^9 m3/year.
        year (int): the account's base year, applied to the volumes.

    Returns:
        pd.DataFrame: m49, municipal_m3, industrial_m3 and domestic_withdrawal_m3, one row per
        country reporting either sector at that year.
    """
    wide = (aquastat_df[aquastat_df['Year'] == year]
            .pivot_table(index=['m49'], columns='VariableCode', values='Value', aggfunc='first')
            .reset_index())
    wide.columns = [str(c) for c in wide.columns]
    wide = wide.rename(columns={str(AQUASTAT_MUNICIPAL_WITHDRAWAL_CODE): 'municipal_km3',
                                str(AQUASTAT_INDUSTRIAL_WITHDRAWAL_CODE): 'industrial_km3',
                                str(AQUASTAT_DESALINATED_CODE): 'desalinated_km3'})
    for column in ('municipal_km3', 'industrial_km3', 'desalinated_km3'):
        if column not in wide.columns:
            wide[column] = float('nan')
    wide = wide[wide[['municipal_km3', 'industrial_km3']].notna().any(axis=1)].copy()
    wide['municipal_m3'] = wide['municipal_km3'] * 1e9
    wide['industrial_m3'] = wide['industrial_km3'] * 1e9
    wide['desalinated_m3'] = wide['desalinated_km3'] * 1e9
    wide['domestic_withdrawal_m3'] = wide[['municipal_m3', 'industrial_m3']].sum(axis=1, min_count=1)
    wide['domestic_ecosystem_m3'] = (wide['domestic_withdrawal_m3']
                                     - wide['desalinated_m3'].fillna(0.0)).clip(lower=0.0)
    return wide[['m49', 'municipal_m3', 'industrial_m3', 'desalinated_m3',
                 'domestic_withdrawal_m3', 'domestic_ecosystem_m3']]


def apply_raw_water_price(df, price_usd_per_m3):
    """Turn the domestic withdrawal volume into a value of raw water.

    `price_usd_per_m3` has no default. It is the price of the RAW resource -- an abstraction
    charge or resource fee -- not the price of delivered water, which is mostly infrastructure
    and treatment. When it is None the GEP column is absent rather than zero, so a run without a
    chosen price publishes the volume and nothing that reads as an account figure.

    Args:
        df (pd.DataFrame): carries `domestic_ecosystem_m3` -- withdrawal net of desalination,
            the part an ecosystem provided.
        price_usd_per_m3 (float): the raw-water price, or None.

    Returns:
        pd.DataFrame: with `water_use_domestic_gep` added when a price is given.
    """
    out = df.copy()
    if price_usd_per_m3 is None:
        return out
    price = float(price_usd_per_m3)
    if price < 0:
        raise ValueError('water_use_raw_water_price_usd_per_m3 is %r; a price cannot be negative'
                         % price_usd_per_m3)
    out['water_use_domestic_gep'] = out['domestic_ecosystem_m3'] * price
    return out


AQUASTAT_AGRICULTURAL_WITHDRAWAL_CODE = 4250   # Agricultural water withdrawal, 10^9 m3/year


def irrigation_gep_from_premium(premium_df, rent_share):
    """The irrigation GEP per country: the premium times the natural-resource rent share.

    The share applies to the PREMIUM -- what irrigation adds over rainfed -- never to the whole
    irrigated value added, which is the error the premium exists to fix.

    A country's negative premium is clipped to zero here: an account cannot report negative
    provisioning, and every negative case is a country whose irrigated share of area exceeds its
    irrigated share of GVA, which is a data question rather than a value.

    Args:
        premium_df (pd.DataFrame): from irrigation_premium_by_country.
        rent_share (float): the natural-resource share of crop value added, in [0, 1].

    Returns:
        pd.DataFrame: premium_df with `water_use_irrigation_gep` added.
    """
    share = float(rent_share)
    if not 0.0 <= share <= 1.0:
        raise ValueError('the rent share is %r; a share of value added has to sit in [0, 1]'
                         % rent_share)
    out = premium_df.copy()
    out['water_use_irrigation_gep'] = out['irrigation_premium_usd'].clip(lower=0.0) * share
    return out


def implied_raw_water_price(irrigation_gep_total, agricultural_withdrawal_m3):
    """The opportunity-cost price of raw water: what a cubic metre earns in agriculture.

    Irrigation is the sector where water's value CAN be isolated, by the rainfed counterfactual.
    Dividing that value by the water that produced it gives a price per cubic metre, and water
    that can flow to a city instead of a field is worth at least what the field would have paid
    for it -- so the same price values the domestic cubic metres.

    Args:
        irrigation_gep_total (float): the irrigation GEP summed over countries, USD.
        agricultural_withdrawal_m3 (float): agricultural withdrawal in the same year, m3.

    Returns:
        float: USD per cubic metre.

    Raises:
        ValueError: on a non-positive withdrawal, because a price from nothing is not a price.
    """
    if not agricultural_withdrawal_m3 > 0:
        raise ValueError('agricultural withdrawal is %r m3; the implied price needs a positive '
                         'volume' % agricultural_withdrawal_m3)
    return float(irrigation_gep_total) / float(agricultural_withdrawal_m3)


def municipal_groundwater_costs(city_df, scenario, nonenergy_factor, source_year, target_year):
    """Rebase the supplied 2% groundwater non-energy costs before city optimisation.

    Electricity is already in target-year dollars. The source's 2% annualised
    capital plus maintenance is converted once, preserving capacity and missing
    inputs. Output retains the three column names read by the city optimisers.
    It is a cost input, not a municipal benefit or a corrected country table.
    """
    marker = 'municipal_nonenergy_price_year'
    if marker in city_df:
        raise ValueError('City costs already carry a conversion marker; use the original source')
    if not np.isfinite(nonenergy_factor) or nonenergy_factor <= 0:
        raise ValueError('The non-energy conversion factor must be finite and positive')
    nonenergy = f'gw_nonenergy_unit_cost_usd_m3_{scenario}_2pcdr'
    energy = f'gw_energy_cost_2019_usd_m3_{scenario}'
    total = f'gw_unit_cost_2019_usd_m3_{scenario}_2pcdr'
    capacity = f'gw_capacity_m3_year_{scenario}'
    if int(target_year) != 2019:
        raise ValueError('The supplied electricity costs are in 2019 dollars')
    out = city_df[['urban_id', nonenergy, energy, total, capacity]].copy()
    if out['urban_id'].isna().any() or out['urban_id'].duplicated().any():
        raise ValueError('City identifiers must be present and unique')
    for column in (nonenergy, energy, total, capacity):
        values = pd.to_numeric(out[column], errors='raise')
        if ((values < 0) | np.isinf(values)).any():
            raise ValueError(f'Invalid nonnegative finite input in {column}')
        out[column] = values
    source_total = out[nonenergy] + out[energy]
    if not np.allclose(out[total], source_total, rtol=1e-9, atol=1e-12, equal_nan=True):
        raise ValueError('Source total must equal its non-energy and energy components')
    out['municipal_nonenergy_source_usd_m3'] = out[nonenergy]
    out[nonenergy] *= nonenergy_factor
    out[total] = out[nonenergy] + out[energy]
    out['municipal_nonenergy_source_year_assumed'] = int(source_year)
    out[marker] = int(target_year)
    out['municipal_nonenergy_conversion_factor'] = float(nonenergy_factor)
    return out


def municipal_gep_by_country(results_df, countries_df):
    """The authors' final municipal values on the account's countries.

    Their model costs each city's least-cost raw-water supply twice, the second time without
    the sources it selected and the candidates on their flow paths, and sums the difference
    over the cities valued in both problems, so a country with unvalued cities carries a
    partial total. The table already carries the account's r250 labels, so this checks it
    rather than reshapes it. A country they could not value stays missing, never zero.

    Args:
        results_df (pd.DataFrame): `iso3_r250_label` and `wateruse_municipal_gep`, one row per
            country.
        countries_df (pd.DataFrame): the account's countries, with `iso3_r250_label`.

    Returns:
        pd.DataFrame: iso3_r250_label and water_use_domestic_gep.

    Raises:
        ValueError: on a missing column, a repeated or unknown label, or a negative value. The
            replacement problem only removes sources, so its cost cannot fall below the baseline.
    """
    for column in ('iso3_r250_label', 'wateruse_municipal_gep'):
        if column not in results_df.columns:
            raise ValueError('the municipal results table has no %r column' % column)
    df = results_df[['iso3_r250_label', 'wateruse_municipal_gep']].copy()
    if df['iso3_r250_label'].duplicated().any():
        raise ValueError('repeated labels in the municipal results: %s'
                         % sorted(df.loc[df['iso3_r250_label'].duplicated(), 'iso3_r250_label']))
    unknown = sorted(set(df['iso3_r250_label']) - set(countries_df['iso3_r250_label']))
    if unknown:
        raise ValueError('municipal results for labels the account does not carry: %s' % unknown)
    if (df['wateruse_municipal_gep'] < 0).any():
        raise ValueError('negative municipal values: %s'
                         % sorted(df.loc[df['wateruse_municipal_gep'] < 0, 'iso3_r250_label']))
    return df.rename(columns={'wateruse_municipal_gep': 'water_use_domestic_gep'})


def _with_country_labels(latest, countries_df):
    """The name-matching tail of water_use_components_from_chain: r250 labels and ids by name."""

    by_name = countries_df.drop_duplicates('iso3_r250_name').set_index('iso3_r250_name')['iso3_r250_label']
    by_long = (countries_df.drop_duplicates('name_long').set_index('name_long')['iso3_r250_label']
               if 'name_long' in countries_df.columns else by_name.iloc[0:0])
    # Exact name, then the long name, then the AQUASTAT spellings in WATER_USE_ISO_LOOKUP.
    # Without that last fallback, countries such as the United States, Turkiye, Viet Nam, the
    # United Kingdom and Cote d'Ivoire match nothing and their water use reaches no country.
    latest['iso3_r250_label'] = (latest['country'].map(by_name)
                                 .fillna(latest['country'].map(by_long))
                                 .fillna(latest['country'].map(WATER_USE_ISO_LOOKUP)))
    latest = latest.merge(countries_df[['iso3_r250_label', 'iso3_r250_id']].drop_duplicates('iso3_r250_label'),
                          on='iso3_r250_label', how='left')
    return one_row_per_country(latest[['country', 'iso3_r250_id', 'iso3_r250_label', 'year',
                                       'water_use_agriculture_value_added',
                                       'water_use_irrigation_value_added',
                                       'water_use_domestic_value_added',
                                       'water_use_all_sector_value_added']])


# The AQUASTAT export names some countries twice, once in full and once short ("Russian
# Federation" and "Russia", "Republic of Korea" and "South Korea"), and both spellings can
# resolve to the same r250 id. Left-merging that table onto the country list then FANS OUT:
# the country gets two rows and is counted twice in every total, so the table is collapsed to
# one row per country first.
# The two `_value_added` columns are the denominators; the two `_gep` columns appear only once
# a water share is set. Both are listed because one_row_per_country has to carry whichever exist.
WATER_USE_VALUE_COLUMNS = ('water_use_agriculture_value_added', 'water_use_all_sector_value_added',
                           'water_use_irrigation_value_added', 'water_use_domestic_value_added',
                           'water_use_irrigation_gep', 'water_use_domestic_gep')


def one_row_per_country(df_components):
    """The components table collapsed to one row per r250 country.

    Rows the name join could not resolve keep their empty id and pass through unchanged, so a
    name drift stays visible. Where two spellings resolved to the same country, their values
    are combined by taking the one non-empty value per column.

    Raises:
        ValueError: if two rows for the same country carry DIFFERENT values for a column.
            That is a conflict about what the country's value is, and picking one silently
            would be the same class of error as the double-count this prevents.
    """
    resolved = df_components[df_components['iso3_r250_id'].notna()]
    # Only the columns actually present. The two `_gep` columns exist only when a water share
    # is set, so a fixed list would make the no-share case -- the default -- raise.
    for column in [c for c in WATER_USE_VALUE_COLUMNS if c in df_components.columns]:
        distinct = resolved.groupby('iso3_r250_id')[column].nunique(dropna=True)
        conflicted = distinct[distinct > 1]
        if len(conflicted):
            raise ValueError(
                f"water_use components disagree on {column} for r250 id(s) "
                f"{sorted(conflicted.index.tolist())}: two spellings of the same country carry "
                f"different values, so which one the account reports is undecided.")

    unresolved = df_components[df_components['iso3_r250_id'].isna()]
    # groupby.last skips nulls, so a column empty on one spelling takes the other's value.
    collapsed = (resolved.sort_values('year')
                 .groupby('iso3_r250_id', as_index=False)
                 .agg({c: 'last' for c in df_components.columns if c != 'iso3_r250_id'}))
    return pd.concat([collapsed, unresolved], ignore_index=True)[list(df_components.columns)]


# The agriculture component: the crop-water valuation in GEP-WaterUse-Agriculture (commit
# e229f881, Code/5-GEP-ag-rain-irr.qmd). Each component is a water-contribution coefficient
# times the monetary basis of the production it supports. The basis is the CALLER's: the
# author's reference basis is theta x GPV 2020, and the account's basis is the 2019
# crop rent of the published crop account with SPAM's irrigated and rainfed shares retained --
# same arithmetic, different basis frame, so the reference reproduction and the account
# valuation are the same function.
AGRICULTURE_LAMBDA_COLUMNS = ('lambda_gn_rf', 'lambda_gn_ir', 'lambda_bl_ir', 'lambda_total_ir')
AGRICULTURE_VMR_LAMBDA_COLUMNS = ('lambda_gn_rf_vmr', 'lambda_gn_ir_vmr')


def crop_rent_from_account(crop_df, country_df, item_names_df, year):
    """The published crop account's rent per country and crop: gross value times the country's rental rate.

    The account publishes the gross value by crop and the rate by country. Their product is the
    crop's part of crop_total_gep, so water values the same crop rent the account reports. The rate
    is applied once, here. A country without a rate has no crop account, and its crops stay missing.

    Args:
        crop_df (pd.DataFrame): crop_accounts_by_country_crop, with iso3, item_code_fao and gross_value_usd.
        country_df (pd.DataFrame): crop_accounts_by_country, with iso3_r250_label, year, rental_rate and
            crop_total_gep.
        item_names_df (pd.DataFrame): FAOSTAT's item list, with Item Code and Item.
        year (int): the account year.

    Returns:
        pd.DataFrame: iso3_r250_label, crop (the FAOSTAT item name), year and crop_rent, USD.

    Raises:
        ValueError: if the account is for another year, a key repeats, an item has no name, or the
            crops do not add up to the country's crop_total_gep.
    """
    if set(country_df['year']) != {int(year)}:
        raise ValueError('the crop account is for %s, not %d' % (sorted(set(country_df['year'])), int(year)))
    for df, keys in ((crop_df, ['iso3', 'item_code_fao']), (country_df, ['iso3_r250_label'])):
        if df.duplicated(keys).any():
            raise ValueError('the crop account repeats %s' % keys)
    names = item_names_df[['Item Code', 'Item']].drop_duplicates()
    names = names.assign(code=pd.to_numeric(names['Item Code'], errors='coerce')).dropna(subset=['code'])
    names = names[names['code'].isin(crop_df['item_code_fao'])]
    unnamed = sorted(set(crop_df['item_code_fao']) - set(names['code']))
    if unnamed or names['code'].duplicated().any():
        raise ValueError('FAOSTAT items without exactly one name: %s'
                         % (unnamed or sorted(names.loc[names['code'].duplicated(), 'code'])))
    country = country_df.set_index('iso3_r250_label')
    out = pd.DataFrame({'iso3_r250_label': crop_df['iso3'],
                        'crop': crop_df['item_code_fao'].map(names.set_index('code')['Item']),
                        'year': int(year),
                        'crop_rent': crop_df['gross_value_usd'] * crop_df['iso3'].map(country['rental_rate'])})
    published = country['crop_total_gep'].dropna()
    rent = out.groupby('iso3_r250_label')['crop_rent'].sum(min_count=1).dropna()
    both = pd.concat([rent, published], axis=1)
    apart = both[~np.isclose(both['crop_rent'], both['crop_total_gep'], rtol=1e-9, atol=1e-2)]
    if len(apart):
        raise ValueError('crop rents do not add up to the crop account in %s' % apart.index.tolist())
    return out


def agriculture_gep_from_lambda(lambda_df, basis_df):
    """Crop-country agriculture water GEP: coefficient times monetary basis, per source.

    Rainfed green water applies to the rainfed basis, irrigated green and blue water to the
    irrigated basis. Rows missing every coefficient, or both basis sides, leave the frame.

    The author's completeness rule (Code/5 at 45c98a85): a side with no production contributes
    zero, whatever its coefficient. A coefficient missing on a side with production leaves that
    component missing, and GEP_total is missing unless all three components are known. A partial
    total never passes for the crop's water value.

    Args:
        lambda_df (pd.DataFrame): one row per CropGBWater_crop and iso3_r250_label carrying
            the AGRICULTURE_LAMBDA_COLUMNS and, when present, the VMR pair.
        basis_df (pd.DataFrame): one row per CropGBWater_crop and iso3_r250_label with
            basis_rain and basis_irr, the monetary basis in the unit the GEP should carry.

    Returns:
        pd.DataFrame: the merged rows with GEP_gn_rf, GEP_gn_ir, GEP_bl_irr, GEP_total_irr
        and GEP_total, plus GEP_gn_rf_vmr and GEP_gn_ir_vmr when the coefficients carry
        them. Column names follow the author's country table so the replication comparison
        reads one to one; the account-facing names are the task layer's concern.
    """
    keys = ['CropGBWater_crop', 'iso3_r250_label']
    df = basis_df.merge(lambda_df, on=keys, how='inner', validate='one_to_one')
    df = df[~df[list(AGRICULTURE_LAMBDA_COLUMNS)].isna().all(axis=1)]
    df = df[~df[['basis_rain', 'basis_irr']].isna().all(axis=1)].copy()

    def contribution(coefficient, basis):
        return (df[coefficient] * df[basis]).mask(df[basis] == 0, 0.0)

    df['GEP_gn_rf'] = contribution('lambda_gn_rf', 'basis_rain')
    df['GEP_gn_ir'] = contribution('lambda_gn_ir', 'basis_irr')
    df['GEP_bl_irr'] = contribution('lambda_bl_ir', 'basis_irr')
    df['GEP_total_irr'] = contribution('lambda_total_ir', 'basis_irr')
    if all(c in df.columns for c in AGRICULTURE_VMR_LAMBDA_COLUMNS):
        df['GEP_gn_rf_vmr'] = contribution('lambda_gn_rf_vmr', 'basis_rain')
        df['GEP_gn_ir_vmr'] = contribution('lambda_gn_ir_vmr', 'basis_irr')
    df['GEP_total'] = df[['GEP_gn_rf', 'GEP_gn_ir', 'GEP_bl_irr']].sum(axis=1, min_count=3)
    return df


def aggregate_agriculture_gep_to_country(crop_country_df):
    """Country rows from the crop-country frame, with the author's missing rule.

    Every column, the VMR pair included, sums the same crops: those with a GEP_total (the author's
    Code/5, lines 189-196). A component is missing where no such crop carries it, and a country
    with no such crop has no row. n_crop counts these crops. Grouping is by iso3_r250_label alone;
    the task layer attaches the country attributes.

    One departure, for the VMR pair only. Where a side has production but no VMR coefficient for any
    of it, the author's sum returns zero if another crop has no production on that side. Here the
    side stays missing. If nothing the country produces has a VMR coefficient, both sides stay
    missing, because the zero of an absent side says nothing about the rest. World totals do not change.
    """
    value_cols = [c for c in crop_country_df.columns if c.startswith('GEP_')]
    valued = crop_country_df[crop_country_df['GEP_total'].notna()]
    grouped = valued.groupby('iso3_r250_label')
    out = grouped[value_cols].sum(min_count=1)
    out['n_crop'] = grouped.size()
    sides = {'GEP_gn_rf_vmr': 'basis_rain', 'GEP_gn_ir_vmr': 'basis_irr'}
    if set(sides) <= set(value_cols):
        produced = pd.DataFrame({c: valued[basis] > 0 for c, basis in sides.items()})
        countries = valued['iso3_r250_label']
        known = (produced & valued[list(sides)].notna()).groupby(countries).any()
        unknown = (produced & valued[list(sides)].isna()).groupby(countries).any()
        nothing_known = unknown.any(axis=1) & ~known.any(axis=1)
        for column in sides:
            out[column] = out[column].mask((unknown[column] & ~known[column]) | nothing_known)
    return out.reset_index()


def agriculture_basis_from_crop_values(crop_values_df, correspondence_df, spam_share_df,
                                       year, value_column):
    """The basis frame for agriculture_gep_from_lambda from a per-crop country value table.

    Traces the author's GPV preparation (Code/1-4-prep-FAO-GPV-table.qmd at e229f881) with
    the caller's values in place of FAOSTAT GPV: items mapped one-to-one or many-to-one sum
    into their CropGBWater crop; an item shared by several crops (Wheat, Millet) is
    allocated by each crop's Q_total_for_share within the country and item, undefined when
    the sharing crops' production sums to zero; the rainfed and irrigated sides are the
    crop total times the SPAM production shares, left missing where the SPAM row is absent
    or its production is zero, with the author's status labels. No theta and no rental rate
    are applied: the value column arrives already on the account's basis, and the output is
    in the caller's units. One departure from the author: his direct sum uses na.rm = TRUE,
    so a country-item group holding only missing values would print zero, and here it stays
    missing, because a missing value in the account's table means no data and a fabricated
    zero would read as a measured one.

    Args:
        crop_values_df (pd.DataFrame): iso3_r250_label, crop (the FAOSTAT item name), year
            and the value column. Historical area aliases may duplicate a country-item pair;
            they collapse to the single value present, and two DIFFERENT values for one pair
            raise, because which one the account means is undecided.
        correspondence_df (pd.DataFrame): CropGBWater_crop, FAOSTAT_Item.
        spam_share_df (pd.DataFrame): iso3_r250_label, CropGBWater_crop, Q_total_for_share,
            share_prod_rain, share_prod_irr.
        year (int): the account year to read from crop_values_df.
        value_column (str): the column holding the monetary value.

    Returns:
        tuple: (basis_df, diagnostics). basis_df carries CropGBWater_crop, iso3_r250_label,
        basis_total, basis_rain, basis_irr and split_status. diagnostics is a dict naming
        what the basis does NOT carry: 'unmapped_items' (items without a correspondence row,
        with their total value; rice is among them),
        'correspondence_items_absent' (mapped items the value table lacks),
        'shared_value_unallocated' (shared item-country values with no sharing crop in SPAM),
        'unsplit_value_by_status' (mapped value that received no rain/irr split), and the
        scalars 'mapped_value_total', 'split_value_total' and 'basis_value_total', the last
        two equal when the split conserves value.

    Raises:
        ValueError: if one country-item pair carries two different non-missing values.
    """
    keys = ['CropGBWater_crop', 'iso3_r250_label']
    if spam_share_df.duplicated(keys).any():
        raise ValueError('SPAM shares must have unique crop-country keys')
    values = crop_values_df[crop_values_df['year'] == int(year)]
    if values.empty:
        raise ValueError(f'no crop-provision values for {year}')
    item_keys = ['iso3_r250_label', 'crop']
    distinct = values.groupby(item_keys)[value_column].nunique(dropna=True)
    conflicted = distinct[distinct > 1]
    if len(conflicted):
        raise ValueError(f'conflicting duplicate values at {year} for {conflicted.index.tolist()}')
    # max over a group whose non-missing values are identical is that value; all-missing stays NaN
    item_values = values.groupby(item_keys)[value_column].max().reset_index()

    corr = correspondence_df[['CropGBWater_crop', 'FAOSTAT_Item']].drop_duplicates()
    per_item = corr.groupby('FAOSTAT_Item')['CropGBWater_crop'].nunique()
    shared_items = set(per_item[per_item > 1].index)
    mapped = item_values.merge(corr, left_on='crop', right_on='FAOSTAT_Item', how='inner')

    keys = ['CropGBWater_crop', 'iso3_r250_label']
    direct = (mapped[~mapped['FAOSTAT_Item'].isin(shared_items)]
              .groupby(keys)[value_column].sum(min_count=1).rename('basis_total').reset_index())

    shared_spam = spam_share_df.merge(corr[corr['FAOSTAT_Item'].isin(shared_items)],
                                      on='CropGBWater_crop', how='inner')
    denominator = shared_spam.groupby(['iso3_r250_label', 'FAOSTAT_Item'])['Q_total_for_share'].transform('sum')
    shared_spam['allocation_share'] = np.where(denominator > 0,
                                               shared_spam['Q_total_for_share'] / denominator, np.nan)
    shared_source = item_values[item_values['crop'].isin(shared_items)].rename(
        columns={'crop': 'FAOSTAT_Item', value_column: 'source_value'})
    shared = shared_spam.merge(shared_source, on=['iso3_r250_label', 'FAOSTAT_Item'], how='inner')
    shared['basis_total'] = shared['source_value'] * shared['allocation_share']

    basis = pd.concat([direct, shared[keys + ['basis_total']]], ignore_index=True)
    if basis.duplicated(keys).any():
        raise ValueError('the correspondence produced duplicate crop-country rows')
    basis = basis.merge(spam_share_df[['iso3_r250_label', 'CropGBWater_crop', 'Q_total_for_share',
                                       'share_prod_rain', 'share_prod_irr']], on=keys, how='left')
    basis['basis_rain'] = basis['basis_total'] * basis['share_prod_rain']
    basis['basis_irr'] = basis['basis_total'] * basis['share_prod_irr']
    positive = basis['basis_total'] > 0
    basis['split_status'] = np.select(
        [positive & basis['Q_total_for_share'].isna(),
         positive & (basis['Q_total_for_share'] == 0),
         positive & basis['share_prod_rain'].notna() & basis['share_prod_irr'].notna(),
         basis['basis_total'] == 0],
        ['missing_SPAM_row', 'zero_SPAM_production', 'split_available', 'zero_value'],
        default='other')
    unsplit = basis['split_status'].isin(('missing_SPAM_row', 'zero_SPAM_production'))
    basis.loc[unsplit, ['basis_rain', 'basis_irr']] = np.nan

    allocated_items = shared.loc[shared['allocation_share'].notna(),
                                 ['iso3_r250_label', 'FAOSTAT_Item']].drop_duplicates()
    unallocated = shared_source.merge(allocated_items, on=['iso3_r250_label', 'FAOSTAT_Item'],
                                      how='left', indicator=True)
    unallocated = unallocated[(unallocated['_merge'] == 'left_only')
                              & unallocated['source_value'].notna()]
    split = basis['split_status'] == 'split_available'
    diagnostics = {
        'unmapped_items': (item_values[~item_values['crop'].isin(set(corr['FAOSTAT_Item']))]
                           .groupby('crop')[value_column].agg(['sum', 'count'])
                           .sort_values('sum', ascending=False).reset_index()),
        'correspondence_items_absent': sorted(set(corr['FAOSTAT_Item']) - set(item_values['crop'])),
        'shared_value_unallocated': unallocated[['iso3_r250_label', 'FAOSTAT_Item', 'source_value']],
        'unsplit_value_by_status': basis[~split].groupby('split_status')['basis_total'].agg(['sum', 'count']),
        'mapped_value_total': mapped.drop_duplicates(item_keys)[value_column].sum(),
        'split_value_total': basis.loc[split, 'basis_total'].sum(),
        'basis_value_total': basis[['basis_rain', 'basis_irr']].sum().sum(),
    }
    return basis[keys + ['basis_total', 'basis_rain', 'basis_irr', 'split_status']], diagnostics
