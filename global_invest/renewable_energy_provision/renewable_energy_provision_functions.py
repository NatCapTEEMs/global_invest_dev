# -*- coding: utf-8 -*-
"""Renewable-energy science: generation times the margin of price over levelized cost.

The method is the author's LCOE resource rent (jacob-harr/gep_renewable_energy_production at
ce194f3): GEP = Q x max(P - LCOE, 0). The region sets, the fallback order and the country names
below ARE that method, so they live in code. The costs themselves are data, in IRENA_LCOE.csv.

Nothing here opens a file. The task layer reads the three source tables (IRENA generation, the
World Bank price series, the LCOE table), hands the frames in and writes back what it gets, so
every step below can be pinned on a hand-built input in the test suite.
"""
import pandas as pd

# Subservice key -> the 'Group Technology' label IRENA gives that resource.
SUBSERVICE_TECHNOLOGIES = {
    'wind_energy_provision': 'Wind energy',
    'solar_energy_provision': 'Solar energy',
    'geothermal_energy_provision': 'Geothermal energy',
}
GENERATION_COLUMN = 'Electricity Generation (GWh)'
LCOE_COLUMN = 'LCOE_usd_2019_per_kwh'
# The World Bank price arrives in US cents per kilowatt-hour and the LCOE in US dollars per
# kilowatt-hour. Generation is in gigawatt-hours, 1e6 kWh each.
CENTS_PER_KWH_TO_USD_PER_GWH = 10000.0
USD_PER_KWH_TO_USD_PER_GWH = 1000000.0

# IRENA's cost-report regions, where they differ from the UN regions the generation table carries.
SOUTH_AMERICA = {'ARG', 'BOL', 'BRA', 'CHL', 'COL', 'ECU', 'FLK', 'GUF', 'GUY', 'PER', 'PRY',
                 'SGS', 'SUR', 'URY', 'VEN'}
EURASIA = {'ARM', 'AZE', 'GEO', 'KAZ', 'KGZ', 'RUS', 'TJK', 'TKM', 'TUR', 'UZB'}
MIDDLE_EAST = {'ARE', 'BHR', 'IRN', 'IRQ', 'ISR', 'JOR', 'KWT', 'LBN', 'OMN', 'PSE', 'QAT', 'SAU',
               'SYR', 'YEM'}
EUROPE_EXTRA = {'CYP'}
# Wider regions tried after a country's own cost region, in order.
FALLBACK_REGIONS = {
    'Middle East': ['Other Asia', 'Asia'],
    'Other Asia': ['Asia'],
    'Eurasia': ['Asia'],
    'Europe': [],
    'Africa': [],
    'North America': ['Americas'],
    'Central America and the Caribbean': ['Americas'],
    'South America': ['Americas'],
    'Oceania': [],
}
# What the LCOE table's `country` column can say: a country, a region, or 'global'.
LCOE_COUNTRY_ISO3 = {
    'Australia': 'AUS', 'Belgium': 'BEL', 'Brazil': 'BRA', 'Canada': 'CAN', 'China': 'CHN',
    'Denmark': 'DNK', 'France': 'FRA', 'Germany': 'DEU', 'India': 'IND', 'Italy': 'ITA',
    'Japan': 'JPN', 'Malaysia': 'MYS', 'Mexico': 'MEX', 'Netherlands': 'NLD',
    'Republic of Korea': 'KOR', 'South Africa': 'ZAF', 'Spain': 'ESP', 'Sweden': 'SWE',
    'Switzerland': 'CHE', 'Thailand': 'THA', 'Turkey': 'TUR', 'United Kingdom': 'GBR',
    'United States': 'USA', 'Viet Nam': 'VNM',
}
LCOE_REGION_LABELS = set(FALLBACK_REGIONS) | {'Asia', 'Americas'}
LCOE_GLOBAL_LABEL = 'global'


def cost_region(iso3, un_region, un_subregion):
    """The IRENA cost-report region of a country, from its ISO3 code and UN region."""
    if iso3 in EURASIA:
        return 'Eurasia'
    if iso3 in MIDDLE_EAST:
        return 'Middle East'
    if iso3 in EUROPE_EXTRA or un_region == 'Europe':
        return 'Europe'
    if un_region in ('Africa', 'Oceania'):
        return un_region
    if un_region == 'Asia':
        return 'Other Asia'
    if un_subregion == 'Northern America':
        return 'North America'
    if iso3 in SOUTH_AMERICA:
        return 'South America'
    return 'Central America and the Caribbean'


def generation_by_subtechnology(df_generation, base_year):
    """Base-year generation of the valued resources, summed over producer type.

    Onshore and offshore wind, and photovoltaic and thermal solar, stay apart because each
    carries its own levelized cost.

    Args:
        df_generation (pd.DataFrame): the IRENA table, one row per country, year, technology,
            sub-technology and producer type.
        base_year (int): the year the account values.

    Returns:
        pd.DataFrame: ISO3 code, Group Technology, Technology and generation in GWh.
    """
    keep = (df_generation['Group Technology'].isin(list(SUBSERVICE_TECHNOLOGIES.values()))
            & (df_generation['Year'] == base_year))
    return (df_generation[keep]
            .groupby(['ISO3 code', 'Group Technology', 'Technology'], as_index=False)
            [GENERATION_COLUMN].sum())


def price_in_usd_per_gwh(df_price, base_year):
    """The base year's World Bank electricity price, in USD per GWh.

    Args:
        df_price (pd.DataFrame): Economy ISO3, Year and Price in US cents per kWh.
        base_year (int): the year the account values.

    Returns:
        pd.DataFrame: ISO3 code and P_electricity_USD_per_GWh, one row per priced country.
    """
    df = df_price[df_price['Year'] == base_year]
    return pd.DataFrame({
        'ISO3 code': df['Economy ISO3'],
        'P_electricity_USD_per_GWh': df['Price'] * CENTS_PER_KWH_TO_USD_PER_GWH,
    }).reset_index(drop=True)


def lcoe_by_country(df_generation, df_lcoe):
    """A levelized cost for every IRENA country and sub-technology, with where it came from.

    Each country takes the first that exists: its own row, a regional row, the median of the
    listed countries in its cost region and then in its wider regions, the global row, the median
    of every row. The median keeps one high-cost country from setting its whole region's cost.

    Args:
        df_generation (pd.DataFrame): the IRENA table, for its countries and their UN regions.
        df_lcoe (pd.DataFrame): country, Technology and LCOE in 2019 USD per kWh.

    Returns:
        pd.DataFrame: ISO3 code, Technology, LCOE_USD_per_GWh and lcoe_source.

    Raises:
        ValueError: If the LCOE table names a country or region this method does not know.
    """
    unknown = (set(df_lcoe['country']) - set(LCOE_COUNTRY_ISO3) - LCOE_REGION_LABELS
               - {LCOE_GLOBAL_LABEL})
    if unknown:
        raise ValueError(f'Unrecognised labels in the LCOE table: {sorted(unknown)}. Add them to '
                         'LCOE_COUNTRY_ISO3 or LCOE_REGION_LABELS.')

    countries = df_generation.drop_duplicates('ISO3 code')
    regions_of, membership = {}, {}
    for iso3, region, subregion in zip(countries['ISO3 code'], countries['Region'],
                                       countries['Sub-region']):
        own_region = cost_region(iso3, region, subregion)
        regions_of[iso3] = list(dict.fromkeys([own_region] + FALLBACK_REGIONS[own_region]
                                              + [region]))
        # A listed country counts towards its cost region's and its UN region's median.
        membership[iso3] = {own_region, region}

    costs = df_lcoe.assign(
        iso3=df_lcoe['country'].map(LCOE_COUNTRY_ISO3),
        cost=df_lcoe[LCOE_COLUMN] * USD_PER_KWH_TO_USD_PER_GWH)

    rows = []
    for technology, listed in costs.groupby('Technology'):
        by_country = listed.dropna(subset=['iso3']).set_index('iso3')['cost'].to_dict()
        by_label = listed[listed['iso3'].isna()].set_index('country')['cost'].to_dict()
        median_of = {}
        for label in LCOE_REGION_LABELS:
            members = [cost for iso3, cost in by_country.items()
                       if label in membership.get(iso3, ())]
            if members:
                median_of[label] = (pd.Series(members).median(),
                                    f'median of {len(members)} listed in {label}')
        for iso3, regions in regions_of.items():
            candidates = ([(by_country[iso3], 'own country')] if iso3 in by_country else [])
            candidates += [(by_label[r], f'{r} regional row') for r in regions if r in by_label]
            candidates += [median_of[r] for r in regions if r in median_of]
            if LCOE_GLOBAL_LABEL in by_label:
                candidates.append((by_label[LCOE_GLOBAL_LABEL], 'global row'))
            candidates.append((listed['cost'].median(), 'median of all rows'))
            rows.append((iso3, technology) + candidates[0])
    return pd.DataFrame(rows, columns=['ISO3 code', 'Technology', 'LCOE_USD_per_GWh',
                                       'lcoe_source'])


def renewable_energy_gep(generation_gwh, price_usd_per_gwh, lcoe_usd_per_gwh):
    """Renewable provision value: generation times the margin of price over levelized cost.

    The margin is floored at zero, so a country whose cost is above its price is worth 0. A
    missing price or cost stays missing.

    Args:
        generation_gwh (pd.Series): electricity generated, gigawatt-hours.
        price_usd_per_gwh (pd.Series): electricity price, USD per gigawatt-hour.
        lcoe_usd_per_gwh (pd.Series): levelized cost of electricity, USD per gigawatt-hour.

    Returns:
        pd.Series: the value, USD.
    """
    return generation_gwh * (price_usd_per_gwh - lcoe_usd_per_gwh).clip(lower=0)


def valued_generation(df_generation, df_price, df_lcoe, base_year):
    """Every producer's base-year generation, its price, its levelized cost and its value.

    A resource's cost is the generation-weighted mean over its sub-technologies. A producer
    without a price keeps its generation and cost and has no value. A row reporting zero
    generation has no weighted cost, so it has no value either.

    Args:
        df_generation (pd.DataFrame): the IRENA table.
        df_price (pd.DataFrame): the World Bank price table.
        df_lcoe (pd.DataFrame): the LCOE table.
        base_year (int): the year the account values.

    Returns:
        pd.DataFrame: one row per country and resource, keyed by iso3_r250_label. nat_contrib is
        the margin as a share of price, floored at zero, and nat_contrib_unfloored is the same
        share before the floor.
    """
    sub = generation_by_subtechnology(df_generation, base_year).merge(
        lcoe_by_country(df_generation, df_lcoe), on=['ISO3 code', 'Technology'], how='left',
        validate='one_to_one')
    uncosted = sub.loc[sub['LCOE_USD_per_GWh'].isna() & (sub[GENERATION_COLUMN] > 0), 'Technology']
    if len(uncosted):
        raise ValueError(f'No levelized cost for {sorted(uncosted.unique())}, which generated in '
                         f'{len(uncosted)} countries.')
    sub['cost_usd'] = sub[GENERATION_COLUMN] * sub['LCOE_USD_per_GWh']

    keys = ['ISO3 code', 'Group Technology']
    df = sub.groupby(keys, as_index=False).agg(
        energy_prod_GWh=(GENERATION_COLUMN, 'sum'), cost_usd=('cost_usd', 'sum'))
    df['LCOE_USD_per_GWh'] = (df['cost_usd'] / df['energy_prod_GWh']).where(df['energy_prod_GWh'] > 0)
    # The source reported is the one behind the sub-technology that generated the most.
    largest = sub.sort_values(GENERATION_COLUMN, ascending=False).drop_duplicates(keys)
    df = df.merge(largest[keys + ['lcoe_source']], on=keys)
    df = df.merge(price_in_usd_per_gwh(df_price, base_year), on='ISO3 code', how='left',
                  validate='many_to_one')

    price, lcoe = df['P_electricity_USD_per_GWh'], df['LCOE_USD_per_GWh']
    df['nat_contrib_unfloored'] = (price - lcoe) / price
    df['nat_contrib'] = df['nat_contrib_unfloored'].clip(lower=0)
    df['renewable_energy_provision_gep'] = renewable_energy_gep(df['energy_prod_GWh'], price, lcoe)
    return df.drop(columns='cost_usd').rename(columns={'ISO3 code': 'iso3_r250_label',
                                                       'Group Technology': 'Resource'})


def value_by_country(df_valued):
    """The three resources summed to one row per country.

    A country with no valued resource stays missing. A bare sum would publish it as zero.
    """
    return (df_valued.groupby('iso3_r250_label', as_index=False)
            ['renewable_energy_provision_gep'].sum(min_count=1))
