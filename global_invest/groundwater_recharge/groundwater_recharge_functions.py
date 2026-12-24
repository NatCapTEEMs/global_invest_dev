# -*- coding: utf-8 -*-
"""Groundwater-recharge valuation and intermediate sectoral attribution functions.

Nothing here opens a file. The task layer loads staged tables, calls these functions, and
writes validated outputs.

Three components (strictly separated to prevent double counting):
1. Headline GEP (`groundwater_gep`): avoided pumping energy cost per country.
2. Intermediate agricultural attribution (`agricultural_recharge_attribution`): tabular
   attribution of crop-country blue-water GEP using pre-derived crop-country recharge shares.
   Excluded from headline GEP.
3. Intermediate municipal attribution (`municipal_recharge_attribution`): tabular attribution
   of city-level replacement-cost GEP using pre-derived 10 km city-buffer recharge volumes.
   Excluded from headline GEP.

Note: Upstream global raster allocation (sectoral groundwater weights, recharge gridding,
QUAlloc/CropGBWater extraction, and 10 km city-buffer dissolution) is not implemented here;
Pathways 2 and 3 consume those derived tabular outputs.
"""
import numpy as np
import pandas as pd

WATER_SPECIFIC_WEIGHT_N_PER_M3 = 9810.0
JOULES_PER_KWH = 3.6e6

# Guard against pairing 2019 WB Doing Business tariffs with the stale 168-row recharge CSV.
STALE_2025_10_RECHARGE_SHA256 = (
    '6db217d7ce9aed0b0342c5b512e9f0147f338d2347d8172f41085bc038ebe040'
)

# Relative and absolute floating-point tolerance for groundwater <= demand and share <= 1 checks.
SHARE_RTOL = 1e-6
SHARE_ATOL = 1e-9


def parse_nonnegative_numeric_series(series, label):
    """Parse nonnegative numeric values while preserving missing observations.

    Args:
        series (pandas.Series): Raw numeric values or text.
        label (str): Column name used in validation errors.

    Returns:
        pandas.Series: Parsed values with blank observations retained as NaN.

    Raises:
        ValueError: If a nonblank value is malformed, infinite or negative.
    """
    is_blank = series.isna() | (series.astype(str).str.strip() == '')
    parsed = pd.to_numeric(series.where(~is_blank, np.nan), errors='coerce')
    malformed = (~is_blank) & parsed.isna()
    if malformed.any():
        bad = sorted(series[malformed].astype(str).unique())
        raise ValueError('Malformed non-numeric values in %s: %s' % (label, ', '.join(bad[:5])))
    nn = parsed.dropna().to_numpy(dtype=float)
    if np.isinf(nn).any():
        raise ValueError('Non-finite (+/-inf) values in %s' % label)
    if (nn < 0.0).any():
        raise ValueError('Negative values in %s' % label)
    return parsed


def validate_pump_efficiency(pump_efficiency):
    """Validate the fraction of electrical energy converted to pumping work.

    Args:
        pump_efficiency (float): Efficiency in the interval (0, 1].

    Returns:
        float: Validated efficiency.

    Raises:
        ValueError: If efficiency is nonnumeric, nonfinite or outside (0, 1].
    """
    try:
        eta = float(pump_efficiency)
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid pump_efficiency: %r' % (pump_efficiency,)) from exc
    if not np.isfinite(eta) or eta <= 0.0 or eta > 1.0:
        raise ValueError('pump_efficiency must be finite and in (0, 1], got %r' % (pump_efficiency,))
    return eta


def pumping_cost_per_m3_per_m(electricity_price_usd_per_kwh, pump_efficiency):
    """Calculate the cost of lifting one cubic metre of water by one metre.

    Args:
        electricity_price_usd_per_kwh (float or pandas.Series): Electricity tariff in USD/kWh.
        pump_efficiency (float): Pump efficiency in (0, 1].

    Returns:
        float or pandas.Series: Pumping cost in USD per cubic metre per metre.

    Raises:
        ValueError: If pump efficiency is invalid.
    """
    eta = validate_pump_efficiency(pump_efficiency)
    return (WATER_SPECIFIC_WEIGHT_N_PER_M3 * electricity_price_usd_per_kwh) / (
        eta * JOULES_PER_KWH)


def groundwater_gep(recharge_df, withdrawal_df, price_df, pump_efficiency, countries_df=None):
    """Calculate country avoided pumping costs using recharge depth as the head-change proxy.

    Args:
        recharge_df (pandas.DataFrame): Country labels and annual recharge depth l_mean_mm.
        withdrawal_df (pandas.DataFrame): Country labels and withdrawal gw_wdw_bil_m3.
        price_df (pandas.DataFrame): Country labels and electricity_usd_per_kwh.
        pump_efficiency (float): Pump efficiency in (0, 1].
        countries_df (pandas.DataFrame or None): Optional canonical country frame retained by left joins.

    Returns:
        pandas.DataFrame: Country values in USD and explicit missing-input notes.

    Raises:
        ValueError: If numeric inputs or efficiency are invalid.
    """
    eta = validate_pump_efficiency(pump_efficiency)
    rch = recharge_df[['iso3_r250_label', 'l_mean_mm']].copy()
    rch['l_mean_mm'] = parse_nonnegative_numeric_series(rch['l_mean_mm'], 'l_mean_mm')
    rch['l_mean_m'] = rch['l_mean_mm'] / 1000.0

    wdw = withdrawal_df[['iso3_r250_label', 'gw_wdw_bil_m3']].copy()
    wdw['gw_wdw_bil_m3'] = parse_nonnegative_numeric_series(wdw['gw_wdw_bil_m3'], 'gw_wdw_bil_m3')

    px = price_df[['iso3_r250_label', 'electricity_usd_per_kwh']].copy()
    px['electricity_usd_per_kwh'] = parse_nonnegative_numeric_series(
        px['electricity_usd_per_kwh'], 'electricity_usd_per_kwh'
    )

    if countries_df is not None:
        out = countries_df.copy()
        out = out.merge(rch, on='iso3_r250_label', how='left')
    else:
        out = rch

    out = out.merge(wdw, on='iso3_r250_label', how='left')
    out = out.merge(px, on='iso3_r250_label', how='left')
    out['groundwater_recharge_gep'] = (
        pumping_cost_per_m3_per_m(out['electricity_usd_per_kwh'], eta)
        * out['l_mean_m'] * out['gw_wdw_bil_m3'] * 1e9)
    absences = {'l_mean_mm': 'no recharge estimate', 'gw_wdw_bil_m3': 'no withdrawal figure',
                'electricity_usd_per_kwh': 'no electricity tariff'}
    out['note'] = out.apply(
        lambda row: '; '.join(absences[c] for c in absences if pd.isna(row[c])), axis=1)
    return out


def with_committed_reference(country_df, committed_df):
    """Attach reference values to the supplied country frame.

    Args:
        country_df (pandas.DataFrame): Calculated country frame with unique iso3_r250_label.
        committed_df (pandas.DataFrame): Reference labels and ground_water_gep values.

    Returns:
        pandas.DataFrame: Input country frame with groundwater_recharge_gep_reference.

    Raises:
        ValueError: If duplicate reference labels contain conflicting values.
    """
    reference = committed_df[['iso3_r250_label', 'ground_water_gep']].rename(
        columns={'ground_water_gep': 'groundwater_recharge_gep_reference'})
    repeated = reference[reference['iso3_r250_label'].duplicated(keep=False)]
    conflicting = sorted(label for label, rows in repeated.groupby('iso3_r250_label')
                         if rows['groundwater_recharge_gep_reference'].nunique(dropna=False) > 1)
    if conflicting:
        raise ValueError('The committed groundwater table gives different values for the same '
                         'country: %s' % ', '.join(conflicting))
    reference = reference.drop_duplicates('iso3_r250_label')
    return country_df.merge(reference, on='iso3_r250_label', how='left', validate='one_to_one')


def wb_electricity_price_usd_per_kwh(wb_df, year=2019):
    """Convert the selected World Bank tariff year from nominal USD cents/kWh to USD/kWh.

    Args:
        wb_df (pandas.DataFrame): Doing Business table with Economy ISO3, Year and Price.
        year (int): Tariff year to retain.

    Returns:
        pandas.DataFrame: Unique country labels and electricity_usd_per_kwh.

    Raises:
        ValueError: If required columns are absent, values invalid or country labels duplicated.
    """
    required = {'Economy ISO3', 'Year', 'Price'}
    absent = sorted(required - set(wb_df.columns))
    if absent:
        raise ValueError('WB electricity price table missing columns: %s' % ', '.join(absent))

    rows = wb_df[pd.to_numeric(wb_df['Year'], errors='coerce') == int(year)].copy()
    iso_raw = rows['Economy ISO3']
    iso_clean = iso_raw.where(iso_raw.notna(), '').astype(str).str.strip()
    rows = rows[iso_clean != ''].copy()
    rows['iso3_r250_label'] = iso_clean[iso_clean != '']

    parsed = parse_nonnegative_numeric_series(rows['Price'], 'WB Price')
    rows['electricity_usd_per_kwh'] = parsed / 100.0
    rows = rows[['iso3_r250_label', 'electricity_usd_per_kwh']].dropna(subset=['electricity_usd_per_kwh'])
    if not rows['iso3_r250_label'].is_unique:
        dups = sorted(rows.loc[rows['iso3_r250_label'].duplicated(), 'iso3_r250_label'].unique())
        raise ValueError('Duplicate ISO3 rows in WB electricity price table: %s' % ', '.join(dups))
    return rows.reset_index(drop=True)


def agricultural_recharge_attribution(ag_gep_df, crop_shares_df):
    """Attribute crop-country blue-water value to recharge, separately from headline GEP.

    Args:
        ag_gep_df (pandas.DataFrame): iso3, CropGBWater_crop and GEP_bl_irr_jr in thousand USD.
        crop_shares_df (pandas.DataFrame): Unique crop-country recharge_share fractions and optional coverage.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: Crop detail and country totals in thousand USD and USD, with missingness counts.

    Raises:
        ValueError: If required columns, keys, numeric values or share bounds are invalid.
    """
    req_ag = {'iso3', 'CropGBWater_crop', 'GEP_bl_irr_jr'}
    miss_ag = sorted(req_ag - set(ag_gep_df.columns))
    if miss_ag:
        raise ValueError('Agricultural GEP table missing required columns: %s' % ', '.join(miss_ag))

    shares = crop_shares_df.copy()
    if 'valuation_crop' in shares.columns and 'CropGBWater_crop' not in shares.columns:
        shares = shares.rename(columns={'valuation_crop': 'CropGBWater_crop'})
    req_sh = {'iso3', 'CropGBWater_crop', 'recharge_share'}
    miss_sh = sorted(req_sh - set(shares.columns))
    if miss_sh:
        raise ValueError('Crop recharge shares table missing required columns: %s' % ', '.join(miss_sh))

    shares['iso3'] = shares['iso3'].astype(str).str.strip()
    shares['CropGBWater_crop'] = shares['CropGBWater_crop'].astype(str).str.strip()
    if shares.duplicated(subset=['iso3', 'CropGBWater_crop']).any():
        raise ValueError('Duplicate (iso3, CropGBWater_crop) keys in crop recharge shares table')

    sh_vals = parse_nonnegative_numeric_series(shares['recharge_share'], 'recharge_share')
    sh_nn = sh_vals.dropna().to_numpy(dtype=float)
    if (sh_nn > 1.0 + SHARE_RTOL).any():
        raise ValueError('Crop recharge_share values must be within [0, 1]')
    shares['recharge_share'] = np.minimum(sh_vals, 1.0)

    ag = ag_gep_df.copy()
    ag['iso3'] = ag['iso3'].astype(str).str.strip()
    ag['CropGBWater_crop'] = ag['CropGBWater_crop'].astype(str).str.strip()
    ag['GEP_bl_irr_jr'] = parse_nonnegative_numeric_series(ag['GEP_bl_irr_jr'], 'GEP_bl_irr_jr')

    share_cols = ['iso3', 'CropGBWater_crop', 'recharge_share']
    if 'coverage' in shares.columns:
        share_cols.append('coverage')
    merged = ag.merge(shares[share_cols], on=['iso3', 'CropGBWater_crop'], how='left', validate='many_to_one')

    merged['recharge_gep_kusd'] = np.where(
        merged['GEP_bl_irr_jr'].isna(),
        np.nan,
        np.where(merged['GEP_bl_irr_jr'] == 0.0, 0.0, merged['GEP_bl_irr_jr'] * merged['recharge_share']),
    )

    records = []
    for iso3, grp in merged.groupby('iso3', sort=True):
        all_na = bool(grp['recharge_gep_kusd'].isna().all())
        kusd = np.nan if all_na else float(grp['recharge_gep_kusd'].sum(skipna=True))
        usd = np.nan if all_na else kusd * 1000.0
        n_rows = int(len(grp))
        pos_miss_sh = int((grp['GEP_bl_irr_jr'].notna() & (grp['GEP_bl_irr_jr'] > 0) & grp['recharge_share'].isna()).sum())
        orig_miss = int(grp['GEP_bl_irr_jr'].isna().sum())
        if pd.isna(usd):
            if orig_miss == n_rows:
                reason = 'Original agricultural blue-water GEP is missing for all crops'
            elif orig_miss > 0 and pos_miss_sh > 0:
                reason = 'Original blue-water GEP is missing for some crops; recharge shares are missing for the remaining positive values'
            elif pos_miss_sh > 0:
                reason = 'Recharge shares are missing for the available positive blue-water GEP values'
            else:
                reason = 'Unable to calculate the recharge-attributed value'
        else:
            reason = ''
        records.append({
            'iso3_r250_label': iso3,
            'gep_ag_recharge_kusd': kusd,
            'gep_ag_recharge_usd': usd,
            'crop_records': n_rows,
            'positive_gep_missing_share': pos_miss_sh,
            'original_blue_gep_missing': orig_miss,
            'missing_reason': reason,
        })
    country_df = pd.DataFrame(records)
    return merged, country_df


def municipal_recharge_attribution(
    city_locations_df,
    city_supply_df,
    city_gep_df,
    city_recharge_df,
    city_country_lookup_df=None,
    iso3n_to_iso3=None,
    valid_iso3_set=None,
):
    """Attribute municipal replacement costs to recharge, separately from headline GEP.

    Args:
        city_locations_df (pandas.DataFrame): Unique urban_id and country_id with optional city names.
        city_supply_df (pandas.DataFrame): Annual demand_m3_year and groundwater_m3_year by urban_id.
        city_gep_df (pandas.DataFrame): extra_cost_2019usd_year by urban_id.
        city_recharge_df (pandas.DataFrame): city_recharge_m3 and optional coverage counts by urban_id.
        city_country_lookup_df (pandas.DataFrame or None): Preferred verified urban_id to iso3 mapping.
        iso3n_to_iso3 (dict or None): Fallback country_id to ISO3 mapping.
        valid_iso3_set (set or None): Optional canonical country labels for validation.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: City detail and country USD totals with coverage counts.

    Raises:
        ValueError: If keys are duplicated, quantities invalid, groundwater exceeds demand beyond tolerance, or countries are unmapped.
    """
    for label, df, req in (
        ('city_locations', city_locations_df, {'urban_id', 'country_id'}),
        ('city_supply', city_supply_df, {'urban_id', 'demand_m3_year', 'groundwater_m3_year'}),
        ('city_gep', city_gep_df, {'urban_id', 'extra_cost_2019usd_year'}),
        ('city_recharge', city_recharge_df, {'urban_id', 'city_recharge_m3'}),
    ):
        miss = sorted(req - set(df.columns))
        if miss:
            raise ValueError('%s table missing required columns: %s' % (label, ', '.join(miss)))
        if not df['urban_id'].is_unique:
            raise ValueError('Duplicate urban_id keys in %s table' % label)

    loc_cols = [c for c in ('urban_id', 'urban_name', 'country_name', 'country_id') if c in city_locations_df.columns]
    city = city_locations_df[loc_cols].merge(
        city_supply_df[['urban_id', 'demand_m3_year', 'groundwater_m3_year']],
        on='urban_id', how='left', validate='one_to_one',
    ).merge(
        city_gep_df[['urban_id', 'extra_cost_2019usd_year']],
        on='urban_id', how='left', validate='one_to_one',
    )
    rch_cols = [c for c in ('urban_id', 'city_recharge_m3', 'buffer_cells', 'buffer_cells_missing_recharge')
                if c in city_recharge_df.columns]
    city = city.merge(city_recharge_df[rch_cols], on='urban_id', how='left', validate='one_to_one')

    for col in ('demand_m3_year', 'groundwater_m3_year', 'extra_cost_2019usd_year', 'city_recharge_m3'):
        city[col] = parse_nonnegative_numeric_series(city[col], col)

    # Reject substantive groundwater_m3_year > demand_m3_year beyond numerical tolerance.
    both_gd = city['demand_m3_year'].notna() & city['groundwater_m3_year'].notna()
    over_demand = both_gd & (
        city['groundwater_m3_year'] > city['demand_m3_year'] * (1.0 + SHARE_RTOL) + SHARE_ATOL
    )
    if over_demand.any():
        bad_ids = city.loc[over_demand, 'urban_id'].head(5).tolist()
        raise ValueError(
            'Municipal groundwater_m3_year exceeds demand_m3_year beyond tolerance for urban_id(s): %s'
            % bad_ids
        )

    zero_gw = city['groundwater_m3_year'].notna() & (city['groundwater_m3_year'] == 0.0)
    city.loc[zero_gw, 'city_recharge_m3'] = 0.0

    pos_gw = city['groundwater_m3_year'].notna() & (city['groundwater_m3_year'] > 0.0) & city['city_recharge_m3'].notna()
    city['recharge_groundwater_share'] = np.nan
    city.loc[zero_gw, 'recharge_groundwater_share'] = 0.0
    city.loc[pos_gw, 'recharge_groundwater_share'] = np.minimum(
        city.loc[pos_gw, 'city_recharge_m3'] / city.loc[pos_gw, 'groundwater_m3_year'], 1.0
    )

    pos_dem = city['demand_m3_year'].notna() & (city['demand_m3_year'] > 0.0)
    raw_water_share = np.where(
        pos_dem,
        city['recharge_groundwater_share'] * city['groundwater_m3_year'] / city['demand_m3_year'],
        np.nan,
    )
    finite_ws = raw_water_share[np.isfinite(raw_water_share)]
    if ((finite_ws < -SHARE_ATOL) | (finite_ws > 1.0 + SHARE_RTOL)).any():
        raise ValueError('Computed municipal recharge_water_share falls outside [0, 1]')
    city['recharge_water_share'] = np.where(
        np.isfinite(raw_water_share), np.clip(raw_water_share, 0.0, 1.0), np.nan
    )

    city['municipal_gep_recharge_usd'] = np.where(
        city['extra_cost_2019usd_year'].isna(),
        np.nan,
        np.where(
            city['extra_cost_2019usd_year'] == 0.0,
            0.0,
            city['extra_cost_2019usd_year'] * city['recharge_water_share'],
        ),
    )

    # Resolve country ISO3 strictly (prefer verified city_country_lookup_df; fail on unmapped cities).
    if city_country_lookup_df is not None:
        req_lu = {'urban_id', 'iso3'}
        miss_lu = sorted(req_lu - set(city_country_lookup_df.columns))
        if miss_lu:
            raise ValueError('city_country_lookup table missing columns: %s' % ', '.join(miss_lu))
        if not city_country_lookup_df['urban_id'].is_unique:
            raise ValueError('Duplicate urban_id keys in city_country_lookup table')
        lu = city_country_lookup_df[['urban_id', 'iso3']].copy()
        lu['iso3'] = lu['iso3'].where(lu['iso3'].notna(), '').astype(str).str.strip()
        city = city.merge(lu.rename(columns={'iso3': 'iso3_r250_label'}),
                          on='urban_id', how='left', validate='one_to_one')
        city.loc[city['iso3_r250_label'] == '', 'iso3_r250_label'] = np.nan
    elif iso3n_to_iso3 is not None:
        city['iso3_r250_label'] = pd.to_numeric(city['country_id'], errors='coerce').map(iso3n_to_iso3)
    else:
        raise ValueError('Must provide city_country_lookup_df or iso3n_to_iso3 mapping')

    unmapped = city['iso3_r250_label'].isna()
    if unmapped.any():
        bad_cids = sorted(city.loc[unmapped, 'country_id'].dropna().unique().tolist())[:8]
        raise ValueError(
            'Unmapped municipal source cities (%d rows, country_id sample: %s). '
            'Provide verified city_country_lookup_df covering all source countries.'
            % (int(unmapped.sum()), bad_cids)
        )
    if valid_iso3_set is not None:
        unknown_iso = sorted(set(city['iso3_r250_label'].unique()) - set(valid_iso3_set))
        if unknown_iso:
            raise ValueError('Mapped municipal ISO3 labels outside canonical country list: %s' % unknown_iso[:8])

    records = []
    for iso3, grp in city.groupby('iso3_r250_label', sort=True):
        all_na = bool(grp['municipal_gep_recharge_usd'].isna().all())
        usd = np.nan if all_na else float(grp['municipal_gep_recharge_usd'].sum(skipna=True))
        miss_rch_cells = (
            int((grp['buffer_cells_missing_recharge'].fillna(0) > 0).sum())
            if 'buffer_cells_missing_recharge' in grp.columns else 0
        )
        records.append({
            'iso3_r250_label': iso3,
            'gep_municipal_recharge_usd': usd,
            'cities': int(len(grp)),
            'cities_with_value': int(grp['municipal_gep_recharge_usd'].notna().sum()),
            'cities_missing_value': int(grp['municipal_gep_recharge_usd'].isna().sum()),
            'cities_missing_original_gep': int(grp['extra_cost_2019usd_year'].isna().sum()),
            'cities_with_missing_recharge_cells': miss_rch_cells,
        })
    country_df = pd.DataFrame(records)
    return city, country_df
