"""Groundwater-recharge GEP tasks: headline avoided-pumping-cost GEP plus intermediate
agricultural and municipal tabular recharge attribution tasks.

This layer owns every file read and write. The science it calls lives in
groundwater_recharge_functions, which never opens a file.

All three tasks enforce:
1. Pre-displacement input existence, schema, key-uniqueness, and numeric validation.
2. Content, parameter, code-module, and country-mapping cache fingerprinting via
   `utilities.file_fingerprint` so changes to science code, task code, country mappings,
   inputs, or parameters invalidate cached outputs.
3. Canonical 250-country (`ee_r250`) export with explicit non-null missingness diagnostics.
4. Strict accounting separation: agricultural and municipal attributions are written to
   their own intermediate task directories and are NEVER added to headline GEP.
"""
import hashlib
import json
import os

import hazelbean as hb
import pandas as pd

from global_invest import utilities
from global_invest.groundwater_recharge import groundwater_recharge_functions as gr

AQUASTAT_NAME_TO_ISO3 = {
    'Bolivia (Plurinational State of)': 'BOL', 'Brunei Darussalam': 'BRN',
    'China, mainland': 'CHN', 'Democratic People\'s Republic of Korea': 'PRK',
    'Iran (Islamic Republic of)': 'IRN', 'Lao People\'s Democratic Republic': 'LAO',
    'Netherlands (Kingdom of the)': 'NLD', 'Republic of Korea': 'KOR',
    'Republic of Moldova': 'MDA', 'Russian Federation': 'RUS', 'Syrian Arab Republic': 'SYR',
    'Türkiye': 'TUR', 'United Kingdom of Great Britain and Northern Ireland': 'GBR',
    'United Republic of Tanzania': 'TZA', 'United States of America': 'USA',
    'Venezuela (Bolivarian Republic of)': 'VEN', 'Viet Nam': 'VNM',
    'Czechia': 'CZE', 'North Macedonia': 'MKD', 'Palestine': 'PSE',
    'Côte d\'Ivoire': 'CIV', 'Cabo Verde': 'CPV', 'Congo': 'COG',
}

PRICE_NAME_TO_ISO3 = {
    'Cape Verde': 'CPV', 'Caribbean Netherlands': 'BES', 'Cocos (Keeling) Islands': 'CCK',
    'Congo': 'COG', 'Congo (Democratic Republic of)': 'COD', 'Czech Republic': 'CZE',
    'Eswatini': 'SWZ', 'Hong Kong': 'HKG', 'Macau': 'MAC', 'Macedonia': 'MKD',
    'Mayotte': 'MYT', 'Palestine, State of': 'PSE', 'Russian Federation': 'RUS',
    'Saint Barthélemy (St. Barts)': 'BLM', 'Saint Helena': 'SHN',
    'Saint Vincent and the Grenadines': 'VCT', 'Saint-Martin (France)': 'MAF',
    'St. Pierre and Miquelon': 'SPM', 'The Netherlands': 'NLD', 'Vietnam': 'VNM',
    'Micronesia (Federated States of)': 'FSM', 'Virgin Islands (British)': 'VGB',
    'Virgin Islands (U.S.)': 'VIR', 'Brunei Darussalam': 'BRN',
    "Lao People's Democratic Republic": 'LAO', 'Åland Islands': 'ALA',
    'United States': 'USA', 'United Kingdom': 'GBR', 'South Korea': 'KOR',
    'Tanzania': 'TZA', 'Syria': 'SYR', 'Moldova': 'MDA', 'Iran': 'IRN',
    'Turkey': 'TUR', 'Bolivia': 'BOL', 'Timor-Leste': 'TLS',
}


def publish_inputs(p):
    """Hydrate groundwater_recharge es_config and es_parameters plus shared country references.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        hazelbean.ProjectFlow: The configured project.
    """
    utilities.hydrate_es_config(p, 'groundwater_recharge', log=hb.log)
    utilities.hydrate_es_parameters(p, 'groundwater_recharge', log=hb.log)
    utilities.initialize_country_paths(p, simplified='30sec')
    if not hasattr(p, 'results'):
        p.results = {}
    return p


def _country_mapping_digest(countries_df, extra_mappings=None):
    """Hash the sorted country labels and additional mappings for cache identity."""
    cols = [c for c in ('iso3_r250_id', 'iso3_r250_label', 'iso3_r250_name') if c in countries_df.columns]
    payload = {
        'countries': countries_df[cols].sort_values('iso3_r250_label').to_dict(orient='records'),
        'extra_mappings': extra_mappings or {},
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _input_fingerprint(params_dict, files_dict, countries_df, extra_mappings=None):
    """Record parameter, input-file, code and country-mapping identities."""
    code_files = {
        'functions_py': os.path.abspath(gr.__file__),
        'tasks_py': os.path.abspath(__file__),
    }
    all_files = {k: utilities.file_fingerprint(v) for k, v in files_dict.items() if v}
    all_files.update({k: utilities.file_fingerprint(v) for k, v in code_files.items() if hb.path_exists(v)})
    return {
        'params': params_dict,
        'mapping_sha256': _country_mapping_digest(countries_df, extra_mappings=extra_mappings),
        'files': all_files,
    }


def _fingerprint_matches(fingerprint_path, current_fp):
    """Check whether an existing fingerprint matches the requested inputs."""
    if not hb.path_exists(fingerprint_path):
        return False
    try:
        with open(fingerprint_path, 'r', encoding='utf-8') as fh:
            return json.load(fh) == current_fp
    except (OSError, ValueError):
        return False


def _displace_prior_outputs(paths):
    """Preserve incompatible outputs under new names before replacement."""
    for path in paths:
        if path and hb.path_exists(path):
            displaced = hb.rsuri(path, 'displaced_other_basis')
            os.rename(path, displaced)
            hb.log('groundwater_recharge: preserved prior output at %s' % displaced)


def gep_calculation(p):
    """Pathway 1 (Headline GEP): avoided pumping energy cost per country.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        bool or hazelbean.ProjectFlow: True when outputs are current or written, or the project when execution is disabled.
    """
    publish_inputs(p)
    table_path = os.path.join(p.cur_dir, 'gep_by_country_base_year.csv')
    fingerprint_path = os.path.join(p.cur_dir, 'groundwater_recharge_input_fingerprint.json')
    p.results.setdefault('groundwater_recharge', {})['gep_by_country_base_year'] = table_path

    if not p.run_this:
        return p

    eta = gr.validate_pump_efficiency(p.groundwater_recharge_pump_efficiency)
    recharge_path = str(p.get_path(p.groundwater_recharge_l_values_input_path))
    withdrawal_path = str(p.get_path(p.groundwater_recharge_withdrawal_input_path))
    price_path = str(p.get_path(p.groundwater_recharge_electricity_price_input_path))
    reference_path = str(p.get_path(p.groundwater_recharge_reference_path))
    for label, path in (('recharge', recharge_path), ('withdrawal', withdrawal_path),
                        ('electricity_price', price_path), ('reference', reference_path)):
        if not hb.path_exists(path):
            raise FileNotFoundError('Missing required groundwater %s input: %s' % (label, path))

    price_year = int(p.groundwater_recharge_electricity_price_year)
    base_year = int(p.gep_base_year)
    xl = pd.ExcelFile(price_path)
    uses_wb = 'WB_price_data' in xl.sheet_names
    needs_cpi = (not uses_wb) or (price_year != base_year)
    cpi_path = str(p.get_path(p.groundwater_recharge_us_cpi_input_path)) if needs_cpi else None
    if cpi_path and not hb.path_exists(cpi_path):
        raise FileNotFoundError('Missing required US CPI input: %s' % cpi_path)

    countries = utilities.collapse_countries_to_r250(p.df_countries)
    if len(countries) != 250 or not countries['iso3_r250_label'].is_unique:
        raise ValueError('Expected 250 unique r250 countries, got %d' % len(countries))

    expected_sha = str(getattr(p, 'groundwater_recharge_expected_recharge_sha256', '') or '').strip()
    current_fp = _input_fingerprint(
        params_dict={
            'gep_base_year': base_year,
            'withdrawal_year': int(p.groundwater_recharge_withdrawal_year),
            'electricity_price_year': price_year,
            'pump_efficiency': eta,
            'expected_recharge_sha256': expected_sha,
        },
        files_dict={
            'recharge': recharge_path,
            'withdrawal': withdrawal_path,
            'price': price_path,
            'reference': reference_path,
            'us_cpi': cpi_path,
        },
        countries_df=countries,
        extra_mappings={'aquastat': AQUASTAT_NAME_TO_ISO3, 'price': PRICE_NAME_TO_ISO3},
    )

    recharge_sha = current_fp['files']['recharge'].get('sha256', '')
    if uses_wb and recharge_sha == gr.STALE_2025_10_RECHARGE_SHA256:
        raise ValueError(
            'Refusing to pair 2019 WB Doing Business tariffs with the stale 2025-10 '
            'l_val_dt_ctry.csv (SHA-256 %s). Existing outputs left untouched.'
            % gr.STALE_2025_10_RECHARGE_SHA256)
    if expected_sha and recharge_sha != expected_sha:
        raise ValueError(
            'Recharge input SHA-256 %s does not match pinned groundwater_recharge_expected_recharge_sha256 %s. '
            'Existing outputs left untouched.' % (recharge_sha, expected_sha))

    if hb.path_exists(table_path) and _fingerprint_matches(fingerprint_path, current_fp):
        # The existence-only helper is safe after the full input fingerprint matches.
        _, already_done = utilities.begin_gep_calculation(p, 'groundwater_recharge')
        if already_done:
            return True

    recharge = hb.df_read(recharge_path)
    if not {'iso3_r250_label', 'l_mean_mm'}.issubset(recharge.columns):
        raise ValueError('Recharge table missing required columns iso3_r250_label / l_mean_mm')
    if not recharge['iso3_r250_label'].notna().all() or not recharge['iso3_r250_label'].is_unique:
        raise ValueError('Recharge table has missing or duplicate iso3_r250_label keys')
    recharge = recharge.copy()
    recharge['l_mean_mm'] = gr.parse_nonnegative_numeric_series(recharge['l_mean_mm'], 'l_mean_mm')

    aquastat = hb.df_read(withdrawal_path)
    if not {'Area', 'Year', 'Value'}.issubset(aquastat.columns):
        raise ValueError('AQUASTAT withdrawal table missing required columns Area / Year / Value')
    aquastat = aquastat[aquastat['Year'] == int(p.groundwater_recharge_withdrawal_year)].copy()
    name_to_iso3 = dict(zip(countries['iso3_r250_name'], countries['iso3_r250_label']))
    name_to_iso3.update(AQUASTAT_NAME_TO_ISO3)
    aquastat['iso3_r250_label'] = aquastat['Area'].map(name_to_iso3)
    withdrawal = aquastat.rename(columns={'Value': 'gw_wdw_bil_m3'})[
        ['iso3_r250_label', 'gw_wdw_bil_m3']].dropna(subset=['iso3_r250_label'])
    if not withdrawal['iso3_r250_label'].is_unique:
        raise ValueError('Mapped AQUASTAT withdrawal table has duplicate iso3_r250_label keys')
    withdrawal['gw_wdw_bil_m3'] = gr.parse_nonnegative_numeric_series(
        withdrawal['gw_wdw_bil_m3'], 'gw_wdw_bil_m3'
    )

    if uses_wb:
        prices = gr.wb_electricity_price_usd_per_kwh(xl.parse('WB_price_data'), year=price_year)
        if price_year != base_year:
            cpi = pd.read_csv(cpi_path)
            deflation = utilities.usd_deflation_factor(cpi, price_year, base_year)
            prices['electricity_usd_per_kwh'] = prices['electricity_usd_per_kwh'] * deflation
        tariff_tag = f'WB_{price_year}'
    else:
        prices = xl.parse(xl.sheet_names[0])
        prices = prices.rename(columns={'Average price of 1KW/h (USD)': 'electricity_usd_per_kwh'})
        cpi = pd.read_csv(cpi_path)
        deflation = utilities.usd_deflation_factor(cpi, price_year, base_year)
        prices['electricity_usd_per_kwh'] = (
            gr.parse_nonnegative_numeric_series(prices['electricity_usd_per_kwh'], 'electricity_usd_per_kwh')
            * deflation
        )
        price_name_to_iso3 = dict(name_to_iso3)
        price_name_to_iso3.update(PRICE_NAME_TO_ISO3)
        prices['iso3_r250_label'] = prices['Country name'].map(price_name_to_iso3)
        prices = prices[['iso3_r250_label', 'electricity_usd_per_kwh']].dropna(subset=['iso3_r250_label'])
        tariff_tag = f'legacy_{price_year}'

    # Pass canonical 250-country table directly so all 250 rows get explicit non-null notes.
    df_gep = gr.groundwater_gep(recharge, withdrawal, prices, eta, countries_df=countries)
    if len(df_gep) != 250 or not df_gep['iso3_r250_label'].is_unique or df_gep['note'].isna().any():
        raise ValueError('Invalid canonical 250-country groundwater output or missing notes')

    committed = hb.df_read(reference_path)
    df_gep = gr.with_committed_reference(df_gep, committed)
    df_gep['year'] = base_year
    df_gep['tariff_source'] = tariff_tag

    _displace_prior_outputs([table_path, table_path.replace('.csv', '.gpkg'), fingerprint_path])
    utilities.write_gep_by_country(
        p, df_gep[utilities.published_country_columns(df_gep, 'groundwater_recharge')],
        table_path)
    if p.gdf_countries_simplified is not None:
        gdf = hb.df_merge(p.gdf_countries_simplified, df_gep, how='outer',
                          left_on='ee_r264_id', right_on='ee_r264_id')
        gdf.to_file(table_path.replace('.csv', '.gpkg'), driver='GPKG')
    with open(fingerprint_path, 'w', encoding='utf-8') as fh:
        json.dump(current_fp, fh, indent=2, sort_keys=True)
    return True


def agricultural_recharge_attribution_calculation(p):
    """Pathway 2 (Intermediate Attribution): agricultural blue-water GEP attributed to recharge.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        bool or hazelbean.ProjectFlow: True when outputs are current or written, or the project when execution is disabled.
    """
    publish_inputs(p)
    table_path = os.path.join(p.cur_dir, 'gep_ag_recharge_by_country_base_year.csv')
    detail_path = os.path.join(p.cur_dir, 'ag_recharge_value_crop_country_base_year.csv')
    fingerprint_path = os.path.join(p.cur_dir, 'ag_recharge_input_fingerprint.json')
    p.results.setdefault('groundwater_recharge', {})['gep_ag_recharge_by_country_base_year'] = table_path

    if not p.run_this:
        return p

    ag_gep_path = str(p.get_path(p.groundwater_recharge_ag_gep_input_path))
    crop_shares_path = str(p.get_path(p.groundwater_recharge_crop_shares_input_path))
    for label, path in (('ag_gep', ag_gep_path), ('crop_recharge_shares', crop_shares_path)):
        if not hb.path_exists(path):
            raise FileNotFoundError('Missing required groundwater agricultural %s input: %s' % (label, path))

    countries = utilities.collapse_countries_to_r250(p.df_countries)
    current_fp = _input_fingerprint(
        params_dict={'gep_base_year': int(p.gep_base_year), 'component': 'agricultural_intermediate'},
        files_dict={'ag_gep': ag_gep_path, 'crop_shares': crop_shares_path},
        countries_df=countries,
    )
    if hb.path_exists(table_path) and _fingerprint_matches(fingerprint_path, current_fp):
        hb.log('groundwater_recharge (ag attribution): cached output matches fingerprints. Skipping.')
        return True

    ag_gep_df = hb.df_read(ag_gep_path)
    crop_shares_df = hb.df_read(crop_shares_path)
    detail_df, country_attr = gr.agricultural_recharge_attribution(ag_gep_df, crop_shares_df)

    out = countries.merge(country_attr, on='iso3_r250_label', how='left', validate='one_to_one')
    if len(out) != 250 or not out['iso3_r250_label'].is_unique:
        raise ValueError('Expected 250 unique r250 countries, got %d' % len(out))
    out['missing_reason'] = out['missing_reason'].fillna('Country absent from agricultural blue-water GEP table')
    out['year'] = int(p.gep_base_year)
    out['accounting_role'] = 'intermediate_agricultural_attribution_excluded_from_headline_gep'

    _displace_prior_outputs([table_path, detail_path, fingerprint_path])
    out.to_csv(table_path, index=False)
    detail_df.to_csv(detail_path, index=False)
    with open(fingerprint_path, 'w', encoding='utf-8') as fh:
        json.dump(current_fp, fh, indent=2, sort_keys=True)
    return True


def municipal_recharge_attribution_calculation(p):
    """Pathway 3 (Intermediate Attribution): municipal replacement-cost GEP attributed to recharge.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        bool or hazelbean.ProjectFlow: True when outputs are current or written, or the project when execution is disabled.
    """
    publish_inputs(p)
    table_path = os.path.join(p.cur_dir, 'gep_municipal_recharge_by_country_base_year.csv')
    detail_path = os.path.join(p.cur_dir, 'municipal_recharge_city_base_year.csv')
    fingerprint_path = os.path.join(p.cur_dir, 'municipal_recharge_input_fingerprint.json')
    p.results.setdefault('groundwater_recharge', {})['gep_municipal_recharge_by_country_base_year'] = table_path

    if not p.run_this:
        return p

    loc_path = str(p.get_path(p.groundwater_recharge_city_locations_input_path))
    sup_path = str(p.get_path(p.groundwater_recharge_city_supply_input_path))
    gep_path = str(p.get_path(p.groundwater_recharge_city_gep_input_path))
    rch_path = str(p.get_path(p.groundwater_recharge_city_recharge_input_path))
    lu_path = str(p.get_path(p.groundwater_recharge_city_country_lookup_input_path))
    for label, path in (('city_locations', loc_path), ('city_supply', sup_path),
                        ('city_gep', gep_path), ('city_buffer_recharge', rch_path),
                        ('city_country_lookup', lu_path)):
        if not hb.path_exists(path):
            raise FileNotFoundError('Missing required groundwater municipal %s input: %s' % (label, path))

    countries = utilities.collapse_countries_to_r250(p.df_countries)
    current_fp = _input_fingerprint(
        params_dict={'gep_base_year': int(p.gep_base_year), 'component': 'municipal_intermediate'},
        files_dict={
            'city_locations': loc_path,
            'city_supply': sup_path,
            'city_gep': gep_path,
            'city_recharge': rch_path,
            'city_country_lookup': lu_path,
        },
        countries_df=countries,
    )
    if hb.path_exists(table_path) and _fingerprint_matches(fingerprint_path, current_fp):
        hb.log('groundwater_recharge (municipal attribution): cached output matches fingerprints. Skipping.')
        return True

    loc_df = hb.df_read(loc_path)
    sup_df = hb.df_read(sup_path)
    gep_df = hb.df_read(gep_path)
    rch_df = hb.df_read(rch_path)
    lu_df = hb.df_read(lu_path)

    city_df, country_attr = gr.municipal_recharge_attribution(
        loc_df, sup_df, gep_df, rch_df,
        city_country_lookup_df=lu_df,
        valid_iso3_set=set(countries['iso3_r250_label']),
    )

    out = countries.merge(country_attr, on='iso3_r250_label', how='left', validate='one_to_one')
    if len(out) != 250 or not out['iso3_r250_label'].is_unique:
        raise ValueError('Expected 250 unique r250 countries, got %d' % len(out))
    out['missing_reason'] = out['gep_municipal_recharge_usd'].apply(
        lambda v: '' if pd.notna(v) else 'No municipal recharge attribution available'
    )
    out['year'] = int(p.gep_base_year)
    out['accounting_role'] = 'intermediate_municipal_attribution_excluded_from_headline_gep'

    _displace_prior_outputs([table_path, detail_path, fingerprint_path])
    out.to_csv(table_path, index=False)
    city_df.to_csv(detail_path, index=False)
    with open(fingerprint_path, 'w', encoding='utf-8') as fh:
        json.dump(current_fp, fh, indent=2, sort_keys=True)
    return True


def gep_result(p):
    """Render the results report(s). Shared implementation in utilities.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        None or hazelbean.ProjectFlow: None after rendering, or the project when execution is disabled.
    """
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.render_service_results(p)
