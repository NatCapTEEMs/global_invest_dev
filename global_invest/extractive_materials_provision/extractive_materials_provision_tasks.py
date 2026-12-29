"""Extractive-materials GEP tasks: the mineral-rent share of GDP, valued on the r250 rows.

This layer owns every file read and write. The science it calls lives in
extractive_materials_provision_functions, which never opens a file.
"""
import os

import hazelbean as hb
import pandas as pd

from global_invest import utilities
from global_invest.extractive_materials_provision import extractive_materials_provision_functions as emf

# Mineral rents already represent nature's contribution, so the full rent is valued with no
# further attribution factor.
MINERAL_RENT_GEP_FACTOR = 1.0
MINERAL_RENT_SIGNATURE = 'full_mineral_rent_signature.json'
# The World Bank CSVs ship UTF-8 with a byte-order mark, which -sig strips (EE spec).
WORLD_BANK_CSV_ENCODING = 'utf-8-sig'


def publish_inputs(p):
    """Every task's first line: the mineral-rents valuation's es_config row (defaults layer -- a caller-set value wins)
    plus the shared country references and the results registry."""
    utilities.hydrate_es_config(p, 'extractive_materials_provision', log=hb.log)
    utilities.hydrate_es_parameters(p, 'extractive_materials_provision', log=hb.log)
    utilities.initialize_country_paths(p, simplified='30sec')
    if not hasattr(p, 'results'):
        p.results = {}
    return p

def extractive_materials_provision(p):
    """
    Parent task for extractive materials provision.
    """
    publish_inputs(p)
    pass  # Inputs resolve in publish_inputs.

def gep_preprocess(p):
    """Preprocessing placeholder, not implemented and not meant to be run by users.

    A preprocess task's output is an input to the model, saved at the canonical project
    attribute p.extractive_materials_provision_input_path and promoted to the base_data_dir
    users receive.
    """
    publish_inputs(p)
    if not p.run_this:
        return p
    pass # NYI

def gep_calculation(p):
    """GEP calculation task for extractive materials provision.

    Mineral rents (percent of GDP) times GDP times the attribution factor, per country and
    year, with the base-year rows split out for the map and the report.
    """
    publish_inputs(p)
    # Define at least the primary output for the service, which for this project is gep_by_country_base_year.
    service_results = {}
    p.results['extractive_materials_provision'] = service_results
    service_results['gep_by_country_base_year'] = os.path.join(p.cur_dir, "gep_by_country_base_year.csv")

    # Optional additional results.
    service_results['gep_by_country_year_mineral'] = os.path.join(p.cur_dir, "gep_by_country_year_mineral.csv")
    service_results['gep_by_country_year'] = os.path.join(p.cur_dir, "gep_by_country_year.csv")
    service_results['gep_by_year'] = os.path.join(p.cur_dir, "gep_by_year.csv")

    if not p.run_this:
        return p
    gpkg_path = hb.replace_ext(service_results['gep_by_country_base_year'], 'gpkg')
    xlsx_path = hb.replace_ext(service_results['gep_by_year'], 'xlsx')
    # The country list and the map boundaries shape the published table and the map as much as
    # the two World Bank series do, so a change to either invalidates the outputs.
    signature = {
        'settings': {'mineral_rent_factor': MINERAL_RENT_GEP_FACTOR,
                     'base_year': int(p.gep_base_year), 'method': 'full-rent-v1'},
        'inputs': {name: utilities.file_fingerprint(getattr(p, name))
                   for name in ('gep_attribution_input_path', 'gep_quantity_input_path',
                                'df_countries_csv_path', 'gdf_countries_vector_simplified_path')},
    }
    signature_path = os.path.join(p.cur_dir, MINERAL_RENT_SIGNATURE)
    reason = utilities.outputs_reuse_reason(
        list(service_results.values()) + [xlsx_path, gpkg_path], signature, signature_path)
    if reason is None:
        hb.log('extractive_materials_provision reuses its gep outputs: the signature is unchanged.')
        return
    hb.log('extractive_materials_provision recomputes its gep, %s' % reason)
    # The signature is the claim that every output matches it. Removing it before the first
    # write means a run that stops part way leaves outputs that the next run recomputes.
    if hb.path_exists(signature_path):
        os.remove(signature_path)
    hb.log("Starting GEP calculation for extractive materials provision.")

    base_year = int(p.gep_base_year)
    df_mineral_values = emf.world_bank_wide_to_long(
        pd.read_csv(p.gep_attribution_input_path, encoding=WORLD_BANK_CSV_ENCODING), 'mineral_rent')
    df_gdp_values = emf.world_bank_wide_to_long(
        pd.read_csv(p.gep_quantity_input_path, encoding=WORLD_BANK_CSV_ENCODING), 'GDP_currentUSD')

    df_gep_by_country_year_mineral = df_mineral_values.merge(
        df_gdp_values, on=['Country Code', 'year'], how='left')
    df_gep_by_country_year_mineral['extractive_materials_provision_gep'] = emf.mineral_rent_gep(
        df_gep_by_country_year_mineral['mineral_rent'],
        df_gep_by_country_year_mineral['GDP_currentUSD'], MINERAL_RENT_GEP_FACTOR)
    # 'Value' is the column group_countries aggregates and the results report plots.
    df_gep_by_country_year_mineral['Value'] = df_gep_by_country_year_mineral['extractive_materials_provision_gep']
    df_gep_by_country_year_mineral.drop_duplicates(subset=['Country Code', 'year'], inplace=True)

    # One row per country: r264 splits large countries, so the correspondence is
    # collapsed before the join.
    ee_r264_to_250 = utilities.collapse_countries_to_r250(p.df_countries)
    df_gep_by_country_year_mineral = hb.df_merge(ee_r264_to_250, df_gep_by_country_year_mineral, how='left', left_on='iso3_r250_label', right_on='Country Code')

    df_gep_by_country_year = df_gep_by_country_year_mineral.copy()
    df_gep_by_country_base_year = df_gep_by_country_year.loc[df_gep_by_country_year['year'] == base_year].copy()
    df_gep_by_year = utilities.sum_countries_to_year(df_gep_by_country_year, 'Value')
    # A year in which no country reports a value is unknown, not zero: the 1960s carry no
    # mineral rents at all, and a plain sum writes them as 0.
    reported_years = df_gep_by_country_year.loc[df_gep_by_country_year['Value'].notna(), 'year'].unique()
    df_gep_by_year.loc[~df_gep_by_year['year'].isin(reported_years), 'Value'] = float('nan')

    # Write to CSVs
    hb.df_write(df_gep_by_country_year_mineral, service_results['gep_by_country_year_mineral'])
    hb.df_write(df_gep_by_country_year, service_results['gep_by_country_year'])
    utilities.write_gep_by_country(
        p, df_gep_by_country_base_year[utilities.published_country_columns(
            df_gep_by_country_base_year, 'extractive_materials_provision')],
        service_results['gep_by_country_base_year'])
    hb.df_write(df_gep_by_year, service_results['gep_by_year'], handle_quotes='all')
    hb.df_write(df_gep_by_year, xlsx_path, handle_quotes='all')

    # Map only: the r264-expanded boundaries, each sub-region carrying its country's value. The
    # table above holds one row per country, so the country value reaches every r264 polygon of
    # that country through the correspondence; nothing is divided, and the table still counts
    # each country once.
    r264_to_country = p.df_countries[['ee_r264_id', 'iso3_r250_label']].drop_duplicates('ee_r264_id')
    country_values = df_gep_by_country_base_year.drop(
        columns=[c for c in df_gep_by_country_base_year.columns if c.startswith('ee_r264')])
    df_map_values = r264_to_country.merge(country_values, on='iso3_r250_label', how='left')
    gdf_gep_by_country_base_year = hb.df_merge(p.gdf_countries_simplified, df_map_values, how='outer', left_on='ee_r264_id', right_on='ee_r264_id')
    gdf_gep_by_country_base_year.to_file(gpkg_path, driver='GPKG')
    utilities.write_outputs_signature(signature, signature_path)

    value_gep_base_year = df_gep_by_country_base_year['extractive_materials_provision_gep'].sum()
    hb.log(f"Total GEP value for base year {base_year}: {value_gep_base_year}")
    return value_gep_base_year

def gep_result(p):
    """Render the results report(s). Shared implementation in utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.render_service_results(p)

def gep_results_distribution(p):
    """Copy this service's results into the output directory. Shared implementation in
    utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.distribute_results(p, 'extractive_materials_provision')
