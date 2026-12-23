import os

import hazelbean as hb
from global_invest import utilities

from global_invest.renewable_energy_provision import renewable_energy_provision_functions as rf

LCOE_TABLE_REF_PATH = 'global_invest/renewable_energy_provision/IRENA_LCOE.csv'


def publish_inputs(p):
    """Every task's first line: the renewable-energy valuation's es_config and es_parameters rows (defaults layer --
    a caller-set value wins) plus the shared country references and the results registry."""
    utilities.hydrate_es_config(p, 'renewable_energy_provision', log=hb.log)
    # The levelized costs are a small definitions table tracked with the library, so each project
    # takes its own copy, the way it does for the settings files.
    utilities.seed_input_template(p, LCOE_TABLE_REF_PATH, hb.log)
    utilities.hydrate_es_parameters(p, 'renewable_energy_provision', log=hb.log)
    utilities.initialize_country_paths(p, simplified='30sec')
    if not hasattr(p, 'results'):
        p.results = {}
    return p

def renewable_energy_provision(p):
    """
    Parent task for renewable energy provision. Inputs resolve in publish_inputs.
    """
    publish_inputs(p)

def gep_preprocess(p):
    """
    Preprocessing step, not meant to be run by users: its output becomes a model input and is promoted
    to the base_data_dir that users receive. Not yet implemented.
    """
    publish_inputs(p)
    if not p.run_this:
        return p
    pass # NYI

def published_table(p, df):
    """A keyed value table on the account's country list, one row per country.

    A country the service has no value for is blank, which is not the same as a zero: zero says
    the levelized cost was at or above the price.
    """
    countries = utilities.collapse_countries_to_r250(p.df_countries)
    table = countries.merge(df, on='iso3_r250_label', how='left')
    utilities.assert_join_coverage(
        table, 'renewable_energy_provision_gep',
        int(df['renewable_energy_provision_gep'].notna().sum()),
        'renewable_energy_provision', log=hb.log)
    table['year'] = int(p.gep_base_year)
    return table


def gep_calculation_signature(p):
    """What the published tables are made from, so a change of base year, input, country list or
    code rebuilds them. The wording of the cost table's source note is left out: no value
    depends on it."""
    settings, inputs = utilities._service_settings_and_inputs(
        p, 'renewable_energy_provision', ignore=('renewable_energy_provision_lcoe_source',))
    settings['gep_base_year'] = int(p.gep_base_year)
    for name in ('gep_quantity_input_path', 'gep_price_input_path', 'df_countries_csv_path',
                 'gdf_countries_vector_simplified_path'):
        inputs[name] = utilities.file_fingerprint(str(getattr(p, name)))
    return utilities._signature(settings, inputs,
                                light_inputs=[__file__, rf.__file__, utilities.__file__])


def gep_calculation(p):
    """GEP valuation for renewable energy: each resource's generation times the margin of the
    electricity price over its levelized cost, floored at zero. One CSV per resource and one for
    the three summed."""
    publish_inputs(p)
    service_results = {'gep_by_country_base_year': os.path.join(
        p.cur_dir, "renewable_energy_provision_gep_by_country_base_year.csv")}
    p.results['renewable_energy_provision'] = service_results
    subservices = {subservice: {'gep_by_country_base_year': os.path.join(
        p.cur_dir, f"{subservice}_gep_by_country_base_year.csv")}
        for subservice in rf.SUBSERVICE_TECHNOLOGIES}
    service_results['subservices'] = subservices

    if not p.run_this:
        return p
    gpkg_path = service_results['gep_by_country_base_year'].replace('.csv', '.gpkg')
    outputs = ([service_results['gep_by_country_base_year']]
               + [s['gep_by_country_base_year'] for s in subservices.values()] + [gpkg_path])
    # Outputs made by the earlier hydropower-share method carry no signature, so they are rebuilt
    # rather than republished.
    signature = gep_calculation_signature(p)
    signature_path = os.path.join(p.cur_dir, 'run_signature.json')
    reason = utilities.outputs_reuse_reason(outputs, signature, signature_path)
    if reason is None:
        hb.log("All results already exist. Skipping GEP calculation for renewable energy provision.")
        return
    hb.log(f"Starting GEP calculation for renewable energy provision: {reason}.")

    df_valued = rf.valued_generation(
        hb.df_read(p.gep_quantity_input_path), hb.df_read(p.gep_price_input_path),
        hb.df_read(p.renewable_energy_provision_lcoe_input_path), int(p.gep_base_year))

    df_gep = published_table(p, rf.value_by_country(df_valued))
    hb.df_write(df_gep[utilities.published_country_columns(df_gep, 'renewable_energy_provision')],
                service_results['gep_by_country_base_year'], index=False)
    for subservice, technology in rf.SUBSERVICE_TECHNOLOGIES.items():
        table = published_table(p, df_valued[df_valued['Resource'] == technology])
        table['Resource'] = technology
        hb.df_write(table[utilities.published_country_columns(table, 'renewable_energy_provision')],
                    subservices[subservice]['gep_by_country_base_year'], index=False)

    # Map only: the r264 boundaries, each canonical country row carrying its country's value.
    gdf = hb.df_merge(p.gdf_countries_simplified, df_gep, how='outer',
                      left_on='ee_r264_id', right_on='ee_r264_id')
    gdf.to_file(gpkg_path, driver='GPKG')
    utilities.write_outputs_signature(signature, signature_path)

    value_gep_base_year = df_gep['renewable_energy_provision_gep'].sum()
    hb.log(f"Total GEP value for base year {int(p.gep_base_year)}: {value_gep_base_year}")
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
    utilities.distribute_results(p, 'renewable_energy_provision')
