
import os

import pandas as pd
import hazelbean as hb
from global_invest import utilities

from global_invest.coastal_protection import coastal_protection_functions

# The mangrove workbook ships its table on a sheet with this name. The coral workbook's sheet of
# this name is the authors' country table, the anchor the study units reproduce.
SOURCE_SHEET_NAME = 'Sheet1'
# The coral workbook's study-unit sheet, one row per Beck et al. (2018) study unit, which the coral
# value is summed from.
CORAL_REEF_UNIT_SHEET_NAME = 'Sheet4'
# Written beside the outputs once the map is written. Its settings and input fingerprints are what
# a later run must match to reuse the table and the map.
COASTAL_PROTECTION_SIGNATURE = 'coastal_protection_signature.json'
COASTAL_PROTECTION_METHOD = 'bcd50-bls-cpi-exposure-growth-v1'


def read_mangrove_values(path):
    """The CWoN mangrove workbook read and renamed. See clean_mangrove_values."""
    return coastal_protection_functions.clean_mangrove_values(
        pd.read_excel(path, sheet_name=SOURCE_SHEET_NAME, engine='openpyxl'))


def publish_inputs(p):
    """Every task's first line: the CWoN coastal-protection valuation's es_config row (defaults layer -- a caller-set value wins)
    plus the shared country references and the results registry."""
    utilities.hydrate_es_config(p, 'coastal_protection', log=hb.log)
    utilities.hydrate_es_parameters(p, 'coastal_protection', log=hb.log)
    utilities.initialize_country_paths(p, simplified='30sec')
    # Auxiliary science input beside the quantity row: the coral-reef workbook (really a second
    # sheet subgroup).
    p.coral_reef_ref_path = p.get_path(p.coastal_protection_coral_reef_path)
    if not hasattr(p, 'results'):
        p.results = {}
    return p

def coastal_protection(p):
    """
    Parent task for mangrove coastal protection. Inputs resolve in publish_inputs.
    """
    publish_inputs(p)


def gep_preprocess(p):
    """Placeholder in the full tree. This service has no preprocessing step: its two valuation
    tables, the mangrove workbook and the coral-reef workbook, are staged in base_data and read
    directly by gep_calculation."""
    publish_inputs(p)
    if not p.run_this:
        return p
    pass  # intentionally empty: the service has no preprocessing step



def gep_calculation(p):
    """ GEP calculation task for coastal protection."""
    publish_inputs(p)
    # Define at least the primary output for the service, which for this project is gep_by_country_base_year.   
    service_results, already_done = utilities.begin_gep_calculation(p, 'coastal_protection')
    base_year = coastal_protection_functions.COASTAL_PROTECTION_BASE_YEAR
    if not p.run_this:
        return p
    table_path = service_results['gep_by_country_base_year']
    gpkg_path = hb.replace_ext(table_path, 'gpkg')
    cpi_path = str(p.get_path(p.coastal_protection_us_cpi_input_path))
    growth_path = str(p.get_path(p.coastal_protection_coral_growth_input_path))
    fallback_labels = sorted(p.coastal_protection_coral_growth_real_gdp_fallback_labels)
    signature = {
        'settings': {'method': COASTAL_PROTECTION_METHOD, 'base_year': base_year,
                     'coral_value_year': coastal_protection_functions.CORAL_REEF_VALUE_YEAR,
                     'coral_unit_column': coastal_protection_functions.CORAL_REEF_UNIT_VALUE_COLUMN,
                     'mangrove_small_area_excluded': sorted(p.coastal_protection_mangrove_small_area_excluded),
                     'coral_growth_real_gdp_fallback_labels': fallback_labels},
        'inputs': {name: utilities.file_fingerprint(path) for name, path in (
            ('mangrove', p.gep_quantity_input_path), ('coral_study_units', p.coral_reef_ref_path),
            ('us_cpi', cpi_path), ('coral_growth', growth_path),
            ('mangrove_excluded', p.coastal_protection_mangrove_excluded_path),
            ('countries', p.gdf_countries_vector_path),
            ('countries_simplified', p.gdf_countries_vector_simplified_path))},
    }
    signature_path = os.path.join(p.cur_dir, COASTAL_PROTECTION_SIGNATURE)
    reason = utilities.outputs_reuse_reason([table_path, gpkg_path], signature, signature_path)
    if reason is None:
        hb.log('coastal_protection reuses its table and map: the signature is unchanged.')
        return
    hb.log('coastal_protection recomputes its table and map, %s' % reason)
    # The signature claims the outputs match it. Removing it before the first write means a run that
    # stops part way leaves outputs the next run recomputes.
    if hb.path_exists(signature_path):
        os.remove(signature_path)
    p.gdf_countries = hb.read_vector(p.gdf_countries_vector_path)

    df_mangrove_value = read_mangrove_values(p.gep_quantity_input_path)
    df_coral_reef_units = pd.read_excel(p.coral_reef_ref_path, sheet_name=CORAL_REEF_UNIT_SHEET_NAME,
                                        engine='openpyxl')
    df_coral_reef_value = coastal_protection_functions.coral_reef_values_from_study_units(
        df_coral_reef_units)
    hb.log('  coral values summed from %d study units: %d countries, %s USD %.2f'
           % (len(df_coral_reef_units), len(df_coral_reef_value),
              coastal_protection_functions.CORAL_REEF_VALUE_YEAR,
              df_coral_reef_value['coral_reef_value'].sum()))
    # The coral table is in CORAL_REEF_VALUE_YEAR USD, carried once to the base year by the
    # official unadjusted annual-average BLS CPI-U ratio (1982-84=100) for coastal protection.
    cpi = pd.read_csv(cpi_path)
    coral_deflation = coastal_protection_functions.annual_cpi_deflation_factor(
        cpi, coastal_protection_functions.CORAL_REEF_VALUE_YEAR, base_year)
    hb.log('  coral values carried from %s to %s USD: annual BLS CPI-U factor %.6f'
           % (coastal_protection_functions.CORAL_REEF_VALUE_YEAR, base_year, coral_deflation))

    df_mangrove = coastal_protection_functions.mangrove_gep_by_country(
        p.gdf_countries, df_mangrove_value)
    df_coral_reef = coastal_protection_functions.coral_reef_gep_by_country(
        p.gdf_countries, df_coral_reef_value, coral_deflation, base_year)
    # The coral benefit protects built capital, which grew between the coral year and the base
    # year. Each country's coral value is scaled by its configured growth ratio, after the CPI
    # factor and before the components are combined. A country with no ratio keeps its coral
    # component missing, so its total holds only what else is measured.
    df_growth = coastal_protection_functions.coral_exposure_growth_ratios(
        hb.df_read(growth_path), coastal_protection_functions.CORAL_REEF_VALUE_YEAR, base_year,
        fallback_labels)
    df_coral_reef = coastal_protection_functions.apply_coral_exposure_growth(df_coral_reef, df_growth)
    lost = df_coral_reef['coral_exposure_growth_missing_reason'].notna()
    hb.log('  coral exposure growth: %d countries scaled, %d without a ratio whose coral component is '
           'missing (%s), holding %.6f%% of the coral value before growth'
           % (int(df_coral_reef['coral_exposure_growth_ratio'].notna().sum()), int(lost.sum()),
              ', '.join(sorted(df_coral_reef.loc[lost, 'iso3_r250_label'])),
              100.0 * df_coral_reef.loc[lost, 'coral_reef_value_before_growth'].sum()
              / df_coral_reef['coral_reef_value_before_growth'].sum()))

    # Countries the mangrove source removed from its analysis: their mangrove component is
    # missing, not the zero area its processing writes for them. It had two reasons.
    geospatial_errors = list(hb.df_read(p.coastal_protection_mangrove_excluded_path)['iso3_r250_label'])
    small_areas = list(p.coastal_protection_mangrove_small_area_excluded)
    excluded = geospatial_errors + small_areas
    unknown = sorted(set(excluded) - set(p.gdf_countries['iso3_r250_label']))
    if unknown:
        raise ValueError(f'mangrove exclusion list names countries outside the correspondence: {unknown}')
    hb.log('  the mangrove source excluded %d countries for geospatial errors (%s) and %d with under '
           '100 ha (%s): their mangrove component is missing'
           % (len(geospatial_errors), ', '.join(geospatial_errors), len(small_areas), ', '.join(small_areas)))

    df_gep_by_country_year = coastal_protection_functions.combine_coastal_components(
        df_mangrove, df_coral_reef, mangrove_excluded_labels=excluded)
    df_gep_by_country_year = coastal_protection_functions.attach_country_attributes(
        df_gep_by_country_year, p.gdf_countries)

    df_gep_by_country_base_year = df_gep_by_country_year.loc[
        df_gep_by_country_year['year'] == base_year].copy()
    # `Value` is the copy of coastal_protection_gep that combine_coastal_components adds for the
    # shared reporting templates. Dropping it here rather than at the write means the map file below
    # carries the account's name as well.
    df_gep_by_country_base_year = df_gep_by_country_base_year.drop(columns=['Value'], errors='ignore')

    # The frame keeps its r264 columns for the map merge below; the published table does not.
    utilities.write_gep_by_country(
        p, df_gep_by_country_base_year[utilities.published_country_columns(
            df_gep_by_country_base_year, 'coastal_protection')],
        p.results['coastal_protection']['gep_by_country_base_year'])

    # Map only: the r264-expanded boundaries, each sub-region carrying its country's value.
    r264_to_country = p.gdf_countries[['ee_r264_id', 'iso3_r250_label']].drop_duplicates('ee_r264_id')
    country_values = df_gep_by_country_base_year.drop(
        columns=[column for column in df_gep_by_country_base_year if column.startswith('ee_r264')])
    df_map_values = r264_to_country.merge(country_values, on='iso3_r250_label', how='left',
                                        validate='many_to_one')
    gdf_gep_by_country_base_year = hb.df_merge(
        p.gdf_countries_vector_simplified_path, df_map_values, how='outer', on='ee_r264_id')
    gdf_gep_by_country_base_year = coastal_protection_functions.normalize_coverage_column(
        gdf_gep_by_country_base_year)
    gdf_gep_by_country_base_year.to_file(gpkg_path, driver='GPKG')
    utilities.write_outputs_signature(signature, signature_path)

    value_gep_base_year = df_gep_by_country_base_year['coastal_protection_gep'].sum()
    value_gep_both_components = df_gep_by_country_base_year['coastal_protection_gep_both_components'].sum()

    hb.log(f"Total GEP value for base year {base_year}: {value_gep_base_year}")
    hb.log(f"  total over countries with both components measured: {value_gep_both_components}")
    hb.log('  countries by coverage: %s' % df_gep_by_country_base_year[
        coastal_protection_functions.COVERAGE_COLUMN].value_counts(dropna=False).to_dict())
    return value_gep_base_year

def gep_result(p):
    """Render the results report(s). Shared implementation in utilities."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.render_service_results(p)

def gep_results_distribution(p):
    """Copy this service's results into the output directory. Shared implementation in
    utilities, which is also where the service key stops being written out by hand."""
    publish_inputs(p)
    if not p.run_this:
        return p
    utilities.distribute_results(p, 'coastal_protection')
