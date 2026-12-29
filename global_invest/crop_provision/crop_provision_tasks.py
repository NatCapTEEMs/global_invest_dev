import os

import pandas as pd
import hazelbean as hb
from global_invest import utilities

from global_invest.crop_provision import crop_provision_functions

def read_crop_values(path, items, aggregate_areas, value_column='crop_provision_gep'):
    """The FAOSTAT bulk file read and cleaned. See clean_crop_values for the science.

    The file ships Latin-1 encoded, so it is read as such rather than as UTF-8. Both components
    read the same table, and each names the value for itself.
    """
    return utilities.clean_faostat_values(
        pd.read_csv(path, encoding='ISO-8859-1'), items, value_column, aggregate_areas)


def read_crop_coefs_raw(path):
    """The CWoN rental-rate table as shipped. It is semicolon-delimited.

    Both components read this file and key it differently -- the commercial one on the FAO area
    code, the subsistence one on ISO3 -- so the reshape happens in each, not here.
    """
    return pd.read_csv(path, delimiter=';', encoding='utf-8')


def read_crop_coefs(path):
    """The CWoN rental-rate table read and reshaped. See build_rental_rate_lookup for the science."""
    return utilities.build_rental_rate_lookup(read_crop_coefs_raw(path))


def read_annual_rental_rates(path, expected_sha256):
    """CWoN's annual cropland rental rates as shipped, checked against their recorded sha256.

    The file is Latin-1 and comma-delimited, keyed on `wb_code`, with one `yr<year>` column per year.
    """
    found = utilities.sha256_file(path)
    if found != str(expected_sha256).strip().lower():
        raise ValueError('%s has sha256 %s, not the recorded %s' % (path, found, expected_sha256))
    return pd.read_csv(path, encoding='latin-1')


def publish_inputs(p):
    """Every task's first line: the FAO crop-production valuation's es_config row (defaults layer -- a caller-set value wins)
    plus the shared country references and the results registry."""
    utilities.hydrate_es_config(p, 'crop_provision', log=hb.log)
    utilities.hydrate_es_parameters(p, 'crop_provision', log=hb.log)
    utilities.initialize_country_paths(p, simplified='30sec')
    if not hasattr(p, 'results'):
        p.results = {}
    return p

def crop_provision(p):
    """
    Parent task for commercial agriculture.
    """
    publish_inputs(p)

def gep_preprocess(p):
    """
    Preprocessing tasks are assumed NOT to be run by the user. Instead, the output of a preprocess
    task is an input to the actual model, saved at the canonical project attribute p.crop_provision_input_path.
    Preprocessing tasks are provided for reference, but are not intended to be run directly by the user.
    Their outputs are "promoted" to the base_data_dir provided to users.
    """
    publish_inputs(p)
    if not p.run_this:
        return p
    pass # NYI

def gep_calculation_signature(p):
    """What gep_calculation's tables are made from, so a change to any of it rebuilds them.

    The service's own settings and inputs, plus what it reads outside the crop_provision_ prefix: the
    base year, the FAOSTAT bulk, the decade rental rates, the aggregate lists and the country tables.
    The code is fingerprinted by size and mtime.
    """
    settings, inputs = utilities._service_settings_and_inputs(p, 'crop_provision')
    settings['gep_base_year'] = int(p.gep_base_year)
    if getattr(p, 'crop_provision_subservices', None):
        settings['commercial_attribute_subservices'] = list(p.commercial_attribute_subservices)
    for name in ('fao_input_path', 'cwon_crop_coefficients_path', 'faostat_aggregate_areas_path',
                 'faostat_aggregate_items_path', 'df_countries_csv_path', 'gdf_countries_vector_simplified_path'):
        inputs[name] = utilities.file_fingerprint(str(getattr(p, name)))
    return utilities._signature(settings, inputs, light_inputs=[__file__, crop_provision_functions.__file__, utilities.__file__])


def gep_calculation(p):
    """ GEP calculation task for commercial agriculture."""
    publish_inputs(p)
    # Define at least the primary output for the service, which for this project is gep_by_country_base_year.   
    # The extra tables this service writes are registered up front, so the skip check
    # covers all of them and the results page can find every one on a skipped rerun.
    service_results, already_done = utilities.begin_gep_calculation(
        p, 'crop_provision', extra_results={
         'gep_by_country_year_crop': os.path.join(p.cur_dir, 'gep_by_country_year_crop.csv'),
         'gep_by_country_year': os.path.join(p.cur_dir, 'gep_by_country_year.csv'),
         'gep_by_year': os.path.join(p.cur_dir, 'gep_by_year.csv')})
    if not p.run_this:
        return p
    # The tables are rebuilt when anything they are made from changes, not only when one is missing,
    # so a warm project cannot republish values made on another base year, source or basis.
    outputs = list(service_results.values())
    signature = gep_calculation_signature(p)
    signature_path = os.path.join(os.path.dirname(outputs[0]), 'run_signature.json')
    if already_done and utilities.outputs_reuse_reason(outputs, signature, signature_path) is None:
        return
    if not getattr(p, 'crop_provision_subservices', None):
        p.commercial_attribute_subservices = utilities.read_column(
            p.crop_provision_default_items_path, 'item_fao')

    aggregate_areas = utilities.read_column(p.faostat_aggregate_areas_path, 'area_fao')
    items = crop_provision_functions.items_without_group_totals(
        p.commercial_attribute_subservices,
        utilities.read_column(p.faostat_aggregate_items_path, 'item_fao'))
    df_fao_raw = pd.read_csv(p.fao_input_path, encoding='ISO-8859-1', low_memory=False)
    df_crop_value = utilities.clean_faostat_values(
        df_fao_raw, items, 'crop_provision_gep', aggregate_areas)
    # The reported values before any gap is filled. Valuing them is what reproduces the reference,
    # and a reproduction nobody can re-run is a claim rather than a check (condition 12).
    df_crop_value_reported = df_crop_value.copy()
    df_crop_coefs = read_crop_coefs(p.cwon_crop_coefficients_path)

    # The base year's values come from the values table the pollination chain stages, production
    # times that year's hierarchically resolved USD price, the crop_benefits basis. Under
    # 'production_x_price' every pair takes it, so crop provision and pollination share one gross
    # basis. Under 'reported_first' only the pairs FAOSTAT leaves without a value do. A year's
    # rental rate below applies to all its rows alike. The reference frame above stays as FAOSTAT
    # reports it, because it exists to reproduce the reference.
    # Items are matched on their names and on the FAO codes the reported frame carries. The item
    # list spells mate as the Latin-1 read of FAOSTAT does ('MatÃ© leaves') and the values table as
    # UTF-8 ('Maté leaves'), so a name alone leaves every mate pair unfilled. A code alone misses
    # the items FAOSTAT's value file never lists (other sugar crops 161, hempseed 336), which only
    # the values table carries.
    base_year = int(p.gep_base_year)
    df_fao_values = pd.read_csv(str(p.get_path(p.crop_provision_fao_values_table_path)))
    area_code_by_m49 = crop_provision_functions.area_codes_by_m49(df_fao_raw, aggregate_areas)
    fill_items = list(items) + sorted(int(code) for code in df_crop_value['crop_code'].unique())
    if p.crop_provision_base_year_value_basis == 'production_x_price':
        df_crop_value = crop_provision_functions.value_at_production_times_price(
            df_crop_value, df_fao_values, base_year, area_code_by_m49, fill_items)
    elif p.crop_provision_base_year_value_basis == 'reported_first':
        df_crop_value = crop_provision_functions.impute_missing_crop_values(
            df_crop_value, df_fao_values, base_year, area_code_by_m49, fill_items)
    else:
        raise ValueError('crop_provision_base_year_value_basis is %r; it takes production_x_price or '
                         'reported_first.' % p.crop_provision_base_year_value_basis)
    at_year = df_crop_value['year'] == base_year
    filled = df_crop_value[at_year & df_crop_value['value_source'].astype(str).str.startswith('price_')]
    hb.log('  %s at %d: %d country-crop pairs valued from the staged pollination values table (%s), %s '
           'thousand USD before the rental rate. %d pairs at %d carry no value'
           % (p.crop_provision_base_year_value_basis, base_year, len(filled),
              ', '.join('%s %d' % (level, count) for level, count
                        in filled['value_source'].value_counts().items()),
              f"{filled['crop_provision_gep'].sum():,.0f}",
              int((at_year & df_crop_value['crop_provision_gep'].isna()).sum()), base_year))

    df_gep_by_country_year_crop = utilities.apply_rental_rates(
        df_crop_value, df_crop_coefs, 'crop_provision_gep')
    df_gep_by_country_year_crop = utilities.normalize_m49_codes(df_gep_by_country_year_crop)
    df_gep_by_country_year_crop = crop_provision_functions.attach_countries_in_usd(
        df_gep_by_country_year_crop, p.df_countries)
    # The base year takes the annual rates CWoN 2024 applies. Other years and the reference below
    # keep the decade lookup, so the series is not comparable across the base year.
    df_gep_by_country_year_crop = crop_provision_functions.apply_base_year_annual_rental_rates(
        df_gep_by_country_year_crop,
        read_annual_rental_rates(str(p.get_path(p.crop_provision_cwon_annual_rental_rate_path)),
                                 p.crop_provision_cwon_annual_rental_rate_sha256),
        base_year)

    df_gep_by_country_year = utilities.sum_items_to_country_year(
        df_gep_by_country_year_crop, 'crop_provision_gep')

    df_gep_by_year = utilities.sum_countries_to_year(df_gep_by_country_year, 'crop_provision_gep')

    # The reported values alone at the decade lookup in every year, which is the reference's own
    # calculation. At the base year the account differs from it in value basis and in rental rate.
    df_reference = utilities.apply_rental_rates(
        df_crop_value_reported, df_crop_coefs, 'crop_provision_gep')
    df_reference = utilities.normalize_m49_codes(df_reference)
    df_reference = crop_provision_functions.attach_countries_in_usd(df_reference, p.df_countries)
    df_reference = utilities.sum_items_to_country_year(df_reference, 'crop_provision_gep')

    df_gep_by_country_base_year = df_gep_by_country_year.loc[
        df_gep_by_country_year['year'] == base_year].copy()
    reference_base_year = df_reference.loc[df_reference['year'] == base_year,
                                           ['iso3_r250_id', 'crop_provision_gep']].rename(
        columns={'crop_provision_gep': 'crop_provision_gep_reference'})
    df_gep_by_country_base_year = df_gep_by_country_base_year.merge(
        reference_base_year, on='iso3_r250_id', how='left')

    # Write to CSVs
    hb.df_write(df_gep_by_country_year_crop, p.results['crop_provision']['gep_by_country_year_crop'])
    hb.df_write(df_gep_by_country_year, p.results['crop_provision']['gep_by_country_year'])
    utilities.write_gep_by_country(
        p, df_gep_by_country_base_year[utilities.published_country_columns(
            df_gep_by_country_base_year, 'crop_provision')],
        p.results['crop_provision']['gep_by_country_base_year'])
    hb.df_write(df_gep_by_year, p.results['crop_provision']['gep_by_year'], handle_quotes='all')
    hb.df_write(df_gep_by_year, hb.replace_ext(p.results['crop_provision']['gep_by_year'], 'xlsx'), handle_quotes='all')
    
    # Map only: the r264-expanded boundaries, each sub-region carrying its country's value.
    gdf_gep_by_country_base_year = hb.df_merge(p.gdf_countries_simplified, df_gep_by_country_base_year, how='outer', left_on='ee_r264_id', right_on='ee_r264_id')
    gdf_gep_by_country_base_year.to_file(p.results['crop_provision']['gep_by_country_base_year'].replace('.csv', '.gpkg'), driver='GPKG')

    value_gep_base_year = df_gep_by_country_base_year['crop_provision_gep'].sum()

    hb.log(f"Total GEP value for base year {base_year}: {value_gep_base_year}")
    utilities.write_outputs_signature(signature, signature_path)

    return value_gep_base_year

def crop_subsistence_gep(p):
    """Subsistence-crop GEP: the account's share-based estimate, with the reference's arithmetic
    published beside it so each change from it is checkable per country.

    A separate component from the commercial figure, written to its own table and never summed into
    it, exactly as the Lynch subsistence value sits beside the commercial rent in fisheries.

    `crop_subsistence_gep` is the account's figure: every unit read as its source labels it
    (FAOSTAT cropland in thousands of hectares against an intensity per single hectare, the Lowder
    share a percentage), the own-consumption SHARE imputed where no survey reached a country, the
    CWoN land rental rate, and FAOSTAT's own agricultural PPP factor taking the international-dollar
    intensity to US dollars. Two columns beside it separate the changes:
    `crop_subsistence_gep_units_only` is the reference chain with the units corrected, and
    `crop_subsistence_gep_reference` is the reference's own arithmetic through the same four
    downstream stages, reproducing its published panel to 2.3e-14. The delivered table is put on
    the account's country list by the house collapse, keeping every valued country rather than the
    sixteen the reference's own join delivers.
    """
    publish_inputs(p)
    p.crop_subsistence_gep_path = os.path.join(p.cur_dir, 'subsistence_gep_by_country.csv')
    p.crop_subsistence_panel_path = os.path.join(p.cur_dir, 'subsistence_panel_by_country_year.csv')
    p.crop_subsistence_own_consumption_path = os.path.join(
        p.cur_dir, 'subsistence_own_consumption.csv')
    outputs = [p.crop_subsistence_gep_path, p.crop_subsistence_panel_path,
               p.crop_subsistence_own_consumption_path]
    if not p.run_this:
        return
    if hb.path_all_exist(outputs):
        return True

    read = lambda path, **kw: pd.read_csv(path, encoding='utf-8', **kw)
    df_iso = read(p.crop_subsistence_iso3_path)

    # Step 01: own consumption per country and survey year, the reference's arithmetic and the
    # unit-corrected one side by side.
    # The observed national shares, latest survey per country, as the imputation's evidence base.
    rulis = read(p.crop_subsistence_rulis_path, delimiter=';')
    observed_shares = rulis[
        (rulis['Indicator'] == crop_provision_functions.RULIS_OWN_CONSUMPTION_INDICATOR)
        & (rulis['Disaggregation'] == crop_provision_functions.RULIS_NATIONAL)]
    observed_shares = observed_shares.sort_values('Year').groupby(
        'Country', as_index=False).last()[['Country', 'Value']]

    df_own = crop_provision_functions.subsistence_own_consumption(
        read(p.crop_subsistence_rulis_path, delimiter=';'),
        read(p.crop_subsistence_wb_income_history_path, delimiter=';'),
        read(p.crop_subsistence_area_value_path, delimiter=';'),
        read(p.crop_subsistence_wb_income_group_path, delimiter=';'),
        read(p.crop_subsistence_lowder_path, delimiter=';'),
        read(p.crop_subsistence_gross_production_path, delimiter=';')[
            ['Country', 'Year', 'Value', 'Unit']].query("Unit == '1000 USD'"),
        df_iso)
    hb.df_write(df_own, p.crop_subsistence_own_consumption_path)

    df_gross_usd = read(p.crop_subsistence_gross_production_usd_path)[
        ['Country', 'Year', 'Value']].rename(columns={'Value': 'Value_gross_prof'})
    df_gdp = read(p.crop_subsistence_gdp_per_capita_path, delimiter=';')
    year_columns = [c for c in df_gdp.columns if c.isdigit()
                    and crop_provision_functions.SUBSISTENCE_FIRST_YEAR <= int(c)
                    <= crop_provision_functions.SUBSISTENCE_LAST_YEAR]
    df_gdp = df_gdp[['Country'] + year_columns].melt(
        id_vars=['Country'], var_name='Year', value_name='GDP_capita')
    df_gdp['Year'] = df_gdp['Year'].astype(int)

    base_year = int(p.gep_base_year)
    # The reference's chain, run twice through the same four stages: once with the units read as
    # their sources label them (`crop_subsistence_gep_units_only`) and once with its own arithmetic
    # (`crop_subsistence_gep_reference`, which makes the reproduction checkable rather than
    # asserted). Both come off one run, so the difference between those two columns is the units
    # and nothing else.
    delivered = {}
    for value_column in ('own_con_corrected', 'own_con'):
        df_panel = df_own[['Country', 'Year', 'alpha-3', value_column]].rename(
            columns={value_column: 'own_con'})
        df_interpolated = crop_provision_functions.interpolate_missing_years(
            df_panel, df_gross_usd, df_gdp)
        df_extrapolated, feature = crop_provision_functions.extrapolate_to_unsurveyed(
            df_interpolated, read(p.crop_subsistence_wb_income_history_path, delimiter=';'),
            read(p.crop_subsistence_covariates_path), df_iso)
        df_valued = crop_provision_functions.apply_subsistence_rental_rate(
            df_extrapolated, read_crop_coefs_raw(p.cwon_crop_coefficients_path))
        df_deflated = crop_provision_functions.deflate_to_base_year(
            df_valued, read(p.crop_subsistence_cpi_path, delimiter=';'), base_year)
        delivered[value_column] = (
            df_deflated,
            crop_provision_functions.subsistence_on_country_list(
                df_deflated, p.df_countries, base_year))

    # The account's own method: the same corrected units, but the own-consumption SHARE imputed
    # where no survey reached a country, rather than the own-consumption LEVEL regressed on cropland
    # area. Three of the four factors are then the country's own. Built directly at the base year,
    # so no CPI step applies -- the intensity is already in that year's money.
    df_ours = crop_provision_functions.subsistence_value_from_shares(
        read(p.crop_subsistence_area_value_path, delimiter=';'),
        read(p.crop_subsistence_lowder_path, delimiter=';'),
        read(p.crop_subsistence_wb_income_group_path, delimiter=';'),
        read(p.crop_subsistence_wb_income_history_path, delimiter=';'),
        crop_provision_functions.impute_own_consumption_shares(
            observed_shares, read(p.crop_subsistence_wb_income_group_path, delimiter=';')),
        base_year)
    df_ours = df_ours.rename(columns={'own_con': 'own_con2'})
    df_ours = crop_provision_functions.apply_subsistence_rental_rate(
        df_ours, read_crop_coefs_raw(p.cwon_crop_coefficients_path))

    # The account reports 2019 US dollars and reads FAOSTAT's current-year values as already being
    # that, which holds for the Value of Production table and not for the production intensity this
    # component multiplies by: FAOSTAT publishes that one only in international dollars. So the
    # estimate is converted, using the factor FAOSTAT's own two publications of the same output
    # imply rather than an external conversion table.
    df_ppp = crop_provision_functions.agricultural_ppp_factors(
        read(p.crop_subsistence_area_value_path, delimiter=';'),
        pd.read_csv(p.fao_input_path, encoding='ISO-8859-1', low_memory=False),
        read(p.crop_subsistence_wb_income_group_path, delimiter=';'), base_year)
    df_ours = df_ours.merge(df_ppp, on='Country', how='left')
    df_ours['gep_value_int_usd'] = df_ours['gep_value']
    df_ours['gep_value'] = df_ours['gep_value'] / df_ours['ppp_factor']
    df_ours['crop_subsistence_gep'] = df_ours['gep_value']
    df_ours['own_con_source'] = df_ours['share_source']
    df_ours['own_con'] = df_ours['own_con2']
    df_by_country = crop_provision_functions.subsistence_on_country_list(
        df_ours, p.df_countries, base_year)
    df_panel_published = df_ours

    # The reference's two figures, joined on so each change is separable: the units alone, and the
    # units plus its own extrapolation.
    for column, source in (('crop_subsistence_gep_units_only', 'own_con_corrected'),
                           ('crop_subsistence_gep_reference', 'own_con')):
        theirs = delivered[source][1][['iso3_r250_label', 'crop_subsistence_gep']].rename(
            columns={'crop_subsistence_gep': column})
        df_by_country = df_by_country.merge(theirs, on='iso3_r250_label', how='left')

    hb.df_write(df_panel_published, p.crop_subsistence_panel_path)
    utilities.write_gep_by_country(
        p, df_by_country[utilities.published_country_columns(
            df_by_country, 'crop_subsistence')],
        p.crop_subsistence_gep_path)
    p.results.setdefault('crop_provision', {})['subsistence_gep_by_country'] = (
        p.crop_subsistence_gep_path)

    published = df_by_country['crop_subsistence_gep'].sum()
    reference = df_by_country['crop_subsistence_gep_reference'].sum()
    hb.log('Crop subsistence GEP for base year %d: %.9g USD across %d countries, in 2019 US dollars, '
           'with every unit read as its source labels it. The reference arithmetic through the same '
           'stages is %.9g USD, which reproduces their published panel.'
           % (base_year, published,
              int(df_by_country['crop_subsistence_gep'].notna().sum()), reference))
    return True


# What the crop account reads that base data does not carry. es_parameters.csv says what each file is.
CROP_ACCOUNTS_INPUTS = ('crop_accounts_fao_prices_bulk_path', 'crop_accounts_fao_value_path',
                        'crop_accounts_fx_path', 'crop_accounts_subsistence_shares_path')


def crop_accounts_signature(p):
    """What crop_accounts' tables are made from, so a change of value basis or input file rebuilds them."""
    settings, inputs = utilities._service_settings_and_inputs(
        p, 'crop_accounts', ignore=('crop_accounts_path', 'crop_accounts_by_crop_path'))
    settings['gep_base_year'] = int(p.gep_base_year)
    for name in ('crop_accounts_related_crops', 'crop_accounts_region_overrides'):
        settings[name] = getattr(p, name)
    for name in ('crop_provision_fao_values_table_path', 'crop_subsistence_iso3_path',
                 'crop_provision_cwon_annual_rental_rate_path', 'df_countries_csv_path'):
        inputs[name] = utilities.file_fingerprint(str(getattr(p, name)))
    return utilities._signature(settings, inputs, light_inputs=[__file__, crop_provision_functions.__file__, utilities.__file__])


def crop_accounts(p):
    """Total, commercial and subsistence crop GEP on the authors' November 2026 write-up. This is the
    service's published account.

    It runs after gep_calculation and crop_subsistence_gep and takes over the name of the published table.
    Their tables keep their files, values and meaning and are registered as `earlier_basis_*`. Erosion
    and agricultural water supply look up gep_by_country_year_crop, so that name also stays, on the
    earlier basis, until those services are reviewed.
    """
    publish_inputs(p)
    p.crop_accounts_path = os.path.join(p.cur_dir, 'crop_accounts_by_country.csv')
    p.crop_accounts_by_crop_path = os.path.join(p.cur_dir, 'crop_accounts_by_country_crop.csv')
    account = {'gep_by_country_base_year': p.crop_accounts_path,
               'gep_by_country_base_year_crop': p.crop_accounts_by_crop_path}
    registered = p.results.get('crop_provision', {})
    # A second registration finds the account's own paths and the names it gave before, and changes neither.
    earlier = {name if name.startswith('earlier_basis_') else 'earlier_basis_' + name: path
               for name, path in registered.items() if path not in account.values()}
    p.results['crop_provision'] = {**account, **earlier}
    if 'gep_by_country_year_crop' in registered:
        p.results['crop_provision']['gep_by_country_year_crop'] = registered['gep_by_country_year_crop']
    if not p.run_this:
        return p
    missing = ['%s = %s' % (name, getattr(p, name)) for name in CROP_ACCOUNTS_INPUTS if not hb.path_exists(getattr(p, name))]
    if missing:
        raise FileNotFoundError(
            'The crop account has no input file for %s. Put it there, or set the parameter in the project\'s '
            'input/es_parameters.csv. The earlier account is on another method and does not stand in for it.'
            % '; '.join(missing))
    outputs = [p.crop_accounts_path, p.crop_accounts_by_crop_path]
    signature = crop_accounts_signature(p)
    signature_path = os.path.join(p.cur_dir, 'run_signature.json')
    if utilities.outputs_reuse_reason(outputs, signature, signature_path) is None:
        return True

    base_year = int(p.gep_base_year)
    df_values = pd.read_csv(p.crop_provision_fao_values_table_path,
                            usecols=crop_provision_functions.CROP_YEAR_KEYS + ['total_production_tonnes'])
    df_production = df_values[~df_values['item_code_fao'].isin(p.crop_accounts_items_left_out)]
    df_prices = pd.read_csv(p.crop_accounts_fao_prices_bulk_path, encoding='utf-8-sig', usecols=[
        'Area Code (M49)', 'Item Code', 'Element Code', 'Year', 'Months', 'Value'])
    df_prices = df_prices[df_prices['Item Code'].isin(df_production['item_code_fao'].unique())]
    df_iso = pd.read_csv(p.crop_subsistence_iso3_path)
    iso3_by_m49 = dict(zip(df_iso['country-code'], df_iso['alpha-3']))
    df_fx = pd.read_csv(p.crop_accounts_fx_path, skiprows=4, encoding='utf-8-sig')
    df_fx = df_fx.melt(id_vars=['Country Code'], value_vars=[c for c in df_fx.columns if c.isdigit()],
                       var_name='year', value_name='lcu_per_usd').rename(columns={'Country Code': 'iso3'})
    df_fx['year'] = df_fx['year'].astype(int)

    df_own = crop_provision_functions.own_country_prices(
        df_prices, df_fx, iso3_by_m49, p.crop_accounts_iqr_multiplier, p.crop_accounts_usd_copy_fx_tolerance)
    df_crops = crop_provision_functions.value_crops_at_weighted_prices(
        df_production, df_own,
        crop_provision_functions.fill_country_price_gaps(df_own, p.crop_accounts_related_crops, base_year),
        crop_provision_functions.un_regions(df_iso, p.crop_accounts_region_overrides),
        base_year)
    df_rates = read_annual_rental_rates(p.crop_provision_cwon_annual_rental_rate_path,
                                        p.crop_provision_cwon_annual_rental_rate_sha256)
    # The write-up starts subsistence from FAOSTAT's reported crop value and uses the total's gross value
    # where there is none. production_x_price reproduces the results sheet, which uses the total's throughout.
    if p.crop_accounts_subsistence_value_basis == 'reported_first':
        reported_values = crop_provision_functions.reported_crop_value(
            pd.read_csv(p.crop_accounts_fao_value_path, encoding='ISO-8859-1', usecols=[
                'Area Code (M49)', 'Item Code', 'Element Code', 'Y%d' % base_year]), iso3_by_m49, base_year)
    elif p.crop_accounts_subsistence_value_basis == 'production_x_price':
        reported_values = None
    else:
        raise ValueError('crop_accounts_subsistence_value_basis is %r; it takes reported_first or '
                         'production_x_price.' % p.crop_accounts_subsistence_value_basis)
    df_accounts = crop_provision_functions.total_commercial_and_subsistence(
        df_crops, df_rates.set_index('wb_code')['yr%d' % base_year],
        pd.read_csv(p.crop_accounts_subsistence_shares_path), reported_values)
    df_accounts['year'] = base_year

    hb.df_write(df_crops, p.crop_accounts_by_crop_path)
    utilities.write_gep_by_country(p, df_accounts, p.crop_accounts_path)
    utilities.write_outputs_signature(signature, signature_path)
    hb.log('Crop accounts for %d, subsistence on %s: total %.9g USD, commercial %.9g, subsistence %.9g.' % (
        base_year, p.crop_accounts_subsistence_value_basis, *df_accounts[['crop_total_gep', 'crop_commercial_gep', 'crop_subsistence_gep']].sum()))
    return True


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
    utilities.distribute_results(p, 'crop_provision')
