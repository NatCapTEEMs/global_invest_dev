"""Local climate regulation (urban cooling) science. This module opens nothing.

Two account bases live here, chosen by the es_parameters row local_climate_regulation_account_basis.

imported_final (the shipped default): the author's delivered country table of 13 July 2026 is
carried as the account value. That table is the December 2025 country table rescaled by the ratio
of two consumption-per-CDD tables (the author's scaling_down_results in v11). The older of those
two tables is not held, so the rescaling cannot be repeated here, and the table is imported, not
recomputed.

written_method: the method as the written description states it.
  1. For each urban area and month, the hottest 1 km temperature pixel stands in for the
     temperature without nature: deg_cooling[m, i] = T[m, max] - T[m, i].
  2. Monthly cooling degree days follow Roxon et al. (2020) in degrees Fahrenheit, converted to
     the Celsius scale: zero below 60 F (15.6 C), the power-law branch up to 70 F (21.1 C), the
     linear branch above, blended across 70 F +/- 1 F with a cubic smoothstep.
  3. kWh saved per person = m_c * sum over months of (CDD without nature - CDD with nature), with
     ONE cross-country cooling gradient m_c in kWh per person per CDD.
  4. Dollars = kWh per person * people * the national 2019 electricity price in USD per kWh,
     summed over pixels, urban areas and then countries. Lambda = 1 (no further nature share).

The people grid is the reference: temperature is sampled onto the population pixels (nearest
pixel centre) so that the population counts are never resampled. A pixel without a temperature
value contributes nothing and its people are reported as uncovered, never valued at the hottest
pixel's cooling.
"""
import numpy as np
import pandas as pd

# Roxon et al. (2020) monthly CDD equation, in its own Fahrenheit form, as the author's code and
# the written method's Celsius restatement both carry it.
ROXON_FLOOR_F = 60.0          # no cooling demand below 60 F (15.56 C, written as 15.6 C)
ROXON_BREAK_F = 70.0          # power-law branch below, linear branch above (21.11 C, written 21.1 C)
ROXON_BLEND_WINDOW_F = 1.0    # half-width of the smoothstep blend around the break
ROXON_POWER_COEFFICIENT = 1.07e-18
ROXON_POWER_EXPONENT = 10.96
ROXON_LINEAR_SLOPE = 29.58
ROXON_LINEAR_INTERCEPT_F = -1905.0
F_TO_C_SCALE = 5.0 / 9.0

# Plausible range of a monthly mean air temperature in Celsius. A raster outside it is in another
# unit (Kelvin, tenths of a degree) or carries an unmasked nodata value.
TEMPERATURE_C_RANGE = (-90.0, 60.0)
# No price ceiling: a real 2019 price reaches 1.238 USD per kWh (Venezuela, 123.8 cents in the
# World Bank workbook), so a ceiling cannot tell cents from dollars. The unit comes from the
# configuration and is checked against the unit the source itself declares (the task reader).

ACCOUNT_BASES = ('imported_final', 'written_method')

# Country status in the written-method table: a zero and a missing value are different findings.
STATUS_COMPUTED = 'computed'
STATUS_COMPUTED_ZERO = 'computed_zero'              # urban areas valued, nature cooling is zero
STATUS_NO_URBAN_AREA = 'no_urban_area'              # no urban polygon in the country
STATUS_NO_VALUED_PIXEL = 'no_valued_pixel'          # urban polygons, but no population pixel with a temperature
STATUS_MISSING_PRICE = 'missing_price'              # urban cooling measured, no price to value it
STATUS_WITHHELD_SOURCE_QUALITY = 'withheld_source_quality'  # approved coverage limit (e.g. PYF, MDG cold source cells)
STATUS_PARTIAL_COVERAGE = 'partial_coverage'        # some urban areas lack a complete 12-month value; sum of complete areas only


def smoothstep01(t):
    """Cubic smoothstep 3t^2 - 2t^3 on t clipped to [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def roxon_monthly_cdd_c(temperature_c):
    """Monthly cooling degree days from a monthly mean temperature, Roxon et al. (2020).

    Equal to the author's v11 temp_degC_to_cdd_smooth for every finite input. A non-finite input
    returns NaN, where the author's code returns 0; a missing temperature is not a cold one.

    Args:
        temperature_c (array-like): monthly mean air temperature in degrees Celsius.

    Returns:
        np.ndarray: CDD on the Celsius scale (the Fahrenheit CDD times 5/9), >= 0, NaN where the
        input is not finite.
    """
    temperature_c = np.asarray(temperature_c, dtype=float)
    finite = np.isfinite(temperature_c)
    fahrenheit = np.where(finite, temperature_c * 9.0 / 5.0 + 32.0, ROXON_FLOOR_F)
    # Below the floor the result is zero, so the power branch is evaluated on the floor there,
    # which keeps the power of a negative Fahrenheit value out of the calculation.
    safe = np.maximum(fahrenheit, ROXON_FLOOR_F)
    below = ROXON_POWER_COEFFICIENT * safe ** ROXON_POWER_EXPONENT
    above = ROXON_LINEAR_SLOPE * safe + ROXON_LINEAR_INTERCEPT_F
    weight = smoothstep01((safe - (ROXON_BREAK_F - ROXON_BLEND_WINDOW_F)) / (2 * ROXON_BLEND_WINDOW_F))
    cdd_f = (1 - weight) * below + weight * above
    cdd_f = np.where(fahrenheit >= ROXON_FLOOR_F, np.maximum(cdd_f, 0.0), 0.0)
    return np.where(finite, cdd_f * F_TO_C_SCALE, np.nan)


def validate_temperature_c(temperature_c, label):
    """Raise unless every finite value is a plausible Celsius monthly mean.

    Args:
        temperature_c (np.ndarray): values after nodata masking.
        label (str): what is being checked, for the message.
    """
    values = np.asarray(temperature_c, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    low, high = TEMPERATURE_C_RANGE
    if values.min() < low or values.max() > high:
        raise ValueError('%s holds temperatures from %.2f to %.2f, outside the Celsius range %s. '
                         'Check its unit and nodata value before valuing cooling.'
                         % (label, values.min(), values.max(), TEMPERATURE_C_RANGE))


def low_cells_cdd_invariance(total_sum_c, total_count, low_sum_c, low_count, accepted_range=TEMPERATURE_C_RANGE):
    """Whether a country-month's CDD is the same wherever its cells below the accepted range really lie.

    The country mean keeps every finite cell, as in the authors' zonal statistics. The cells below
    the accepted lower bound are then bounded, not changed: if each of them were replaced by any
    value in the accepted range, the country mean would lie between the two means returned here.
    Roxon CDD never decreases with temperature, so CDD is invariant exactly when it is the same at
    the actual mean and at both ends of that interval.

    Args:
        total_sum_c (float): sum of every finite cell the country uses this month (deg C).
        total_count (int): number of those cells.
        low_sum_c (float): sum of the cells among them below the accepted lower bound.
        low_count (int): number of those cells.
        accepted_range (tuple): the accepted Celsius range (low, high).

    Returns:
        dict: actual, lowest and highest possible country mean, their CDD, and 'invariant'.
    """
    low, high = accepted_range
    rest = total_sum_c - low_sum_c
    means = np.array([total_sum_c, rest + low_count * low, rest + low_count * high]) / total_count
    cdd = roxon_monthly_cdd_c(means)
    return {'cells': int(low_count), 'pixels': int(total_count), 'mean_c': float(means[0]),
            'mean_if_replaced_low_c': float(means[1]), 'mean_if_replaced_high_c': float(means[2]),
            'cdd': float(cdd[0]), 'cdd_if_replaced_low': float(cdd[1]), 'cdd_if_replaced_high': float(cdd[2]),
            'invariant': bool(cdd[0] == cdd[1] == cdd[2])}


def nearest_source_indices(target_geotransform, rows, cols, source_geotransform):
    """Row and column of the source pixel whose cell holds each target pixel centre.

    Nearest-pixel sampling at the target centres, the rule of rioxarray reproject_match's default
    resampling the author's code uses. Both grids must be north-up and in the same coordinate
    system.

    Args:
        target_geotransform (sequence): GDAL geotransform of the target (population) grid.
        rows, cols (np.ndarray): target pixel indices, any matching shape.
        source_geotransform (sequence): GDAL geotransform of the source (temperature) grid.

    Returns:
        tuple: (source_rows, source_cols) as integer arrays of the input shape.
    """
    for gt in (target_geotransform, source_geotransform):
        if gt[2] != 0 or gt[4] != 0:
            raise ValueError('rotated grids are not supported: %s' % (tuple(gt),))
    x = target_geotransform[0] + (np.asarray(cols) + 0.5) * target_geotransform[1]
    y = target_geotransform[3] + (np.asarray(rows) + 0.5) * target_geotransform[5]
    source_cols = np.floor((x - source_geotransform[0]) / source_geotransform[1]).astype(np.int64)
    source_rows = np.floor((y - source_geotransform[3]) / source_geotransform[5]).astype(np.int64)
    return source_rows, source_cols


def urban_area_month_cooling(temperature_c, population, inside):
    """Equation (1) and the person-weighted CDD reduction for one urban area and month.

    Args:
        temperature_c (np.ndarray): temperature sampled on the population grid, NaN where none.
        population (np.ndarray): people per population pixel, NaN or negative where none.
        inside (np.ndarray): True for population pixels whose centre lies in the urban polygon.

    Returns:
        dict: t_max_c (hottest pixel), cdd_person_reduction (sum over pixels of people x
        (CDD(T_max) - CDD(T_i)), in CDD x persons), population (people inside),
        population_with_temperature, pixels (pixels inside) and valid_population_pixels. When the
        area has pixels but none holds a population value, population and cdd_person_reduction
        are NaN: unavailable population, not a genuine zero.
    """
    temperature_c = np.asarray(temperature_c, dtype=float)
    population = np.asarray(population, dtype=float)
    inside = np.asarray(inside, dtype=bool)
    people = inside & np.isfinite(population) & (population >= 0)
    has_temperature = inside & np.isfinite(temperature_c)
    out = {'pixels': int(inside.sum()), 'valid_population_pixels': int(people.sum()),
           'population': float(population[people].sum()),
           'population_with_temperature': float(population[people & has_temperature].sum()),
           't_max_c': np.nan, 'cdd_person_reduction': np.nan}
    if inside.any() and not people.any():   # population unavailable, never a computed zero
        out['population'] = np.nan
        out['population_with_temperature'] = np.nan
        return out
    if not has_temperature.any():
        return out
    t_max = float(temperature_c[has_temperature].max())
    valued = people & has_temperature
    reduction = roxon_monthly_cdd_c(t_max) - roxon_monthly_cdd_c(temperature_c[valued])
    if np.any(reduction < -1e-9):
        raise ValueError('a pixel has more cooling degree days than the hottest pixel, so the '
                         'temperature ordering is wrong.')
    out['t_max_c'] = t_max
    out['cdd_person_reduction'] = float(np.sum(reduction * population[valued]))
    return out


def annual_cdd_by_country(country_month_temperature):
    """Annual CDD per country from its 12 monthly mean temperatures, the predictor of the
    author's v03 calculate_mc (country mean temperature per month, Roxon CDD, summed).

    A country carries at most one row per month, every month is 1 to 12, and the annual value is
    kept only when all 12 months hold a finite temperature. A duplicate or an out-of-range month
    is refused, because a sum over it would be wrong without looking wrong.

    Args:
        country_month_temperature (pd.DataFrame): iso3_r250_label, month, temperature_c.

    Returns:
        pd.DataFrame: iso3_r250_label, months (count of finite months), annual_cdd (NaN unless
        all 12 months are present).
    """
    df = country_month_temperature.copy()
    months = pd.to_numeric(df['month'], errors='coerce')
    if months.isna().any() or not months.isin(range(1, 13)).all():
        raise ValueError('country temperatures carry months outside 1 to 12: %s'
                         % sorted(set(df.loc[~months.isin(range(1, 13)), 'month'].astype(str))))
    duplicated = df.duplicated(['iso3_r250_label', 'month'], keep=False)
    if duplicated.any():
        raise ValueError('%d country temperature rows repeat a country and month (first %s); the '
                         'annual sum would count a month twice.'
                         % (int(duplicated.sum()), tuple(df.loc[duplicated, ['iso3_r250_label', 'month']].iloc[0])))
    df['cdd'] = roxon_monthly_cdd_c(df['temperature_c'])
    grouped = df.groupby('iso3_r250_label').agg(months=('cdd', 'count'), annual_cdd=('cdd', 'sum'))
    grouped.loc[grouped['months'] != 12, 'annual_cdd'] = np.nan
    return grouped.reset_index()


def fit_cooling_gradient(table, energy_column, cdd_column, intercept):
    """Ordinary least squares of cooling energy per person on annual CDD; the slope is m_c.

    Rows with a missing value in either column are dropped and counted; zeros are kept as data.
    The caller names the energy column and the intercept choice, because the written method does
    not fix either.

    Args:
        table (pd.DataFrame): one row per country.
        energy_column (str): cooling electricity per person per year, kWh.
        cdd_column (str): annual CDD on the same scale as roxon_monthly_cdd_c.
        intercept (bool): fit a constant beside the slope (the author's v03 does).

    Returns:
        dict: m_c, intercept_kwh (0 when not fitted), n, dropped, zeros, r_squared.
    """
    if not isinstance(intercept, bool):
        raise ValueError('the intercept choice must be true or false, not %r' % (intercept,))
    y = pd.to_numeric(table[energy_column], errors='coerce')
    x = pd.to_numeric(table[cdd_column], errors='coerce')
    infinite = np.isinf(y) | np.isinf(x)
    if infinite.any():
        raise ValueError('%d countries carry an infinite energy or CDD value; no gradient is fitted.'
                         % int(infinite.sum()))
    keep = y.notna() & x.notna()
    y, x = y[keep].to_numpy(float), x[keep].to_numpy(float)
    if len(y) < 3:
        raise ValueError('only %d countries carry both values; no gradient can be fitted' % len(y))
    design = np.column_stack([np.ones_like(x), x]) if intercept else x[:, None]
    rank = int(np.linalg.matrix_rank(design))
    if rank < design.shape[1]:
        raise ValueError('the regression design has rank %d of %d (the countries\' CDD do not vary '
                         'enough); no gradient is fitted.' % (rank, design.shape[1]))
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError('the fitted coefficients are not finite: %s' % (coefficients,))
    fitted = design @ coefficients
    total = np.sum((y - y.mean()) ** 2) if intercept else np.sum(y ** 2)
    out = {'m_c': float(coefficients[-1]),
           'intercept_kwh': float(coefficients[0]) if intercept else 0.0,
           'n': int(len(y)), 'dropped': int((~keep).sum()), 'zeros': int((y == 0).sum()),
           'r_squared': float(1 - np.sum((y - fitted) ** 2) / total), 'rank': rank}
    if 'iso3_r250_label' in table:
        out['countries'] = sorted(table.loc[keep, 'iso3_r250_label'].astype(str))
        out['countries_dropped'] = sorted(table.loc[~keep, 'iso3_r250_label'].astype(str))
    return out


def zone_sums(zone_ids, values, n_zones):
    """Sum and count of finite values per zone id, for one block of a raster.

    Args:
        zone_ids (np.ndarray): integer zone per pixel, 0 for no zone.
        values (np.ndarray): the same shape, NaN where missing.
        n_zones (int): the largest zone id.

    Returns:
        tuple: (sums, counts), each of length n_zones + 1, indexed by zone id.
    """
    zone_ids = np.asarray(zone_ids).ravel()
    values = np.asarray(values, dtype=float).ravel()
    valid = (zone_ids > 0) & np.isfinite(values)
    sums = np.bincount(zone_ids[valid], weights=values[valid], minlength=n_zones + 1)
    counts = np.bincount(zone_ids[valid], minlength=n_zones + 1)
    return sums, counts


def validate_prices_usd(prices):
    """Raise unless every given price is a finite positive number.

    It does not judge the unit: no bound separates cents from dollars across real prices. The
    unit is established where the prices are read, from the configured unit and the source's own
    declaration.
    """
    values = pd.to_numeric(prices['price_usd_per_kwh'], errors='coerce').dropna()
    bad = values[~np.isfinite(values) | (values <= 0)]
    if len(bad):
        raise ValueError('%d electricity prices are not finite positive numbers (first %r).'
                         % (len(bad), bad.iloc[0]))


def written_method_gep_by_country(urban_month, m_c, prices, countries, withheld_countries=None):
    """Equation (2) and the dollar step, aggregated to one row per account country.

    Args:
        urban_month (pd.DataFrame): one row per urban area and month with iso3_r250_label,
            cdd_person_reduction, population and population_with_temperature.
        m_c (float): kWh per person per CDD.
        prices (pd.DataFrame): iso3_r250_label, price_usd_per_kwh.
        countries (pd.DataFrame): the account's countries, with iso3_r250_label.
        withheld_countries (list | None): countries whose annual value is withheld under an
            approved source-quality coverage limit (status withheld_source_quality, value NaN).
            Their urban rows are still summed into the physical columns as diagnostics.

    Returns:
        pd.DataFrame: countries plus cooling_kwh, price_usd_per_kwh,
        local_climate_regulation_gep, local_climate_regulation_status, urban_population and
        urban_population_with_temperature. Value is NaN unless the status is computed or
        computed_zero.
    """
    if not np.isfinite(m_c) or m_c <= 0:
        raise ValueError('the cooling gradient m_c must be a positive number of kWh per person '
                         'per CDD, not %r' % (m_c,))
    validate_prices_usd(prices)
    if prices['iso3_r250_label'].duplicated().any():
        raise ValueError('more than one electricity price for: %s'
                         % sorted(prices.loc[prices['iso3_r250_label'].duplicated(), 'iso3_r250_label']))
    months = urban_month.groupby('urban_area_id')['month'].agg(['nunique', 'size'])
    incomplete = months[(months['nunique'] != 12) | (months['size'] != 12)]
    if len(incomplete):
        raise ValueError('%d urban areas lack exactly one row per month (first %r); the annual '
                         'sum would be wrong.' % (len(incomplete), incomplete.index[0]))
    unknown = sorted(set(urban_month['iso3_r250_label']) - set(countries['iso3_r250_label']))
    if unknown:
        raise ValueError('urban areas carry country labels outside the account: %s' % unknown)
    # An urban area has an annual value only with a finite CDD reduction in all 12 months.
    # Incomplete areas (a missing month, no pixel, or unavailable population) are counted, and
    # never enter the country sum as a silent partial.
    city = urban_month.groupby('urban_area_id').agg(
        iso3_r250_label=('iso3_r250_label', 'first'),
        finite_months=('cdd_person_reduction', 'count'),
        cdd_person_reduction=('cdd_person_reduction', 'sum'),
        population_missing=('population', lambda s: bool(s.isna().any())))
    city['complete'] = city['finite_months'] == 12
    city.loc[~city['complete'], 'cdd_person_reduction'] = np.nan
    by_country = city.groupby('iso3_r250_label').agg(
        cdd_person_reduction=('cdd_person_reduction', lambda s: s.sum(min_count=1)),
        urban_areas=('complete', 'size'),
        urban_areas_incomplete=('complete', lambda s: int((~s).sum())),
        urban_areas_population_missing=('population_missing', 'sum'))
    by_country = by_country.join(urban_month.groupby('iso3_r250_label').agg(
        urban_population_month_sum=('population', 'sum'),
        urban_population_with_temperature_month_sum=('population_with_temperature', 'sum')))
    out = countries.merge(by_country.reset_index(), on='iso3_r250_label', how='left')
    out = out.merge(prices[['iso3_r250_label', 'price_usd_per_kwh']], on='iso3_r250_label', how='left')
    # Population is counted once per month above; one month's count is the urban population.
    out['urban_population'] = out.pop('urban_population_month_sum') / 12.0
    out['urban_population_with_temperature'] = out.pop('urban_population_with_temperature_month_sum') / 12.0
    out['cooling_kwh'] = m_c * out['cdd_person_reduction']
    out['local_climate_regulation_gep'] = out['cooling_kwh'] * out['price_usd_per_kwh']
    has_urban = out['iso3_r250_label'].isin(by_country.index)
    withheld = out['iso3_r250_label'].isin([str(c).upper() for c in (withheld_countries or [])])
    status = np.select(
        [withheld, ~has_urban, out['cdd_person_reduction'].isna(), out['price_usd_per_kwh'].isna(),
         out['urban_areas_incomplete'] > 0, out['cdd_person_reduction'] == 0],
        [STATUS_WITHHELD_SOURCE_QUALITY, STATUS_NO_URBAN_AREA, STATUS_NO_VALUED_PIXEL, STATUS_MISSING_PRICE,
         STATUS_PARTIAL_COVERAGE, STATUS_COMPUTED_ZERO],
        default=STATUS_COMPUTED)
    out['local_climate_regulation_status'] = status
    # partial_coverage keeps the sum over complete areas, labelled; it is never 'computed'.
    out.loc[~out['local_climate_regulation_status'].isin([STATUS_COMPUTED, STATUS_COMPUTED_ZERO, STATUS_PARTIAL_COVERAGE]),
            'local_climate_regulation_gep'] = np.nan
    return out


def parse_dollar_column(series):
    """The committed accounting CSVs store values as dollar-formatted strings."""
    return pd.to_numeric(series.astype(str).str.replace(r'[\$,]', '', regex=True),
                         errors='coerce')


def city_savings_identity(merged_df):
    """The committed city-month files' own identity: total_savings_usd = kwh_diff x price.
    Raises if it breaks."""
    recomputed = merged_df['kwh_diff'] * merged_df['price_usd_per_kwh']
    if not np.allclose(recomputed, merged_df['total_savings_usd'], rtol=1e-6):
        raise ValueError('the committed city-month savings no longer equal kwh x price -- '
                         're-identify before trusting the chain.')
    return float(merged_df['total_savings_usd'].sum())


def local_climate_gep_by_country(final_df, countries_df):
    """The committed accounting values joined onto the r250 country list by label."""
    df = final_df.copy()
    df.columns = [c.strip() for c in df.columns]
    df['local_climate_regulation_gep'] = parse_dollar_column(df['local_climate_regulation'])
    out = countries_df.merge(df[['iso3_r250_label', 'local_climate_regulation_gep']],
                             on='iso3_r250_label', how='left')
    return out


# The city-month files are the December 2025 run's own output, one per country, carrying the
# avoided kilowatt-hours, the national price and their product. Their kilowatt-hours already carry
# a country-specific consumption-per-CDD factor that no held table reproduces, so they cannot
# supply the written method's physical CDD reduction.
CITY_SAVINGS_COLUMN = 'total_savings_usd'


def city_savings_by_country(city_df):
    """One row per country: the avoided cooling energy priced and summed over its cities.

    The file's own identity (kilowatt-hours times price equals savings) is asserted before the
    sum, so a file that has drifted fails here rather than contributing a wrong total.

    Args:
        city_df (pd.DataFrame): the concatenated city-month valuations, carrying iso3_r250_id,
            kwh_diff, price_usd_per_kwh and total_savings_usd.

    Returns:
        pd.DataFrame: iso3_r250_id and local_climate_regulation_gep.
    """
    city_savings_identity(city_df)
    grouped = city_df.groupby('iso3_r250_id', as_index=False)[CITY_SAVINGS_COLUMN].sum(min_count=1)
    return grouped.rename(columns={CITY_SAVINGS_COLUMN: 'local_climate_regulation_gep'})


def cas_cooling_by_country(cas_df, countries_df):
    """The CAS 2019 cooling results onto the account's country ids.

    The workbook keys countries by English name, so the join folds accents and hyphens and
    matches ONLY the account's own iso3_r250_name column -- the sovereign-name columns hand
    territories their parent's name (Kosovo reads "Serbia"), which is the ambiguity this
    avoids. An unmatched or ambiguous name raises with its row rather than dropping value.
    """
    import unicodedata

    def fold(name):
        folded = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode()
        return folded.replace('-', ' ').strip().lower()

    # The account correspondence spells CIV "Cote d'lvoire" with a lowercase L, a long-standing
    # upstream typo; the alias maps the correct spelling onto it.
    aliases = {"cote d'ivoire": "cote d'lvoire"}
    lookup = {}
    for name, rid in zip(countries_df['iso3_r250_name'], countries_df['iso3_r250_id']):
        key = fold(name)
        if key and key != 'nan':
            lookup.setdefault(key, set()).add(int(rid))
    rows = []
    for record in cas_df.itertuples():
        key = fold(record.COUNTRY)
        ids = lookup.get(aliases.get(key, key))
        if not ids:
            raise ValueError('CAS cooling country not in the account correspondence: %r'
                             % record.COUNTRY)
        if len(ids) > 1:
            raise ValueError('CAS cooling country %r matches several account ids: %s'
                             % (record.COUNTRY, sorted(ids)))
        rows.append((next(iter(ids)), float(record.total_usd), float(record.total_kwh)))
    out = pd.DataFrame(rows, columns=['iso3_r250_id', 'local_climate_regulation_gep',
                                      'cooling_kwh'])
    return out.groupby('iso3_r250_id', as_index=False).sum()
