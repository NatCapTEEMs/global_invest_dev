# -*- coding: utf-8 -*-
import hashlib
import io
import json
import os
import re
import logging
from decimal import Decimal
from datetime import datetime, timezone
import urllib.request
import zipfile

import pandas as pd


WORLD_BANK_CSV_URL = (
    "https://api.worldbank.org/v2/en/indicator/{indicator_code}"
    "?downloadformat=csv"
)


def results_use_plain_decimals(paths):
    """Rebuild older CSVs if any numeric field still uses an exponent."""
    exponent = re.compile(rb'(?:^|,)"?[+-]?[0-9]+(?:[.][0-9]*)?[Ee][+-]?[0-9]+"?(?=,|\r?$)', re.MULTILINE)
    for path in paths:
        with open(path, "rb") as source:
            if exponent.search(source.read()):
                return False
    return True


def write_results_csv(df, path, **options):
    """Expand exponents without rounding small rents or changing missing cells."""
    df.to_csv(
        path, index=False, na_rep="", encoding="utf-8",
        float_format=lambda value: format(Decimal(str(value)), "f"),
        **options,
    )


def _validate_wdi_csv(csv_bytes, indicator_code, years_to_validate):
    """Validate World Bank CSV structure and required year columns."""
    if not csv_bytes.strip():
        raise ValueError("Empty CSV")
    first_line = csv_bytes.decode(
        "utf-8-sig", errors="replace"
    ).splitlines()[0].lstrip()
    skiprows = 4 if first_line.startswith(('Data Source', '"Data Source"')) else 0
    header = pd.read_csv(io.BytesIO(csv_bytes), skiprows=skiprows)
    if ("Indicator Code" not in header or header.empty
            or not header["Indicator Code"].eq(indicator_code).all()):
        raise ValueError(f"Expected data for {indicator_code}.")
    if "Country Code" not in header.columns:
        raise ValueError(f"Downloaded {indicator_code} CSV lacks Country Code.")
    missing_years = [
        year for year in years_to_validate if str(year) not in header.columns
        or not pd.to_numeric(header[str(year)], errors="coerce").notna().any()
    ]
    if missing_years:
        raise ValueError(
            f"Downloaded {indicator_code} CSV lacks required years {missing_years}."
        )


def download_world_bank_indicator(
    indicator_code: str,
    target_dir: str,
    fallback_path: str,
    required_year=None,
    required_years=None,
    refresh: bool = False,
):
    """Download a World Bank indicator CSV, falling back to a local snapshot.

    The World Bank CSV endpoint returns a ZIP archive. The primary data CSV is
    extracted to a deterministic filename in the ProjectFlow input directory.
    Existing project downloads are reused unless ``refresh`` is true.

    Returns
    -------
    tuple[str, bool]
        Selected CSV path and whether a fresh API download succeeded.
    """
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, f"{indicator_code}.csv")
    if os.path.exists(target_path) and not refresh:
        logging.info(f"Using cached World Bank indicator: {target_path}")
        return target_path, False

    url = WORLD_BANK_CSV_URL.format(indicator_code=indicator_code)
    temp_path = f"{target_path}.download"
    years_to_validate = list(required_years or [])
    if required_year is not None:
        years_to_validate.append(required_year)
    years_to_validate = list(dict.fromkeys(years_to_validate))
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "global-invest-extractive-materials/1.0"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            archive_bytes = response.read()

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            # World Bank export filenames vary. Select the data by its contents.
            matches = []
            rejected = []
            for member in archive.namelist():
                if not member.lower().endswith(".csv"):
                    continue
                candidate = archive.read(member)
                try:
                    _validate_wdi_csv(candidate, indicator_code, years_to_validate)
                except ValueError as exc:
                    rejected.append((member, str(exc)))
                    continue
                matches.append((member, candidate))
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one valid CSV for {indicator_code}. "
                    f"Archive entries: {archive.namelist()}. Rejected: {rejected}."
                )
            archive_member, csv_bytes = matches[0]

        with open(temp_path, "wb") as target_file:
            target_file.write(csv_bytes)
        os.replace(temp_path, target_path)

        manifest = {
            "indicator_code": indicator_code,
            "source_url": url,
            "archive_member": archive_member,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(csv_bytes).hexdigest(),
        }
        manifest_path = f"{target_path}.manifest.json"
        manifest_temp_path = f"{manifest_path}.download"
        with open(manifest_temp_path, "w", encoding="utf-8") as manifest_file:
            json.dump(manifest, manifest_file, indent=2)
            manifest_file.write("\n")
        os.replace(manifest_temp_path, manifest_path)

        logging.info(f"Downloaded World Bank indicator {indicator_code} to {target_path}.")
        return target_path, True
    except Exception as error:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        if os.path.exists(target_path):
            try:
                with open(target_path, "rb") as cached:
                    _validate_wdi_csv(cached.read(), indicator_code, years_to_validate)
            except (OSError, ValueError) as cache_error:
                logging.warning("Invalid World Bank cache: %s", cache_error)
            else:
                logging.warning("Refresh failed (%s). Using %s", error, target_path)
                return target_path, False
        if os.path.exists(fallback_path):
            try:
                with open(fallback_path, "rb") as fallback_file:
                    fallback_bytes = fallback_file.read()
                _validate_wdi_csv(
                    fallback_bytes,
                    indicator_code,
                    years_to_validate,
                )
            except Exception as fallback_error:
                raise RuntimeError(
                    f"World Bank API download failed for {indicator_code}, and local "
                    f"fallback is invalid: {fallback_path}"
                ) from fallback_error
            logging.warning(
                f"World Bank API download failed for {indicator_code}: {error}. "
                f"Using local fallback {fallback_path}."
            )
            return fallback_path, False
        raise RuntimeError(
            f"World Bank API download failed for {indicator_code}, and local fallback "
            f"does not exist: {fallback_path}"
        ) from error

def _read_wdi_indicator(path: str, value_name: str):
    """Read one World Bank indicator CSV and reshape annual values to long format."""
    try:
        with open(path, encoding="utf-8-sig") as source_file:
            first_line = source_file.readline().lstrip()
        skiprows = 4 if first_line.startswith(('Data Source', '"Data Source"')) else 0
        df_raw = pd.read_csv(path, skiprows=skiprows, encoding="utf-8-sig")
        logging.info(f"Loaded World Bank indicator from {path} ({df_raw.shape[0]} rows).")
    except Exception as e:
        logging.error(f"Failed to read World Bank indicator file '{path}': {e}")
        raise

    year_columns = [column for column in df_raw.columns if str(column).isdigit()]
    df = df_raw.melt(
        id_vars=["Country Code"],
        value_vars=year_columns,
        var_name="year",
        value_name=value_name,
    )
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    return df


def read_mineral_values(path: str):
    """Read World Bank mineral rents as a percentage of GDP."""
    return _read_wdi_indicator(path, "mineral_rent")


def read_GDP_values(path: str):
    """Read World Bank GDP in current US dollars (NY.GDP.MKTP.CD)."""
    return _read_wdi_indicator(path, "GDP_current_USD")


def read_GDP_deflator_values(path: str):
    """Read World Bank GDP deflator index values."""
    return _read_wdi_indicator(path, "GDP_deflator")


def get_us_deflator_factors(df_deflator: pd.DataFrame, base_year: int):
    """US GDP-deflator ratios for each year, rebased to base_year USD.

    Uses the USA series only, regardless of the country whose rents are valued.
    Missing/invalid source-year observations stay missing rather than becoming zero.
    """
    us = df_deflator.loc[
        df_deflator["Country Code"].eq("USA"), ["year", "GDP_deflator"]
    ].copy()
    base = us.loc[us["year"].eq(base_year), "GDP_deflator"]
    if len(base) != 1 or pd.isna(base.iloc[0]) or base.iloc[0] <= 0:
        raise ValueError(f"Valid US GDP deflator for {base_year} is required.")
    if us["year"].duplicated().any():
        raise ValueError("US GDP deflator contains duplicate years.")
    us["us_deflator_factor"] = (
        base.iloc[0] / us["GDP_deflator"].where(us["GDP_deflator"] > 0)
    )
    return us[["year", "us_deflator_factor"]]


def calculate_mineral_gep_2019_usd(df: pd.DataFrame):
    """Convert the full mineral rent share of GDP to constant USD."""
    for column in ("mineral_rent_percent", "GDP_current_USD", "us_deflator_factor"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if (df["GDP_current_USD"].dropna() < 0).any():
        raise ValueError("GDP_current_USD cannot be negative.")
    if (df["us_deflator_factor"].dropna() <= 0).any():
        raise ValueError("US deflator factors must be positive.")
    values = (
        df["mineral_rent_percent"] / 100
        * df["GDP_current_USD"]
        * df["us_deflator_factor"]
    )

    # A reported zero needs no currency conversion. Missing rents stay missing.
    return values.mask(df["mineral_rent_percent"].eq(0).fillna(False), 0.0)


def group_countries(df: pd.DataFrame):
    """Leave annual totals missing when no country has an observed value."""
    return df.groupby("year", as_index=False)["Value"].sum(min_count=1)
