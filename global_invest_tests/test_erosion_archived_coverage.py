"""Regression: Nigeria AEZ10 (zone 2710) future-coverage exception restored from archive.

Zone 2710 has 857.4 ha baseline cropland with zero severe area. In every future
scenario-year the cropland footprint disappears, so d_t is unmeasurable while d_2023 is
known. The zone must be excluded with its reason recorded, not shocked with an invented
zero. The cause is unresolved and the exclusion says so.

The test calls actual tables_to_seam with tiny tables. It does not assert source strings.
"""
import pandas as pd
import pytest

from global_invest.erosion.erosion_damage_pipeline import (FUTURE_COVERAGE_EXCLUSIONS,
                                                           tables_to_seam)

ANCHORS = [2030, 2050]
YEARS = list(range(2023, 2051))
BASE_SCENARIO, BASE_YEAR = 'baseline', 2023
SCENARIOS = ['current_policies', 'net_zero']
ZONE_2710 = 2710


def row(zone, level, valid, severe=0.0, excluded=0.0):
    return {'zone_id': zone, 'level': level, 'stressed_level': level,
            'valid_crop_ha': valid, 'severe_crop_ha': severe, 'excluded_crop_ha': excluded}


def labels_for(zones):
    rows = []
    for z in zones:
        aez = 10 if z == ZONE_2710 else 1
        reg = 'nga' if z == ZONE_2710 else 'col'
        rows.append({'zone_id': z, 'aez18_id': aez, 'gtapv7_r50_label': reg})
    return pd.DataFrame(rows)


def _build_tables(zone_under_test, future_absent=True, keeps_cropland=False):
    """One healthy zone (1001) plus the zone under test.

    zone_under_test has 857.4 ha baseline cropland, zero severe. In the future it either
    disappears (future_absent=True, the archived state) or retains valid cropland
    (keeps_cropland=True, the contradictory case).
    """
    healthy = 1001
    base = pd.DataFrame([
        row(healthy, -0.5, 900.0, 40.0),
        row(zone_under_test, -0.0, 857.4, 0.0),
    ])
    tables = {(BASE_SCENARIO, BASE_YEAR): base}
    for scenario in SCENARIOS + [BASE_SCENARIO]:
        for year in ANCHORS:
            healthy_row = row(healthy, -0.4, 900.0, 36.0)
            if future_absent:
                future = pd.DataFrame([healthy_row])
            elif keeps_cropland:
                future = pd.DataFrame([
                    healthy_row,
                    row(zone_under_test, float('nan'), 100.0, 0.0, 0.0),
                ])
            else:
                future = pd.DataFrame([
                    healthy_row,
                    row(zone_under_test, -0.0, 857.4, 0.0, 0.0),
                ])
            tables[(scenario, year)] = future
    return tables


def _run(tables, zones, excluded_path=None):
    return tables_to_seam(
        tables, labels_for(zones), SCENARIOS, ANCHORS, YEARS,
        BASE_SCENARIO, BASE_YEAR, ['PDR'], 0.2, 2030,
        excluded_path=excluded_path)


# ---------- Zone 2710 is in the exclusion list ----------

def test_zone_2710_is_a_named_exclusion():
    assert ZONE_2710 in FUTURE_COVERAGE_EXCLUSIONS
    reason = FUTURE_COVERAGE_EXCLUSIONS[ZONE_2710]
    assert 'unresolved' in reason.lower()
    assert '857' in reason


# ---------- Behavioral: excluded and never shocked ----------

def test_zone_2710_absent_in_future_is_excluded_with_recorded_reason(tmp_path):
    """Zone 2710 absent from all future tables: excluded, not shocked."""
    out = tmp_path / 'excluded.csv'
    got = _run(_build_tables(ZONE_2710, future_absent=True), [1001, ZONE_2710],
               excluded_path=str(out))
    # The healthy zone is shocked; the excluded (NGA, AEZ10) pair must be absent
    assert len(got) > 0
    nga_rows = got[(got.REG == 'NGA') & (got.ENDW == 'AEZ10')]
    assert nga_rows.empty, 'excluded zone 2710 must not appear in economic rows'

    frame = pd.read_csv(out)
    excluded_zones = set(frame.zone_id)
    assert ZONE_2710 in excluded_zones
    z_row = frame[frame.zone_id == ZONE_2710].iloc[0]
    assert z_row.baseline_crop_ha == pytest.approx(857.4)
    assert z_row.baseline_severe_crop_ha == pytest.approx(0.0)
    assert 'unresolved' in z_row.reason.lower()


# ---------- Unnamed equivalent must still fail ----------

def test_unnamed_zone_with_same_state_raises():
    """An equivalent unnamed zone must stop the run, not be absorbed by the rule."""
    unnamed = 9999
    assert unnamed not in FUTURE_COVERAGE_EXCLUSIONS
    tables = _build_tables(unnamed, future_absent=True)
    with pytest.raises(ValueError, match='not named exceptions'):
        _run(tables, [1001, unnamed])


# ---------- Named zone with contradictory cropland fails ----------

def test_named_zone_with_positive_future_cropland_fails():
    """A named zone that still holds valid cropland contradicts the stated cause."""
    tables = _build_tables(ZONE_2710, future_absent=False, keeps_cropland=True)
    with pytest.raises(ValueError, match='named cause does not hold'):
        _run(tables, [1001, ZONE_2710])


# ---------- When zone 2710 IS defined in future, no exclusion needed ----------

def test_zone_2710_with_defined_future_is_shocked_normally(tmp_path):
    """If zone 2710 has valid damage in all future years, it is shocked, not excluded."""
    out = tmp_path / 'excluded.csv'
    tables = _build_tables(ZONE_2710, future_absent=False, keeps_cropland=False)
    got = _run(tables, [1001, ZONE_2710], excluded_path=str(out))
    assert len(got) > 0
    # Zone 2710 should be in economic rows as (NGA, AEZ10)
    nga_rows = got[(got.REG == 'NGA') & (got.ENDW == 'AEZ10')]
    assert not nga_rows.empty, 'zone 2710 with defined future must be shocked'
    if out.exists():
        frame = pd.read_csv(out)
        assert ZONE_2710 not in set(frame.zone_id)
