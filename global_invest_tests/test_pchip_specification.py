"""Annual interpolation preserves physical bounds, anchor values and stress timing."""
import numpy as np
import pytest
import json
from pathlib import Path

from global_invest import utilities
from global_invest.erosion.erosion_damage import annual_damage_change

ANCHORS = [2023, 2030, 2040, 2050]
YEARS = list(range(2023, 2051))


def test_erosion_interpolation_matches_preserved_reference_values():
    path = Path(__file__).with_name('data') / 'ngfs_erosion_interpolation.json'
    reference = json.loads(path.read_text())
    for row in reference['series']:
        years = np.array(row['years'])
        ordinary = np.array(row['ordinary_levels'])
        stress = np.array(row['stressed_levels'])
        anchors = np.isin(years, reference['anchor_years'])
        for stressed in (False, True):
            actual = annual_damage_change(
                row['base_level'], reference['anchor_years'], ordinary[anchors], years,
                base_year=reference['base_year'], stress_from=reference['stress_from'],
                stressed_levels=stress[anchors] if stressed else None)
            expected = ordinary.copy()
            if stressed:
                active = years >= reference['stress_from']
                expected[active] = stress[active]
            np.testing.assert_allclose(actual, expected - row['base_level'], rtol=0,
                                       atol=reference['absolute_tolerance_pp'],
                                       err_msg='%s %s %s' % (row['REG'], row['ENDW'], stressed))


def test_erosion_stress_preserves_bounds_and_never_improves_productivity():
    years = np.array(YEARS)
    levels = [-7.0, -7.5, -2.0]
    stressed_levels = [-7.1, -7.6, -2.1]
    ordinary = annual_damage_change(-1.0, ANCHORS[1:], levels, years)
    stressed = annual_damage_change(-1.0, ANCHORS[1:], levels, years,
                                    stressed_levels=stressed_levels)
    np.testing.assert_array_equal(stressed[years < 2030], ordinary[years < 2030])
    assert np.all(stressed <= ordinary + 1e-12)
    assert np.all((stressed - 1.0 >= -8.0) & (stressed - 1.0 <= 0.0))
    np.testing.assert_allclose(stressed[np.isin(years, ANCHORS[1:])],
                               np.array(stressed_levels) + 1.0, rtol=0, atol=1e-12)


def test_erosion_at_maximum_damage_has_no_remaining_stress():
    ordinary = annual_damage_change(-8.0, ANCHORS[1:], [-8.0] * 3, YEARS)
    stressed = annual_damage_change(-8.0, ANCHORS[1:], [-8.0] * 3, YEARS,
                                    stressed_levels=[-8.0] * 3)
    np.testing.assert_array_equal(stressed, ordinary)


def test_anchor_values_are_returned_exactly():
    values = [0.0, -4.0, -9.0, -11.0]
    out = utilities.anchored_series(YEARS, ANCHORS, values)
    for year, want in zip(ANCHORS, values):
        assert out[YEARS.index(year)] == pytest.approx(want, abs=1e-12)


def test_no_overshoot_between_adjacent_anchors():
    """Shape preservation is the reason PCHIP was chosen over a natural cubic spline."""
    values = [0.0, -4.0, -9.0, -9.2]
    out = utilities.anchored_series(YEARS, ANCHORS, values)
    for lo, hi, a, b in zip(ANCHORS[:-1], ANCHORS[1:], values[:-1], values[1:]):
        segment = out[YEARS.index(lo):YEARS.index(hi) + 1]
        assert segment.min() >= min(a, b) - 1e-9
        assert segment.max() <= max(a, b) + 1e-9


def test_a_positive_factor_path_stays_positive():
    factors = [1.0, 0.82, 0.55, 0.4]
    out = utilities.anchored_series(YEARS, ANCHORS, factors)
    assert (out > 0).all()


def test_annual_increments_compound_back_to_the_anchor_levels():
    """The economic model composes annual percentage changes multiplicatively."""
    levels = [0.0, -4.0, -9.0, -11.0]
    smooth = utilities.anchored_series(YEARS, ANCHORS, levels)
    factor = 1 + smooth / 100.0
    annual = 100.0 * (factor[1:] / factor[:-1] - 1.0)
    rebuilt = np.concatenate([[1.0], np.cumprod(1 + annual / 100.0)])
    for year, want in zip(ANCHORS, levels):
        assert rebuilt[YEARS.index(year)] == pytest.approx(1 + want / 100.0, rel=1e-12)


def test_the_annual_increment_jump_at_the_anchors_is_smaller_than_linear():
    """The defect PCHIP removes: linear levels make the increment jump at 2030 and 2040."""
    levels = [0.0, -4.0, -9.0, -11.0]
    jumps = {}
    for method in ('linear', 'pchip'):
        series = utilities.anchored_series(YEARS, ANCHORS, levels, method=method)
        increment = np.diff(series)
        jumps[method] = max(abs(increment[YEARS.index(a) - 1 + 1] - increment[YEARS.index(a) - 1])
                            for a in (2030, 2040))
    assert jumps['pchip'] < jumps['linear']


def test_two_anchors_reduce_to_the_straight_line():
    """Fisheries' ramp has only endpoints, so the specification is a no-op there, not an error."""
    out = utilities.anchored_series([2023, 2030, 2050], [2023, 2050], [0.0, -10.0])
    assert out[1] == pytest.approx(np.interp(2030, [2023, 2050], [0.0, -10.0]))


def test_an_unknown_method_is_refused_rather_than_silently_linear():
    with pytest.raises(ValueError, match="'pchip' or 'linear'"):
        utilities.anchored_series(YEARS, ANCHORS, [0.0, -1.0, -2.0, -3.0], method='cubic')


def test_a_single_anchor_is_refused():
    with pytest.raises(ValueError, match='at least two anchors'):
        utilities.anchored_series(YEARS, [2023], [0.0])


def test_es20_stress_keeps_its_timing_on_top_of_a_pchip_path():
    """A ratio-form provision cut begins at the configured year."""
    ordinary = utilities.anchored_series(YEARS, ANCHORS, [0.0, -4.0, -9.0, -11.0])
    stress_ratio = np.where(np.asarray(YEARS) >= 2030, 0.8, 1.0)
    stressed = (1 + ordinary / 100.0) * stress_ratio
    before = np.asarray(YEARS) < 2030
    assert np.allclose(stressed[before], (1 + ordinary / 100.0)[before])
    assert stressed[YEARS.index(2030)] == pytest.approx((1 + ordinary[YEARS.index(2030)] / 100.0) * 0.8)


def test_the_pollination_path_that_actually_runs_is_on_pchip():
    """Retained pollination values use shape-preserving interpolation."""
    import pandas as pd
    from global_invest.pollination import retained_value

    zones = pd.MultiIndex.from_tuples([('AEZ1', 'aaa')], names=['ENDW', 'REG'])
    unpaired_base = pd.Series([100.0], index=zones)
    # Anchors at 2030/2040/2050 with a decelerating path, where PCHIP and linear differ.
    base_by_year = {2030: pd.Series([100.0], index=zones),
                    2040: pd.Series([100.0], index=zones),
                    2050: pd.Series([100.0], index=zones)}
    future_by_year = {2030: pd.Series([80.0], index=zones),
                      2040: pd.Series([55.0], index=zones),
                      2050: pd.Series([50.0], index=zones)}
    frame = retained_value.annual_retained_rows(
        base_by_year, future_by_year, unpaired_base, 'scn', 2023, ['V_F'])
    by_year = frame.set_index('year')['shock_pct']

    # Anchors exact: 100*(future-base)/initial at each supplied anchor year.
    for year, future in ((2030, 80.0), (2040, 55.0), (2050, 50.0)):
        assert by_year.loc[year] == pytest.approx(100.0 * (future - 100.0) / 100.0, abs=1e-9), \
            'anchor %d moved' % year

    # A non-anchor year must NOT sit on the straight line between its bracketing anchors, which is
    # exactly what this function produced before the fix.
    lo, hi = by_year.loc[2040], by_year.loc[2050]
    assert min(lo, hi) - 1e-9 <= by_year.loc[2045] <= max(lo, hi) + 1e-9, 'overshoot between anchors'
    assert by_year.loc[2045] != pytest.approx((lo + hi) / 2.0, abs=1e-9), \
        'the production pollination path is still linear'


def test_anchor_identity_holds_at_production_magnitude():
    """Preserve large monetary anchors and zero endpoints exactly."""
    values = [6.4e8, 3.0e8, 1.0e8, 0.0]
    out = utilities.anchored_series(YEARS, ANCHORS, values)
    for year, want in zip(ANCHORS, values):
        assert out[YEARS.index(year)] == want
    assert (out >= 0.0).all()


def test_anchor_identity_holds_for_a_two_dimensional_table():
    """Carbon interpolates a whole zone table at once, with the anchors on axis 0."""
    columns = np.array([[6.4e8, 1.0, 0.0],
                        [3.0e8, 0.5, 0.0],
                        [1.0e8, 0.2, 0.0],
                        [0.0, 0.0, 0.0]])
    out = utilities.anchored_series(YEARS, ANCHORS, columns)
    assert out.shape == (len(YEARS), columns.shape[1])
    for position, year in enumerate(ANCHORS):
        assert (out[YEARS.index(year)] == columns[position]).all()
    assert (out >= 0.0).all()
