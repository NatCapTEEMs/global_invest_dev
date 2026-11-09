"""Per-rate physical erosion stress: real damage functions on tiny grids, mocked I/O only.

Tests that erosion_damage_shock produces distinct per-rate stress outputs using
existing summarize_damage_areas and tables_to_seam, with correct metadata, keys,
reuse behaviour and skipped-task path publication.
"""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from global_invest.erosion import erosion_damage as damage
from global_invest.erosion import erosion_damage_pipeline as pipeline


# -- Tiny physical grids: 3 cells in zone 101, 1 cell outside (zone 0). ---------
# Cell (0,0): usle=12 >11, always ordinary-severe.
# Cell (0,1): usle=8, rkls=30, prevention=22.  Crosses 11 when rate > 3/22 ~ 0.136.
# Cell (1,0): usle=8, rkls=20, prevention=12.  Crosses 11 when rate > 3/12 = 0.25.
# At 10% loss: 1 stressed-severe cell. At 20%: 2. At 30%: 3.
# Stressed levels: -8/3, -16/3, -8 at ES10/ES20/ES30; ordinary = -8/3.
SHAPE = (2, 2)
ZONES = np.array([[101, 101], [101, 0]], dtype='int32')
BASE_USLE = np.array([[6., 4.], [4., np.nan]])
BASE_RKLS = np.array([[20., 30.], [20., np.nan]])
FUTURE_USLE = np.array([[12., 8.], [8., np.nan]])
FUTURE_RKLS = np.array([[20., 30.], [20., np.nan]])
CROP = np.array([[1., 1.], [1., 0.]])
COVERAGE = np.ones(SHAPE)

_GEOMETRY = None
SCENARIOS = ['current_policies', 'noclimate']


def _get_geometry():
    """Real Affine/CRS geometry tuple, lazily initialised."""
    global _GEOMETRY
    if _GEOMETRY is None:
        from rasterio.crs import CRS
        from rasterio.transform import Affine
        _GEOMETRY = (SHAPE, Affine(100, 0, 0, 0, -100, 200), CRS.from_epsg(8857))
    return _GEOMETRY


HECTARES = 1.0  # abs(100 * -100) / 10000


def _mock_read_grid(path, expected=None):
    """Return tiny arrays keyed on the filename."""
    name = str(path)
    geo = _get_geometry()
    # Crop fraction / coverage dispatched FIRST (their names also contain scenario tags).
    if 'crop_fraction' in name and 'coverage' in name:
        arr = COVERAGE.copy()
    elif 'crop_fraction' in name:
        arr = CROP.copy()
    elif 'baseline_ignore_dependencies_2023' in name:
        arr = BASE_USLE.copy() if 'usle' in name else BASE_RKLS.copy()
    else:
        arr = FUTURE_USLE.copy() if 'usle' in name else FUTURE_RKLS.copy()
    return arr, geo


def _mock_crop_fraction(source, reference, destination):
    """Return paths that _mock_read_grid can dispatch on."""
    dest = str(destination)
    coverage = dest.replace('.tif', '_source_coverage.tif')
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).touch()
    Path(coverage).touch()
    return dest, coverage


def _make_boundary():
    """Real GeoDataFrame that normalise_zone_ids handles natively."""
    import geopandas as gpd
    from shapely.geometry import box
    geo = _get_geometry()
    return gpd.GeoDataFrame({
        'ee_r50_aez18_id': ['101'],  # string, as in real gpkg
        'aez18_id': [1],
        'gtapv7_r50_label': ['aus'],
        'geometry': [box(0, 0, 200, 200)],
    }, crs=geo[2])


def _make_p(tmp_path, specs=None):
    """A minimal ProjectFlow stand-in with correct attributes."""
    work = tmp_path / 'intermediate' / 'erosion_shock'
    sdr = tmp_path / 'intermediate' / 'erosion_sdr'
    shock_dir = tmp_path / 'es_shocks'
    for d in (work, sdr, shock_dir):
        d.mkdir(parents=True, exist_ok=True)
    base = 'baseline_ignore_dependencies'
    anchors = [2030, 2050]
    cases = [(base, 2023)] + [(s, y) for s in SCENARIOS for y in anchors]
    lulc_paths = {}
    for sc, yr in cases:
        tag = '%s_%d' % (sc, yr)
        folder = sdr / tag
        folder.mkdir(parents=True, exist_ok=True)
        for prefix in ('usle_', 'rkls_'):
            (folder / (prefix + tag + '.tif')).touch()
        lulc = tmp_path / 'lulc' / (tag + '.tif')
        lulc.parent.mkdir(parents=True, exist_ok=True)
        lulc.touch()
        lulc_paths.setdefault(sc, {})[yr] = str(lulc)
    boundary = tmp_path / 'boundary.gpkg'
    boundary.touch()
    p = SimpleNamespace(
        run_this=1,
        cur_dir=str(work),
        es_shock_dir=str(shock_dir),
        es_shock_base_scenario='baseline_ignore_dependencies',
        es_shock_base_year=2023,
        es_shock_end_year=2050,
        es_shock_years=[2030, 2050],
        es_provision_from_year=2030,
        es_provision_retained=0.8,
        es_provision_label='current_policies-es20',
        es_provision_source_scenario='current_policies',
        es_shock_scenarios=['current_policies', 'noclimate'],
        es_shock_excluded_scenarios=[],
        erosion_shock_acts=['wht', 'gro'],
        scenario_lulc_paths=lulc_paths,
        erosion_sdr_dir=str(sdr),
        region_boundary_path=str(boundary),
        get_path=lambda x: x,
    )
    if specs is not None:
        p.es_provision_specs = specs
    return p


def _std_specs():
    """Three specs at ES10/ES20/ES30 with all required fields."""
    return [
        {'source_scenario': 'current_policies', 'label': 'es10',
         'retained': 0.9, 'onset_year': 2030,
         'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'},
        {'source_scenario': 'current_policies', 'label': 'es20',
         'retained': 0.8, 'onset_year': 2030,
         'clean_source': 'noclimate', 'clean_label': 'noclimate-es20'},
        {'source_scenario': 'current_policies', 'label': 'es30',
         'retained': 0.7, 'onset_year': 2030,
         'clean_source': 'noclimate', 'clean_label': 'noclimate-es30'},
    ]


def _task_patches():
    """Common patches applied to every test that calls the real task."""
    return [
        patch.object(pipeline, 'read_grid', side_effect=_mock_read_grid),
        patch.object(pipeline, 'crop_fraction', side_effect=_mock_crop_fraction),
        patch('geopandas.read_file', side_effect=lambda *a, **k: _make_boundary()),
        patch('rasterio.features.rasterize', return_value=ZONES.copy()),
        patch('importlib.metadata.version', return_value='3.15.0'),
        patch.object(pipeline.utilities, 'file_fingerprint', return_value={'sha256': 'test'}),
    ]


def _run_task(p):
    """Run erosion_damage_shock with all I/O mocked."""
    patches = _task_patches()
    for patcher in patches:
        patcher.start()
    try:
        pipeline.erosion_damage_shock(p)
    finally:
        for patcher in reversed(patches):
            patcher.stop()


# ---------------------------------------------------------------------------
# Core regression tests
# ---------------------------------------------------------------------------

def test_scalar_matches_es20_legacy(tmp_path):
    """A single spec matching legacy rate/onset produces byte-identical copy."""
    specs = [{'source_scenario': 'current_policies', 'label': 'current_policies-es20',
              'retained': 0.8, 'onset_year': 2030,
              'clean_source': 'noclimate', 'clean_label': 'noclimate-es20'}]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    legacy_bytes = open(p.erosion_shock_output_path, 'rb').read()
    stress_bytes = open(p.erosion_stress_output_paths['current_policies-es20'], 'rb').read()
    assert legacy_bytes == stress_bytes, 'Files are not byte-identical'


def test_three_distinct_threshold_responses(tmp_path):
    """ES10/ES20/ES30 produce genuinely different stressed levels from the threshold."""
    specs = _std_specs()
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    frames = {label: pd.read_csv(path)
              for label, path in p.erosion_stress_output_paths.items()}

    # All three must have rows
    for label, df in frames.items():
        assert len(df) > 0, label

    # Numeric verification at the 2030 anchor.
    # 3 cells (usle=[12,8,8], rkls=[20,30,20], crop=1, hectares=1):
    #   ordinary: 1 severe of 3 -> level = -100*0.08*1/3 = -8/3
    #   ES10 (loss=0.1): 1 stressed-severe -> -8/3
    #   ES20 (loss=0.2): 2 stressed-severe -> -16/3
    #   ES30 (loss=0.3): 3 stressed-severe -> -8
    expected_stressed = {'es10': -8. / 3, 'es20': -16. / 3, 'es30': -8.}
    expected_ordinary = -8. / 3
    for label, df in frames.items():
        at_2030 = df[(df.year == 2030) & (df.scenario == 'current_policies')]
        assert len(at_2030) > 0, '%s has no 2030 cp rows' % label
        row = at_2030.iloc[0]
        np.testing.assert_allclose(row.damage_level_stressed,
                                   expected_stressed[label], atol=1e-10,
                                   err_msg='%s stressed level at 2030' % label)
        np.testing.assert_allclose(row.damage_level, expected_ordinary, atol=1e-10,
                                   err_msg='%s ordinary level at 2030' % label)

    # All three pairwise distinct
    for a, b in [('es10', 'es20'), ('es10', 'es30'), ('es20', 'es30')]:
        sa = set(frames[a].damage_level_stressed.round(10))
        sb = set(frames[b].damage_level_stressed.round(10))
        assert sa != sb, '%s and %s must produce distinct stressed levels' % (a, b)

    # Compare complete annual series with independent real damage calls.
    # base_level = 0 (base usle [6,4,4] all <=11 -> 0 severe -> level=0).
    base_level = 0.0
    anchors = [2030, 2050]
    years = list(range(2023, 2051))
    ordinary_levels = [expected_ordinary, expected_ordinary]
    for label, df in frames.items():
        stressed_levels = [expected_stressed[label], expected_stressed[label]]
        expected_series = damage.annual_damage_change(
            base_level, anchors, ordinary_levels, years,
            base_year=2023, stressed_levels=stressed_levels, stress_from=2030)
        expected_full = base_level + expected_series
        sector_rows = (df[(df.scenario == 'current_policies') & (df.ACTS == 'WHT')]
                       .sort_values('year'))
        actual_stressed = sector_rows.damage_level_stressed.values
        np.testing.assert_allclose(actual_stressed, expected_full, atol=1e-10,
                                   err_msg='%s annual stressed series' % label)


def test_ordinary_rows_equal_across_rates(tmp_path):
    """shock_pct (ordinary, unstressed) is rate-independent."""
    specs = [
        {'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
         'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'},
        {'source_scenario': 'current_policies', 'label': 'es30', 'retained': 0.7,
         'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es30'},
    ]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    df10 = pd.read_csv(p.erosion_stress_output_paths['es10'])
    df30 = pd.read_csv(p.erosion_stress_output_paths['es30'])
    merged = df10.merge(df30, on=['ENDW', 'ACTS', 'REG', 'scenario', 'year'],
                        suffixes=('_10', '_30'))
    np.testing.assert_allclose(merged.shock_pct_10, merged.shock_pct_30, atol=1e-12)
    np.testing.assert_allclose(merged.damage_level_10, merged.damage_level_30, atol=1e-12)
    np.testing.assert_allclose(merged.damage_level_base_10, merged.damage_level_base_30, atol=1e-12)


def test_both_source_pathways_included(tmp_path):
    """Both current_policies and noclimate appear in every stress output."""
    specs = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
              'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    df = pd.read_csv(p.erosion_stress_output_paths['es10'])
    scenarios = set(df.scenario)
    assert 'current_policies' in scenarios
    assert 'noclimate' in scenarios


def test_metadata_and_keys_correct(tmp_path):
    """Each output carries correct erosion_provision_loss and erosion_stress_from_year."""
    specs = [
        {'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
         'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'},
        {'source_scenario': 'current_policies', 'label': 'es30', 'retained': 0.7,
         'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es30'},
    ]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    for spec in specs:
        df = pd.read_csv(p.erosion_stress_output_paths[spec['label']])
        expected_loss = 1 - spec['retained']
        np.testing.assert_allclose(df.erosion_provision_loss.values, expected_loss, atol=1e-12,
                                   err_msg='%s: wrong provision_loss' % spec['label'])
        assert (df.erosion_stress_from_year == spec['onset_year']).all(), \
            '%s: wrong stress_from_year' % spec['label']
        keys = df[['ENDW', 'ACTS', 'REG', 'scenario', 'year']]
        assert not keys.duplicated().any(), '%s: duplicate keys' % spec['label']


def test_missing_output_invalidates_reuse(tmp_path):
    """Deleting one stress output forces rebuild on next run."""
    specs = [
        {'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
         'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'},
        {'source_scenario': 'current_policies', 'label': 'es30', 'retained': 0.7,
         'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es30'},
    ]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    os.unlink(p.erosion_stress_output_paths['es10'])
    _run_task(p)
    assert os.path.isfile(p.erosion_stress_output_paths['es10'])
    assert os.path.isfile(p.erosion_stress_output_paths['es30'])


def test_changed_rate_invalidates_reuse(tmp_path):
    """Changing a spec's rate triggers rebuild with new metadata."""
    specs_v1 = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
                 'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p = _make_p(tmp_path, specs=specs_v1)
    _run_task(p)
    df1 = pd.read_csv(p.erosion_stress_output_paths['es10'])

    specs_v2 = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.85,
                 'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p2 = _make_p(tmp_path, specs=specs_v2)
    _run_task(p2)
    df2 = pd.read_csv(p2.erosion_stress_output_paths['es10'])
    np.testing.assert_allclose(df2.erosion_provision_loss.iloc[0], 0.15, atol=1e-10)
    np.testing.assert_allclose(df1.erosion_provision_loss.iloc[0], 0.10, atol=1e-10)


def test_changed_onset_invalidates_reuse(tmp_path):
    """Changing onset_year triggers rebuild with new metadata."""
    specs_v1 = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
                 'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p = _make_p(tmp_path, specs=specs_v1)
    _run_task(p)
    df1 = pd.read_csv(p.erosion_stress_output_paths['es10'])
    assert (df1.erosion_stress_from_year == 2030).all()

    specs_v2 = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
                 'onset_year': 2050, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p2 = _make_p(tmp_path, specs=specs_v2)
    _run_task(p2)
    df2 = pd.read_csv(p2.erosion_stress_output_paths['es10'])
    assert (df2.erosion_stress_from_year == 2050).all()


def test_noop_reuse_valid_outputs(tmp_path):
    """A second run with unchanged specs reuses: same bytes, same mtime, no grid reads."""
    specs = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
              'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    path = p.erosion_stress_output_paths['es10']
    mtime = os.path.getmtime(path)
    content = open(path, 'rb').read()
    # Second run with call counting on read_grid
    patches = _task_patches()
    for patcher in patches:
        patcher.start()
    try:
        read_grid_mock = pipeline.read_grid  # the active mock object
        read_grid_mock.reset_mock()
        pipeline.erosion_damage_shock(p)
        assert read_grid_mock.call_count == 0, \
            'read_grid called %d times during reuse' % read_grid_mock.call_count
    finally:
        for patcher in reversed(patches):
            patcher.stop()
    assert os.path.getmtime(path) == mtime, 'File mtime changed'
    assert open(path, 'rb').read() == content, 'File content changed'


def test_skipped_task_publishes_paths(tmp_path):
    """With run_this=0, stress output paths are published without creating files."""
    specs = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
              'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p = _make_p(tmp_path, specs=specs)
    p.run_this = 0
    pipeline.erosion_damage_shock(p)
    assert 'es10' in p.erosion_stress_output_paths
    assert p.erosion_stress_output_paths['es10'].endswith('erosion_interpolated_es10.csv')
    assert not os.path.isfile(p.erosion_stress_output_paths['es10'])


def test_no_specs_leaves_legacy_unchanged(tmp_path):
    """Without es_provision_specs, only legacy output is produced."""
    p = _make_p(tmp_path, specs=None)
    _run_task(p)
    assert os.path.isfile(p.erosion_shock_output_path)
    assert p.erosion_stress_output_paths == {}


def test_legacy_output_unchanged_by_specs(tmp_path):
    """Adding specs does not change the legacy erosion_interpolated.csv."""
    p_no = _make_p(tmp_path / 'no_specs', specs=None)
    _run_task(p_no)
    legacy_no = pd.read_csv(p_no.erosion_shock_output_path)

    specs = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
              'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p_yes = _make_p(tmp_path / 'with_specs', specs=specs)
    _run_task(p_yes)
    legacy_yes = pd.read_csv(p_yes.erosion_shock_output_path)
    pd.testing.assert_frame_equal(legacy_no, legacy_yes)


def test_retained_zero_through_computation(tmp_path):
    """retained=0 (full loss) runs through the pipeline; all cells become stressed-severe."""
    specs = [{'source_scenario': 'current_policies', 'label': 'es-full-loss',
              'retained': 0.0, 'onset_year': 2030,
              'clean_source': 'noclimate', 'clean_label': 'noclimate-full-loss'}]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    df = pd.read_csv(p.erosion_stress_output_paths['es-full-loss'])
    assert len(df) > 0
    # At 100% loss, stressed_soil_loss = rkls for every cell. All rkls (20,30,20) > 11,
    # so all 3 cells are stressed-severe. stressed_level = -100*0.08*3/3 = -8.
    at_2030 = df[(df.year == 2030) & (df.scenario == 'current_policies')].iloc[0]
    np.testing.assert_allclose(at_2030.damage_level_stressed, -8., atol=1e-10)
    np.testing.assert_allclose(at_2030.erosion_provision_loss, 1.0, atol=1e-12)


def test_retained_one_through_computation(tmp_path):
    """retained=1 (zero loss, control) runs through; stressed == ordinary everywhere."""
    specs = [{'source_scenario': 'current_policies', 'label': 'control',
              'retained': 1.0, 'onset_year': 2030,
              'clean_source': 'noclimate', 'clean_label': 'noclimate-control'}]
    p = _make_p(tmp_path, specs=specs)
    _run_task(p)
    df = pd.read_csv(p.erosion_stress_output_paths['control'])
    assert len(df) > 0
    np.testing.assert_allclose(df.damage_level_stressed.values, df.damage_level.values, atol=1e-10)
    np.testing.assert_allclose(df.erosion_provision_loss.values, 0.0, atol=1e-12)


def test_near_threshold_rate_not_copied_from_legacy(tmp_path):
    """A rate within 1e-12 of legacy must be recomputed; approximate matching is unsafe.

    With usle=8, rkls=23: stressed_soil_loss at loss=0.2 is exactly 11.0 (not >11, not
    severe). At loss=0.2+5e-13 it crosses to 11+7.5e-12 (severe). Copying the legacy
    would give stressed_level=0; recomputing gives -8.
    """
    near_future_usle = np.array([[8., 8.], [8., np.nan]])
    near_future_rkls = np.array([[23., 23.], [23., np.nan]])

    def near_read_grid(path, expected=None):
        name = str(path)
        geo = _get_geometry()
        if 'crop_fraction' in name and 'coverage' in name:
            return COVERAGE.copy(), geo
        elif 'crop_fraction' in name:
            return CROP.copy(), geo
        elif 'baseline_ignore_dependencies_2023' in name:
            return (BASE_USLE.copy() if 'usle' in name else BASE_RKLS.copy()), geo
        else:
            return (near_future_usle.copy() if 'usle' in name else near_future_rkls.copy()), geo

    near_retained = 0.8 - 5e-13  # loss = 0.2 + 5e-13; within 1e-12 of legacy but not equal
    specs = [{'source_scenario': 'current_policies', 'label': 'near-es20',
              'retained': near_retained, 'onset_year': 2030,
              'clean_source': 'noclimate', 'clean_label': 'noclimate-near-es20'}]
    p = _make_p(tmp_path, specs=specs)
    near_patches = [
        patch.object(pipeline, 'read_grid', side_effect=near_read_grid),
        patch.object(pipeline, 'crop_fraction', side_effect=_mock_crop_fraction),
        patch('geopandas.read_file', side_effect=lambda *a, **k: _make_boundary()),
        patch('rasterio.features.rasterize', return_value=ZONES.copy()),
        patch('importlib.metadata.version', return_value='3.15.0'),
        patch.object(pipeline.utilities, 'file_fingerprint', return_value={'sha256': 'test'}),
    ]
    for patcher in near_patches:
        patcher.start()
    try:
        pipeline.erosion_damage_shock(p)
    finally:
        for patcher in reversed(near_patches):
            patcher.stop()

    legacy = pd.read_csv(p.erosion_shock_output_path)
    stress = pd.read_csv(p.erosion_stress_output_paths['near-es20'])
    legacy_2030 = legacy[(legacy.year == 2030) & (legacy.scenario == 'current_policies')].iloc[0]
    stress_2030 = stress[(stress.year == 2030) & (stress.scenario == 'current_policies')].iloc[0]
    # Legacy (loss=0.2): stressed=11.0 everywhere, not >11 -> stressed_level=0
    np.testing.assert_allclose(legacy_2030.damage_level_stressed, 0., atol=1e-10,
                               err_msg='Legacy should have 0 stressed level (11.0 not > 11)')
    # Near-miss (loss=0.2+5e-13): stressed>11 -> all 3 severe -> stressed_level=-8
    np.testing.assert_allclose(stress_2030.damage_level_stressed, -8., atol=1e-10,
                               err_msg='Near-threshold rate must be recomputed to -8')


# ---------------------------------------------------------------------------
# Validation tests (unit: _validate_stress_specs directly)
# ---------------------------------------------------------------------------

def test_duplicate_labels_rejected():
    specs = [{'label': 'es10', 'retained': 0.9, 'onset_year': 2030,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate',
              'clean_label': 'noclimate-es10'},
             {'label': 'es10', 'retained': 0.8, 'onset_year': 2030,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate',
              'clean_label': 'noclimate-es20'}]
    with pytest.raises(ValueError, match='unique'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_onset_not_anchor_rejected():
    specs = [{'label': 'es10', 'retained': 0.9, 'onset_year': 2035,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate',
              'clean_label': 'noclimate-es10'}]
    with pytest.raises(ValueError, match='anchor'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_fractional_onset_rejected():
    specs = [{'label': 'es10', 'retained': 0.9, 'onset_year': 2030.5,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate',
              'clean_label': 'noclimate-es10'}]
    with pytest.raises(ValueError, match='integer'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_unsafe_label_rejected():
    specs = [{'label': 'es 10', 'retained': 0.9, 'onset_year': 2030,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate',
              'clean_label': 'noclimate-es10'}]
    with pytest.raises(ValueError, match='safe string'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_integer_label_rejected():
    """Label must be a string, not an integer that str() silently converts."""
    specs = [{'label': 10, 'retained': 0.9, 'onset_year': 2030,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate',
              'clean_label': 'noclimate-es10'}]
    with pytest.raises(ValueError, match='safe string'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_rate_out_of_range_rejected():
    for bad in (-0.1, 1.5):
        specs = [{'label': 'x', 'retained': bad, 'onset_year': 2030,
                  'source_scenario': 'current_policies', 'clean_source': 'noclimate',
                  'clean_label': 'noclimate-x'}]
        with pytest.raises(ValueError, match='retained'):
            pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_retained_endpoints_valid():
    """Both retained=0 (full loss) and retained=1 (control) pass validation."""
    for r in (0.0, 1.0):
        specs = [{'label': 'endpoint', 'retained': r, 'onset_year': 2030,
                  'source_scenario': 'current_policies', 'clean_source': 'noclimate',
                  'clean_label': 'noclimate-endpoint'}]
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_identical_rates_different_onset_allowed():
    """Same rate with different onset is valid."""
    specs = [
        {'label': 'es20-early', 'retained': 0.8, 'onset_year': 2030,
         'source_scenario': 'current_policies', 'clean_source': 'noclimate',
         'clean_label': 'noclimate-es20-early'},
        {'label': 'es20-late', 'retained': 0.8, 'onset_year': 2050,
         'source_scenario': 'current_policies', 'clean_source': 'noclimate',
         'clean_label': 'noclimate-es20-late'},
    ]
    pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_missing_source_scenario_rejected():
    specs = [{'label': 'es10', 'retained': 0.9, 'onset_year': 2030,
              'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    with pytest.raises(ValueError, match='source_scenario'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_missing_clean_source_rejected():
    specs = [{'label': 'es10', 'retained': 0.9, 'onset_year': 2030,
              'source_scenario': 'current_policies', 'clean_label': 'noclimate-es10'}]
    with pytest.raises(ValueError, match='clean_source'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_missing_clean_label_rejected():
    specs = [{'label': 'es10', 'retained': 0.9, 'onset_year': 2030,
              'source_scenario': 'current_policies', 'clean_source': 'noclimate'}]
    with pytest.raises(ValueError, match='clean_label'):
        pipeline._validate_stress_specs(specs, [2030, 2050], SCENARIOS)


def test_nonexistent_source_scenario_rejected_by_task(tmp_path):
    """A nonempty but nonexistent source_scenario is caught by the real task."""
    specs = [{'source_scenario': 'nonexistent_policy', 'label': 'es10', 'retained': 0.9,
              'onset_year': 2030, 'clean_source': 'noclimate', 'clean_label': 'noclimate-es10'}]
    p = _make_p(tmp_path, specs=specs)
    with pytest.raises(ValueError, match='source_scenario.*not among'):
        _run_task(p)


def test_nonexistent_clean_source_rejected_by_task(tmp_path):
    """A nonempty but nonexistent clean_source is caught by the real task."""
    specs = [{'source_scenario': 'current_policies', 'label': 'es10', 'retained': 0.9,
              'onset_year': 2030, 'clean_source': 'nonexistent_clean', 'clean_label': 'nc-es10'}]
    p = _make_p(tmp_path, specs=specs)
    with pytest.raises(ValueError, match='clean_source.*not among'):
        _run_task(p)
