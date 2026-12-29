"""The erosion damage coefficient (p.erosion_damage_alpha) through the real erosion_damage_shock task.

Why: a coefficient sensitivity is only usable if the reference 0.08 run is unchanged byte for byte, every
output the coefficient touches (ordinary and stressed, every stress spec) follows it, a bad value is refused
before any work, and a changed coefficient can never reuse outputs computed with another one. The task runs on
the tiny mocked grids of test_erosion_multi_stress; no maps or solves.

PINNED_GLOBAL_INVEST_ROOT, when set, names a package root holding the pinned (unpatched) global_invest, against
which the default run is compared byte for byte.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from global_invest.erosion import erosion_damage_pipeline as pipeline
from global_invest_tests import test_erosion_multi_stress as harness

LEVEL_COLUMNS = ['shock_pct', 'damage_level_base', 'damage_level', 'damage_level_stressed']
KEYS = ['ENDW', 'ACTS', 'REG', 'scenario', 'year']


def run(tmp_path, alpha=None):
    p = harness._make_p(tmp_path, specs=harness._std_specs())
    if alpha is not None:
        p.erosion_damage_alpha = alpha
    harness._run_task(p)
    return p


def outputs(p):
    paths = {'reference': p.erosion_shock_output_path, **p.erosion_stress_output_paths}
    return {label: pd.read_csv(path).sort_values(KEYS).reset_index(drop=True) for label, path in paths.items()}


def output_bytes(p):
    work = Path(p.cur_dir)
    paths = [p.erosion_shock_output_path, *p.erosion_stress_output_paths.values(),
             work / 'damage_signature.json', work / 'stress_signature.json', work / 'damage_coverage.csv']
    return {Path(path).name: Path(path).read_bytes() for path in paths}


def test_default_and_explicit_reference_coefficient_are_byte_identical(tmp_path):
    default = output_bytes(run(tmp_path / 'default'))
    explicit = output_bytes(run(tmp_path / 'explicit', alpha=0.08))
    assert default.keys() == explicit.keys()
    for name in default:
        if name.endswith('.json'):     # the signature records the run's own input paths; compare the settings
            a, b = json.loads(default[name]), json.loads(explicit[name])
            assert a['settings'] == b['settings']
        else:
            assert default[name] == explicit[name], name
    frame = pd.read_csv(tmp_path / 'default' / 'es_shocks' / 'erosion_interpolated.csv')
    assert 'erosion_damage_alpha' not in frame.columns
    assert frame.erosion_accounting.eq('damage_area_8pct_v1').all()


PRODUCE = '''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from global_invest_tests import test_erosion_multi_stress as harness
p = harness._make_p(Path(sys.argv[2]), specs=harness._std_specs())
harness._run_task(p)
work = Path(p.cur_dir)
paths = [p.erosion_shock_output_path, *p.erosion_stress_output_paths.values(),
         work / 'damage_signature.json', work / 'stress_signature.json', work / 'damage_coverage.csv']
root = str(Path(sys.argv[1]).resolve())
def content(x):
    data = Path(x).read_bytes()
    if str(x).endswith('.json'):            # signatures name each package's own module files: normalise that root only
        return data.decode().replace(root, '<PACKAGE_ROOT>')
    return data.hex()
print(json.dumps({Path(x).name: content(x) for x in paths}))
'''


@pytest.mark.skipif(not os.environ.get('PINNED_GLOBAL_INVEST_ROOT'), reason='set PINNED_GLOBAL_INVEST_ROOT')
def test_default_matches_the_pinned_task_byte_for_byte(tmp_path):
    candidate_root = str(Path(__file__).resolve().parents[1])
    results = {}
    for name, root in (('pinned', os.environ['PINNED_GLOBAL_INVEST_ROOT']), ('candidate', candidate_root)):
        work = tmp_path / 'same_place'          # the same path for both, so the signatures' input paths agree
        subprocess.run(['rm', '-rf', str(work)], check=True)
        done = subprocess.run([sys.executable, '-B', '-c', PRODUCE, root, str(work)], capture_output=True, text=True,
                              env=dict(os.environ, PYTHONPATH=''))
        assert done.returncode == 0, done.stderr[-2000:]
        results[name] = json.loads(done.stdout.strip().splitlines()[-1])
    assert results['pinned'] == results['candidate']


@pytest.mark.parametrize('alpha', [0.04, 0.12])
def test_ordinary_and_stressed_rows_of_every_spec_follow_the_declared_coefficient(tmp_path, alpha):
    reference = outputs(run(tmp_path / 'reference'))
    variant_p = run(tmp_path / 'variant', alpha=alpha)
    variant = outputs(variant_p)
    assert variant.keys() == reference.keys() == {'reference', 'es10', 'es20', 'es30'}
    label = pipeline.damage_accounting(alpha)
    assert label != 'damage_area_8pct_v1'
    for name, frame in variant.items():
        ref = reference[name]
        assert frame[KEYS].equals(ref[KEYS])
        assert frame.erosion_accounting.eq(label).all() and frame.erosion_damage_alpha.eq(alpha).all()
        for column in LEVEL_COLUMNS:
            np.testing.assert_allclose(frame[column], alpha / 0.08 * ref[column], rtol=1e-12, atol=1e-12)
        assert frame.damage_level_stressed.min() >= -100 * alpha - 1e-10
    # The stressed levels are exercised and differ by spec: the coefficient reaches all three.
    stressed = {name: variant[name].damage_level_stressed.min() for name in ('es10', 'es20', 'es30')}
    assert stressed['es10'] > stressed['es20'] > stressed['es30']
    assert np.isclose(stressed['es30'], -100 * alpha)
    for name in ('damage_signature.json', 'stress_signature.json'):
        settings = json.loads((Path(variant_p.cur_dir) / name).read_text())['settings']
        assert settings['alpha'] == alpha and settings['accounting'] == label


def test_zero_coefficient_gives_zero_damage_everywhere(tmp_path):
    for frame in outputs(run(tmp_path, alpha=0.0)).values():
        for column in LEVEL_COLUMNS:
            assert (frame[column] == 0).all(), column
        assert frame.erosion_damage_alpha.eq(0.0).all()


@pytest.mark.parametrize('bad', [math.nan, -0.01, 1.01, math.inf, 'abc'])
def test_invalid_coefficients_are_refused_before_any_output(tmp_path, bad):
    with pytest.raises(ValueError):
        run(tmp_path, alpha=bad)
    assert not any((tmp_path / 'es_shocks').iterdir())


def test_a_changed_coefficient_in_the_same_folder_recomputes_every_output(tmp_path):
    p = run(tmp_path)
    before = output_bytes(p)
    reference = outputs(p)
    p.erosion_damage_alpha = 0.12
    harness._run_task(p)                     # same folder, same p: the signatures must force recomputation
    after = output_bytes(p)
    variant = outputs(p)
    for name in before:
        assert after[name] != before[name], '%s was reused across a coefficient change' % name
    for name, frame in variant.items():
        np.testing.assert_allclose(frame.shock_pct, 1.5 * reference[name].shock_pct, rtol=1e-12, atol=1e-12)
    p.erosion_damage_alpha = 0.08            # and back: the reference is recomputed, not left at 0.12
    harness._run_task(p)
    assert output_bytes(p) == before
