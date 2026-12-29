"""Unit tests for the shared utilities.

These cover the parts every service depends on, where a defect is invisible in any one service's
tests because each one sees only its own configuration.
"""
import os

import pandas as pd
import pytest

from global_invest import utilities


def _write(path, records):
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def test_the_project_copy_takes_rows_columns_and_blanks_the_template_is_ahead_on(tmp_path):
    # Seeding copies a definitions CSV only when it is absent, so a copy made before a key was
    # added shadows the template forever. All three ways the template can be ahead are filled.
    template = _write(tmp_path / 't.csv',
                      [{'service': 'a', 'parameter': 'p1', 'value': 'TPL', 'note': 'n1'},
                       {'service': 'a', 'parameter': 'p2', 'value': 'TPL2', 'note': 'n2'}])
    local = _write(tmp_path / 'l.csv', [{'service': 'a', 'parameter': 'p1', 'value': ''}])

    utilities.add_rows_missing_from_template(str(local), str(template),
                                             ['service', 'parameter'], log=lambda *a: None)

    out = pd.read_csv(local).set_index('parameter')
    assert list(out.index) == ['p1', 'p2']          # the absent row was appended
    assert 'note' in out.columns                    # the absent column was added
    assert out.at['p1', 'value'] == 'TPL'           # the blank cell was filled
    assert out.at['p1', 'note'] == 'n1'


def test_a_value_the_machine_has_set_is_never_overwritten(tmp_path):
    # Machine-specific settings ship blank in the template and are filled in the project's copy.
    # Syncing the schema must not reach into them, or a run would silently use another machine's
    # ssh host or drive path.
    template = _write(tmp_path / 't.csv',
                      [{'service': 'flood', 'parameter': 'vm_ssh_host', 'value': ''},
                       {'service': 'flood', 'parameter': 'gempack_dir', 'value': ''}])
    local = _write(tmp_path / 'l.csv',
                   [{'service': 'flood', 'parameter': 'vm_ssh_host', 'value': 'user@192.168.64.2'},
                    {'service': 'flood', 'parameter': 'gempack_dir', 'value': 'C:\\GP'}])
    before = open(local).read()

    utilities.add_rows_missing_from_template(str(local), str(template),
                                             ['service', 'parameter'], log=lambda *a: None)

    assert open(local).read() == before             # nothing to do, so nothing written


def test_a_template_value_does_not_replace_a_different_local_one(tmp_path):
    """The template's value is a default, not an instruction: a copy that answers differently keeps
    its answer, because that is the whole reason the copy exists."""
    template = _write(tmp_path / 't.csv',
                      [{'service': 'a', 'parameter': 'p1', 'value': 'from_template'}])
    local = _write(tmp_path / 'l.csv',
                   [{'service': 'a', 'parameter': 'p1', 'value': 'set_on_this_machine'}])

    utilities.add_rows_missing_from_template(str(local), str(template),
                                             ['service', 'parameter'], log=lambda *a: None)

    assert pd.read_csv(local).at[0, 'value'] == 'set_on_this_machine'


def test_a_missing_file_on_either_side_is_left_alone(tmp_path):
    """A project without the copy yet is seeded elsewhere; this step has nothing to add to it."""
    template = _write(tmp_path / 't.csv', [{'service': 'a', 'parameter': 'p1', 'value': 'x'}])
    absent = tmp_path / 'nothing_here.csv'
    utilities.add_rows_missing_from_template(str(absent), str(template),
                                             ['service', 'parameter'], log=lambda *a: None)
    assert not os.path.exists(absent)


def test_writing_identical_content_does_not_touch_the_file(tmp_path):
    """Reuse downstream is decided on size and mtime, so a task that rewrites an unchanged file
    tells everything after it that its input moved. Flood's Section C did exactly that and cost
    Section D a full recompute of 250 countries on every run."""
    import time

    path = tmp_path / 'x.csv'
    frame = pd.DataFrame([{'a': 1, 'b': 'x'}, {'a': 2, 'b': 'y'}])

    utilities.write_csv(frame, str(path))
    first = os.stat(path).st_mtime_ns
    time.sleep(1.1)
    utilities.write_csv(frame, str(path))

    assert os.stat(path).st_mtime_ns == first          # same bytes, file untouched


def test_writing_changed_content_still_writes(tmp_path):
    """The skip must not swallow a real change, which would be far worse than a needless rerun."""
    import time

    path = tmp_path / 'x.csv'
    utilities.write_csv(pd.DataFrame([{'a': 1}]), str(path))
    before = os.stat(path).st_mtime_ns
    time.sleep(1.1)
    utilities.write_csv(pd.DataFrame([{'a': 9}]), str(path))

    assert os.stat(path).st_mtime_ns != before
    assert pd.read_csv(path)['a'].tolist() == [9]


def test_a_fingerprint_survives_a_touch(tmp_path):
    """The question reuse asks is whether the bytes changed, not whether the file was written. A
    restore from backup, an rsync without --times, or a task rewriting its own unchanged output all
    move the mtime and none of them is a reason to redo the work that read it."""
    import time

    path = tmp_path / 'raster.bin'
    path.write_bytes(b'some staged input')
    before = utilities.file_fingerprint(str(path))

    time.sleep(1.1)
    os.utime(path, None)                                  # touched, not changed
    assert utilities.file_fingerprint(str(path)) == before

    path.write_bytes(b'a different input')
    assert utilities.file_fingerprint(str(path)) != before


def test_size_and_mtime_remain_available_for_a_file_too_big_to_read(tmp_path):
    """Hashing is cheap against a false rebuild, but not against every possible caller, so the old
    behaviour stays reachable and says so at the call site."""
    path = tmp_path / 'huge.bin'
    path.write_bytes(b'x' * 32)
    cheap = utilities.file_fingerprint(str(path), content=False)
    assert 'sha256' not in cheap and 'mtime' in cheap


def test_plot_gep_choropleth_refuses_unmapped_r264_and_maps_via_correspondence(tmp_path):
    """Incompatible ee_r264_id geometry without correspondence must raise ValueError rather than
    silently joining ee_r264_id to iso3_r250_id; explicit correspondence and canonical r250 both plot."""
    gpd = pytest.importorskip('geopandas')
    from shapely.geometry import box

    # ee_r264_id=10 collides numerically with Antarctica (iso3_r250_id=10) if joined directly,
    # whereas correspondence maps ee_r264_id=10 -> iso3_r250_id=840 (USA).
    r264_only = gpd.GeoDataFrame({'ee_r264_id': [10]}, geometry=[box(0, 0, 1, 1)], crs='EPSG:4326')
    r264_path = tmp_path / 'ee_r264_test.gpkg'
    r264_only.to_file(r264_path, driver='GPKG')

    df = pd.DataFrame({'iso3_r250_id': [840], 'test_gep': [1_000_000.0]})
    out_png = tmp_path / 'map.png'

    with pytest.raises(ValueError, match='refusing to join ee_r264_id directly'):
        utilities.plot_gep_choropleth(df, 'test_gep', str(r264_path), str(out_png))
    assert not out_png.exists()

    # Sibling ee_r264_correspondence.csv enables explicit safe mapping.
    corr_path = tmp_path / 'ee_r264_correspondence.csv'
    pd.DataFrame({'ee_r264_id': [10], 'iso3_r250_id': [840]}).to_csv(corr_path, index=False)
    result = utilities.plot_gep_choropleth(df, 'test_gep', str(r264_path), str(out_png))
    assert result == str(out_png) and out_png.exists() and out_png.stat().st_size > 0

    # Canonical r250 geometry with iso3_r250_id plots directly without correspondence.
    r250 = gpd.GeoDataFrame({'iso3_r250_id': [840]}, geometry=[box(0, 0, 1, 1)], crs='EPSG:4326')
    r250_path = tmp_path / 'r250_test.gpkg'
    r250.to_file(r250_path, driver='GPKG')
    out_png2 = tmp_path / 'map_r250.png'
    result2 = utilities.plot_gep_choropleth(df, 'test_gep', str(r250_path), str(out_png2))
    assert result2 == str(out_png2) and out_png2.exists() and out_png2.stat().st_size > 0

    # Geometry with neither ID column raises ValueError.
    bad = gpd.GeoDataFrame({'other_id': [840]}, geometry=[box(0, 0, 1, 1)], crs='EPSG:4326')
    bad_path = tmp_path / 'bad.gpkg'
    bad.to_file(bad_path, driver='GPKG')
    with pytest.raises(ValueError, match='neither iso3_r250_id nor ee_r264_id'):
        utilities.plot_gep_choropleth(df, 'test_gep', str(bad_path), str(tmp_path / 'bad.png'))


def test_plot_gep_choropleth_renders_signed_diverging_map_with_distinct_zero_and_missing(tmp_path, monkeypatch):
    """When negative values exist, plot_gep_choropleth uses a signed diverging scale (including
    negative-only inputs), renders distinct zero and missing polygons, and never mutates the input."""
    gpd = pytest.importorskip('geopandas')
    from shapely.geometry import box
    from matplotlib.colors import SymLogNorm, to_rgba

    displays = []
    savefig = utilities.plt.savefig

    def capture_display(*args, **kwargs):
        figure = utilities.plt.gcf()
        axes = figure.axes[0]
        displays.append((axes.collections, [t.get_text() for t in axes.get_legend().get_texts()],
                         figure.axes[1].get_ylabel()))
        return savefig(*args, **kwargs)

    monkeypatch.setattr(utilities.plt, 'savefig', capture_display)

    geom = gpd.GeoDataFrame(
        {'iso3_r250_id': [840, 76, 156, 56, 10]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1), box(3, 0, 4, 1), box(4, 0, 5, 1)],
        crs='EPSG:4326',
    )
    geom_path = tmp_path / 'signed_r250.gpkg'
    geom.to_file(geom_path, driver='GPKG')

    df = pd.DataFrame({
        'iso3_r250_id': [840, 76, 156, 56, 10],
        'fire_protection_gep': [-187_311_000.0, -571_002_900.0, 256_648_700.0, 0.0, float('nan')],
    })
    df_copy = df.copy(deep=True)
    out_png = tmp_path / 'signed_map.png'
    res = utilities.plot_gep_choropleth(df, 'fire_protection_gep', str(geom_path), str(out_png),
                                      label='Value (2023 USD)')
    assert res == str(out_png) and out_png.exists() and out_png.stat().st_size > 0
    pd.testing.assert_frame_equal(df, df_copy)
    collections, legend, axis_label = displays[0]
    assert tuple(collections[0].get_facecolors()[0]) == to_rgba('#cccccc')
    assert tuple(collections[1].get_facecolors()[0]) == to_rgba('#ffffff')
    signed = next(c for c in collections if isinstance(c.norm, SymLogNorm))
    assert sorted(signed.get_array().tolist()) == [-571_002_900.0, -187_311_000.0, 256_648_700.0]
    assert signed.norm(-1e6) < signed.norm(0) < signed.norm(1e6)
    assert legend == ['Zero', 'Missing / no data']
    assert '2023 USD' in axis_label and '2019' not in axis_label

    # All-negative table also renders instead of returning None.
    neg_only = pd.DataFrame({'iso3_r250_id': [840, 76], 'fire_protection_gep': [-1e6, -5e8]})
    out_neg = tmp_path / 'neg_only.png'
    res_neg = utilities.plot_gep_choropleth(neg_only, 'fire_protection_gep', str(geom_path), str(out_neg))
    assert res_neg == str(out_neg) and out_neg.exists() and out_neg.stat().st_size > 0
