"""add_pollination_tasks grafts the zone-sector table only when a project opts in."""
import pytest

import hazelbean as hb
from global_invest.pollination import pollination_initialize


def _parent():
    pass


def _children(tmp_path, dynamic, enabled):
    p = hb.ProjectFlow(project_dir=str(tmp_path / 'project'), run_mode='check')
    p.dynamic_es = ['pollination'] if dynamic else []
    if enabled is not None:
        p.pollination_zone_sector_values_enabled = enabled
    parent = p.add_task(_parent)
    pollination_initialize.add_pollination_tasks(p, parent=parent)
    return p, [task.name for task in parent.children]


@pytest.mark.parametrize('dynamic, shock', [(False, 'pollination_shock_static'), (True, 'pollination_shock')])
def test_enabled_grafts_the_table_before_the_shock(tmp_path, dynamic, shock):
    p, names = _children(tmp_path, dynamic, True)
    assert names == ['pollination_zone_sector_values', shock]
    task = p.pollination_zone_sector_values_task
    assert task.skip_existing == 0 and task.run == 1


@pytest.mark.parametrize('enabled', [None, False, 'true', 1])
@pytest.mark.parametrize('dynamic, shock', [(False, 'pollination_shock_static'), (True, 'pollination_shock')])
def test_anything_but_true_leaves_the_tree_unchanged(tmp_path, dynamic, shock, enabled):
    p, names = _children(tmp_path, dynamic, enabled)
    assert names == [shock]
    assert not hasattr(p, 'pollination_zone_sector_values_task')
