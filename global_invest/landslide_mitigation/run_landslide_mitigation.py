"""Landslide-mitigation GEP run: the authors' v0.3.0 country table (m-braaksma/landslide_mitigation),
valued and reported. Thin runner: one tree, executed."""
import hazelbean as hb

from global_invest.landslide_mitigation import landslide_mitigation_initialize

def build_task_tree(p):
    # This project's task tree: delegates unchanged to the shared library builder.
    landslide_mitigation_initialize.build_gep_service_task_tree(p)


def run_project(p):

    # Every task publishes its own inputs (publish_inputs in the tasks module): no setup call.
    build_task_tree(p)

    p.skip_tasks(p.tasks_to_skip)

    hb.log('Created ProjectFlow object at ' + p.project_dir + '\n    from script ' + p.calling_script)
    p.execute()

    return p


if __name__ == '__main__':

    # Create ProjectFlow object. This folder is the account's version: deaths, buildings and roads, at
    # the authors' median age. projects/gep_landslide_mitigation holds the earlier deaths-only results
    # and versions/three_components_20261218 the 75th-percentile age, so neither is read nor written.
    p = hb.ProjectFlow(project_name='gep_landslide_mitigation/versions/median_age_20261218', run_mode='check')

    # Run the project
    run_project(p)

    result = 'Done!'
