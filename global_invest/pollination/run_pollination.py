"""Full pollination GEP run: value-raster summarize -> per-country valuation -> results report.

Thin runner: builds ONE tree and executes it. Inputs are published by each task itself
(publish_inputs in the tasks module); base_data_dir is
resolved by ProjectFlow (default / machine.env), never hardcoded here. The ES-shock runner is
run_pollination_shock.py -- a separate tree, a separate thin runner, no mode switch.
"""
import hazelbean as hb

from global_invest.pollination import pollination_initialize

def build_task_tree(p):
    # This project's task tree: delegates unchanged to the shared library builder.
    pollination_initialize.build_gep_service_task_tree(p)


def run_project(p):

    # Every task publishes its own inputs (publish_inputs in the tasks module): no setup call.
    build_task_tree(p)

    p.skip_tasks(p.tasks_to_skip)

    hb.log('Created ProjectFlow object at ' + p.project_dir + '\n    from script ' + p.calling_script)
    p.execute()

    return p


if __name__ == '__main__':

    # Create ProjectFlow object. This folder is the account's version: the November 2026 price filters and the
    # cropland rental rate. projects/gep_pollination itself holds the October 2026 gross results that other work
    # cites, so it is neither read nor written. Where this folder is empty, the whole account is built in it.
    p = hb.ProjectFlow(project_name='gep_pollination/versions/rental_rate_20261218', run_mode='check')

    # Once the gross value rasters are in the folder, a run starts from them instead of rebuilding them.
    p.tasks_to_skip = pollination_initialize.tasks_before_finished_gross_value(p)

    # Run the project
    run_project(p)

    result = 'Done!'
