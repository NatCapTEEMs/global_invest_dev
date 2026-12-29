"""Run the selected local-climate-regulation account and its report.

The imported_final basis retains the author table for comparison. The written_method
basis prices the library calculation using its saved regression and city-month data,
with explicit population gaps and source-quality exclusions. Configure the selected
basis and inputs in es_parameters; partial coverage is retained in the report.
"""
import hazelbean as hb

from global_invest.local_climate_regulation import local_climate_regulation_initialize


def build_task_tree(p):
    # This project's task tree: delegates unchanged to the shared library builder.
    local_climate_regulation_initialize.build_gep_service_task_tree(p)


def run_project(p):

    # Every task publishes its own inputs (publish_inputs in the tasks module): no setup call.
    build_task_tree(p)

    p.skip_tasks(p.tasks_to_skip)

    hb.log('Created ProjectFlow object at ' + p.project_dir + '\n    from script ' + p.calling_script)
    p.execute()

    return p


if __name__ == '__main__':

    # Create ProjectFlow object
    p = hb.ProjectFlow(project_name='gep_local_climate_regulation', run_mode='check')

    # Run the project
    run_project(p)

    result = 'Done!'
