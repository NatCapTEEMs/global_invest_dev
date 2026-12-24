from global_invest.groundwater_recharge import groundwater_recharge_tasks


def build_gep_service_calculation_task_tree(p):
    """Build the three-component groundwater calculation task tree.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        hazelbean.ProjectFlow: The configured project.
    """
    p.groundwater_recharge_gep_calculation_task = p.add_task(
        groundwater_recharge_tasks.gep_calculation
    )
    p.groundwater_recharge_ag_attribution_task = p.add_task(
        groundwater_recharge_tasks.agricultural_recharge_attribution_calculation
    )
    p.groundwater_recharge_municipal_attribution_task = p.add_task(
        groundwater_recharge_tasks.municipal_recharge_attribution_calculation
    )
    return p


def build_gep_service_task_tree(p):
    """Build the default GEP task tree: all three calculations then the results report.

    Args:
        p (hazelbean.ProjectFlow): Project carrying configuration and task-owned paths.

    Returns:
        hazelbean.ProjectFlow: The configured project.
    """
    p = build_gep_service_calculation_task_tree(p)
    p.groundwater_recharge_gep_result_task = p.add_task(groundwater_recharge_tasks.gep_result)
    return p
