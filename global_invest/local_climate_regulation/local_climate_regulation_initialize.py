"""Local-climate-regulation wiring: GEP task trees (global_invest module layout)."""
from global_invest.local_climate_regulation import local_climate_regulation_tasks


def build_gep_service_calculation_task_tree(p):
    """GEP calculation tree. The three raster and gradient tasks do nothing unless
    local_climate_regulation_account_basis is written_method, so the tree is the same for both bases."""
    p.local_climate_regulation_cooling_by_urban_area_task = p.add_task(local_climate_regulation_tasks.cooling_by_urban_area)
    p.local_climate_regulation_country_month_temperature_task = p.add_task(local_climate_regulation_tasks.country_month_temperature)
    p.local_climate_regulation_cooling_gradient_task = p.add_task(local_climate_regulation_tasks.cooling_gradient)
    p.gep_calculation_task = p.add_task(local_climate_regulation_tasks.gep_calculation)
    return p


def build_gep_service_task_tree(p):
    """Full GEP run: the calculation plus the results/report task."""
    p = build_gep_service_calculation_task_tree(p)
    p.local_climate_regulation_gep_result_task = p.add_task(local_climate_regulation_tasks.gep_result)
    return p
