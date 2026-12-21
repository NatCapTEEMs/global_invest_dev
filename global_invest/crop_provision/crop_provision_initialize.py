
from global_invest.crop_provision import crop_provision_tasks

def build_gep_service_calculation_task_tree(p, parent=None):
    """GEP calculation tree: the two tasks on the earlier basis, whose per-crop table erosion and
    agricultural water supply read, then the published account. crop_accounts comes last because it
    takes over the registered result names."""
    p.crop_provision_gep_calculation_task = p.add_task(crop_provision_tasks.gep_calculation)
    p.crop_subsistence_gep_task = p.add_task(crop_provision_tasks.crop_subsistence_gep)
    p.crop_accounts_task = p.add_task(crop_provision_tasks.crop_accounts)
    return p

def build_gep_service_task_tree(p, parent=None):
    """Build the default GEP task tree: the calculation tree, then the results report."""
    p = build_gep_service_calculation_task_tree(p, parent=parent)
    p.crop_provision_gep_result_task = p.add_task(crop_provision_tasks.gep_result) 
    return p

    
def build_gep_task_tree(p):
    """Build the full task tree: preprocess, the calculations, results report and results distribution.

    Kept for the same builder set the other services define. No run file calls it.
    """
    p.crop_provision_gep_preprocess_task = p.add_task(crop_provision_tasks.gep_preprocess)  
    p.crop_provision_gep_calculation_task = p.add_task(crop_provision_tasks.gep_calculation)  
    p.crop_subsistence_gep_task = p.add_task(crop_provision_tasks.crop_subsistence_gep)
    p.crop_accounts_task = p.add_task(crop_provision_tasks.crop_accounts)
    p.crop_provision_gep_result_task = p.add_task(crop_provision_tasks.gep_result)   
    p.crop_provision_gep_results_distribution_task = p.add_task(crop_provision_tasks.gep_results_distribution)      
    return p
    
