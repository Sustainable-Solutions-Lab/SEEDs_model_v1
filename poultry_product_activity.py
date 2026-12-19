"""Keep physical egg activity separate from the food-product model boundary.

All eggs cost feed, including hatching, damaged and own-consumed eggs. This
module audits that activity without modifying a trade model's production. An
egg-only budget is deliberately a partial lower bound, never whole-flock proof.
"""
import numpy as np
import pandas as pd


def audit_egg_activity(activities, coefficients):
    """Audit explicit, disjoint activity and species-specific coefficient rows.

    ``statistical_egg_t`` covers all eggs produced; ``mapped_food_egg_t`` is the
    part explicitly represented by the current model mapping, not an assertion
    about national food consumption. Source and target species may differ only
    when a nonempty transfer rationale is supplied. Retained energy is a physical
    energy floor, not a measured metabolizable-energy requirement.
    """
    keys=['M49_Country_Code','year','component']
    required=keys+['species','group','statistical_egg_t','mapped_food_egg_t',
                   'statistical_scope','food_scope_status','source_id']
    c_required=['species','coefficient_MJ_per_kg','energy_basis','source_species',
                'coefficient_source_id','transfer_rationale']
    a=activities.copy();c=coefficients.copy()
    if a.empty or not set(required).issubset(a) or not set(c_required).issubset(c):
        raise ValueError('Complete egg activities and coefficient provenance are required')
    if a.duplicated(keys).any() or c.duplicated('species').any():
        raise ValueError('Duplicate egg activity or coefficient would double count energy')
    for name in ['source_id','statistical_scope','food_scope_status','species','group']:
        if a[name].isna().any() or a[name].astype(str).str.strip().eq('').any():
            raise ValueError('Missing physical activity scope or provenance')
    v=a[['statistical_egg_t','mapped_food_egg_t']].to_numpy(float)
    if (~np.isfinite(v)|(v<0)).any() or (v[:,1]>v[:,0]+1e-9).any():
        raise ValueError('Invalid physical egg quantities or mapped subset')
    if not a.statistical_scope.eq('all_produced_including_hatching_loss_own_use').all():
        raise ValueError('Full physical egg production scope must be explicit')
    a=a.merge(c[c_required],on='species',how='left',validate='many_to_one')
    for name in ['coefficient_source_id','source_species']:
        if a[name].isna().any() or a[name].astype(str).str.strip().eq('').any():
            raise ValueError('Missing species-specific egg energy coefficient')
    coeff=pd.to_numeric(a.coefficient_MJ_per_kg,errors='coerce').to_numpy()
    if (~np.isfinite(coeff)|(coeff<=0)).any():
        raise ValueError('Invalid egg energy coefficient')
    if not a.energy_basis.isin(['metabolizable','retained_energy_lower_bound']).all():
        raise ValueError('Unknown egg energy basis')
    transferred=a.species.ne(a.source_species)
    reason=a.transfer_rationale.fillna('').astype(str).str.strip()
    if (transferred&reason.eq('')).any():
        raise ValueError('Cross-species energy transfer requires explicit rationale')
    a['coefficient_transferred']=transferred
    a['physical_activity_outside_food_mapping_t']=a.statistical_egg_t-a.mapped_food_egg_t
    a['egg_energy_lower_MJ']=a.statistical_egg_t*1000*coeff
    a['unmapped_egg_energy_lower_MJ']=a.physical_activity_outside_food_mapping_t*1000*coeff
    a['coverage']='partial_group_lower_bound'
    a['food_model_mutated']=False
    a['whole_flock_validated']=False
    a['audit_status']=np.where(transferred,'explicit_species_transfer_sensitivity',
        np.where(a.energy_basis.eq('metabolizable'),'egg_energy_only','retained_energy_floor_only'))
    return a


def egg_only_absolute_bounds(audit):
    """Produce additive group lower bounds without replacing diet screening.

    Each group is an accounting allocation, not a second physical flock. The
    caller must not add these again to a full energy budget that already includes
    the same eggs. Cross-species transfers remain visible in the evidence.
    """
    required=['M49_Country_Code','year','component','group','egg_energy_lower_MJ',
              'coverage','source_id','coefficient_source_id','audit_status']
    if not set(required).issubset(audit) or audit.empty:
        raise ValueError('Validated egg audit is required')
    if audit.duplicated(['M49_Country_Code','year','component']).any():
        raise ValueError('Duplicate physical egg activity')
    if not audit.coverage.eq('partial_group_lower_bound').all():
        raise ValueError('An egg-only budget cannot certify a whole group')
    values=audit.egg_energy_lower_MJ.to_numpy(float)
    if (~np.isfinite(values)|(values<0)).any():raise ValueError('Invalid audited egg energy')
    rows=[]
    for (country,year,group),g in audit.groupby(['M49_Country_Code','year','group'],sort=True):
        rows.append(dict(M49_Country_Code=country,year=year,group=group,
            lower_MJ=float(g.egg_energy_lower_MJ.sum()),upper_MJ=np.inf,
            coverage='partial_group_lower_bound',
            source_id=';'.join(sorted(set(g.source_id.astype(str))|set(g.coefficient_source_id.astype(str)))),
            components=';'.join(g.component),audit_status=';'.join(sorted(set(g.audit_status))),
            excluded_costs='maintenance;growth;replacement;breeders_except_recorded_eggs'))
    return pd.DataFrame(rows)
