"""Auditable, finite-resource calibration of estimated feed recipes.

This is an input preparation tool, not a physiological ration validator.
Callers must provide compatible ingredients, nutrient coefficients and explicit
nutrient bounds. No missing supply is treated as an observed zero, no supply is
inferred from demand, and an infeasible result never becomes a candidate diet.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog


def calibrate_recipe(prior, options, capacities, nutrient_bounds, *, extra_limits=None,
                     resource_shortfall_diagnostic=False):
    """Minimize absolute DM changes subject to shared caps and fixed group DMI.

    Inputs are one country's one compatible material class. ``group`` denotes
    an animal account; ``item`` a material; ``pool`` a physical resource shared
    by all animals/material aliases. Options contain nutrient columns in units
    per kg DM. Bounds contain group, nutrient, lower, upper (per-kg-DM means).
    Extra limits have constraint, item, coefficient and limit; coefficients
    multiply annual kg DM, enabling independent land and other resource caps.
    Missing capacities make a material ineligible, not a zero observation.
    ``resource_shortfall_diagnostic`` first minimizes explicit resource deficits,
    then recipe changes. It never relaxes DMI, nutrients, or extra land limits.
    Any deficit keeps success false and candidate None; the separate
    diagnostic_diet is for identifying repairs, never a publishable recipe.
    """
    key = ['group', 'item']
    p, o, c, nb = (x.copy() for x in (prior, options, capacities, nutrient_bounds))
    for frame, keys, label in [(p,key,'prior'),(o,key,'options'),
                                (c,['pool'],'capacities'),(nb,['group','nutrient'],'nutrient bounds')]:
        if frame.duplicated(keys).any():
            raise ValueError('Duplicate ' + label)
        if frame[keys].isna().any().any():
            raise ValueError('Missing key in ' + label)
    if p.empty or (~np.isfinite(p.dm_kg) | p.dm_kg.lt(0)).any():
        raise ValueError('Prior DM must be finite and nonnegative')
    if (~np.isfinite(c.capacity_dm_kg) | c.capacity_dm_kg.lt(0)).any():
        raise ValueError('Supplied capacities must be finite and nonnegative')
    if (~np.isfinite(nb[['lower','upper']])).any().any() or (nb.lower < 0).any() or (nb.lower > nb.upper).any():
        raise ValueError('Invalid nutrient bounds')
    total = p.groupby('group').dm_kg.sum()
    if total.le(0).any() or set(o.group) - set(total.index) or set(nb.group) != set(total.index):
        raise ValueError('Groups need positive DMI and explicit nutrient bounds')
    cap = c.set_index('pool').capacity_dm_kg
    rejected = o.loc[~o.pool.isin(cap.index), key + ['pool']].copy()
    o = o[o.pool.isin(cap.index)].reset_index(drop=True)
    if o.empty or set(total.index) - set(o.group):
        return dict(success=False, status='missing_eligible_resources', solver_status=None,
                    rejected_options=rejected, candidate=None, audit=pd.DataFrame())
    # Require every option of a group to have each constrained nutrient. Never
    # zero-fill missing nutrient measurements or infer animal compatibility.
    for row in nb.itertuples(index=False):
        if row.nutrient not in o:
            raise ValueError('Missing nutrient coefficient: ' + row.nutrient)
        values=o.loc[o.group.eq(row.group), row.nutrient]
        if (~np.isfinite(values) | values.lt(0)).any():
            raise ValueError('Invalid nutrient coefficient: ' + row.nutrient)
    n=len(o)
    # Variables are fractions of each animal's fixed DMI. L1 deviations are
    # measured in national mass share; the reference totals never change.
    mass=o.group.map(total).to_numpy(float)
    old=o.set_index(key).index.map(p.set_index(key).dm_kg.to_dict()).to_numpy(float)
    old=np.nan_to_num(old)/mass
    objective=np.r_[np.zeros(n), mass / total.sum()]
    eq=[]; rhs=[]; ub=[]; limits=[]; descriptions=[]
    for group in total.index:
        eq.append(np.r_[o.group.eq(group).to_numpy(float),np.zeros(n)]);rhs.append(1.)
    for pool, amount in cap.items():
        mask=o.pool.eq(pool).to_numpy(float)
        if not mask.any():continue
        scale=max(float(amount),float(total.sum()) if resource_shortfall_diagnostic else 1.)
        ub.append(np.r_[mask*mass/scale,np.zeros(n)]);limits.append(float(amount)/scale)
        descriptions.append(('resource',str(pool),float(amount),scale))
    for row in nb.itertuples(index=False):
        a=np.where(o.group.eq(row.group),o[row.nutrient].fillna(0),0).astype(float)
        scale=max(abs(float(row.upper)),1.)
        ub.extend([np.r_[a/scale,np.zeros(n)],np.r_[-a/scale,np.zeros(n)]])
        limits.extend([row.upper/scale,-row.lower/scale])
        descriptions.extend([('nutrient_upper',f'{row.group}/{row.nutrient}',row.upper,scale),
                             ('nutrient_lower',f'{row.group}/{row.nutrient}',-row.lower,scale)])
    if extra_limits is not None and not extra_limits.empty:
        ex=extra_limits.copy()
        if ex.duplicated(['constraint','item']).any():raise ValueError('Duplicate extra limit coefficient')
        if (~np.isfinite(ex[['coefficient','limit']])).any().any() or (ex[['coefficient','limit']]<0).any().any():
            raise ValueError('Invalid extra limit')
        for name, rows in ex.groupby('constraint'):
            if rows.limit.nunique()!=1:raise ValueError('Inconsistent extra limit')
            limit=float(rows.limit.iloc[0]);scale=max(limit,1.)
            coeff=o.item.map(rows.set_index('item').coefficient).fillna(0).to_numpy(float)
            ub.append(np.r_[coeff*mass/scale,np.zeros(n)]);limits.append(limit/scale)
            descriptions.append(('extra',name,limit,scale))
    count=len(ub)
    for i in range(n):
        a=np.zeros(2*n);a[i]=1.;a[n+i]=-1.;ub.append(a);limits.append(old[i])
        a=np.zeros(2*n);a[i]=-1.;a[n+i]=-1.;ub.append(a);limits.append(-old[i])
    matrix=np.asarray(ub); equalities=np.asarray(eq)
    variable_bounds=[(0,1)]*n+[(0,None)]*n
    solver_options={'primal_feasibility_tolerance':1e-9,
                    'dual_feasibility_tolerance':1e-9}
    diagnostic_minimum=None
    if resource_shortfall_diagnostic:
        resource_rows=[i for i,d in enumerate(descriptions) if d[0]=='resource']
        k=len(resource_rows)
        matrix=np.pad(matrix,((0,0),(0,k)))
        equalities=np.pad(equalities,((0,0),(0,k)))
        for j,i in enumerate(resource_rows):
            matrix[i,2*n+j]=-float(total.sum())/descriptions[i][3]
        variable_bounds += [(0,None)]*k
        deficit_objective=np.r_[np.zeros(2*n),np.ones(k)]
        first=linprog(deficit_objective,A_ub=matrix,b_ub=limits,
                      A_eq=equalities,b_eq=rhs,bounds=variable_bounds,
                      method='highs',options=solver_options)
        if not first.success:
            return dict(success=False,status='nutrient_or_extra_limits_infeasible' if first.status==2 else 'solver_failed',
                        solver_status=int(first.status),message=first.message,
                        rejected_options=rejected,candidate=None,diagnostic_diet=None,audit=pd.DataFrame())
        diagnostic_minimum=max(0.,float(first.fun))*float(total.sum())
        # Retain the optimum exactly: the second stage cannot trade a resource
        # deficit against a smaller recipe change.
        equalities=np.vstack([equalities,deficit_objective])
        rhs=list(rhs)+[max(0.,float(first.fun))]
        objective=np.r_[objective,np.zeros(k)]
    result=linprog(objective,A_ub=matrix,b_ub=np.asarray(limits),
                   A_eq=equalities,b_eq=rhs,bounds=variable_bounds,
                   method='highs',options=solver_options)
    if not result.success:
        return dict(success=False,status='infeasible' if result.status==2 else 'solver_failed',
                    solver_status=int(result.status),message=result.message,
                    rejected_options=rejected,candidate=None,audit=pd.DataFrame())
    # HiGHS may return tiny negative fractions within its feasibility tolerance.
    # Clip those before restoring DMI, then independently recheck every cap.
    candidate=o.copy();candidate['dm_kg']=np.maximum(result.x[:n],0.)*mass
    # Remove floating-point equality residuals before the independent checks.
    # This never changes a reference total or relaxes a resource/nutrient bound.
    for group, indexes in candidate.groupby('group').groups.items():
        candidate.loc[indexes,'dm_kg']*=float(total[group])/float(candidate.loc[indexes,'dm_kg'].sum())
    checked_x=result.x.copy();checked_x[:n]=candidate.dm_kg.to_numpy()/mass
    audits=[]
    for group, dm in candidate.groupby('group').dm_kg.sum().items():
        audits.append(dict(kind='DMI',key=group,value=dm,limit=total[group],
                           residual=dm-total[group],passes=bool(np.isclose(dm,total[group],rtol=1e-10,atol=.001))))
    values=np.asarray(ub[:count])@checked_x[:2*n]
    for i,(kind,name,limit,scale) in enumerate(descriptions):
        actual=float(values[i]*scale);residual=actual-limit
        audits.append(dict(kind=kind,key=name,value=actual,limit=limit,residual=residual,
                           passes=bool(residual<=1e-7+1e-9*abs(limit))))
    audit=pd.DataFrame(audits)
    valid=bool(audit.passes.all())
    hard_valid=bool(audit.loc[~audit.kind.eq('resource'),'passes'].all())
    diagnosed=bool(resource_shortfall_diagnostic and hard_valid and not valid)
    return dict(success=valid,status='feasible' if valid else 'resource_shortfall' if diagnosed else 'numerical_validation_failed',
                solver_status=int(result.status),rejected_options=rejected,
                candidate=candidate if valid else None,audit=audit,
                diagnostic_diet=candidate if resource_shortfall_diagnostic and hard_valid else None,
                minimum_resource_shortfall_dm_kg=diagnostic_minimum,
                objective_absolute_DM_fraction=float(
                    p.set_index(key).dm_kg.subtract(candidate.set_index(key).dm_kg,fill_value=0).abs().sum()/total.sum()))
