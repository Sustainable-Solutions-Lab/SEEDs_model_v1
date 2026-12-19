"""Joint intake/composition LP with independent physiological requirements.

Unlike a fixed-DMI recipe comparison, the decision mass may change inside
caller-supplied physical bounds. Absolute annual nutrient requirements and
concentration bounds are both enforced against actual decision mass. Resource
shortfall diagnostics never become publishable candidates.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from feed_market_balance import validate_market_links,market_demand_from_diet


def calibrate_physical_recipe(prior, options, capacities, intake_bounds,
                              nutrient_bounds, absolute_requirements, *,
                              extra_limits=None, resource_shortfall_diagnostic=False,
                              market_links=None):
    p, o, c, ib, nb, ar = [x.copy() for x in
        (prior, options, capacities, intake_bounds, nutrient_bounds, absolute_requirements)]
    key=['group','item']
    for frame,keys,name in [(p,key,'prior'),(o,key,'options'),(c,['pool'],'capacities'),
                           (ib,['group'],'intake bounds'),(nb,['group','nutrient'],'nutrient bounds'),
                           (ar,['group','nutrient'],'absolute requirements')]:
        if frame.duplicated(keys).any() or frame[keys].isna().any().any():raise ValueError('Duplicate or missing '+name)
    if p.empty or (~np.isfinite(p.dm_kg)|p.dm_kg.lt(0)).any():raise ValueError('Invalid prior DM')
    total=float(p.dm_kg.sum())
    if total<=0:raise ValueError('Positive prior total is required for numerical scaling')
    groups=set(p.group)
    if set(ib.group)!=groups or set(o.group)-groups or set(nb.group)-groups or set(ar.group)-groups:raise ValueError('Inconsistent groups')
    for frame,cols in [(ib,['lower_dm_kg','upper_dm_kg']),(nb,['lower','upper']),(ar,['lower','upper'])]:
        values=frame[cols].to_numpy(float)
        invalid=~np.isfinite(values)|(values<0)
        # An absolute physical lower bound may have no independently known
        # upper bound. Infinity means absent upper constraint, never a made-up
        # very large nutritional requirement or a relaxed lower requirement.
        if frame is ar:invalid[:,1]=np.isnan(values[:,1])|(values[:,1]<0)
        if invalid.any() or (frame[cols[0]]>frame[cols[1]]).any():raise ValueError('Invalid physiological bounds')
        if 'source_id' not in frame or frame.source_id.isna().any() or frame.source_id.astype(str).str.strip().eq('').any():raise ValueError('Physiological bounds require provenance')
    if (~np.isfinite(c.capacity_dm_kg)|c.capacity_dm_kg.lt(0)).any():raise ValueError('Invalid capacity')
    market=None if market_links is None else validate_market_links(market_links)
    market_pools=set() if market is None else set(market.pool)
    historical_market=c[c.pool.isin(market_pools)].copy()
    # A primary market request is cleared by the joint production/trade/land
    # model, never by an invented large cap here. Nonmarket capacities remain.
    c=c[~c.pool.isin(market_pools)].copy()
    eligible=set(c.pool)|market_pools
    rejected=o[~o.pool.isin(eligible)][key+['pool']].copy();o=o[o.pool.isin(eligible)].reset_index(drop=True)
    if set(o.group)!=groups:return dict(success=False,status='missing_eligible_resources',candidate=None,diagnostic_diet=None,audit=pd.DataFrame(),rejected_options=rejected)
    for r in pd.concat([nb,ar]).itertuples():
        if r.nutrient not in o or (~np.isfinite(o.loc[o.group.eq(r.group),r.nutrient])|o.loc[o.group.eq(r.group),r.nutrient].lt(0)).any():raise ValueError('Missing or invalid nutrient: '+r.nutrient)
    group_mass=p.groupby('group').dm_kg.sum()
    if group_mass.le(0).any():raise ValueError('Each group needs a positive numerical reference mass')
    mass=o.group.map(group_mass).to_numpy(float)
    n=len(o);old=o.set_index(key).index.map(p.set_index(key).dm_kg.to_dict()).to_numpy(float)
    old=np.nan_to_num(old)/mass
    matrix=[];rhs=[];audit_rows=[];audit_scales=[];equalities=[];equality_rhs=[]
    def constraint(coeff,limit,kind,name,scale):
        scale=max(float(scale),1.)
        matrix.append(np.r_[np.asarray(coeff)*mass/scale,np.zeros(n)]);rhs.append(float(limit)/scale)
        audit_rows.append((np.asarray(coeff),float(limit),kind,str(name)))
        audit_scales.append(scale)
    for r in ib.itertuples():
        mask=o.group.eq(r.group).to_numpy(float)
        constraint(mask,r.upper_dm_kg,'DMI_upper',r.group,max(group_mass[r.group],r.upper_dm_kg))
        constraint(-mask,-r.lower_dm_kg,'DMI_lower',r.group,max(group_mass[r.group],r.lower_dm_kg))
        if r.lower_dm_kg==r.upper_dm_kg:
            # Fixed intake is an equality. Keeping it only as two inequalities
            # lets national resource scaling erode tiny-group conservation.
            scale=float(group_mass[r.group]);equalities.append(np.r_[mask*mass/scale,np.zeros(n)]);equality_rhs.append(r.lower_dm_kg/scale)
    for r in c.itertuples():
        # One shared pool has its own physical quantity scale. National DM
        # scaling can erase a small or zero pool's entire supply constraint.
        constraint(o.pool.eq(r.pool).to_numpy(float),r.capacity_dm_kg,'resource',r.pool,max(r.capacity_dm_kg,1.))
    for r in nb.itertuples():
        mask=o.group.eq(r.group).to_numpy(float);v=o[r.nutrient].fillna(0).to_numpy(float)
        upper_coeff=mask*(v-r.upper);lower_coeff=mask*(r.lower-v)
        constraint(upper_coeff,0,'nutrient_upper',f'{r.group}/{r.nutrient}',group_mass[r.group]*max(np.abs(upper_coeff).max(),1.))
        constraint(lower_coeff,0,'nutrient_lower',f'{r.group}/{r.nutrient}',group_mass[r.group]*max(np.abs(lower_coeff).max(),1.))
    for r in ar.itertuples():
        coeff=np.where(o.group.eq(r.group),o[r.nutrient].fillna(0),0)
        # These bounds concern one physical group. National total scaling can
        # make a small flock's entire restriction smaller than the LP solver's
        # feasibility tolerance. Scale by that group's nutrient magnitude; the
        # physical bound and the independent post-solve audit do not change.
        group_scale=float(group_mass[r.group])*max(float(np.abs(coeff).max()),1.)
        if np.isfinite(r.upper):constraint(coeff,r.upper,'absolute_upper',f'{r.group}/{r.nutrient}',max(r.upper,group_scale))
        constraint(-coeff,-r.lower,'absolute_lower',f'{r.group}/{r.nutrient}',max(r.lower,group_scale))
    if extra_limits is not None and not extra_limits.empty:
        ex=extra_limits
        if ex.duplicated(['constraint','item']).any() or (~np.isfinite(ex[['coefficient','limit']])|ex[['coefficient','limit']].lt(0)).any().any():raise ValueError('Invalid extra limits')
        for name,g in ex.groupby('constraint'):
            if g.limit.nunique()!=1:raise ValueError('Inconsistent extra limit')
            coeff=o.item.map(g.set_index('item').coefficient).fillna(0).to_numpy(float)
            constraint(coeff,g.limit.iloc[0],'extra',name,max(g.limit.iloc[0],total))
    for i in range(n):
        a=np.zeros(2*n);a[i]=1.;a[n+i]=-1.;matrix.append(a);rhs.append(old[i])
        a=np.zeros(2*n);a[i]=-1.;a[n+i]=-1.;matrix.append(a);rhs.append(-old[i])
    A=np.asarray(matrix);b=np.asarray(rhs);objective=np.r_[np.zeros(n),mass/total]
    bounds=[(0,None)]*(2*n)
    if not resource_shortfall_diagnostic:
        zero_pools=set(c.loc[c.capacity_dm_kg.eq(0),'pool'])
        for i,pool in enumerate(o.pool):
            if pool in zero_pools:bounds[i]=(0.,0.)
    eq=np.asarray(equalities) if equalities else None;eq_rhs=np.asarray(equality_rhs) if equalities else None;minimum=None;optimality_tolerance=0.
    solver_options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,'presolve':False}
    diagnostic_requested=resource_shortfall_diagnostic;strict_result=None
    if resource_shortfall_diagnostic:
        # A true no-slack feasible solution needs no slack optimization. In
        # particular a zero-capacity option is exactly unavailable, even when
        # national quantities make a tiny normalized slack look like zero.
        probe_bounds=list(bounds);zero_pools=set(c.loc[c.capacity_dm_kg.eq(0),'pool'])
        for i,pool in enumerate(o.pool):
            if pool in zero_pools:probe_bounds[i]=(0.,0.)
        probe=linprog(objective,A_ub=A,b_ub=b,A_eq=eq,b_eq=eq_rhs,bounds=probe_bounds,method='highs-ds',options=solver_options)
        if probe.success:
            strict_result=probe;bounds=probe_bounds;resource_shortfall_diagnostic=False;minimum=0.
    if resource_shortfall_diagnostic:
        indexes=[i for i,r in enumerate(audit_rows) if r[2]=='resource'];k=len(indexes)
        A=np.pad(A,((0,0),(0,k)))
        # Slack variables still represent kg / national total. Rescaling a
        # resource row must not change the kilograms minimized across pools.
        for j,i in enumerate(indexes):A[i,2*n+j]=-total/audit_scales[i]
        bounds += [(0,None)]*k
        deficit=np.r_[np.zeros(2*n),np.ones(k)]
        if eq is not None:eq=np.pad(eq,((0,0),(0,k)))
        first=linprog(deficit,A_ub=A,b_ub=b,A_eq=eq,b_eq=eq_rhs,bounds=bounds,method='highs-ds',options=solver_options)
        if not first.success:return dict(success=False,status='physiology_or_extra_limits_infeasible' if first.status==2 else 'solver_failed',candidate=None,diagnostic_diet=None,audit=pd.DataFrame(),solver_message=first.message)
        minimum=max(0.,float(first.fun))*total
        # The first optimum is floating-point, not an exact mathematical
        # rational. An equality to its rounded value can force milligram-scale
        # violations of fixed small-herd mass. A recorded objective-only gap
        # keeps all physical constraints unchanged. A zero-deficit solution
        # receives no positive slack allowance.
        optimality_tolerance=max(1e-6,total*1e-11) if minimum>1e-6 else 0.
        A=np.vstack([A,deficit]);b=np.r_[b,max(0.,float(first.fun))+optimality_tolerance/total]
        objective=np.r_[objective,np.zeros(k)]
    result=strict_result if strict_result is not None else linprog(objective,A_ub=A,b_ub=b,A_eq=eq,b_eq=eq_rhs,bounds=bounds,method='highs-ds',options=solver_options)
    if not result.success:return dict(success=False,status='infeasible' if result.status==2 else 'solver_failed',candidate=None,diagnostic_diet=None,audit=pd.DataFrame(),solver_message=result.message)
    def physical_audit(solution):
        candidate=o.copy();candidate['dm_kg']=np.maximum(solution.x[:n],0.)*mass
        audits=[]
        for coeff,limit,kind,name in audit_rows:
            value=float(coeff@candidate.dm_kg.to_numpy());residual=value-limit
            magnitude=max(abs(limit),float(np.abs(coeff)@candidate.dm_kg.to_numpy()))
            passes=residual<=1e-6+1e-9*magnitude
            audits.append(dict(kind=kind,key=name,value=value,limit=limit,residual=residual,passes=bool(passes)))
        return candidate,pd.DataFrame(audits)
    diet,audit=physical_audit(result);solver_method='highs-ds';solver_refinement_attempted=False
    if not resource_shortfall_diagnostic and not audit.passes.all():
        # A solver success code is insufficient after restoring physical units.
        # Retry the identical LP with interior-point/crossover; no constraint,
        # resource quantity or physical acceptance tolerance is changed.
        solver_refinement_attempted=True
        refined=linprog(objective,A_ub=A,b_ub=b,A_eq=eq,b_eq=eq_rhs,bounds=bounds,
                        method='highs-ipm',options={**solver_options,'ipm_optimality_tolerance':1e-12})
        if refined.success:
            refined_diet,refined_audit=physical_audit(refined)
            if refined_audit.passes.all():
                result=refined;diet=refined_diet;audit=refined_audit;solver_method='highs-ipm'
    valid=bool(audit.passes.all());hard=bool(audit.loc[~audit.kind.eq('resource'),'passes'].all())
    requests=pd.DataFrame() if market is None else market_demand_from_diet(diet,market)
    pending=bool(not requests.empty and requests.dm_kg.sum()>0)
    return dict(success=valid and not pending,status='requires_joint_market_clearance' if valid and pending else 'feasible' if valid else 'resource_shortfall' if hard and resource_shortfall_diagnostic else 'numerical_validation_failed',
        candidate=diet if valid and not pending else None,diagnostic_diet=diet if (diagnostic_requested or pending) and hard else None,
        joint_market_demand=requests,historical_market_capacity_reference=historical_market,
        requires_joint_market_clearance=pending,nonmarket_and_nutrition_passed=valid,
        audit=audit,rejected_options=rejected,minimum_resource_shortfall_dm_kg=minimum,
        solver_method=solver_method,solver_refinement_attempted=solver_refinement_attempted,
        diagnostic_resource_optimality_tolerance_dm_kg=optimality_tolerance,
        realized_resource_shortfall_dm_kg=float(audit.loc[audit.kind.eq('resource'),'residual'].clip(lower=0).sum()),
        before_dmi_kg=p.groupby('group').dm_kg.sum().to_dict(),after_dmi_kg=diet.groupby('group').dm_kg.sum().to_dict())
