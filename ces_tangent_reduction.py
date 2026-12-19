"""Affine reduction of the complete CES tangent LP, with original-row replay."""
from __future__ import annotations
import math
import time
from typing import Any
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from solver_budget import SolveBudgetExceeded

AFFINE_DEFINITIONS = (
    ('supply[','Qs['), ('demand[','Qd['), ('human_food_balance[','HumanFood['),
    ('balance[','net_import['), ('E_def[','E['), ('C_def[','C['),
    ('ces_production_split[','Exports['), ('ces_physical_use[','Qdom['),
    ('ces_source_demand[','Imports['), ('ces_price_index[','CES_price['),
    ('ces_quantity_bridge[','CES_quantity['),
    ('luc_d_grass_def[','luc_d_grass['), ('luc_d_crop_def[','luc_d_crop['))


def solve_reduced_tangent(model: Any, economic: Any, point: list[float], magnitude: float,
                          *, return_candidate: bool = False,
                          feasibility_tolerance: float = 1e-9,
                          phase: str = 'CES-reduced-original-domain-stationarity') -> dict:
    """Eliminate definitions, retain every other row and all implied bounds."""
    started=time.monotonic();model.update()
    variables=model.getVars();rows=model.getConstrs();names=[v.VarName for v in variables]
    index={name:i for i,name in enumerate(names)};n=len(variables);x0=np.asarray(point,dtype=float)
    A=model.getA().tocsr();rhs=np.array(model.RHS);sense=np.array(model.Sense)
    lower=np.array(model.LB);upper=np.array(model.UB);fixed=lower==upper
    # Include the RHS in the compensated sum. Subtracting it afterwards loses
    # small physical balances when the individual account terms are large.
    seed_rhs=np.array([math.fsum([float(rhs[i]),
        *(-float(a*x0[j]) for j,a in zip(A.indices[A.indptr[i]:A.indptr[i+1]],
                                        A.data[A.indptr[i]:A.indptr[i+1]]))])
        for i in range(len(rows))])
    cost=np.zeros(n)
    for i in range(economic.size()):cost[index[economic.getVar(i).VarName]]+=economic.getCoeff(i)
    current=float(cost@x0+economic.getConstant())
    definitions={};removed=[]
    for ri,row in enumerate(rows):
        if row.Sense!='=':continue
        target=None
        for prefix,replacement in AFFINE_DEFINITIONS:
            if row.ConstrName.startswith(prefix):
                target=index.get(replacement+row.ConstrName[len(prefix):]);break
        if target is None or fixed[target]:continue
        a=A.getrow(ri);coefficient=float(A[ri,target])
        if coefficient==0. or target in definitions:
            raise ValueError(f'Invalid or duplicate affine definition: {row.ConstrName}')
        remainder=seed_rhs[ri]
        definitions[target]=(remainder/coefficient,
            {int(k):-float(v)/coefficient for k,v in zip(a.indices,a.data) if k!=target})
        removed.append(ri)
    free=[i for i in range(n) if not fixed[i] and i not in definitions]
    position={i:j for j,i in enumerate(free)};scales=np.maximum(abs(x0[free]),1.)
    for j,i in enumerate(free):
        if names[i].startswith(('Pc[','Pw[','ImportMass[')):scales[j]=max(abs(x0[i]),1e-4)
    memo={i:(float(lower[i]-x0[i]),{}) for i in np.flatnonzero(fixed)};visiting=set()

    def expand(i):
        if i in memo:return memo[i]
        if i in position:
            result=(0.,{position[i]:float(scales[position[i]])});memo[i]=result;return result
        if i in visiting:raise ValueError(f'Cyclic affine definition: {names[i]}')
        visiting.add(i);constant,terms=definitions[i];coefficients={}
        for k,coefficient in terms.items():
            offset,expression=expand(k);constant+=coefficient*offset
            for j,value in expression.items():coefficients[j]=coefficients.get(j,0.)+coefficient*value
        result=(constant,{j:v for j,v in coefficients.items() if v!=0.})
        memo[i]=result;visiting.remove(i);return result

    ri=[];ci=[];data=[];delta_offset=np.empty(n)
    for i in range(n):
        constant,expression=expand(i);delta_offset[i]=constant
        for j,value in expression.items():ri.append(i);ci.append(j);data.append(value)
    B=sparse.csr_matrix((data,(ri,ci)),shape=(n,len(free)))
    AB=(A@B).tocsr();residual_rhs=seed_rhs-A@delta_offset
    physical_scale=np.maximum.reduce([np.ones(len(rows)),abs(rhs),abs(A)@abs(x0)])
    identity_error=0.
    if removed:
        coefficient_scale=np.maximum(1.,np.asarray((abs(A[removed])@abs(B)).max(axis=1).toarray()).ravel())
        coefficient_error=np.asarray(abs(AB[removed]).max(axis=1).toarray()).ravel()/coefficient_scale
        identity_error=max(float(coefficient_error.max()),float((abs(residual_rhs[removed])/physical_scale[removed]).max()))
        if identity_error>1e-10:raise ValueError(f'Affine substitution fails original definitions: {identity_error}')
    keep=np.ones(len(rows),dtype=bool);keep[removed]=False
    free_lower=(lower[free]-x0[free])/scales
    free_upper=(upper[free]-x0[free])/scales
    bound_lower=lower-x0-delta_offset;bound_upper=upper-x0-delta_offset
    # Independent-variable bounds belong to the LP columns. A derived bound
    # can be omitted only if the whole independent-variable box implies it.
    # Outward rounding deliberately keeps near-active and uncertain bounds.
    positive=B.maximum(0.);positive.eliminate_zeros()
    negative=B.minimum(0.);negative.eliminate_zeros()
    box_lower=positive@free_lower+negative@free_upper
    box_upper=positive@free_upper+negative@free_lower
    box_magnitude=abs(B)@np.maximum(abs(free_lower),abs(free_upper))
    enclosure=8*np.finfo(float).eps*(np.diff(B.indptr)+2)*np.maximum(1.,box_magnitude)
    implied_lower=np.isfinite(box_lower)&np.isfinite(enclosure)&(box_lower-enclosure>=bound_lower)
    implied_upper=np.isfinite(box_upper)&np.isfinite(enclosure)&(box_upper+enclosure<=bound_upper)
    bound_lower[implied_lower]=-np.inf;bound_upper[implied_upper]=np.inf
    derived_bounds=np.ones(n,dtype=bool);derived_bounds[free]=False
    derived_bounds&=np.isfinite(bound_lower)|np.isfinite(bound_upper)
    matrix=sparse.vstack([AB[keep],B[derived_bounds]],format='csr')
    lows=np.r_[np.where(sense[keep]=='<',-np.inf,residual_rhs[keep]),bound_lower[derived_bounds]]
    highs=np.r_[np.where(sense[keep]=='>',np.inf,residual_rhs[keep]),bound_upper[derived_bounds]]
    row_scale=np.r_[physical_scale[keep],np.maximum(1.,abs(x0[derived_bounds]))]
    active=np.diff(matrix.indptr)>0
    constant_absolute=float(np.maximum(np.maximum(lows[~active],-highs[~active]),0.).max(initial=0.))
    constant_error=float((np.maximum(np.maximum(lows[~active],-highs[~active]),0.)/row_scale[~active]).max(initial=0.))
    if constant_error>1e-8:raise ValueError(f'Constant affine constraint conflicts with original domain: {constant_error}')
    matrix=matrix[active].multiply(1./row_scale[active,None]).tocsr()
    lows=lows[active]/row_scale[active];highs=highs[active]/row_scale[active]
    objective=np.asarray(cost@B).ravel();objective_scale=max(1.,float(abs(objective).max(initial=0.))/1000.)
    equality=lows==highs;upper_rows=np.isfinite(highs)&~equality;lower_rows=np.isfinite(lows)&~equality
    inequality=sparse.vstack([matrix[upper_rows],-matrix[lower_rows]],format='csr')
    inequality_rhs=np.r_[highs[upper_rows],-lows[lower_rows]]
    budget=getattr(model,'_nzf_solve_budget',None)
    if budget is not None and budget.started is None:budget.started=time.monotonic()
    remaining=budget.remaining() if budget is not None else float(model.Params.TimeLimit)
    if budget is not None and (budget.exhausted or remaining==0.):
        budget.exhausted=True
        raise SolveBudgetExceeded('First-order solve budget exhausted before reduced CES stationarity')
    options={'dual_feasibility_tolerance':feasibility_tolerance,
             'primal_feasibility_tolerance':feasibility_tolerance,
             'small_matrix_value':1e-12}
    if remaining is not None and math.isfinite(remaining):options['time_limit']=remaining
    solve_start=time.monotonic()
    result=linprog(objective/objective_scale,A_ub=inequality,b_ub=inequality_rhs,
        A_eq=matrix[equality],b_eq=highs[equality],bounds=list(zip(free_lower,free_upper)),method='highs',options=options)
    status={0:2,1:9,2:3,3:5,4:12}[int(result.status)]
    if budget is not None:
        budget.calls.append(dict(phase=phase,solver='HiGHS',
            allowed_seconds=remaining,elapsed_seconds=time.monotonic()-solve_start,status=status,
            solution_count=int(result.x is not None)))
        if status==9:
            budget.exhausted=True
            raise SolveBudgetExceeded('First-order solve reached TIME_LIMIT during reduced CES stationarity')
    solution = result.x if result.success else None
    solver_name, solver_message = 'HiGHS', result.message
    numerical_retry = None
    seed_error = float((abs(seed_rhs)/physical_scale)[sense == '='].max(initial=0.))
    seed_inequality = np.where(sense == '<', np.maximum(-seed_rhs, 0.),
                              np.where(sense == '>', np.maximum(seed_rhs, 0.), 0.))
    seed_error = max(seed_error, float((seed_inequality/physical_scale).max(initial=0.)),
        float((np.maximum.reduce([np.zeros(n), lower-x0, x0-upper])
               / np.maximum(1., abs(x0))).max(initial=0.)))
    # The complete BIO land LP reproduced a HiGHS numeric failure, despite
    # a verified incoming market/land point. Retry the identical LP once with
    # dual simplex; never weaken its rows, bounds, objective or replay gates.
    if result.status == 4 or (result.status == 2 and seed_error <= 1e-8):
        import gurobipy as gp
        remaining_retry = budget.remaining() if budget is not None else remaining
        if remaining_retry is not None and remaining_retry <= 0.:
            if budget is not None:budget.exhausted = True
            raise SolveBudgetExceeded('Reduced LP numerical retry has no remaining solve budget')
        retry_limit = min(120., remaining_retry) if remaining_retry is not None else 120.
        numerical_retry = dict(first_solver='HiGHS', first_status=int(result.status),
            first_message=result.message, original_seed_relative_error=seed_error,
            method='Gurobi dual simplex', allowed_seconds=retry_limit,
            original_lp_unchanged=True)
        retry_start = time.monotonic()
        with gp.Model('reduced_affine_numeric_retry') as retry:
            retry.Params.OutputFlag = 0
            retry.Params.Method = 1
            retry.Params.NumericFocus = 3
            retry.Params.ScaleFlag = 2
            retry.Params.FeasibilityTol = 1e-9
            retry.Params.OptimalityTol = 1e-9
            retry.Params.Threads = 1
            retry.Params.TimeLimit = retry_limit
            decision = retry.addMVar(len(free), lb=free_lower, ub=free_upper)
            retry.addMConstr(inequality, decision, '<', inequality_rhs)
            retry.addMConstr(matrix[equality], decision, '=', highs[equality])
            retry.setObjective((objective/objective_scale) @ decision)
            retry.optimize()
            status = int(retry.Status)
            solution = decision.X if status == gp.GRB.OPTIMAL else None
            numerical_retry.update(status=status, solution_count=int(retry.SolCount),
                                   seconds=time.monotonic()-retry_start)
            if budget is not None:
                budget.calls.append(dict(phase=phase+'-numeric-retry', solver='Gurobi',
                    allowed_seconds=retry_limit, elapsed_seconds=numerical_retry['seconds'],
                    status=status, solution_count=int(retry.SolCount)))
        solver_name = 'HiGHS then Gurobi'
        solver_message = result.message + '; bounded identical-LP retry status=' + str(status)
    report=dict(status=status,solver=solver_name,solver_message=solver_message,original_price_domain=True,
        accepted=False,seconds=time.monotonic()-started,variables_before=n,variables_after=len(free),
        definition_rows=len(removed),definition_identity_relative_error=identity_error,
        retained_derived_bound_rows=int(derived_bounds.sum()),
        implied_lower_bounds=int(implied_lower.sum()),implied_upper_bounds=int(implied_upper.sum()),
        constant_identity_absolute_error=constant_absolute,
        constant_identity_relative_error=constant_error,numerical_objective_scale=objective_scale)
    if numerical_retry is not None:
        report['numerical_retry'] = numerical_retry
    if solution is not None and status == 2:
        candidate=x0+(delta_offset+B@solution);lhs=A@candidate
        residual=np.where(sense=='=',abs(lhs-rhs),np.where(sense=='<',np.maximum(lhs-rhs,0.),np.maximum(rhs-lhs,0.)))
        denominator=np.maximum.reduce([np.ones(len(rows)),abs(rhs),abs(A)@abs(candidate)])
        bound=np.maximum(np.maximum(lower-candidate,candidate-upper),0.)/np.maximum(1.,abs(candidate))
        row_error=float((residual/denominator).max(initial=0.));bound_error=float(bound.max(initial=0.))
        value=float(cost@candidate+economic.getConstant());gap=float((current-value)/magnitude)
        report.update(relative_gap=gap,objective=current,tangent_objective=value,
            maximum_original_linear_relative_error=row_error,maximum_original_bound_relative_error=bound_error,
            accepted=abs(gap)<=1e-8 and max(row_error,bound_error)<=1e-8)
        if return_candidate:
            report['candidate'] = candidate.tolist()
    return report
