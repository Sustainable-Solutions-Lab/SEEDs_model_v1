"""Residual-checked local CES fallback for a stalled sequential linear solve.

No resource or behavioral acceptance tolerance is relaxed. The candidate must
satisfy the original CES functions and an independent LP stationarity check over
the original price domain before a small price neighborhood is used to preserve
that candidate during extraction/land-source selection. This is local nonlinear
stationarity, not a global nonconvex optimality certificate.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any
import gurobipy as gp
from armington_ces import update_ces_approximation
from solver_budget import attach_budget, optimize_budgeted

CES_TOL = 1e-7  # Same original-function threshold as the legacy CES solver.
# Solve more tightly than the acceptance gate so equivalent historical model
# structures do not stop on different sides of a shallow numerical optimum.
SOLVE_RESIDUAL_TOL = 1e-8
STATIONARITY_TOL = 1e-8


def _values(state: dict, point=None) -> dict:
    from trade_source_model import pool_values
    if point is None:
        value = lambda var: float(var.X)
    elif isinstance(point, dict):
        value = lambda var: float(point[var.VarName])
    else:
        value = lambda var: float(point[var.index])
    values = {key:(value(rec['pd']),value(rec['pm']),value(rec['qd'])+rec['bio'])
              for key,rec in state['records'].items()}
    if state.get('source_pools'): values['_source_pools'] = pool_values(state,value)
    return values


def ces_error(state: dict) -> tuple[float, float]:
    maximum = total = weight = 0.
    for rec in state['records'].values():
        physical = float(rec['qd'].X)+rec['bio']
        cost, hd, hi = rec['account'].hicks(float(rec['pd'].X), float(rec['pm'].X))
        mass = rec['source_pool']['mass'].X if rec.get('source_pool') else 1.
        h = hd+hi*mass
        errors = (abs(rec['price'].X-cost)/max(cost, 1e-8),
                  abs(rec['imports'].X-hi*mass/h*physical)/max(physical, 1e-6),
                  abs(rec['composite'].X-physical/h)/max(physical/h, 1e-6))
        maximum = max(maximum, *errors)
        # Weight only the optimization merit, never the maximum acceptance
        # residual. Composite is an uncoupled reporting coordinate.
        w = max(physical, 1.)
        total += sum(errors[:2])*w
        weight += w
    if state.get('source_pools'):
        from trade_source_model import source_pool_residuals
        pool_error, _ = source_pool_residuals(state, lambda var:float(var.X))
        maximum=max(maximum,pool_error);total+=pool_error*max(weight,1.)
    return maximum, total/max(weight, 1.)


def linearize_at(model: Any, state: dict, values: dict, *, cloned: bool = False,
                 initial: bool = False) -> None:
    for key, rec in state['records'].items():
        dp, mp, physical = values[key]
        account = rec['account']; cost, hd, hi = account.hicks(dp, mp)
        pool = rec.get('source_pool')
        mass = values['_source_pools'][key[1:]]['mass'] if pool else 1.
        h = hd+hi*mass; share = hi*mass/h
        mass_derivative = 0. if initial or not pool else physical*share*(1-share)/mass
        d_dp = account.sigma*share*(1-share)/dp
        d_mp = -account.sigma*share*(1-share)/mp
        rows = [(rec['cprice'], 0., hd, hi, cost-hd*dp-hi*mp),
                (rec['cimport'], share, 0. if initial else physical*d_dp,
                 0. if initial else physical*d_mp,
                 0. if initial else -physical*(d_dp*dp+d_mp*mp)-mass_derivative*mass)]
        variables = {name: model.getVarByName(rec[name].VarName) if cloned else rec[name]
                     for name in ('qd', 'pd', 'pm')}
        for con, qcoef, pcoef, mcoef, intercept in rows:
            if cloned: con = model.getConstrByName(con.ConstrName)
            model.chgCoeff(con, variables['qd'], -qcoef)
            model.chgCoeff(con, variables['pd'], -pcoef)
            model.chgCoeff(con, variables['pm'], -mcoef)
            if pool:
                mass_var=model.getVarByName(pool['mass'].VarName) if cloned else pool['mass']
                model.chgCoeff(con,mass_var,-mass_derivative if con.ConstrName==rec['cimport'].ConstrName else 0.)
            con.RHS = intercept+qcoef*rec['bio']
        # Express this accounting identity in physical quantity units. An
        # absolute LP tolerance in the potentially tiny CES index otherwise
        # permits a much larger relative error in the reported index.
        quantity_row = model.getConstrByName(rec['cquantity'].ConstrName) if cloned else rec['cquantity']
        composite = model.getVarByName(rec['composite'].VarName) if cloned else rec['composite']
        model.chgCoeff(quantity_row, composite, h)
        model.chgCoeff(quantity_row, variables['qd'], -1.)
        model.chgCoeff(quantity_row, variables['pd'], 0.)
        model.chgCoeff(quantity_row, variables['pm'], 0.)
        quantity_row.RHS = rec['bio']
        if not cloned: rec['iterate'] = (dp, mp, physical)
    if state.get('source_pools'):
        from trade_source_model import linearize_source_pools
        linearize_source_pools(model,state,values['_source_pools'],cloned=cloned,initial=initial)


def clean_fixed_objective(model: Any, objective: Any) -> tuple[Any, list[dict]]:
    """Exact substitution; fixed-zero 1e17 terms must not amplify bound noise."""
    expression = gp.LinExpr(objective.getConstant())
    removed = []
    for i in range(objective.size()):
        var, coefficient = objective.getVar(i), objective.getCoeff(i)
        if var.LB == var.UB:
            expression += coefficient*var.LB
            removed.append(dict(variable=var.VarName, value=float(var.LB), coefficient=coefficient))
        else:
            expression += coefficient*var
    return expression, removed


def _restore_price_bounds(state: dict) -> None:
    for var, lower, upper in state.get('price_bounds', {}).values():
        var.LB, var.UB = lower, upper


def clear_ces_solution_selection(model: Any, *, preserve_audit: bool = False) -> None:
    """Restore the original domain/objective before a different cached sample."""
    state = (getattr(model, '_nzf_cache', {}) or {}).get('armington_ces', {})
    changed = False
    selection_rows = state.pop('solution_selection_constraints', [])
    if selection_rows:
        model.remove(selection_rows)
        changed = True
    for key in ('solution_selection_bounds', 'zero_cleanup_bounds', 'restoration_bounds'):
        for var, lower, upper in state.pop(key, []):
            var.LB, var.UB = lower, upper
            changed = True
    _restore_price_bounds(state)
    if state.get('price_bounds'): changed = True
    objective = state.pop('pre_fallback_objective', None)
    if objective is not None:
        model.setObjective(objective)
        changed = True
    if changed: model.update()
    state.pop('damping_override', None)
    state.pop('trust_factor', None)
    state.pop('stationarity', None)
    state.pop('verified_initial_point', None)
    state.pop('reoptimize_from_verified_seed', None)
    if not preserve_audit:
        state.pop('proximal_audit', None)
        if state.get('method') == 'proximal_sequential_programming':state.pop('method', None)


def prepare_next_ces_objective(model: Any, expression: Any, optimum: float, tolerance: float) -> None:
    """Carry a verified feasible point, releasing the previous selection domain."""
    cache = model._nzf_cache
    state = cache.get('armington_ces', {})
    if not state.get('proximal_audit', {}).get('accepted'):
        return
    point = {v.VarName: float(v.X) for v in model.getVars()}
    verified = state.get('verified_initial_point')
    if verified is not None:
        value = expression.getConstant() + sum(expression.getCoeff(i)*verified[expression.getVar(i).VarName]
                                                for i in range(expression.size()))
        if value <= optimum+tolerance:
            point = verified
    clear_ces_solution_selection(model)
    cache['ces_initial_point'] = point
    state['reoptimize_from_verified_seed'] = True


def _save(model: Any, audit: dict) -> None:
    output = model._nzf_cache.get('output_dir')
    if output:
        folder = Path(output)/'Diagnostics'; folder.mkdir(parents=True, exist_ok=True)
        (folder/'ces_proximal_solver.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')


def _exact_zero_bounds(model: Any, state: dict) -> list[dict]:
    """Expose zeros proved by nonnegative homogeneous physical rows.

    CES tangent rows are excluded: their implications need not hold over the
    original nonlinear domain. No small measured quantity is rounded to zero.
    """
    import numpy as np
    model.update()
    variables=model.getVars();rows=model.getConstrs();A=model.getA().tocsr()
    lower=np.array(model.LB);upper=np.array(model.UB)
    candidates=[i for i,row in enumerate(rows) if row.RHS==0. and not
                row.ConstrName.startswith(('ces_price_index[','ces_source_demand[','ces_quantity_bridge[','source_pool_'))]
    proof=[];bounds=[]
    for _ in range(len(variables)):
        changed=False
        for i in candidates:
            start,end=A.indptr[i:i+2];ids=A.indices[start:end];coeff=A.data[start:end]
            if not len(ids):continue
            sense=rows[i].Sense
            for side in ([1.,-1.] if sense=='=' else ([1.] if sense=='<' else [-1.])):
                signed=side*coeff
                if not np.all(np.where(signed>0,lower[ids]>=0.,upper[ids]<=0.)):continue
                for j in ids:
                    if lower[j]==upper[j]==0.:continue
                    if not lower[j]<=0.<=upper[j]:
                        raise ValueError(f'Physical zero row {rows[i].ConstrName} conflicts with {variables[j].VarName}')
                    bounds.append((variables[j],float(lower[j]),float(upper[j])))
                    proof.append(dict(variable=variables[j].VarName,row=rows[i].ConstrName))
                    lower[j]=upper[j]=0.;changed=True
        if not changed:break
    for var,_,_ in bounds:var.LB=var.UB=0.
    state['zero_cleanup_bounds']=bounds
    model.update()
    return proof


def _optimize_lp(model: Any, *, primal_start: list[float] | None = None,
                 phase: str = 'CES-fallback') -> int:
    if primal_start is not None:
        # In the full model, presolve and automatic scaling can reject a
        # verified feasible seed. Preserve the original rows and load PStart
        # after all mutations, which otherwise invalidate an LP warm start.
        model.Params.Method = 0
        model.Params.Presolve = 0
        model.Params.LPWarmStart = 1
        model.Params.ScaleFlag = 0
        model.Params.MarkowitzTol = .9
        model.Params.Quad = 1
        model.Params.NumericFocus = 3
        model.Params.FeasibilityTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        model.update()
        # A retained simplex basis takes precedence over PStart. Discard it
        # when explicitly handing over a verified point between changed rows.
        model.reset()
        model.setAttr('PStart', model.getVars(), primal_start)
        optimize_budgeted(model, phase=phase)
        return int(model.Status)
    optimize_budgeted(model, phase=phase)
    if model.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD, gp.GRB.NUMERIC):
        model.Params.Presolve = 0
        model.Params.Method = 0
        optimize_budgeted(model, phase=phase)
    return int(model.Status)


def _stationarity(model: Any, state: dict, economic: Any, magnitude: float,
                  *, omit_constraints: tuple = (), point: dict[str,float] | None = None) -> dict:
    if economic.size()==0:
        value=float(economic.getConstant())
        return dict(status=gp.GRB.OPTIMAL,original_price_domain=True,accepted=True,
                    relative_gap=0.,objective=value,tangent_objective=value,
                    certificate='constant_objective_on_original_feasible_domain')
    from ces_tangent_reduction import solve_reduced_tangent
    primal_start = [point[v.VarName] for v in model.getVars()] if point is not None else list(model.X)
    values=_values(state,primal_start)
    trial = model.copy()
    attach_budget(trial, getattr(model, '_nzf_solve_budget', None))
    try:
        for row in (*omit_constraints, *state.get('solution_selection_constraints', [])):
            trial.remove(trial.getConstrByName(row.ConstrName))
        linearize_at(trial, state, values, cloned=True)
        for var, lower, upper in state.get('price_bounds', {}).values():
            target = trial.getVarByName(var.VarName); target.LB, target.UB = lower, upper
        return solve_reduced_tangent(trial,economic,primal_start,magnitude)
    finally:
        trial.dispose()


def _solution_selection_rows(model: Any, values: list[float], *, prefix: str,
                             exact: bool = True) -> list:
    """Materialize all verified coordinates without reoptimizing their values.

    Original equations remain in the model. Normalized equalities retain
    dependent quantities whose different units otherwise destabilize cost-stage
    loading. Every temporary row is removed for original-domain stationarity
    and before the independent land-source optimization.
    """
    defined = set()
    if not exact:
        from ces_tangent_reduction import AFFINE_DEFINITIONS
        for row in model.getConstrs():
            if row.Sense != '=':
                continue
            for name, replacement in AFFINE_DEFINITIONS:
                if row.ConstrName.startswith(name):
                    defined.add(replacement+row.ConstrName[len(name):])
                    break
    rows = []
    for var, value in zip(model.getVars(), values):
        if var.LB == var.UB or var.VarName in defined:
            continue
        value = min(var.UB, max(var.LB, value))
        floor = 1e-6 if var.VarName.startswith(('Pc[', 'Pw[')) else 1.
        scale = max(abs(value), floor)
        if exact:
            rows.append(model.addConstr(var/scale == value/scale,
                                        name=f'{prefix}_exact_{var.index}'))
        else:
            radius = 1e-9*scale
            rows.append(model.addConstr(var/scale >= max(var.LB, value-radius)/scale,
                                        name=f'{prefix}_lower_{var.index}'))
            rows.append(model.addConstr(var/scale <= min(var.UB, value+radius)/scale,
                                        name=f'{prefix}_upper_{var.index}'))
    return rows


def _load_solution_coordinates(model: Any, values: list[float], *, prefix: str,
                               primal_start: list[float], attempts: list) -> tuple:
    """Bounded numerical loading; neither attempt supplies an optimality proof.

    Fully selected quantities avoid the ill-conditioned economic pivoting seen
    in the global model. Rounded candidates can require the established tiny
    independent-coordinate neighborhood instead. All failed attempts are
    recorded, and the common solve budget and original acceptance gates apply.
    """
    for exact in (True, False):
        rows = _solution_selection_rows(model, values, prefix=prefix, exact=exact)
        status = _optimize_lp(model, primal_start=primal_start)
        method = 'normalized_full_point' if exact else 'independent_coordinate_neighborhood'
        attempts.append(dict(method=method, status=status, temporary_rows=len(rows)))
        if status == gp.GRB.OPTIMAL:
            return rows, method
        model.remove(rows)
        model.update()
    raise RuntimeError(f'CES verified-coordinate loading failed: {attempts}')


def _polish(model: Any, state: dict, economic: Any, *, anchor: dict | None = None) -> dict:
    values = _values(state,anchor)
    primal_start = list(model.X)
    prices = {rec[field].index: (rec[field], float(rec[field].X) if anchor is None else anchor[rec[field].VarName])
              for rec in state['records'].values() for field in ('pd', 'pm')}
    # Extraction retains the verified coordinates. Use the point's
    # source shares directly: quantity*price derivatives can fall below the
    # solver's coefficient floor for small accounts with large absolute prices.
    # The unrestricted stationarity problem still uses the complete tangent.
    linearize_at(model, state, values, initial=True)
    selection_point = (primal_start if anchor is None else
                       [anchor[v.VarName] for v in model.getVars()])
    model.setObjective(economic)
    model.Params.ObjScale=max(1.,max((abs(economic.getCoeff(i)) for i in range(economic.size())),default=0.))
    model.Params.Method = 1
    model.Params.Presolve = 0
    model.Params.FeasibilityTol = 1e-9
    attempts = []
    rows, method = _load_solution_coordinates(model, selection_point,
        prefix='ces_solution_coordinate', primal_start=primal_start, attempts=attempts)
    state['solution_selection_constraints'] = rows
    # Recompute the uncoupled reporting index. This does not change physical
    # demand, source prices, source-demand equations, or the economic objective.
    residual, _ = ces_error(state)
    if residual > CES_TOL:
        primal_start = list(model.X)
        for rec in state['records'].values():
            _, hd, hi = rec['account'].hicks(rec['pd'].X, rec['pm'].X)
            mass=rec['source_pool']['mass'].X if rec.get('source_pool') else 1.
            model.chgCoeff(rec['cquantity'], rec['composite'], hd+hi*mass)
            model.chgCoeff(rec['cquantity'], rec['qd'], -1.)
            rec['cquantity'].RHS = rec['bio']
        if _optimize_lp(model, primal_start=primal_start) != gp.GRB.OPTIMAL:
            raise RuntimeError(f'CES reporting-index refresh failed: status={model.Status}')
        residual, _ = ces_error(state)
    if residual > CES_TOL:
        raise RuntimeError(f'CES candidate extraction failed original functions: residual={residual}')
    return dict(status=int(model.Status), original_ces_residual=residual,
                selection_mode=method, loading_attempts=attempts,
                price_selection_relative_radius=0. if method=='normalized_full_point' else 1e-9,
                selected_prices=len(prices),
                selected_coordinates=len(rows) if method=='normalized_full_point' else len(rows)//2,
                economic_objective=float(economic.getValue()))


def _optimize_feasible_ces(model, state, economic, magnitude, audit, logger, *,
                           max_iterations, point=None, point_error_sum=None):
    """Optimize a feasible CES seed; certify only the resulting new optimum."""
    penalty = 1.
    model.Params.Method = 2
    model.Params.BarConvTol = 1e-11
    for iteration in range(max_iterations):
        if point is None:
            before = float(economic.getValue())/magnitude
            _, old_sum = ces_error(state)
        else:
            before = (economic.getConstant() + sum(economic.getCoeff(i)*point[economic.getVar(i).VarName]
                      for i in range(economic.size())))/magnitude
            old_sum = point_error_sum
        centers = {rec[field].index: (rec[field], float(rec[field].X) if point is None else point[rec[field].VarName],
                   rec['account'].domestic_price if field=='pd' else rec['account'].import_price)
                   for rec in state['records'].values() for field in ('pd', 'pm')}
        linearize_at(model, state, _values(state, point))
        _restore_price_bounds(state)
        proximity = gp.quicksum(((var-value)/reference)**2 for var, value, reference in centers.values())
        accepted = False
        for attempt in range(12):
            model.setObjective(economic/magnitude+penalty*proximity)
            optimize_budgeted(model, phase='CES-fallback')
            if model.Status in (gp.GRB.NUMERIC, gp.GRB.SUBOPTIMAL):
                retry = dict(iteration=iteration, attempt=attempt, initial_status=int(model.Status))
                audit.setdefault('proximal_numeric_retries', []).append(retry)
                model.Params.Method=0
                model.Params.Presolve=0
                optimize_budgeted(model, phase='CES-fallback-same-QP-primal-retry')
                retry['retry_status']=int(model.Status)
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f'CES proximal subproblem failed: status={model.Status}')
            current = float(economic.getValue())/magnitude
            residual, total = ces_error(state)
            merit = current+10.*total
            if merit <= before+10.*old_sum+1e-10:
                accepted = True
                break
            penalty *= 4.
        row = dict(iteration=iteration, economic_objective=current*magnitude,
                   original_ces_residual=residual, merit=merit, penalty=penalty, accepted=accepted)
        audit['iterations'].append(row)
        if iteration % 25 == 0: _save(model, audit)
        if not accepted:
            raise RuntimeError('CES proximal merit search failed')
        point = None
        penalty = max(1e-8, penalty*.8)
        if residual <= SOLVE_RESIDUAL_TOL:
            stationarity = _stationarity(model, state, economic, magnitude)
            row['stationarity'] = stationarity
            if stationarity['accepted']:
                audit['extraction'] = _polish(model, state, economic)
                state['stationarity'] = stationarity
                state['method'] = audit['method']
                state['converged'] = True
                audit['accepted'] = True
                state['verified_initial_point'] = {v.VarName: float(v.X) for v in model.getVars()}
                logger.info('[CES] local original-domain stationarity gap=%.6g; original residual=%.6g',
                            stationarity['relative_gap'], audit['extraction']['original_ces_residual'])
                return int(model.Status)
    raise RuntimeError('CES local stationarity did not converge within the iteration budget')


def optimize_ces_from_point(model: Any, logger: Any, point: dict[str, float]) -> int:
    """Load a full feasible point, then certify it on the original price domain.

    Temporary normalized coordinate rows load an LP solution without losing the
    nonlinear feasible seed. They are removed from the independent stationarity
    problem and replaced for extraction. Explicit objective transitions resume
    optimization; ordinary nonstationary certification requests remain rejected.
    """
    import numpy as np
    cache=model._nzf_cache;state=cache['armington_ces']
    reoptimize = state.pop('reoptimize_from_verified_seed', False)
    if state.get('native_nonlinear'):
        raise ValueError('A verified CES seed cannot replace native CE global optimization')
    model.update();variables=model.getVars()
    x=np.array([float(point[v.VarName]) for v in variables])
    if not np.isfinite(x).all():raise ValueError('CES initial point is not finite')
    values=_values(state,x)
    for key,rec in state['records'].items():
        dp,mp,physical=values[key];cost,hd,hi=rec['account'].hicks(dp,mp)
        actual=[x[rec[field].index] for field in ('price','imports','composite')]
        mass=values['_source_pools'][key[1:]]['mass'] if rec.get('source_pool') else 1.
        h=hd+hi*mass
        expected=[cost,physical*hi*mass/h,physical/h]
        scale=[max(cost,1e-8),max(physical,1e-6),max(expected[2],1e-6)]
        if max(abs(a-b)/s for a,b,s in zip(actual,expected,scale))>SOLVE_RESIDUAL_TOL:
            raise ValueError(f'CES initial point fails original functions: {key}')
    if state.get('source_pools'):
        from trade_source_model import source_pool_residuals
        pool_error, _ = source_pool_residuals(state,lambda var:float(x[var.index]))
        if pool_error>SOLVE_RESIDUAL_TOL:
            raise ValueError(f'Source-pool initial point fails original functions: {pool_error}')
    if any(x[v.index]!=0. for v in state['linearization_slacks']):
        raise ValueError('CES initial point retains restoration flow')
    linearize_at(model,state,values);model.update()
    A=model.getA().tocsr();rhs=np.array(model.RHS);sense=np.array(model.Sense);lhs=A@x
    residual=np.where(sense=='=',abs(lhs-rhs),np.where(sense=='<',np.maximum(lhs-rhs,0.),np.maximum(rhs-lhs,0.)))
    scale=np.maximum.reduce([np.ones(len(rhs)),abs(rhs),abs(A)@abs(x)])
    bound=np.maximum(np.maximum(np.array(model.LB)-x,x-np.array(model.UB)),0.)/np.maximum(1.,abs(x))
    error=max(float((residual/scale).max()),float(bound.max()))
    if error>SOLVE_RESIDUAL_TOL:
        i=int(np.argmax(residual/scale));j=int(np.argmax(bound))
        raise ValueError(f'CES initial point fails original linear rows or bounds: {error}; '
                         f'row={model.getConstrs()[i].ConstrName} residual={residual[i]/scale[i]}; '
                         f'variable={variables[j].VarName} bound_error={bound[j]}')
    audit=dict(method='verified_seed_original_domain_stationarity',certificate='local_CES_stationarity',
        global_nonconvex_optimality=False,accepted=False,initial_original_error=error,
        initial_candidate_tolerance=SOLVE_RESIDUAL_TOL,
        original_ces_acceptance_tolerance=CES_TOL,stationarity_tolerance=STATIONARITY_TOL)
    state['proximal_audit']=audit;state['pre_fallback_objective']=model.getObjective()
    state['restoration_bounds']=[(v,float(v.LB),float(v.UB)) for v in state['linearization_slacks']]
    for v in state['linearization_slacks']:v.UB=0.
    model.update()
    audit['exact_zero_bound_proofs']=_exact_zero_bounds(model,state)
    economic,removed=clean_fixed_objective(model,model.getObjective())
    # The reconstructed point is verified in physical units, but decimal
    # serialization and elimination need not satisfy every LP row to its raw
    # absolute tolerance when different raw units are mixed. Normalized result
    # coordinates retain all original rows; their original-unit errors are
    # checked separately and all selection rows leave the domain certificate.
    pins = []
    success=False
    try:
        linearize_at(model,state,values,initial=True)
        model.setObjective(economic);model.Params.Method=1;model.Params.NumericFocus=3
        model.Params.ObjScale=max(1.,max((abs(economic.getCoeff(i)) for i in range(economic.size())),default=0.))
        model.Params.FeasibilityTol=1e-9;model.Params.OptimalityTol=1e-9
        audit['loading_attempts'] = []
        pins, method = _load_solution_coordinates(model, x.tolist(),
            prefix='ces_initial_coordinate', primal_start=x.tolist(), attempts=audit['loading_attempts'])
        residual,_=ces_error(state)
        # Loading and final extraction use the same original-function contract.
        # SOLVE_RESIDUAL_TOL remains the stricter search/initial-candidate target;
        # it is not a second, inconsistent acceptance gate for an LP extraction.
        audit['loaded_original_ces_residual']=residual
        if residual>CES_TOL:raise RuntimeError(f'CES loaded point fails original functions: {residual}')
        stationarity=_stationarity(model,state,economic,max(1.,abs(economic.getValue())),
                                   omit_constraints=tuple(pins),point=point)
        audit.update(stationarity=stationarity,fixed_objective_terms=removed,temporary_selection_rows=len(pins),
                     seed_price_relative_radius=0. if method=='normalized_full_point' else 1e-9,
                     selection_mode=method)
        if not stationarity['accepted']:
            if not reoptimize:
                raise RuntimeError(f'CES initial point is feasible but not stationary on the original domain: {stationarity}')
            _, old_sum = ces_error(state)
            magnitude = max(1., abs(economic.getValue()))
            model.remove(pins); pins=[]
            audit.update(method='proximal_sequential_programming',
                         initialization='verified_feasible_objective_handoff',
                         seed_stationarity=stationarity, iterations=[])
            status = _optimize_feasible_ces(model, state, economic, magnitude,
                audit, logger, max_iterations=2500, point=point, point_error_sum=old_sum)
            success=True
            return status
        model.remove(pins);pins=[]
        audit['extraction']=_polish(model,state,economic,anchor=point)
        cost_gap=abs(audit['extraction']['economic_objective']-stationarity['objective'])/max(1.,abs(stationarity['objective']))
        audit['extraction']['relative_cost_change_from_verified_point']=cost_gap
        if cost_gap>STATIONARITY_TOL:
            raise RuntimeError(f'CES extraction changed the independently verified objective: {cost_gap}')
        state.update(stationarity=stationarity,method=audit['method'],converged=True)
        audit['accepted']=True;success=True
        state['verified_initial_point']=dict(point)
        logger.info('[CES] verified seed accepted only after original-domain stationarity: %s',stationarity)
        return int(model.Status)
    finally:
        if pins:model.remove(pins)
        if not success:clear_ces_solution_selection(model,preserve_audit=True)
        _save(model,audit)


def optimize_ces_fallback(model: Any, logger: Any, *, max_iterations: int = 2500) -> int:
    state = model._nzf_cache['armington_ces']
    if state.get('native_nonlinear'):
        raise ValueError('The local CES fallback cannot replace native CE global optimization')
    original_params = {name: getattr(model.Params, name) for name in
                       ('Method', 'Presolve', 'BarConvTol', 'FeasibilityTol')}
    audit = dict(method='proximal_sequential_programming', certificate='local_CES_stationarity',
                 global_nonconvex_optimality=False, accepted=False, iterations=[],
                 original_ces_acceptance_tolerance=CES_TOL,
                 solve_residual_tolerance=SOLVE_RESIDUAL_TOL,
                 stationarity_tolerance=STATIONARITY_TOL)
    state['proximal_audit'] = audit
    state['pre_fallback_objective'] = model.getObjective()
    state['restoration_bounds'] = [(v, float(v.LB), float(v.UB)) for v in state['linearization_slacks']]
    success = False
    try:
        _restore_price_bounds(state)
        for var, lower, upper in state['restoration_bounds']: var.LB, var.UB = lower, upper
        for var in state.get('price_linearization_slacks', []):
            var.UB = gp.GRB.INFINITY
        scale = float(model._nzf_cache.get('qty_scale', 1.))
        initial = {key: (rec['account'].domestic_price, rec['account'].import_price,
                        max(rec['account'].quantity/scale, 1e-9)) for key, rec in state['records'].items()}
        if state.get('source_pools'):
            initial['_source_pools']={key:dict(rec['iterate']) for key,rec in state['source_pools'].items()}
        # Keep the original import and export price responses in restoration.
        # Frozen reference shares can contradict hard source/land capacities
        # even when the exact CES market has a feasible stationary solution.
        linearize_at(model, state, initial)
        audit['initialization'] = 'full_CES_price_and_quantity_tangent'
        state['converged'] = False
        state['damping_override'] = .3
        state['trust_factor'] = 2.
        initial_status = _optimize_lp(model)
        if initial_status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD) and state.get('source_linearization_slacks'):
            # A tangent to the concave source cost can be infeasible at the
            # reference prices even with an exact feasible CES solution.
            # Restore it once; all temporary quantities must return to zero.
            audit['source_initialization_restoration'] = dict(initial_status=initial_status)
            for var in state['source_linearization_slacks']:
                var.UB = gp.GRB.INFINITY
            initial_status = _optimize_lp(model)
            audit['source_initialization_restoration']['restored_status'] = initial_status
        if initial_status != gp.GRB.OPTIMAL:
            raise RuntimeError(f'CES fallback initial LP failed: status={model.Status}')
        # Intermediate restoration is removed before accepting any seed.
        for iteration in range(240):
            if iteration >= 10:
                state['trust_factor'] = 1.+max(1e-9, .2*.5**((iteration-10)//5))
                # Close restoration only after the exact functions converge.
                # A fixed iteration cutoff can reject a feasible curved system.
            residual = update_ces_approximation(model, state)
            if state['converged']:
                break
            status = _optimize_lp(model)
            if status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD, gp.GRB.NUMERIC):
                tightened = [dict(variable=v.VarName, index=v.index,
                    original_bounds=[float(lower), float(upper)], current_bounds=[float(v.LB), float(v.UB)])
                    for v, lower, upper in state.get('price_bounds', {}).values()
                    if v.LB > lower or v.UB < upper]
                if tightened:
                    retry = dict(iteration=iteration, guarded_status=status, price_bounds=tightened,
                                 original_domain_status=None)
                    audit.setdefault('original_domain_retries', []).append(retry)
                    output = model._nzf_cache.get('output_dir')
                    if output:
                        folder = Path(output)/'Diagnostics'; folder.mkdir(parents=True, exist_ok=True)
                        path = folder/f'ces_seed_guard_failed_{iteration}.mps'
                        model.write(str(path))
                        retry['guarded_model_mps'] = str(path)
                        _save(model, audit)
                    # The trust box is an iteration safeguard, not the economic
                    # price domain. Retry once on that original domain, with the
                    # same rows, objective, restoration bounds and shared budget.
                    _restore_price_bounds(state)
                    model.update()
                    status = _optimize_lp(model)
                    retry['original_domain_status'] = status
            if status != gp.GRB.OPTIMAL:
                raise RuntimeError(f'CES seed restoration failed: iteration={iteration}, status={model.Status}')
        else:
            raise RuntimeError(f'CES feasible seed did not converge: residual={residual}')
        if any(abs(v.X)>1e-9 for v in state['linearization_slacks']):
            raise RuntimeError('CES seed retains an intermediate restoration flow')
        # Hard zero, regardless of how quickly the seed converged.
        for var in state['linearization_slacks']: var.UB = 0.
        # All seed updates are complete; an equivalent solve applies hard bounds.
        if _optimize_lp(model) != gp.GRB.OPTIMAL:
            raise RuntimeError('CES hard-zero restoration verification failed')
        economic, removed = clean_fixed_objective(model, state['pre_fallback_objective'])
        magnitude = max(1., abs(economic.getValue()))
        audit.update(seed_iterations=iteration+1, fixed_objective_terms=removed)
        # A calibrated or warm-started model may already be stationary. Do not
        # introduce a numerical QP step merely to rediscover that same point.
        if max_iterations > 0 and ces_error(state)[0] <= SOLVE_RESIDUAL_TOL:
            stationarity = _stationarity(model, state, economic, magnitude)
            audit['seed_stationarity'] = stationarity
            if stationarity['accepted']:
                audit['extraction'] = _polish(model, state, economic)
                state.update(stationarity=stationarity, method=audit['method'], converged=True)
                audit['accepted'] = True
                success = True
                return int(model.Status)
        status = _optimize_feasible_ces(model, state, economic, magnitude, audit, logger,
                                        max_iterations=max_iterations)
        success = True
        return status
    except Exception as exc:
        audit['error'] = f'{type(exc).__name__}: {exc}'
        output = model._nzf_cache.get('output_dir')
        if output:
            # Preserve the failing tangent rows and trust bounds before cleanup.
            folder = Path(output)/'Diagnostics'; folder.mkdir(parents=True, exist_ok=True)
            model.update()
            audit['failure_state'] = dict(status=int(model.Status),
                damping=state.get('damping_override'), trust_factor=state.get('trust_factor'),
                history=state.get('history', [])[-5:], accounts=[],
                restoration_bounds=[dict(variable=v.VarName, index=v.index, lower=float(v.LB), upper=float(v.UB))
                                    for v in state['linearization_slacks']])
            for key, rec in state['records'].items():
                pd = rec['pd']; pm = rec['pm']
                _, lower, upper = state.get('price_bounds', {}).get(pd.index, (pd, pd.LB, pd.UB))
                audit['failure_state']['accounts'].append(dict(key=list(key),
                    sigma=rec['account'].sigma, iterate=list(rec['iterate']), bio=rec['bio'],
                    domestic_price_variable=pd.VarName, domestic_price_index=pd.index, original_domestic_bounds=[float(lower), float(upper)],
                    current_domestic_bounds=[float(pd.LB), float(pd.UB)],
                    import_price_variable=pm.VarName, import_price_index=pm.index, import_price_bounds=[float(pm.LB), float(pm.UB)],
                    constraints={name: rec[name].ConstrName for name in ('cprice','cimport','cquantity')}))
            audit['failure_models'] = []
            for suffix in ('lp', 'mps'):
                path = folder/f'ces_proximal_failed.{suffix}'
                model.write(str(path))
                audit['failure_models'].append(str(path))
        raise
    finally:
        if not success: clear_ces_solution_selection(model, preserve_audit=True)
        for name, value in original_params.items(): setattr(model.Params, name, value)
        _save(model, audit)
