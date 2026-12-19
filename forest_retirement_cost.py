"""Conditional resource allocation with mutually exclusive national land uses."""
from dataclasses import dataclass
import math
from time import monotonic

import gurobipy as gp
import numpy as np
from scipy import sparse


@dataclass
class RetirementOptimum:
    status: int
    delta: np.ndarray | None
    objective: float | None
    bound: float | None


def minimize_retirement_allocation(objective, equalities, equality_rhs, inequalities,
                                   inequality_rhs, bounds, reference, pairs, seconds):
    """Optimize changes from a reference, applying the SOS1 to absolute allocations."""
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.start()
        with gp.Model('national_retirement_allocation', env=env) as model:
            model.Params.Threads = 2
            model.Params.TimeLimit = seconds
            model.Params.IntFeasTol = model.Params.FeasibilityTol = model.Params.OptimalityTol = 1e-9
            model.Params.MIPGap = 1e-11
            model.Params.MIPGapAbs = 1e-12
            model.Params.NumericFocus = 2
            model.Params.PreSOS1BigM = 0
            delta = model.addMVar(len(objective), lb=bounds[:,0], ub=bounds[:,1], obj=objective)
            if equalities.shape[0]:
                model.addMConstr(equalities, delta, '=', equality_rhs)
            if inequalities.shape[0]:
                model.addMConstr(inequalities, delta, '<', inequality_rhs)
            delta_variables = delta.tolist()
            for first, second in pairs:
                activities = []
                for j in (first, second):
                    activity = model.addVar(lb=0., ub=reference[j]+bounds[j,1])
                    model.addConstr(activity == reference[j]+delta_variables[j])
                    activity.Start = max(0., reference[j])
                    activities.append(activity)
                model.addSOS(gp.GRB.SOS_TYPE1, activities)
            delta.Start = np.zeros(len(objective))
            model.optimize()
            if not model.SolCount:
                return RetirementOptimum(model.Status, None, None, None)
            return RetirementOptimum(model.Status, delta.X, model.ObjVal, model.ObjBound)


def stationary_retirement_bound(original, resource_rows, allocation, point, costs, locks, objective, seconds, candidate=None, *, include_physical=False, area_unit=1.):
    """Land lower bound with the native allocation stationarity and complementarity.

    A globally cost-minimizing market also has to support its national scarcity
    rents. Leave all these rents free. Sales, producer-price and demand equations
    can be omitted from this relaxation without excluding any original solution.
    Quantities supplied to the resource network are fixed by the market stage.
    """
    var_names, row_names = original.VarName, original.ConstrName
    row_index = {name:i for i,name in enumerate(row_names)}
    matrix = original.getA().tocsr()
    stationarity = np.array([i for i,r in enumerate(row_names)
                             if r.startswith('PhysicalResourceAllocationStationarity[')],dtype=int)
    free = set(allocation) | set(matrix[stationarity].indices)
    selected_rows = set(resource_rows) | set(stationarity)
    pairs = [tuple(var.index for var in original.getSOS(s)[1]) for s in original.getSOSs()]
    for pair in pairs:
        if any(j in free for j in pair):
            for j in pair:
                name = var_names[j]
                if name.startswith('PhysicalResource') and 'Slack[' in name:
                    free.add(j)
                    selected_rows.add(row_index[name.replace('Slack[','SlackDefinition[')])
    rr, cols = np.array(sorted(selected_rows)), np.array(sorted(free))
    local = {j:i for i,j in enumerate(cols)}
    physical = np.array([local[j] for j in allocation])
    if candidate is None:
        candidate = point
    # Keep the original price and activity coordinates. Use their physical magnitudes
    # to normalize equivalent primal and stationarity equations in the auxiliary solve.
    other = point.copy()
    other[cols] = 0.
    block = matrix[rr][:,cols].tocsr()
    quantity = np.asarray(original.RHS)[rr]-matrix[rr]@other
    peak = abs(block).max(axis=1).toarray().ravel()
    magnitude = abs(block)@abs(candidate[cols])
    station = np.isin(rr,stationarity)
    # On a numerically infeasible relaxation, retry once without amplifying
    # sub-unit price equations. All coefficients, locks and SOS sets are equivalent.
    deadline = monotonic()+seconds
    attempts = []
    for unit_floor in (0.,1.):
        minimum = np.where(station & (peak>0.),np.maximum(unit_floor,peak*1e-5),1.)
        row_unit = np.maximum.reduce([minimum,abs(quantity),np.minimum(peak,np.maximum(minimum,magnitude))])
        target = quantity/row_unit
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag',0)
            env.start()
            with gp.Model('national_land_at_stationary_resource_prices',env=env) as model:
                model.Params.Threads = 2
                model.Params.TimeLimit = max(0., deadline-monotonic())
                model.Params.NumericFocus = 2
                model.Params.FeasibilityTol = model.Params.OptimalityTol = model.Params.IntFeasTol = 1e-9
                model.Params.MIPGap, model.Params.MIPGapAbs = 1e-11, 1e-12
                model.Params.PreSOS1BigM = 0
                x = model.addMVar(len(cols),lb=np.asarray(original.LB)[cols],ub=np.asarray(original.UB)[cols])
                model.addMConstr(block.multiply(1./row_unit[:,None]).tocsr(),x,np.asarray(original.Sense)[rr],target)
                vs = x.tolist()
                for pair in pairs:
                    if all(j in local for j in pair):
                        model.addSOS(gp.GRB.SOS_TYPE1,[vs[local[j]] for j in pair])
                bill = costs/max(1.,abs(costs).max())
                ceiling = float(bill@point[allocation])
                bill_scale = max(1.,abs(ceiling))
                model.addConstr((bill/bill_scale)@x[physical] <= ceiling/bill_scale)
                for c,maximum in locks:
                    lock_scale = max(1.,abs(maximum))
                    model.addConstr((c/lock_scale)@x[physical] <= maximum/lock_scale)
                value = objective@x[physical]
                reference_area = 0.
                if area_unit != 1.:
                    # Certify the change in hectares relative to the feasible market.
                    # Presolve derives its own finite SOS bounds from the same equations.
                    reference_area = float(objective@candidate[allocation])
                    model.Params.Presolve = 2
                    model.Params.PreSOS1BigM = -1.
                    model.Params.DualReductions = 0
                    model.Params.NumericFocus = model.Params.MIPFocus = 3
                    model.Params.MIPGap = 0.
                    model.Params.MIPGapAbs = 1e-12 * area_unit
                model.setObjective(area_unit * (value - reference_area))
                x.Start = candidate[cols]
                model.optimize()
                attempts.append(dict(minimum_price_equation_unit=unit_floor,status=int(model.Status),solutions=int(model.SolCount)))
                if (unit_floor==0. and model.Status==gp.GRB.INFEASIBLE and np.any(row_unit[station]<1.)
                        and monotonic()<deadline):
                    continue
                if model.Status!=gp.GRB.OPTIMAL or not model.SolCount:
                    raise RuntimeError(f'Conditional land bound with original resource prices failed, attempts {attempts}')
                result = dict(bound=reference_area+float(model.ObjBound)/area_unit,
                            incumbent=reference_area+float(model.ObjVal)/area_unit,objective_unit=area_unit,stationarity_rows=len(stationarity),
                            resource_rows=len(resource_rows),sos=model.NumSOS,free_variables=len(cols),minimum_price_equation_unit=unit_floor,attempts=attempts)
                if include_physical:
                    result['physical_witness'] = x.X[physical]
                return result


@dataclass
class RetirementMarketInputs:
    allocations: np.ndarray
    names: list[str] | np.ndarray
    physical: sparse.csr_matrix
    rhs: np.ndarray
    sense: np.ndarray
    rent_indices: np.ndarray
    rent_conversion: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    costs: np.ndarray
    pairs: list[tuple[int, int]]


def retirement_pattern_at_market(point, problem, seconds):
    """Select displaced national uses by their real cost after valuing the shared resource equalities."""
    allocations, names = problem.allocations, problem.names
    physical, rhs, sense = problem.physical, problem.rhs, problem.sense
    rent_indices, rent_conversion = problem.rent_indices, problem.rent_conversion
    lower, upper, costs, pairs = problem.lower, problem.upper, problem.costs, problem.pairs
    block=physical[:,allocations].tocsr()
    active=np.flatnonzero(block.getnnz(axis=1))
    block=block[active]
    rows=physical[active]
    right=rhs[active]
    signs=np.where(sense[active]=='>',-1.,1.)
    equal=sense[active]=='='
    amounts=point[allocations]
    units=np.minimum(abs(block).max(axis=1).toarray().ravel(),
                     np.maximum.reduce([np.ones(len(active)),abs(right),abs(rows)@abs(point)]))
    residual = np.empty(len(right))
    for i, bound in enumerate(right):
        start, end = rows.indptr[i:i+2]
        terms = -rows.data[start:end] * point[rows.indices[start:end]]
        residual[i] = math.fsum([bound, *terms]) / units[i]
    scaled=block.multiply((1./units)[:,None]).tocsr()
    cost_unit=max(1.,abs(costs).max(initial=0.))
    result=minimize_retirement_allocation(costs/cost_unit,scaled[equal],residual[equal],
        scaled[~equal].multiply(signs[~equal,None]),(signs*residual)[~equal],np.column_stack([lower-amounts,upper-amounts]),
        amounts,pairs,seconds)
    if result.status!=2 or result.delta is None:
        raise RuntimeError(f'No global national-retirement cost bound at the cleared market, status {result.status}')
    base=math.fsum(costs*amounts)
    gap=-result.bound*cost_unit
    tolerance=1e-5+1e-9*abs(base)
    report=dict(original_operating_cost=base,minimum_operating_cost=base-gap,operating_gap=gap,
                operating_tolerance=tolerance,retirement_pairs=len(pairs))
    if abs(gap)<=tolerance:
        return {},{},report
    if gap<0. or abs(result.objective-result.bound)*cost_unit>tolerance:
        raise RuntimeError(f'Inconsistent national-retirement lower and upper bound: {report}')
    # A local move may release or use a global resource. Its cleared marginal value
    # must be restored before attributing a saving to a country.
    countries=np.array([name.partition('[')[2].split(',',1)[0] for name in names])
    shared=np.array([i for i in range(len(active)) if len(set(countries[block.indices[block.indptr[i]:block.indptr[i+1]]]))>1],dtype=int)
    common=active[shared]
    priced=costs+np.asarray(block[shared].T@(rent_conversion[common]*point[rent_indices[common]])).ravel()
    savings={c:math.fsum(priced[countries==c]*result.delta[countries==c]) for c in set(countries)}
    local_roundoff=max(1e-5,32.*math.ulp(base))
    affected={c for c,spending in savings.items() if spending < -local_roundoff}
    target=amounts+result.delta
    chosen={}
    for first,second in pairs:
        if countries[first] not in affected:
            continue
        if max(target[first],target[second])>1e-8:
            open_index,close_index=(first,second) if target[first]>target[second] else (second,first)
            chosen[names[open_index]]=names[close_index]
    if not chosen:
        raise RuntimeError(f'The lower resource bill has no attributable legal retirement switch: {report}')
    allocations_for_start={names[k]:float(x) for k,x in enumerate(target) if countries[k] in affected}
    report['country_cost_changes']={c:savings[c] for c in sorted(affected)}
    return chosen,allocations_for_start,report


def reprice_cleared_retirement(x, native_point, problem, coordinates, scale, original_lower, original_upper,
                              lower, upper, equality, selectors, evaluate, derivative, deadline, runtime=None):
    """Reprice one evidenced set of cheaper national choices on the original country/commodity/land equations."""
    import time
    from bio_market_equilibrium import _correct_market_branch
    if time.monotonic() >= deadline:
        raise RuntimeError('No solve time remains to check the national retirement bill')
    point=native_point(x)
    choices,physical,original=retirement_pattern_at_market(point,problem,min(120.,deadline-time.monotonic()))
    if not choices:
        return x,dict(original=original,recomputed=False)
    column={name:i for i,name in enumerate(coordinates)}
    lo,hi=lower.copy(),upper.copy()
    for opened,closed in choices.items():
        i,j=column[opened],column[closed]
        lo[i],hi[i]=original_lower[i]/scale[i],original_upper[i]/scale[i]
        lo[j]=hi[j]=0.
    initial=x.copy()
    for name,amount in physical.items():
        j=column.get(name)
        if j is not None:
            initial[j]=amount/scale[j]
    initial=np.clip(initial,lo,hi)
    def natural(q,marginal):
        errors=q-np.clip(q-marginal,lo,hi)
        errors[equality]=marginal[equality]
        return errors
    prices=np.flatnonzero([name.startswith(('Pc[','Ps[','Pw[','Qs[','ImportMass[','ImportIndexTotal[','bioenergy_processing['))
                            for name in coordinates])
    # Keep the existing optional simultaneous nonlinear solver when it is available.
    # The temporary national choice changes numeric search bounds only.
    if runtime is not None:
        import os
        from path_capi_python import JacobianStructure, PATHLoader, solve_nonlinear_mcp
        free=np.delete(np.arange(len(x)),selectors)
        visiting=initial.copy()
        def value(v):
            visiting[free]=v
            return evaluate(visiting)[free]
        def jacobian(v):
            visiting[free]=v
            return derivative(visiting)[free][:,free].tocsc()
        first=jacobian(initial[free]);first.sort_indices()
        if PATHLoader.check_license(runtime,len(free),first.nnz):
            structure=JacobianStructure((first.indptr[:-1]+1).tolist(),np.diff(first.indptr).tolist(),(first.indices+1).tolist())
            def entries(v):
                current=jacobian(v);current.sort_indices()
                return current.data
            before=os.environ.get('PATH_CAPI_OPTIONS')
            try:
                for _ in range(2):
                    remaining=deadline-time.monotonic()
                    if remaining <= 0.:
                        break
                    os.environ['PATH_CAPI_OPTIONS']=(before or '')+f';convergence_tolerance 1e-10;major_iteration_limit 150;time_limit {min(35.,remaining):.3f};output no'
                    solver=solve_nonlinear_mcp(runtime,n=len(free),lb=lo[free],ub=hi[free],x0=initial[free],
                        callback_f=value,callback_jac=entries,jacobian_structure=structure,output=False)
                    candidate=initial.copy()
                    candidate[free]=np.clip(np.asarray(solver.x),lo[free],hi[free])
                    old_error=natural(initial,evaluate(initial))[free]
                    new_error=natural(candidate,evaluate(candidate))[free]
                    if np.linalg.norm(new_error)<np.linalg.norm(old_error):
                        initial=candidate
                    if np.max(abs(new_error)) <= 1e-10:
                        break
            finally:
                if before is None:
                    os.environ.pop('PATH_CAPI_OPTIONS',None)
                else:
                    os.environ['PATH_CAPI_OPTIONS']=before
    corrected,steps=_correct_market_branch(initial,lo,hi,equality,selectors,prices,evaluate,derivative,natural,deadline)
    residual=natural(corrected,evaluate(corrected));residual[selectors]=0.
    peak=float(np.max(abs(residual)))
    if peak>1e-10:
        raise RuntimeError(f'One joint reprice of the evidenced retirement pattern did not clear: {peak}')
    remaining = deadline-time.monotonic()
    if remaining <= 0.:
        raise RuntimeError('The national retirement reprice exhausted its deadline before cost recertification')
    _,_,rechecked=retirement_pattern_at_market(native_point(corrected),problem,min(120.,remaining))
    if abs(rechecked['operating_gap'])>rechecked['operating_tolerance']:
        raise RuntimeError(f'The repriced market still exceeds the globally minimum resource bill: {rechecked}')
    return corrected,dict(original=original,recomputed=True,rechecked=rechecked,market_maximum=peak,
                          changed_national_choices=choices,price_correction=steps)
