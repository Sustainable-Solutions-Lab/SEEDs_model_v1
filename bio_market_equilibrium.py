"""Simultaneous country sales, world trade and physical-resource equilibrium for BIO markets."""
import os
import time

import casadi as ca
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


def _solve_market_branch(x, lower, upper, equality, selectors, residue, evaluate, derivative, natural, deadline):
    """Solve the active resource and country market equations in their scaled coordinates."""
    history = []
    selectors = np.asarray(selectors,dtype=int)
    def error(point, marginal):
        remaining = natural(point,marginal)
        remaining[selectors] = 0.
        return remaining
    for iteration in range(100):
        value = evaluate(x)
        remaining = error(x,value)
        norm = np.linalg.norm(remaining)
        maximum = np.max(abs(remaining))
        history.append(dict(iteration=iteration,norm=float(norm),maximum=float(maximum)))
        if maximum < 1e-12 or time.monotonic() >= deadline:
            break
        jacobian = derivative(x)
        if not np.isfinite(jacobian.data).all():
            history[-1]['stop'] = 'nonfinite_jacobian'
            break
        lower_face = (~equality) & (x-value <= lower)
        upper_face = (~equality) & (~lower_face) & (x-value >= upper)
        active = lower_face | upper_face
        fixed_step = np.zeros(len(x))
        fixed_step[lower_face] = lower[lower_face]-x[lower_face]
        fixed_step[upper_face] = upper[upper_face]-x[upper_face]
        active[selectors] = True
        fixed_step[selectors] = 0.
        accepted = False
        for damping in (1e-7,1e-4,1e-2):
            held, step = active.copy(), fixed_step.copy()
            for pivot in range(4):
                free = np.flatnonzero(~held)
                rows = jacobian[free]
                right = -value[free]-rows[:,held]@step[held]
                block = rows[:,free].tocsr()
                row_scale = 1./np.maximum(abs(block).max(axis=1).toarray().ravel(),1e-7)
                block = block.multiply(row_scale[:,None]).tocsr()
                col_scale = 1./np.maximum(abs(block).max(axis=0).toarray().ravel(),1e-5)
                system = (block.multiply(col_scale)+damping*sparse.eye(len(free))).tocsc()
                try:
                    factor = splu(system)
                except RuntimeError as exc:
                    if 'singular' not in str(exc).lower():
                        raise
                    history[-1]['factorization'] = str(exc)
                    break
                step[free] = col_scale*factor.solve(right*row_scale)
                tied = (~equality)&(~held)&(((x <= lower+1e-12)&(step < 0.)) | ((x >= upper-1e-12)&(step > 0.)))
                if not tied.any() or pivot==3:
                    for halve in range(25):
                        trial = np.clip(x+step*(.5**halve),lower,upper)
                        if np.linalg.norm(error(trial,evaluate(trial))) < norm*(1.-1e-7):
                            x, accepted = trial, True
                            break
                    break
                held |= tied
                step[tied] = 0.
            if accepted or time.monotonic() >= deadline:
                break
        if not accepted:
            history[-1]['stop'] = 'no_decreasing_branch_step'
            break

    # At fixed quotes and marginal costs, the distribution of straw between
    # feed and energy is affine. Resolve a near-marginal resource conflict
    # against every linked balance before returning the point for raw replay.
    value = evaluate(x)
    remaining = error(x,value)
    worst = int(np.argmax(abs(remaining)))
    eligible = np.flatnonzero(residue & (abs(value)<1e-10))
    if 1e-12 < abs(remaining[worst]) < 1e-6 and len(eligible):
        jacobian = derivative(x)
        incidence = jacobian[:,eligible].tocsr()
        incidence.eliminate_zeros()
        rows = np.flatnonzero(incidence.getnnz(axis=1))
        if worst in rows:
            edges = incidence[rows].astype(bool)
            _, labels = connected_components(sparse.bmat([[None,edges],[edges.T,None]],format='csr'),directed=False)
            group = labels[np.flatnonzero(rows==worst)[0]]
            ids = eligible[labels[len(rows):]==group]
            rows = rows[labels[:len(rows)]==group]
            block = jacobian[rows][:,ids]
            low = (~equality[rows]) & (x[rows]<=lower[rows]+1e-14)
            high = (~equality[rows]) & (~low) & (x[rows]>=upper[rows]-1e-14)
            interior = ~(low | high)
            zeros = sparse.csr_matrix((len(rows),1))
            eye = sparse.eye(len(ids))
            radius = sparse.csr_matrix(-np.ones((len(ids),1)))
            inequalities = sparse.vstack([sparse.hstack([-block[low],zeros[low]]),
                sparse.hstack([block[high],zeros[high]]),sparse.hstack([eye,radius]),sparse.hstack([-eye,radius])])
            unit = 1e10
            bounds = list(zip(np.maximum(-1e5,(lower[ids]-x[ids])*unit),np.minimum(1e5,(upper[ids]-x[ids])*unit)))
            result = linprog(np.r_[np.zeros(len(ids)),1.],A_eq=sparse.hstack([block[interior],zeros[interior]]),
                b_eq=-value[rows[interior]]*unit,A_ub=inequalities,
                b_ub=np.r_[value[rows[low]]*unit,-value[rows[high]]*unit,np.zeros(2*len(ids))],
                bounds=bounds+[(0.,1e5)],method='highs',
                options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
            history[-1]['residue_reassignment'] = dict(status=int(result.status),message=result.message,
                rows=len(rows),activities=len(ids))
            if result.success:
                trial = x.copy()
                trial[ids] += result.x[:-1]/unit
                if np.linalg.norm(error(trial,evaluate(trial))) < np.linalg.norm(remaining):
                    x = trial
    return x, history


def _reallocate_conventional_land(point, lower, upper, equality, coordinates, rent_rows, costs,
                                 coordinate_scale, evaluate, derivative, deadline):
    """Optimize the conventional land flows at fixed commodity and BIO activity."""
    land_prefixes = ('grass_to_', 'crop_to_', 'forest_to_', 'nonforest_to_', 'other_to_',
                     'crop_expansion_need_', 'crop_contraction_need_', 'grass_expansion_need_',
                     'grass_contraction_need_')
    land = np.asarray([i for i,name in enumerate(coordinates) if name.startswith(land_prefixes)])
    receipt = dict(land_activities=len(land))
    if not len(land):
        return point, receipt
    rows = np.asarray(rent_rows)
    matrix = derivative(point)[rows][:,land].tocsr()
    matrix.eliminate_zeros()
    linked = np.flatnonzero(matrix.getnnz(axis=1))
    rows, matrix = rows[linked], matrix[linked]
    # At fixed commodity and dedicated-crop outputs these accounting constraints
    # are affine in the conventional conversions. The mixed residual is positive
    # for an available resource and zero for a resource equality.
    rhs = matrix @ point[land] - evaluate(point)[rows]
    eq = equality[rows]
    objective = np.asarray([costs.get(coordinates[i],0.) for i in land]) * coordinate_scale[land]
    objective /= max(1., abs(objective).max())
    result = linprog(objective, A_eq=matrix[eq], b_eq=rhs[eq],
        A_ub=-matrix[~eq], b_ub=-rhs[~eq], bounds=list(zip(lower[land],upper[land])),
        method='highs', options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,
                                 'time_limit':max(.01,deadline-time.monotonic())})
    receipt.update(rows=len(rows), status=int(result.status), message=result.message)
    if not result.success:
        return point,receipt
    out = point.copy()
    out[land] = result.x
    return out,receipt


def _correct_market_branch(point, lower, upper, equality, selectors, prices, evaluate, derivative, natural, deadline):
    """Correct prices and resource choices together on the original mixed equations."""
    import gurobipy as gp

    selected = np.zeros(len(point), dtype=bool)
    selected[selectors] = True
    best = point.copy()
    current = point.copy()
    residual = natural(current, evaluate(current))
    residual[selected] = 0.
    best_norm = np.linalg.norm(residual)
    trace = []
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.start()
        for iteration in range(24):
            if time.monotonic() >= deadline:
                break
            value = evaluate(current)
            residual = natural(current, value)
            residual[selected] = 0.
            maximum = float(np.max(abs(residual)))
            if maximum < 1e-12:
                return current, trace
            # Express small native-coordinate corrections in units large enough for
            # the auxiliary LP. Trust bounds are always applied in native coordinates.
            unit = min(1e8, max(1., 1e4 / maximum))
            radius = max(.1, min(4., 2. * maximum))
            low = (~equality) & (current - value <= lower)
            high = (~equality) & (~low) & (current - value >= upper)
            equal = np.flatnonzero(~(low | high | selected))
            jacobian = derivative(current).tocsr()
            if not np.isfinite(jacobian.data).all():
                trace.append(dict(iteration=iteration, stop='nonfinite_jacobian'))
                break
            low_step = np.maximum(lower-current, -radius) * unit
            high_step = np.minimum(upper-current, radius) * unit
            high_step[low] = low_step[low]
            low_step[high] = high_step[high]
            with gp.Model(env=env) as subproblem:
                subproblem.Params.Threads = 1
                subproblem.Params.Method = 1
                subproblem.Params.ScaleFlag = 2
                subproblem.Params.FeasibilityTol = 1e-8
                subproblem.Params.OptimalityTol = 1e-9
                subproblem.Params.TimeLimit = max(.01, min(45., deadline-time.monotonic()))
                step = subproblem.addMVar(len(current), lb=low_step, ub=high_step)
                error = subproblem.addMVar(1, lb=0.)
                for rows, sign in ((equal,1), (equal,-1), (np.flatnonzero(low),-1), (np.flatnonzero(high),1)):
                    if len(rows):
                        subproblem.addConstr(sign * (jacobian[rows] @ step + value[rows] * unit) <= error)
                subproblem.setObjective(error.sum())
                subproblem.optimize()
                record = dict(iteration=iteration, initial_maximum=maximum, linear_status=int(subproblem.Status))
                trace.append(record)
                if subproblem.SolCount == 0:
                    record['stop'] = 'no_linear_correction'
                    break
                direction = step.X / unit
                first_error = float(error.X[0])
                record['linear_maximum'] = first_error / unit
                if time.monotonic() < deadline:
                    # Among corrections with this accuracy, preserve price, trade
                    # and processing continuity. Physical allocations can change
                    # along degenerate faces without moving commodity prices.
                    error.UB = max(1e-7, first_error * 1.000001)
                    movement = subproblem.addMVar(1, lb=0.)
                    subproblem.addConstr(step[prices] <= movement)
                    subproblem.addConstr(-step[prices] <= movement)
                    subproblem.setObjective(movement.sum())
                    subproblem.Params.TimeLimit = max(.01, min(45., deadline-time.monotonic()))
                    subproblem.optimize()
                    record['movement_status'] = int(subproblem.Status)
                    if subproblem.SolCount:
                        direction = step.X / unit
            for halving in range(12):
                candidate = np.clip(current + (.5 ** halving) * direction, lower, upper)
                error = natural(candidate, evaluate(candidate))
                error[selected] = 0.
                norm = np.linalg.norm(error)
                if np.isfinite(norm) and norm < max(1e-4, 100.*best_norm):
                    break
            else:
                record['stop'] = 'no_finite_local_step'
                break
            current = candidate
            record.update(trial_maximum=float(np.max(abs(error))), trial_norm=float(norm), halvings=halving)
            if norm < best_norm:
                best, best_norm = current.copy(), norm
            if record['trial_maximum'] < 1e-12:
                return current, trace
    return best, trace


def solve_bio_market(*, model, coordinate_names, coordinates, values, names, residual, labels,
                     pool_columns, start, lower, upper, runtime, seconds, feed_update, logger):
    """Mixed complementarity initializer. All original rows are subsequently replayed by the caller."""
    cache = model._nzf_cache
    net = cache['price_feedback']['resource_network']
    column = {name:i for i,name in enumerate(coordinate_names)}
    vid = {name:i for i,name in enumerate(names)}
    rid = {label:i for i,label in enumerate(labels)}
    eq = residual(coordinates)
    terms = [None]*len(start)
    lo, hi = lower.copy(), upper.copy()
    if getattr(net,'exclusive_upper_rents',{}):
        # Choose a legal national retirement pattern at the starting outputs.
        # These bounds apply only to this numerical search. The native model
        # admits every branch and the land stage checks the global resource bill.
        from forest_retirement_cost import minimize_retirement_allocation
        variables = model.getVars()
        native = ca.Function('retirement_reference',[coordinates],
                             [ca.vertcat(*(values[v.index] for v in variables))])
        point = np.asarray(native(start)).ravel()
        allocations = [v for v in cache['price_feedback']['allocation_variables'] if v.LB != v.UB]
        ids = np.array([v.index for v in allocations])
        by_name = {v.VarName:k for k,v in enumerate(allocations)}
        pairs = [(by_name[a],by_name[b]) for a,b in net.exclusive_upper_rents]
        physical_rows = [model.getConstrByName(name) for name in net.row_rents]
        matrix = model.getA().tocsr()[[row.index for row in physical_rows]]
        block = matrix[:,ids]
        live = block.getnnz(axis=1)>0
        rhs = (np.array([row.RHS for row in physical_rows])-matrix@point)[live]
        sense = np.array([row.Sense for row in physical_rows])[live]
        block = block[live]
        equal = sense=='='
        sign = np.where(sense[~equal]=='>',-1.,1.)
        costs = np.array([cache['price_feedback']['allocation_operating_costs'].get(v.VarName,0.) for v in allocations])
        bounds = np.column_stack([[v.LB for v in allocations],[v.UB for v in allocations]])-point[ids,None]
        optimum = minimize_retirement_allocation(costs/max(1.,abs(costs).max()),block[equal],rhs[equal],
            block[~equal].multiply(sign[:,None]),rhs[~equal]*sign,bounds,point[ids],pairs,min(60.,seconds))
        selection = point[ids] if optimum.delta is None else point[ids]+optimum.delta
        for (a,b),(i,j) in zip(net.exclusive_upper_rents,pairs):
            disabled=a if abs(selection[i])<=abs(selection[j]) else b
            lo[column[disabled]]=hi[column[disabled]]=0.
        logger.info('[MARKET-INIT] national retirement start: conditional resource status %s; %d pairs',
                    optimum.status,len(pairs))
    used = set()
    audit = {r['row']:r for r in net.audit}
    for label, rent in net.row_rents.items():
        i = column[rent.VarName]
        if audit[label]['sense'] != '=':
            terms[i] = values[vid[rent.VarName.replace('Rent[','Slack[')]]
            lo[i] = 0.
        elif label in rid:
            terms[i] = -eq[rid[label]]
            used.add(label)
        elif label.startswith(('luc_d_crop_def[','luc_d_grass_def[')):
            # Free accounting deltas have zero marginal cost and no other uses.
            terms[i] = coordinates[i]
        else:
            return start, dict(status='unmapped_resource_equality', row=label)
    for name in net.lower_rents.keys() | net.upper_rents.keys():
        if name not in column:
            continue
        low, high = net.lower_rents.get(name), net.upper_rents.get(name)
        terms[column[name]] = (values[low.index] if low is not None else 0.) - (values[high.index] if high is not None else 0.)
    # The temporary SOS branch fixes one use to zero. The other use must
    # retain its own original marginal even when both quantities are zero.
    for pair, closing_rents in getattr(net, 'exclusive_upper_rents', {}).items():
        for activity, rent in zip(pair, closing_rents):
            i = column[activity]
            if lo[i] < hi[i]:
                terms[i] -= values[rent.index]
    for k, j in enumerate(pool_columns):
        label = f'pool_projection[{k}]'
        terms[j] = eq[rid[label]]
        used.add(label)
    elastic = set()
    capacity_choices = []
    for key in cache['armington_ces']['records']:
        bracket = '['+','.join(map(str,key))+']'
        split = 'ces_production_split'+bracket
        net_return = 'net_resource_return'+str(key)
        surplus = 'primary_surplus_zero_value'+str(key)
        domestic, producer = column.get('Pc'+bracket), column.get('Ps'+bracket)
        supply = column.get('Qs'+bracket)
        if surplus in rid and domestic is not None:
            terms[domestic] = values[cache['primary_product_surplus']['items'][key]['quantity'].index]
            used.add(surplus)
        # A bounded primary output with no supply-price equation still clears by
        # its export quote. Keep the reference quote for an interior output;
        # at capacity the quote can rise until domestic sales and exports fit.
        if (split in rid and net_return not in rid and surplus not in rid
                and domestic is not None and producer is None and supply is not None):
            terms[domestic] = eq[rid[split]]
            terms[supply] = start[domestic] - coordinates[domestic]
            elastic.add(domestic)
            capacity_choices.append(supply)
            used.add(split)
            continue
        for label, j in ((net_return,domestic if split in rid and producer is not None and surplus not in rid else producer),
                         (split,supply if supply is not None else producer if producer is not None and net_return in rid else domestic)):
            if label not in rid:
                continue
            if j is None or terms[j] is not None:
                return start, dict(status='unmapped_sales_or_return', row=label)
            terms[j] = eq[rid[label]]
            used.add(label)
            elastic.add(j)
    processing = cache.get('bioenergy_first_processing', {})
    groups = {}
    for key, activity in processing.get('activities', {}).items():
        if activity.VarName in column:
            group = processing['contract']['sites'][key].market_target
            groups.setdefault(group, []).append(column[activity.VarName])
    for (item, year), sites in groups.items():
        label = f'bioenergy_global_processing[{item},{year}]'
        if label in rid:
            pivot = max(sites,key=lambda j:start[j])
            terms[pivot] = eq[rid[label]]
            used.add(label)
    unassigned = [k for k in labels if k not in used and not k.startswith('PhysicalResource')]
    if unassigned:
        return start, dict(status='unmapped_equations', count=len(unassigned), rows=unassigned[:15])
    # Nonunique processing allocations and inactive quotes use their starting values
    # to select a point. Bounds and all scientific equations still undergo the full replay.
    anchored = [i for i,t in enumerate(terms) if t is None]
    for i in anchored:
        terms[i] = coordinates[i]-start[i]
    raw = ca.Function('bio_market_conditions',[coordinates],[ca.vertcat(*terms)]).expand()
    n=len(start)
    z=ca.SX.sym('scaled_market',n)
    scale = np.ones(n)
    physical = [column[name] for name in net.lower_rents.keys() | net.upper_rents.keys() if name in column]
    scale[physical] = np.maximum(1e-3, np.minimum(1e3,np.maximum(abs(start[physical]),
        np.where((upper[physical]<1e20)&(lower[physical]>-1e20),upper[physical]-lower[physical],0.))))
    # x = scale*z. The conjugate marginal value in these coordinates is scale*gradient.
    expr = ca.DM(scale)*raw(z*ca.DM(scale))
    f = ca.Function('bio_mcp_value',[z],[expr])
    jac_expr = ca.jacobian(expr,z)
    jac = ca.Function('bio_mcp_jacobian',[z],[jac_expr])
    ri, ci = map(np.asarray,jac_expr.sparsity().get_triplet())
    lo,hi=np.maximum(lo/scale,-1e20),np.minimum(hi/scale,1e20)
    x=np.clip(start/scale,lo,hi)
    weight = np.ones(n)
    first_jac=np.asarray(jac(x).nonzeros())
    if not np.isfinite(first_jac).all():
        return start, dict(status='nonfinite_initial_derivative', count=int((~np.isfinite(first_jac)).sum()))
    diagonal=np.zeros(n)
    diag=ri==ci
    diagonal[ri[diag]]=first_jac[diag]
    for j in elastic:
        if diagonal[j]<0.:
            weight[j]=-1.
    row_max = np.zeros(n)
    np.maximum.at(row_max,ri,abs(first_jac))
    weight /= np.maximum(1., row_max)
    # Price domains are finite even when sales and trade clearance are
    # equalities. At a price limit these equations must still clear in full.
    equality = np.ones(n, dtype=bool)
    equality[physical] = False
    equality[capacity_choices] = False
    for label, rent in net.row_rents.items():
        if audit[label]['sense'] != '=':
            equality[column[rent.VarName]] = False
    for item in cache.get('primary_product_surplus', {}).get('items', {}).values():
        j = column.get(item['price'].VarName)
        if j is not None:
            equality[j] = False
    def evaluate(q):
        return np.asarray(f(q)).ravel()*weight
    def natural(q, value):
        error = q-np.clip(q-value,lo,hi)
        error[equality] = value[equality]
        return error
    def derivative(q):
        entries = np.asarray(jac(q).nonzeros())*weight[ri]
        return sparse.csc_matrix((entries,(ri,ci)),shape=(n,n)).tocsr()
    deadline = time.monotonic()+seconds

    def finish_market(scaled,record):
        if not getattr(net,'exclusive_upper_rents',{}) or record['status']!='target_reached':
            return scaled*scale,record
        from forest_retirement_cost import RetirementMarketInputs, reprice_cleared_retirement
        physical_names=[v.VarName for v in allocations]
        resource_names=[row.ConstrName for row in physical_rows]
        ledger={row['row']:row for row in net.audit}
        conversions=np.array([ledger[k]['orientation']*ledger[k]['rent_currency_per_original_unit'] for k in resource_names])
        indices=np.array([net.row_rents[k].index for k in resource_names])
        problem=RetirementMarketInputs(ids,physical_names,matrix,np.array([row.RHS for row in physical_rows]),
            np.array([row.Sense for row in physical_rows]),indices,conversions,np.array([v.LB for v in allocations]),
            np.array([v.UB for v in allocations]),costs,pairs)
        adjusted,details=reprice_cleared_retirement(scaled,lambda q:np.asarray(native(q*scale)).ravel(),problem,
            coordinate_names,scale,lower,upper,lo,hi,equality,selectors,evaluate,derivative,deadline,runtime)
        record['national_retirement_pricing']=details
        return adjusted*scale,record
    selectors = [j for j in anchored if coordinate_names[j].startswith('bioenergy_processing[')]
    residue = np.array([name.startswith(('residue_feed_origin[','residue_energy_production[')) for name in coordinate_names])
    trial, branch = _solve_market_branch(x.copy(),lo,hi,equality,selectors,residue,evaluate,derivative,
        natural,min(deadline,time.monotonic()+.75*seconds))
    error = natural(trial,evaluate(trial))
    # The capacity and quote choice selects an iterate; only economic rows enter
    # the original-model merit and the final free-coordinate correction.
    choices = selectors + capacity_choices
    error[choices] = 0.
    maximum = float(np.max(abs(error)))
    if 1e-10 < maximum < 1e-4 and time.monotonic() < deadline:
        # A simplex basis can retain a redundant land conversion and pin quotes
        # to the wrong resource face even after market residuals are small.
        price_and_activity = np.asarray([i for i,name in enumerate(coordinate_names) if name.startswith(
            ('Pc[','Ps[','Pw[','ImportMass[','ImportIndexTotal[','Qs[','bioenergy_processing['))])
        resource_rows = [column[rent.VarName] for rent in net.row_rents.values()]
        prepared, allocation = _reallocate_conventional_land(trial,lo,hi,equality,coordinate_names,resource_rows,
            cache['price_feedback']['allocation_operating_costs'],scale,evaluate,derivative,deadline)
        corrected, steps = _correct_market_branch(prepared,lo,hi,equality,choices,price_and_activity,
            evaluate,derivative,natural,deadline)
        mixed = natural(corrected,evaluate(corrected))
        mixed[choices] = 0.
        corrected_max = float(max(abs(mixed)))
        if corrected_max < maximum:
            trial, error, maximum = corrected, mixed, corrected_max
        branch.append(dict(method='bounded_price_correction',land=allocation,steps=steps,
                           corrected_maximum=corrected_max,retained_maximum=maximum))
    logger.info('[MARKET-INIT] simultaneous country, trade and resource branch residual %.6g',maximum)
    if maximum <= 1e-10:
        return finish_market(trial,dict(status='target_reached',method='active_market_branch',achieved_fraction=1.,
            variables=n,jacobian_nonzeros=len(ri),maximum_scaled_residual=maximum,branch=branch))
    if np.linalg.norm(error) < np.linalg.norm(natural(x,evaluate(x))):
        x = trial
    if runtime is None:
        return x*scale, dict(status='branch_incomplete',branch=branch,maximum_scaled_residual=maximum,
            continuation='no_optional_PATH_runtime')
    from path_capi_python import JacobianStructure, PATHLoader, solve_nonlinear_mcp
    if not PATHLoader.check_license(runtime,n,len(ri)):
        return x*scale, dict(status='branch_incomplete',branch=branch,maximum_scaled_residual=maximum,
            continuation='PATH_runtime_size_limit',variables=n,nonzeros=len(ri))
    counts = np.bincount(ci,minlength=n)
    structure = JacobianStructure((1+np.r_[0,np.cumsum(counts)[:-1]]).tolist(),counts.tolist(),(ri+1).tolist())
    at_start=evaluate(x)
    # Shift only the part that violates the mixed equations at the reference point.
    # At fraction one the shift is exactly zero and the requested policy applies.
    forcing = at_start.copy()
    forcing[(~equality) & (((x==lo)&(at_start>=0.)) | ((x==hi)&(at_start<=0.)))] = 0.
    fraction, step = 0., .25
    history = []
    base_options=os.environ.get('PATH_CAPI_OPTIONS')
    while fraction < 1. and step >= 1./128 and time.monotonic()<deadline:
        target=min(1.,fraction+step)
        shift=(1.-target)*forcing
        remaining=deadline-time.monotonic()
        slice_seconds=max(1.,min(remaining,max(8.,seconds/6.)))
        os.environ['PATH_CAPI_OPTIONS']=(base_options or '')+f';convergence_tolerance 1e-11;major_iteration_limit 150;time_limit {slice_seconds:.2f};output no'
        try:
            result=solve_nonlinear_mcp(runtime,n=n,lb=lo,ub=hi,x0=x,
                callback_f=lambda q:evaluate(q)-shift,
                callback_jac=lambda q:np.asarray(jac(q).nonzeros())*weight[ri],
                jacobian_structure=structure,output=False)
        finally:
            if base_options is None:
                os.environ.pop('PATH_CAPI_OPTIONS',None)
            else:
                os.environ['PATH_CAPI_OPTIONS']=base_options
        trial=np.clip(np.asarray(result.x),lo,hi)
        trial_error=natural(trial,evaluate(trial)-shift)
        error=float(abs(trial_error).max())
        history.append(dict(target_fraction=target,maximum_scaled_residual=error,
                            worst_coordinate=coordinate_names[int(np.argmax(abs(trial_error)))],
                            path_status=int(result.termination_code), major_iterations=result.major_iterations))
        logger.info('[MARKET-INIT] joint BIO fraction %.6g, maximum mixed residual %.6g',target,error)
        tolerance = 1e-10 if target==1. else 1e-6
        if np.isfinite(error) and error<=tolerance:
            x=trial
            fraction=target
            step=min(.25,step*2.)
            reassigned, feed_report=feed_update(x*scale)
            corrected=reassigned/scale
            if np.linalg.norm(natural(corrected,evaluate(corrected)-shift))<=np.linalg.norm(trial_error):
                x=corrected
            history[-1]['reassigned_origin_groups']=feed_report['reassigned_groups']
        else:
            # Accept a partial numerical improvement only at the full target;
            # a failed intermediate step is retried from the last completed point.
            if target==1. and np.linalg.norm(natural(trial,evaluate(trial))) < np.linalg.norm(natural(x,evaluate(x))):
                x=trial
            step/=2.
    out=x*scale
    repaired, feed_report = feed_update(out)
    if np.linalg.norm(natural(repaired/scale,evaluate(repaired/scale)))<=np.linalg.norm(natural(x,evaluate(x))):
        out=repaired
    return finish_market(out/scale,dict(status='target_reached' if fraction==1. else 'continuation_incomplete',
        achieved_fraction=fraction, variables=n, jacobian_nonzeros=len(ri), anchored_coordinates=len(anchored),
        history=history, branch=branch, final_feed_reassignment=feed_report))
