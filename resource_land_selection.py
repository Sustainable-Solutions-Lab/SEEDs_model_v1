"""Certify secondary land choices on the conditional primary resource optimum."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile
from pathlib import Path

import gurobipy as gp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _retained_land_areas(locks, allocation, land_scale):
    """Re-evaluate prior area limits at the physical witness in the original model units."""
    checks = []
    for coefficients, maximum in locks:
        actual = math.fsum(rate*value for rate,value in zip(coefficients, allocation) if rate)
        checks.append(dict(actual_model_area=actual, maximum_model_area=maximum,
                           excess_ha=(actual-maximum)*land_scale, passed=actual<=maximum))
    return checks


def select_resource_land(model, incumbent, groups, output, *, _full_domain_failure=None):
    """Bound each stage on the full resource primal and replay a feasible original point.

    All allocation rows in the resource KKT contain only the allocation, Qs
    and fixed constants. Once Qs is fixed, each native equilibrium minimizes
    the same linear operating cost. Removing all other original constraints
    gives a valid lower bound; restoring the incumbent dual faces supplies an
    upper bound after original linear, nonlinear, bound and SOS replay.
    """
    cache = model._nzf_cache
    state = cache['price_feedback']
    network = state['resource_network']
    options = cache['response_options']
    land = cache['land_accounting_options']
    land_scale = float(cache['land_scale'])
    model.update()
    variables = model.getVars()
    n = len(variables)
    var_names = [v.VarName for v in variables]
    by_var = {name: i for i, name in enumerate(var_names)}
    row_names = model.getAttr('ConstrName')
    by_row = {name: i for i, name in enumerate(row_names)}
    rows = model.getA().tocsr()
    rhs = np.array(model.RHS)
    sense = np.array(model.Sense)
    lb, ub = np.array(model.LB), np.array(model.UB)
    x0 = incumbent.copy()
    from response_diagnostics import original_constraint_scales
    original_scale = np.ones(len(rhs))
    for i, factor in original_constraint_scales(model).items():
        original_scale[i] = factor
    dest = Path(output)/'Diagnostics'/'conditional_resource_land' if output else None
    if dest and _full_domain_failure is None:
        from solver_model_export import export_failure_model
        dest.mkdir(parents=True,exist_ok=True)
        activity = {var.index for group in ('Qs','Qd','Pc','Pw','net_import')
                    for var in (cache.get(group) or {}).values()}
        for rec in cache.get('armington_ces',{}).get('records',{}).values():
            activity.update(rec[k].index for k in ('domestic','imports','exports','composite','price'))
        # Store the actual primary model once per solve pass; row-price and
        # allocation coverage can then be checked without rebuilding the model.
        artifact = dest/'original_market.zip'
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            folder = Path(tmp)
            export_failure_model(model,folder/'market.lp')
            matrix = folder/'market.mps'
            np.savez_compressed(folder/'point.npz',value=x0,market_positions=np.array(sorted(activity),dtype=int),
                                row_scale=original_scale)
            receipt = dict(primary_fingerprint=f'{model.Fingerprint&0xffffffff:08x}',
                mps_sha256=hashlib.sha256(matrix.read_bytes()).hexdigest(),
                variable_order_sha256=hashlib.sha256('\n'.join(var_names).encode()).hexdigest(),
                point_sha256=hashlib.sha256(x0.tobytes()).hexdigest(),fixed_market_count=len(activity))
            with ZipFile(folder/'original_market.zip','w',compression=ZIP_DEFLATED,compresslevel=3) as archive:
                for name in ('market.mps','market.names.json','point.npz'):
                    archive.write(folder/name,name)
                archive.writestr('receipt.json',json.dumps(receipt,indent=2))
            (folder/'original_market.zip').replace(artifact)
    columns = np.array([var.index for var in state['allocation_variables'] if lb[var.index] != ub[var.index]])
    priced = np.array([by_row[name] for name in network.row_rents])
    block = rows[priced][:, columns].tocsr()
    nonconstant = block.getnnz(axis=1) != 0
    priced = priced[nonconstant]
    block = block[nonconstant]
    from scipy.sparse.csgraph import connected_components

    objective_columns = set()
    for _, members in groups:
        expression = gp.quicksum(members)
        objective_columns.update(expression.getVar(k).index for k in range(expression.size())
                                 if expression.getCoeff(k) != 0.)
    costs_by_name = state['allocation_operating_costs']
    retirement_names = {name for pair in getattr(network, 'exclusive_upper_rents', {}) for name in pair}
    relevant = [i in objective_columns or costs_by_name.get(var_names[i], 0.) != 0.
                or var_names[i] in retirement_names for i in columns]
    graph = sparse.bmat([[None, block], [block.T, None]], format='csr')
    _, component = connected_components(graph, directed=False)
    row_component, column_component = np.split(component, [len(priced)])
    objective_components = np.unique(column_component[relevant])
    moving = np.isin(column_component, objective_components)
    live_rows = np.isin(row_component, objective_components)
    if dest:
        kept = dict(verified_primary_columns=int((~moving).sum()), verified_primary_rows=int((~live_rows).sum()),
                    fixed_names=[var_names[i] for i in columns[~moving]],
                    fixed_resource_rows=[row_names[i] for i in priced[~live_rows]])
        (dest/'preserved_primary_resource_components.json').write_text(json.dumps(kept, indent=2))
    if _full_domain_failure is not None:
        if dest:
            frozen = dict(full_problem_failure=_full_domain_failure, original_rows=len(priced),
                          original_variables=len(columns), fixed_rows=int((~live_rows).sum()),
                          fixed_columns=int((~moving).sum()), fixed_names=[var_names[i] for i in columns[~moving]],
                          fixed_resource_rows=[row_names[i] for i in priced[~live_rows]])
            (dest/'fixed_objective_independent_resources.json').write_text(json.dumps(frozen, indent=2))
        if moving.all() or not moving.any():
            raise RuntimeError(f'Conditional resource cost minimization failed: {_full_domain_failure}')
        # The neutral components retain their verified original quantities. The final
        # replay still checks every native row, bound and complementarity in the market.
        columns = columns[moving]
        priced = priced[live_rows]
        block = block[live_rows][:, moving].tocsr()
        moving = np.ones(len(columns), dtype=bool)
    col_pos = {i: j for j, i in enumerate(columns)}
    row_unit = abs(block).max(axis=1).toarray().ravel()
    if getattr(network, 'exclusive_upper_rents', {}):
        # For the national retirement MIP, keep small resource caps visible in their physical units.
        physical_scale = np.maximum.reduce([np.ones(len(priced)), abs(rhs[priced]), abs(rows[priced]) @ abs(x0)])
        row_unit = np.minimum(row_unit, physical_scale)
    block = block.multiply(1. / row_unit[:, None]).tocsr()
    # Keep zero coefficients in the source ledger out of the reduced residual.
    target = np.array([math.fsum([rhs[i], *(-float(c*x0[j]) for c, j in zip(
        rows.data[rows.indptr[i]:rows.indptr[i+1]], rows.indices[rows.indptr[i]:rows.indptr[i+1]]))]) for i in priced]) / row_unit
    row_sense = sense[priced]
    equal = row_sense == '='
    sign = np.where(row_sense == '>', -1., 1.)
    eq = block[equal]
    beq = target[equal]
    ine = block[~equal].multiply(sign[~equal, None]).tocsr()
    bine = target[~equal]*sign[~equal]
    bounds = np.column_stack([lb[columns]-x0[columns], ub[columns]-x0[columns]])
    costs = np.array([state['allocation_operating_costs'].get(var_names[i], 0.) for i in columns])
    cost_scale = max(1., abs(costs).max(initial=0.))
    settings = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
    budget = getattr(model, '_nzf_solve_budget', None)
    retirement_rents = getattr(network,'exclusive_upper_rents',{})
    retirement_pairs = [(col_pos[by_var[a]],col_pos[by_var[b]]) for a,b in retirement_rents]

    def optimize_retirement(c, *, has_verified_previous_stage=False):
        from forest_retirement_cost import minimize_retirement_allocation
        seconds = min(120.,budget.remaining()) if budget and budget.remaining() is not None else 120.
        if seconds <= 0.:
            raise RuntimeError('Solver budget exhausted before national forest retirement certification')
        result = minimize_retirement_allocation(c,eq,beq,ine,bine,bounds,x0[columns],retirement_pairs,seconds)
        if has_verified_previous_stage and result.status == gp.GRB.INFEASIBLE and result.delta is None:
            return result
        if result.status != gp.GRB.OPTIMAL or result.delta is None or not math.isfinite(result.bound):
            raise RuntimeError(f'National forest retirement optimization has no usable bound and incumbent, status {result.status}')
        return result

    def optimize(cost, eq_matrix, eq_rhs, limits, name, inequality_rhs=None):
        remaining = budget.remaining() if budget else None
        if remaining is not None and remaining <= 0:
            raise RuntimeError(f'Conditional resource allocation exhausted the solver budget at {name}')
        cfg = dict(settings, time_limit=min(120.,remaining) if remaining is not None else 120.)
        return linprog(cost, A_eq=eq_matrix, b_eq=eq_rhs, A_ub=ine, b_ub=bine if inequality_rhs is None else inequality_rhs,
                       bounds=limits, method='highs', options=cfg)

    # First test whether the individual operating-cost lower bounds are jointly
    # attainable. This often certifies zero operating costs exactly and avoids
    # treating roundoff at zero as a budget to buy a different land allocation.
    positive, negative = costs > 0, costs < 0
    floor_bounds = bounds.copy()
    floor_bounds[positive,1] = floor_bounds[positive,0]
    floor_bounds[negative,0] = floor_bounds[negative,1]
    finite_floor = np.isfinite(floor_bounds[positive,0]).all() and np.isfinite(floor_bounds[negative,1]).all()
    floor = (optimize(np.zeros(len(columns)),eq,beq,floor_bounds,'attained cost floor')
             if finite_floor and not retirement_pairs else None)
    candidate_cost_primal = None
    certificate_cost_rows = []
    material, at_lower, at_upper = [], [], []
    def physical_cost_replay(delta):
        point = x0.copy()
        point[columns] += delta
        physical_lhs = rows[priced]@point
        physical_error = physical_lhs-rhs[priced]
        violation = np.where(row_sense=='=', abs(physical_error),
                             np.maximum(0., np.where(row_sense=='<',physical_error,-physical_error)))
        denominator = np.maximum.reduce([np.ones(len(priced)),abs(rhs[priced]),abs(rows[priced])@abs(point)])
        residual = float((violation/denominator).max(initial=0.))
        bound_violation = float((np.maximum.reduce([np.zeros(len(columns)),lb[columns]-point[columns],
            point[columns]-ub[columns]])/np.maximum(1.,abs(point[columns]))).max(initial=0.))
        if max(residual,bound_violation)>1e-8:
            raise RuntimeError(f'Conditional operating-cost primal violates original resources: rows={residual}, bounds={bound_violation}')
        return max(residual,bound_violation)

    country_faces = None
    if retirement_pairs:
        optimum = optimize_retirement(costs/cost_scale)
        reference_cost = math.fsum(costs*x0[columns])
        gap = -optimum.bound*cost_scale
        tolerance = 1e-5+1e-9*abs(reference_cost)
        if abs(gap)>tolerance:
            raise RuntimeError(f'National retirement pattern requires repricing at current outputs: '
                               f'incumbent {reference_cost}, global lower {reference_cost-gap}, tolerance {tolerance}')
        candidate_cost_primal = optimum.delta
        cost_residual = physical_cost_replay(optimum.delta)
        physical_cost_replay(np.zeros(len(columns)))
        operating = dict(method='globally_priced_national_retirement',incumbent_currency=reference_cost,
                         global_lower_bound_currency=reference_cost-gap,conditional_currency=reference_cost+optimum.objective*cost_scale,
                         cash_tolerance=tolerance,national_retirement_pairs=len(retirement_pairs),
                         original_primal_maximum_relative_error=cost_residual)
        from national_retirement_faces import country_retirement_faces
        ledger = {entry['row']:entry for entry in network.audit}
        shared_prices = np.array([row_unit[k]*ledger[row_names[i]]['orientation']
            *ledger[row_names[i]]['rent_currency_per_original_unit']*x0[network.row_rents[row_names[i]].index]
            for k,i in enumerate(priced)])
        country_faces, reason = country_retirement_faces(block,target,row_sense,bounds,x0[columns],costs,
            [var_names[i] for i in columns],retirement_pairs,shared_prices)
        if country_faces is not None:
            bounds[country_faces.lower,1] = bounds[country_faces.lower,0]
            bounds[country_faces.upper,0] = bounds[country_faces.upper,1]
            if country_faces.binding:
                eq = sparse.vstack([eq,block[country_faces.binding]],format='csr')
                beq = np.r_[beq,target[country_faces.binding]]
            operating['national_operating_faces'] = country_faces.certificates
        else:
            operating['national_operating_faces_unavailable'] = reason
        # An equilibrium cannot spend more than its feasible original allocation.
        # Keep all national retirement choices available to each land lower bound.
        ine = sparse.vstack([ine,sparse.csr_matrix((costs/cost_scale)[None,:])],format='csr')
        bine = np.r_[bine,0.]
    elif floor is not None and floor.success:
        candidate_cost_primal = floor.x
        cost_residual = physical_cost_replay(floor.x)
        bounds = floor_bounds
        operating = dict(original_primal_maximum_relative_error=cost_residual,method='attained_individual_cost_bounds', cost_floor_currency=float(
            costs[positive]@lb[columns][positive]+costs[negative]@ub[columns][negative]))
    else:
        if floor is not None and floor.status != 2:
            raise RuntimeError(f'Conditional resource cost floor LP failed: {floor.message}')
        cheapest = optimize(costs/cost_scale,eq,beq,bounds,'conditional operating cost')
        if not cheapest.success:
            if cheapest.status==2 and _full_domain_failure is None:
                return select_resource_land(model, incumbent, groups, output, _full_domain_failure=cheapest.message)
            raise RuntimeError(f'Conditional resource cost minimization failed: {cheapest.message}')
        # Every equilibrium is a minimizer. The expense of either feasible
        # allocation is an upper bound, without assuming a particular dual.
        candidate_cost_primal = cheapest.x
        cost_residual = physical_cost_replay(cheapest.x)
        physical_cost_replay(np.zeros(len(columns)))
        from resource_cost_faces import resource_cost_faces
        material, at_lower, at_upper, remaining_costs = resource_cost_faces(
            rows[priced].tocsr(),rhs[priced],row_sense,columns,lb,ub,x0,costs,cheapest.x,dest)
        if material:
            eq = sparse.vstack([eq,block[material]],format='csr')
            beq = np.r_[beq,target[material]]
        bounds[at_lower,1] = bounds[at_lower,0]
        bounds[at_upper,0] = bounds[at_upper,1]
        for indices, cash_limit in remaining_costs:
            rates = costs[indices]
            unit = max(1.,abs(rates).max())
            cost_row = sparse.csr_matrix((rates/unit,(np.zeros(len(indices),dtype=int),indices)),
                                         shape=(1,len(columns)))
            # The numerical LP can use a looser cash budget. Its same feasible
            # dual is evaluated at the certified component-specific upper bound.
            baseline = math.fsum(rates*x0[columns[indices]])
            allowance = 1e-5+1e-9*abs(baseline+cash_limit)
            certificate_cost_rows.append((len(bine),cash_limit/unit))
            ine = sparse.vstack([ine,cost_row],format='csr')
            bine = np.r_[bine,(cash_limit+allowance)/unit]
        reference_cost = math.fsum(costs*x0[columns])
        operating = dict(method='certified_component_operating_faces',incumbent_currency=reference_cost,
                         conditional_currency=reference_cost+math.fsum(costs*cheapest.x),
                         certified_active_rows=len(material),certified_lower_bounds=len(at_lower),
                         certified_upper_bounds=len(at_upper),local_cost_upper_bounds=len(remaining_costs),
                         original_primal_maximum_relative_error=cost_residual)
    # Complementary slackness with the fixed primary dual belongs to the
    # upper-bound candidate. These faces never restrict the independent lower LP.
    eps = float(model.Params.IntFeasTol)
    active = np.array([not e and x0[network.row_rents[row_names[i]].index] > eps for i,e in zip(priced,equal)])
    original_sos = [model.getSOS(s) for s in model.getSOSs()]
    if any(kind != gp.GRB.SOS_TYPE1 for kind,_,_ in original_sos):
        raise RuntimeError('Unexpected SOS type in conditional resource stage')
    sos = [tuple(v.index for v in members) for _,members,_ in original_sos]

    def candidate_domain(preserve_incumbent):
        active_block = block[active]
        if preserve_incumbent:
            # Keep the verified incumbent's residual on equality and paid resource rows.
            # The candidate directions have zero RHS in native slack units. The independent
            # lower bound and the final original-equation checks still use the recorded RHS.
            units = {item['row']: item['slack_scale'] for item in network.audit}
            scales = np.maximum(1., [row_unit[k]/units[row_names[priced[k]]] for k in np.flatnonzero(active)])
            trial_eq = sparse.vstack([eq, active_block.multiply(scales[:,None])],format='csr')
            trial_rhs = np.zeros(trial_eq.shape[0])
        else:
            trial_eq = sparse.vstack([eq,active_block],format='csr')
            trial_rhs = np.r_[beq,target[active]]
        trial_bounds = bounds.copy()
        for side, rent_map in ((0,network.lower_rents),(1,network.upper_rents)):
            for name,rent in rent_map.items():
                if x0[rent.index]>eps and by_var[name] in col_pos:
                    j = col_pos[by_var[name]]
                    trial_bounds[j] = bounds[j,side]
        # A binding row with one movable activity fixes its quantity. Set that
        # bound in the candidate LP so row scaling cannot create a false slack.
        for row in np.flatnonzero(active):
            start, end = block.indptr[row:row+2]
            if end-start == 1:
                col = block.indices[start]
                fixed = 0. if preserve_incumbent else target[row]/block.data[start]
                if trial_bounds[col,0] <= fixed <= trial_bounds[col,1]:
                    trial_bounds[col] = fixed
        # Retirement and agricultural growth are the only primal SOS pairs. Keep
        # the observed feasible face for the upper witness and relax it in the lower LP.
        for pair in (() if retirement_pairs else sos):
            moving = [i for i in pair if i in col_pos]
            if len(moving) > 1:
                retained = max(moving,key=lambda i:abs(x0[i]))
                for i in moving:
                    if i!=retained:
                        trial_bounds[col_pos[i]] = -x0[i]
        for pair,closed_rents in retirement_rents.items():
            for name,rent in zip(pair,closed_rents):
                if x0[rent.index]>eps:
                    trial_bounds[col_pos[by_var[name]]] = -x0[by_var[name]]
        return trial_eq, trial_rhs, trial_bounds

    translated = False
    trial_eq, trial_rhs, trial_bounds = candidate_domain(translated)
    def original_candidate(c, label):
        limits = trial_bounds
        if retirement_pairs:
            from forest_retirement_cost import minimize_retirement_allocation
            from scipy.optimize import OptimizeResult
            remaining = budget.remaining() if budget else None
            seconds = 120. if remaining is None else min(120.,remaining)
            if seconds <= 0.:
                raise RuntimeError(f'Solver budget exhausted at {label}')
            choice = minimize_retirement_allocation(c,trial_eq,trial_rhs,ine,bine,limits,
                                                    x0[columns],retirement_pairs,seconds)
            if choice.status!=gp.GRB.OPTIMAL or choice.delta is None:
                return OptimizeResult(success=False,status=2 if choice.status==gp.GRB.INFEASIBLE else 1,
                                      message=f'National-retirement candidate status {choice.status}')
            # Country activities can switch branches at zero rent. Refine the
            # least-land compatible pattern found with the original prices.
            amounts = x0[columns]+choice.delta
            limits = trial_bounds.copy()
            for a,b in retirement_pairs:
                closed = a if abs(amounts[a])<=abs(amounts[b]) else b
                limits[closed] = -x0[columns[closed]]
        return optimize(c,trial_eq,trial_rhs,limits,label)
    derived = []
    definitions = [('PhysicalResourceSlackDefinition[','PhysicalResourceSlack['),
                   ('PhysicalResourceLowerSlackDefinition[','PhysicalResourceLowerSlack['),
                   ('PhysicalResourceUpperSlackDefinition[','PhysicalResourceUpperSlack['),
                   ('E_def[','E['), ('C_def[','C[')]
    for source,name in enumerate(row_names):
        for prefix,replacement in definitions:
            if name.startswith(prefix):
                j = by_var[replacement+name[len(prefix):]]
                a,b = rows.indptr[source:source+2]
                js,cs = rows.indices[a:b],rows.data[a:b]
                derived.append((source,j,js[js!=j],cs[js!=j],float(rows[source,j])))
                break
    gross_source = ('forest_to_', 'grass_to_', 'crop_to_', 'other_to_', 'nonforest_to_')
    stock_rows = []
    for i,name in enumerate(row_names):
        if not name.startswith(('land_source_C[','land_source_G[','land_source_F[','land_source_O[',
                                'cropland_actual_nonneg[','grassland_actual_nonneg[','forest_actual_nonneg[')):
            continue
        a,b = rows.indptr[i:i+2]
        js = rows.indices[a:b]
        co = rows.data[a:b] * (1. if sense[i]=='<' else -1.)
        ceiling = rhs[i] * (1. if sense[i]=='<' else -1.)
        source = np.array([k for k,j in enumerate(js) if co[k]>0. and j in col_pos
                           and var_names[j].startswith(gross_source)],dtype=int)
        if len(source): stock_rows.append((name, js, co, ceiling, source))
    # The two LUC change accounts are exact affine definitions of the flows.
    for i,name in enumerate(row_names):
        for prefix, target_name in [('luc_d_crop_def[','luc_d_crop['),('luc_d_grass_def[','luc_d_grass[')]:
            if not name.startswith(prefix): continue
            j=by_var[target_name+name[len(prefix):]]
            if j not in col_pos: continue
            a,b=rows.indptr[i:i+2];js,cs=rows.indices[a:b],rows.data[a:b]
            derived.insert(0,(i,j,js[js!=j],cs[js!=j],float(rows[i,j])))
    possible_change = set(columns) | {j for _,j,_,_,_ in derived}
    for g in model.getGenConstrs():
        target_var,_,data,_ = model.getGenConstrNLAdv(g)
        if target_var.index in possible_change or any(v.index in possible_change for v in data if isinstance(v,gp.Var)):
            raise RuntimeError(f'Conditional resource LP would change a nonlinear expression: {g.GenConstrName}')
    if dest:
        sparse.save_npz(dest/'physical_matrix.npz',block)
        np.savez_compressed(dest/'domain.npz',variable=np.array([var_names[i] for i in columns]),reference=x0[columns],
            row=np.array([row_names[i] for i in priced]),row_scale=row_unit,rhs=target,sense=row_sense,cost=costs,
            bounds=bounds,trial_bounds=trial_bounds,active_rows=active,certified_operating_rows=np.array(material,dtype=int),
            certified_lower=np.array(at_lower,dtype=int),certified_upper=np.array(at_upper,dtype=int),operating=json.dumps(operating),
            operating_primal_delta=candidate_cost_primal, currency_scale=cost_scale)
    # Conditional fixed-market land stages also fix the original economic objective.
    primary = model.getObjective()
    original_cost = np.zeros(n)
    for k in range(primary.size()):
        original_cost[primary.getVar(k).index] += primary.getCoeff(k)
    original_level = float(primary.getConstant()+original_cost@x0)
    primary_tolerance = max(1e-5,abs(original_level)*1e-9)
    x = x0.copy()
    stages = []
    prior_land_limits = []
    country_hull_locks = []
    for label, members in groups:
        if not members:
            continue
        objective = gp.quicksum(members)
        coefficients = np.zeros(n)
        for k in range(objective.size()):
            coefficients[objective.getVar(k).index] += objective.getCoeff(k)
        if any(i not in col_pos and lb[i]!=ub[i] for i in np.flatnonzero(coefficients)):
            raise RuntimeError(f'Unmapped land objective on the reduced resource account: {label}')
        intercept = float(objective.getConstant()+coefficients@x0)
        c = coefficients[columns]
        global_mip = optimize_retirement(c, has_verified_previous_stage=bool(prior_land_limits)) if retirement_pairs else None
        stationary_area_unit = land_scale if retirement_pairs and label == 'other_land_buffer' else 1.
        priced_recovery = None
        if global_mip and global_mip.delta is None:
            # The previously certified market is a witness under every completed area lock.
            # Rebuild the resource stationarity and retirement SOS directly from the original market.
            from forest_retirement_cost import RetirementOptimum, stationary_retirement_bound
            remaining = budget.remaining() if budget else None
            seconds = min(120., remaining) if remaining is not None else 120.
            if seconds <= 0.:
                raise RuntimeError(f'No time remains for the original priced retirement check at {label}')
            priced_recovery = stationary_retirement_bound(model, priced, columns, x0, costs, prior_land_limits,
                                                          c, seconds, x, include_physical=True, area_unit=stationary_area_unit)
            physical_witness = priced_recovery.pop('physical_witness')
            reference_area = float(c @ x0[columns])
            priced_recovery['unpriced_relaxation_status'] = int(global_mip.status)
            global_mip = RetirementOptimum(gp.GRB.OPTIMAL, physical_witness-x0[columns],
                                          priced_recovery['incumbent']-reference_area,
                                          priced_recovery['bound']-reference_area)
        certificate_rhs = bine.copy()
        for index, value in certificate_cost_rows:
            certificate_rhs[index] = value
        lower = None if global_mip else optimize(c,eq,beq,bounds,label+' lower',certificate_rhs)
        if not global_mip and not lower.success and certificate_cost_rows and lower.status in (2, 4):
            lower = optimize(c,eq,beq,bounds,label+' lower with numerical spending allowance')
        upper = original_candidate(c,label+' original candidate')
        original_candidate_message = None
        if (global_mip or lower.success) and upper.status == 2 and not translated:
            original_candidate_message = upper.message
            translated = True
            trial_eq, trial_rhs, trial_bounds = candidate_domain(translated)
            upper = original_candidate(c,label+' incumbent directions')
        if not (global_mip or lower.success and upper.success):
            reason = (f'Conditional resource stage {label} failed: lower={global_mip.status if global_mip else lower.message}, '
                      f'candidate={upper.message}, first candidate={original_candidate_message}')
            # The land and cost objectives exclude disconnected, unpriced activities.
            # Retain their cleared quantities and verify the full market at every stage.
            if (not global_mip and lower.success and upper.status == 2 and _full_domain_failure is None
                    and moving.any() and not moving.all()):
                return select_resource_land(model, incumbent, groups, output, _full_domain_failure=reason)
            raise RuntimeError(reason)
        # A dual bound is meaningful also with free columns: only finite
        # bounds contribute, and stationarity is checked for every column.
        if global_mip:
            bound = intercept+global_mip.bound
            dual_error = None
            certificate_data = dict(lower_primal_delta=global_mip.delta,mip_objective_bound=global_mip.bound,
                                    mip_incumbent=global_mip.objective,mip_status=global_mip.status)
        else:
            dl,de,bl,bu = lower.ineqlin.marginals,lower.eqlin.marginals,lower.lower.marginals,lower.upper.marginals
            flo,fhi = np.isfinite(bounds[:,0]),np.isfinite(bounds[:,1])
            bound = float(intercept+dl@certificate_rhs+de@beq+bl[flo]@bounds[flo,0]+bu[fhi]@bounds[fhi,1])
            dual_error = float(abs(c-ine.T@dl-eq.T@de-bl-bu).max(initial=0.))
            certificate_data = dict(lower_primal_delta=lower.x,dual_inequalities=dl,dual_equalities=de,
                                    dual_lower=bl,dual_upper=bu)
        hull_record = None
        if country_faces is not None:
            remaining = budget.remaining() if budget else None
            seconds = min(120.,remaining) if remaining is not None else 120.
            bound, hull_record = country_faces.lower_bound(c,intercept,country_hull_locks,seconds)
            certificate_data['country_hull_lower_bound'] = bound
        # The all-country optimum can itself support the original market rents.
        # Replay it against every native equation before trying a fixed-price LP witness.
        witnesses = [('incumbent_feasible_directions' if translated else 'original_rhs', upper.x)] if upper.success else []
        if global_mip:
            coordinates = 'stationary_physical_witness' if priced_recovery else 'global_national_allocation'
            witnesses.insert(0, (coordinates,global_mip.delta))
        attempted = []
        for coordinates,delta in witnesses:
            x = x0.copy()
            # A land tie-break must preserve the original equilibrium in disconnected
            # components with zero operating cost and no land objective coefficients.
            x[columns[moving]] += delta[moving]
            if coordinates == 'stationary_physical_witness':
                # The auxiliary optimum may choose alternative rents. Keep the actual market's
                # rents and restore the exact original endpoint wherever its rent is positive.
                for endpoint, rents in ((lb, network.lower_rents), (ub, network.upper_rents)):
                    for var_name, rent in rents.items():
                        if x0[rent.index] > eps:
                            j = by_var[var_name]
                            if j in col_pos and moving[col_pos[j]]:
                                x[j] = endpoint[j]
            # Old incumbents may contain negative roundoff on nonnegative rents.
            # The exact lower bound preserves the zero face when a slack grows.
            for rent in (*network.lower_rents.values(), *network.upper_rents.values(),
                         *network.row_rents.values()):
                i = rent.index
                if lb[i] >= 0. and x[i] < lb[i]:
                    x[i] = lb[i]
            x[columns] = np.clip(x[columns],lb[columns],ub[columns])
            repairs=[]
            for name,js,co,ceiling,source in stock_rows:
                values=co*x[js]
                excess=math.fsum([*values,-ceiling])
                magnitude=max(abs(ceiling),math.fsum(abs(values)))
                # Keep four floating-point units inside the exact physical budget,
                # so evaluating the same endpoint in hectares cannot flip its sign.
                margin=4.*math.ulp(magnitude)
                if excess+margin<=0.: continue
                room=co[source]*(x[js[source]]-lb[js[source]])
                k=source[int(np.argmax(room))]
                correction=(excess+margin)/co[k]
                if correction<=0. or room.max(initial=0.)<=0.: continue
                if correction*land_scale>land['atol_ha']:
                    # Preserve a material discrepancy so the original physical checks reject it.
                    repairs.append(dict(row=name,variable=var_names[js[k]],area_ha=0.,unreconciled_ha=float(correction*land_scale)))
                    continue
                j=js[k];old=x[j]
                x[j]=max(lb[j],np.nextafter(old-correction,-np.inf))
                if x[j]!=old:repairs.append(dict(row=name,variable=var_names[j],area_ha=float((old-x[j])*land_scale)))
            for _ in range(2):
                for i,j,js,cs,pivot in derived:
                    x[j] = math.fsum([rhs[i], *(-cs*x[js])])/pivot
            error = rows@x-rhs
            vio = np.where(sense=='=',abs(error),np.maximum(0.,np.where(sense=='<',error,-error)))
            scale = np.maximum.reduce([np.ones(len(rhs)),abs(rhs),abs(rows)@abs(x)])
            row_error = float((vio/scale).max(initial=0.))
            physical_tol = 1e-4+1e-9*original_scale*(abs(rhs)+abs(rows)@abs(x))
            physical_error = float((vio*original_scale/physical_tol).max(initial=0.))
            bound_error = float((np.maximum.reduce([np.zeros(n),lb-x,x-ub])/np.maximum(1.,abs(x))).max(initial=0.))
            sos_error = max((sorted(abs(x[list(pair)]))[-2] for pair in sos if len(pair)>1),default=0.)
            estimate=float(objective.getConstant()+coefficients@x)
            absolute = estimate*land_scale
            is_money = label=='land_cost'
            exact_tol = (1e-5+1e-9*abs(absolute)) if is_money else land['atol_ha']+land['rtol']*abs(absolute)
            lock = (exact_tol/land_scale if is_money or label=='other_land_buffer' else
                    options.response_land_absolute_tolerance/land_scale+options.response_relative_tolerance*max(1.,abs(estimate)))
            gap = (estimate-bound)*land_scale
            objective_change = float(original_cost@(x-x0))
            original_feasible = (abs(objective_change)<=primary_tolerance and physical_error<=1. and row_error<=1e-8
                                 and bound_error<=1e-8 and sos_error<=eps and not any('unreconciled_ha' in r for r in repairs))
            priced_bound = priced_recovery
            if priced_bound is None and country_faces is None and original_feasible and gap>exact_tol:
                from forest_retirement_cost import stationary_retirement_bound
                remaining = budget.remaining() if budget else None
                seconds = 120. if remaining is None else min(120.,remaining)
                if seconds<=0.:
                    raise RuntimeError(f'Solver budget exhausted at {label} resource-price certificate')
                priced_bound = stationary_retirement_bound(model,priced,columns,x0,costs,prior_land_limits,c,seconds,x,
                                                           area_unit=stationary_area_unit)
                offset = intercept-c@x0[columns]
                bound = max(bound,float(offset+priced_bound['bound']))
                gap = (estimate-bound)*land_scale
                certificate_data['stationary_bound_absolute'] = priced_bound['bound']
            if priced_recovery:
                # The physical replay verifies the full native model; the lexicographic locks
                # were added between stages and require a separate check in their original units.
                checks = _retained_land_areas(prior_land_limits, x[columns], land_scale)
                priced_recovery['retained_land_areas'] = checks
                original_feasible = original_feasible and all(item['passed'] for item in checks)
            passed = original_feasible and abs(gap)<=exact_tol and (global_mip is not None or dual_error<=1e-8)
            report = dict(stage=label,status=2 if passed else None,accepted=bool(passed),
                certificate=('global_retirement_branch_bound_and_original_feasible_point' if global_mip else 'conditional_resource_relaxation_dual_and_original_feasible_point'),
                candidate_coordinates=coordinates,
                first_candidate_message=original_candidate_message,
                global_lower_bound=bound*land_scale,global_gap=gap,dual_stationarity_error=dual_error,
                primary_objective_change=objective_change, primary_objective_tolerance=primary_tolerance,
                solver='Gurobi SOS1 lower bound and HiGHS candidate' if global_mip else 'HiGHS',
                maximum_original_linear_relative_error=row_error,original_physical_tolerance_ratio=physical_error,source_roundoff_total_ha=sum(z['area_ha'] for z in repairs),source_roundoff_rows=repairs,maximum_original_bound_relative_error=bound_error,
                maximum_sos_second_member=float(sos_error),retention_tolerance=lock*land_scale,
                **{('cost' if is_money else 'area_ha'):absolute})
            if hull_record is not None:
                report['certificate'] = 'certified_national_operating_faces_and_country_convex_hull'
                report['country_hull'] = hull_record
            if priced_bound:
                report['certificate'] = 'stationary_resource_prices_and_original_feasible_point'
                report['stationary_resource_bound'] = priced_bound
            if not passed:
                physical_ratio = vio*original_scale/physical_tol
                worst_pair = max(sos,key=lambda pair:sorted(abs(x[list(pair)]))[-2],default=None)
                attempted.append(dict(coordinates=coordinates,gap=gap,physical_ratio=physical_error,
                    worst_row=row_names[int(physical_ratio.argmax())],bound_error=bound_error,sos_overlap=float(sos_error),
                    worst_sos=[var_names[j] for j in worst_pair] if worst_pair else [],
                    unreconciled=[r for r in repairs if 'unreconciled_ha' in r]))
            if passed:
                break
        if attempted:
            report['candidate_diagnostics'] = attempted
        stages.append(report)
        if dest:
            (dest/'stages.json').write_text(json.dumps(stages,indent=2))
            np.savez_compressed(dest/(label+'.npz'),objective=c,offset=intercept,
                candidate_delta=(x-x0)[columns],previous_inequality_rhs=bine,certificate_inequality_rhs=certificate_rhs,
                retention_upper=estimate+lock,**certificate_data)
        if not passed:
            raise RuntimeError(f'Conditional resource land optimality not verified: {report}')
        ine = sparse.vstack([ine,sparse.csr_matrix(c[None,:])],format='csr')
        bine = np.r_[bine,estimate-intercept+lock]
        prior_land_limits.append((c,float(estimate-intercept+c@x0[columns]+lock)))
        if country_faces is not None:
            country_hull_locks.append((c,estimate-intercept+lock))
    return x, dict(stages=stages,conditional_operating_cost=operating,
                   conditional_resource_rows=len(priced),conditional_resource_variables=len(columns),
                   optimal_face_method='conditional_resource_primal_dual_with_full_replay')
