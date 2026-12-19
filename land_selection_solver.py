"""Select land sources on a verified CES market without redundant market pins."""
from __future__ import annotations
import json
import csv
import math
from pathlib import Path
import gurobipy as gp
import numpy as np
from ces_proximal_solver import CES_TOL, ces_error, clean_fixed_objective
from ces_tangent_reduction import AFFINE_DEFINITIONS, solve_reduced_tangent
from solver_budget import attach_budget, optimize_budgeted


def reconcile_retirement_at_fixed_market(model, physical, low, high, dynamic, jac, origin,
                                         lower, upper, rest, *, time_limit=120.):
    """Find a physical starting allocation on the original SOS faces at fixed prices and quantities."""
    import time
    start = time.monotonic()
    stats = {}
    with gp.Model('forest_target_fixed_market') as sub:
        sub.Params.OutputFlag = 0
        sub.Params.Threads = 2
        sub.Params.TimeLimit = time_limit
        sub.Params.FeasibilityTol = 1e-9
        sub.Params.IntFeasTol = 1e-9
        sub.Params.NumericFocus = 3
        z = sub.addMVar(len(rest), lb=lower, ub=upper, name='allocation')
        eq = dynamic & (low == high)
        lo = dynamic & np.isfinite(low) & ~eq
        hi = dynamic & np.isfinite(high) & ~eq
        for mask, sense, rhs in ((eq,'=',low),(lo,'>',low),(hi,'<',high)):
            if mask.any():
                sub.addMConstr(physical[mask],z,sense,rhs[mask])
        # On the fixed market each original variable is an affine function of z.
        # Positive prices/rents select their exact zero-slack face. Movable pairs
        # (in particular extra retirement vs growth) retain their original SOS1.
        zero_face = set()
        systems = []
        for sos in model.getSOSs():
            kind, members, weights = model.getSOS(sos)
            if kind != gp.GRB.SOS_TYPE1:
                raise ValueError('Unexpected non-SOS1 in native forest allocation')
            ids = [v.index for v in members]
            moving = [i for i in ids if jac.indptr[i+1] != jac.indptr[i]]
            active = [i for i in ids if i not in moving and abs(origin[i]) > 1e-9]
            if len(active)>1:
                return None, dict(status='inconsistent_fixed_sos',members=[model.getVars()[i].VarName for i in active])
            if active:
                zero_face.update(moving)
            elif len(moving)>1:
                systems.append((moving,[weights[ids.index(i)] for i in moving]))
        if zero_face:
            indices = sorted(zero_face)
            sub.addMConstr(jac[indices],z,'=',-origin[indices])
        members_by_id = {}
        for ids, weights in systems:
            for i in ids:
                if i not in members_by_id:
                    var = sub.addVar(lb=-gp.GRB.INFINITY)
                    sub.addConstr(var == (jac.getrow(i) @ z).item()+origin[i])
                    members_by_id[i] = var
            sub.addSOS(gp.GRB.SOS_TYPE1,[members_by_id[i] for i in ids],weights)
        sub.optimize()
        stats.update(status=int(sub.Status), fixed_resource_faces=len(zero_face), movable_sos=len(systems))
        if sub.Status != gp.GRB.OPTIMAL:
            return None, stats
        # Polish the selected face on the identical physical rows in continuous
        # arithmetic before returning to the high-precision original-equation audit.
        constraints = sub.getSOSs()
        zero_members = []
        for constraint in constraints:
            _, members, _ = sub.getSOS(constraint)
            keep = max(members,key=lambda v:abs(v.X))
            zero_members.extend(v for v in members if v.index != keep.index)
        for v in zero_members:
            v.LB = v.UB = 0.
        sub.remove(constraints)
        sub.Params.Presolve = 0
        sub.Params.Method = 1
        sub.Params.TimeLimit = max(0.,time_limit-(time.monotonic()-start))
        sub.optimize()
        stats.update(polished_status=int(sub.Status),seconds=time.monotonic()-start)
        return (z.X if sub.Status==gp.GRB.OPTIMAL else None), stats


def select_verified_market_land(model, logger):
    """Solve the affine land face, then load its fixed costs into the same model.

    The checked market is a constant input to this secondary problem. Keep
    only land flows independent. Recompute affine market outputs at the fixed
    prices instead of pinning quantities rounded in an older representation.
    Pure market rows are verified as constants by the affine reducer; all
    original rows are replayed afterwards.
    """
    cache = model._nzf_cache
    state = cache['armington_ces']
    native = bool(cache.get('response_options') and cache['response_options'].uses_native_solver)
    model.update()
    variables = model.getVars()
    before = np.array(model.X)
    primary = model.getObjective()
    sense = model.ModelSense
    primary_value = float(primary.getValue())
    cost_tolerance = max(1e-5, abs(primary_value)*1e-9)
    seed = state.get('verified_initial_point')
    x = np.array([seed[v.VarName] for v in variables]) if seed else before.copy()
    x = np.maximum(np.array(model.LB), np.minimum(np.array(model.UB), x))
    ces_prices = {rec[key].index for rec in state['records'].values()
                  for key in ('pd', 'pm', 'price')}
    unused_prices = []
    for group in ('Pc', 'Pw'):
        for var in (cache.get(group) or {}).values():
            if var.index not in ces_prices and var.Obj == 0. and model.getCol(var).size() == 0:
                # Unused reporting prices have no identified market value.
                # Retain the current observation, not an arbitrary seed value.
                x[var.index] = before[var.index]
                unused_prices.append(var.VarName)
    # The native incumbent identifies the feasible SOS1 branch. A root seed
    # can retain a sub-feasibility-tolerance rent which becomes a positive
    # lower bound when every coordinate is fixed for result loading.
    sos_zeroed=[]
    for sos in model.getSOSs():
        kind,members,_=model.getSOS(sos)
        if kind!=gp.GRB.SOS_TYPE1:continue
        for var in members:
            i=var.index
            if (abs(before[i])<=model.Params.IntFeasTol and var.LB<=0.<=var.UB
                    and 0.<abs(x[i])<=model.Params.FeasibilityTol):
                sos_zeroed.append(dict(variable=var.VarName,root_value=float(x[i]),incumbent_value=float(before[i])))
                x[i]=0.
    # Canonicalizing a tiny domestic price to its exact SOS zero face changes
    # its CES Hicks factors. Rebuild that account's dependent price/quantity
    # coordinates at the zero limit; retain all physical market decisions.
    # The original rows, native expressions and physical-unit CES gates below
    # still reject any inconsistent production, demand or trade.
    zero_price_ces = []
    if native:
        from market_initialization import _native_expression
        zeroed_names = {row['variable'] for row in sos_zeroed}
        for key, rec in state['records'].items():
            if not (rec.get('zero_domestic_boundary') and rec['pd'].VarName in zeroed_names):
                continue
            unit_price, hd, hi = rec['account'].hicks(0., x[rec['pm'].index])
            mass = x[rec['source_pool']['mass'].index] if rec.get('source_pool') else 1.
            x[rec['composite'].index] = (x[rec['qd'].index]+rec['bio'])/(hd+hi*mass)
            # Single-source CES uses a linear price identity. Its quantity rows
            # already reference the physical decisions retained at this handoff.
            x[rec['price'].index] = unit_price
            physical_outputs = {rec['domestic'].index, rec['imports'].index}
            for constraint in rec['native_constraints']:
                if isinstance(constraint, gp.Constr):
                    continue
                dependent, ops, data, parents = model.getGenConstrNLAdv(constraint)
                if dependent.index in physical_outputs:
                    continue
                children = [[] for _ in ops]
                for i, parent in enumerate(parents):
                    if parent >= 0:
                        children[parent].append(i)
                x[dependent.index] = _native_expression(ops, data, children, x, math)
            zero_price_ces.append(str(key))
    target = math.fsum([primary.getConstant(), *(primary.getCoeff(i)*x[primary.getVar(i).index]
                        for i in range(primary.size()))])
    if abs(target-primary_value) > cost_tolerance:
        raise RuntimeError('Verified market handoff changes the primary cost')
    activity = {v.index for group in ('Qs', 'Qd', 'Pc', 'Pw', 'net_import')
                for v in (cache.get(group) or {}).values()}
    activity.update(rec[field].index for rec in state['records'].values()
                    for field in ('domestic', 'imports', 'exports', 'composite', 'price'))
    from pasture_luc_accounts import land_source_selection_stages
    groups = land_source_selection_stages(cache)
    scale = float(cache.get('land_scale', 1.))
    land_options = cache.get('land_accounting_options') or {}
    audit = dict(policy='primary_then_fixed_activity_then_forest_then_pasture',
                 optimal_face_method='affine_reduction_with_original_row_replay',
                 primary_optimum=primary_value, handoff_cost=target,
                 fixed_activity_count=len(activity), unchanged_unused_prices=unused_prices,
                 stages=[], accepted=False, canonicalized_sos_zero_members=sos_zeroed,
                 reconstructed_zero_price_ces=zero_price_ces,
                 other_natural_land_buffer_priority=land_options.get('other_natural_land_buffer_priority','fixed_market'))
    if native:
        audit['policy'] = 'fixed_primary_market_solution_native_nonlinear'
    output = cache.get('output_dir')
    destination = Path(output)/'Diagnostics'/'land_affine_selection.json' if output else None
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(audit, indent=2))
    selection_rows = state.pop('solution_selection_constraints', [])
    audit['removed_temporary_solution_rows'] = len(selection_rows)
    if selection_rows:
        model.remove(selection_rows)
        model.update()
    if native and cache.get('price_feedback', {}).get('mode') == 'resource_trade_network':
        from resource_land_selection import select_resource_land
        x, proof = select_resource_land(model, before, groups, output)
        audit.update(proof)
        if destination:
            destination.write_text(json.dumps(audit, indent=2))
    else:
        trial = model.copy()
        attach_budget(trial, getattr(model, '_nzf_solve_budget', None))
        trial_vars = trial.getVars()
        flow_groups = ('forest_to_cropland', 'forest_to_grassland',
                       'grassland_to_cropland', 'grassland_to_forest', 'grassland_to_othernat',
                       'cropland_to_grassland', 'cropland_to_forest', 'cropland_to_othernat',
                       'nonforest_to_cropland', 'nonforest_to_grassland', 'nonforest_to_forest')
        land_indices = {var.index for group in flow_groups
                        for var in (cache.get(group) or {}).values() if isinstance(var, gp.Var)}
        land_indices.update(v.index for v in variables if v.VarName.startswith((
            'bioenergy_crop_area[','bioenergy_plantation_source[', 'luc_d_crop[', 'luc_d_grass[', 'luc_d_crop_pos[', 'luc_d_crop_neg[',
            'luc_d_grass_pos[', 'luc_d_grass_neg[', 'grazing_pasture_replacement[', 'residue_feed_origin[','residue_energy_production[')))
        # The native incumbent identifies a physically feasible retirement/growth face.
        # Keep this branch in the affine secondary optimization and replay SOS1 below.
        retirement_faces = {}
        for key, (extra, growth, *_) in cache.get('forest_target_sources', {}).items():
            if extra is None:
                continue
            land_indices.update((extra.index,growth.index))
            inactive = extra if before[growth.index] > model.Params.IntFeasTol else growth
            trial_vars[inactive.index].UB = 0.
            retirement_faces[str(key)] = inactive.VarName
        if retirement_faces:
            audit['forest_target_zero_members_fixed_at_primary'] = retirement_faces
        derived = set()
        lookup = {v.VarName: v for v in variables}
        for name, row_sense in zip(model.getAttr('ConstrName'), model.getAttr('Sense')):
            if row_sense != '=':
                continue
            for prefix, target in AFFINE_DEFINITIONS:
                if name.startswith(prefix):
                    var = lookup.get(target+name[len(prefix):])
                    if var is not None:
                        derived.add(var.index)
                    break
        free_indices = land_indices | derived
        if native:
            # In a native model the market equations have already been solved.
            # Only land and its affine emission/cost accounts may move here.
            derived = {i for i in derived if variables[i].VarName.startswith(
                ('E[', 'C[', 'luc_d_grass[', 'luc_d_crop['))}
            nonlinear_indices = set()
            for constraint in model.getGenConstrs():
                target, _, data, _ = model.getGenConstrNLAdv(constraint)
                nonlinear_indices.add(target.index)
                nonlinear_indices.update(v.index for v in data if isinstance(v, gp.Var))
            if land_indices & nonlinear_indices:
                raise RuntimeError('Fixed-market land LP has a nonlinear land dependency')
            derived -= nonlinear_indices
            free_indices = land_indices | derived
            feedback=cache.get('price_feedback',{})
            if feedback.get('mode')=='resource_trade_network':
                # Fix market prices and their scarcity rents, but reconstruct the
                # physical slacks when land moves. A positive fixed rent selects
                # its exact active physical face. Zero-rent rows remain inequalities.
                network=feedback['resource_network']
                free_indices.update(slack.index for _,_,slack in network.complementarity_pairs)
                selected=[]
                for label,rent,slack in network.complementarity_pairs:
                    if abs(x[rent.index])>model.Params.IntFeasTol:
                        trial_vars[slack.index].UB=0.
                        selected.append(label)
                audit['fixed_resource_rent_active_faces']=selected
                audit['resource_prices_retained']=True
            audit['native_equations_constant_on_land_face'] = model.NumGenConstrs
        for var, value in zip(trial_vars, x):
            if var.index not in free_indices:
                var.LB = var.UB = float(value)
        audit.update(land_variables=len(land_indices),
                     dependent_variables=len(derived),
                     fixed_market_variables=len(variables)-len(free_indices),
                     market_policy='retain_independent_market_decisions_recompute_affine_outputs')
        economic = gp.LinExpr(primary.getConstant())
        for i in range(primary.size()):
            economic += primary.getCoeff(i)*trial_vars[primary.getVar(i).index]
        objective_scale = max(1., max((abs(primary.getCoeff(i)) for i in range(primary.size())), default=0.))
        # Preserve the existing primary-cost acceptance interval. An exact equality
        # at a rounded optimum is stricter than that contract and can be infeasible.
        # Leave a numerical interior for the reduced LP; the final original-cost
        # acceptance tolerance stays unchanged. A boundary optimum can otherwise
        # exceed that gate by a few floating-point dollars on a trillion-dollar sum.
        face_tolerance = .99*cost_tolerance
        audit['optimization_face_cost_tolerance'] = face_tolerance
        audit['primary_cost_acceptance_tolerance'] = cost_tolerance
        trial.addConstr(economic/objective_scale <= (primary_value+face_tolerance)/objective_scale,
                        name='land_primary_face_upper')
        trial.addConstr(economic/objective_scale >= (primary_value-face_tolerance)/objective_scale,
                        name='land_primary_face_lower')
        try:
            for label, stage_variables in groups:
                if not stage_variables:
                    continue
                expression = gp.quicksum(stage_variables)
                coefficients = {}
                for k in range(expression.size()):
                    i = expression.getVar(k).index
                    coefficients[i] = coefficients.get(i, 0.) + expression.getCoeff(k)
                constant = expression.getConstant()
                objective = constant + gp.quicksum(co*trial_vars[i] for i,co in coefficients.items())
                trial.setObjective(objective)
                report = solve_reduced_tangent(trial, objective, x.tolist(),
                    max(1., abs(math.fsum([constant, *(co*x[i] for i,co in coefficients.items())]))),
                    return_candidate=True, feasibility_tolerance=1e-10,
                    phase='land-source-'+label+'-reduced')
                candidate = report.pop('candidate', None)
                # The incoming point need not minimize this new secondary objective.
                # Its movement is not an optimality gap for the solved LP.
                report['stationary_at_input'] = report.pop('accepted')
                report['relative_objective_improvement'] = report.pop('relative_gap', None)
                report['original_price_domain'] = False
                passed = (report['status'] == gp.GRB.OPTIMAL and candidate is not None
                          and max(report['maximum_original_linear_relative_error'],
                                  report['maximum_original_bound_relative_error']) <= 1e-8)
                report.update(stage=label, accepted=passed,
                              certificate='LP_optimum_at_fixed_verified_market')
                audit['stages'].append(report)
                if destination:
                    destination.write_text(json.dumps(audit, indent=2))
                if not passed:
                    raise RuntimeError(f'Land-source reduced {label} failed: {report}')
                x = np.array(candidate)
                optimum = math.fsum([constant, *(co*x[i] for i,co in coefficients.items())])
                # Same hectare accuracy as the physical land ledger. A floating
                # optimum must not become a stricter bit-for-bit equality next stage.
                area_tolerance = (float(land_options.get('atol_ha', 1e-4))
                                  + float(land_options.get('rtol', 1e-9))*abs(optimum*scale))
                if label == 'land_cost':
                    land_cost_tolerance = 1e-5 + 1e-9*abs(optimum*scale)
                    trial.addConstr(objective <= optimum+land_cost_tolerance/scale,
                                    name='land_select_'+label)
                    report.update(cost=optimum*scale, retention_tolerance_cost=land_cost_tolerance)
                else:
                    trial.addConstr(objective <= optimum+area_tolerance/scale,
                                    name='land_select_'+label)
                    report.update(area_ha=optimum*scale, retention_tolerance_ha=area_tolerance)
        finally:
            trial.dispose()

    # Materialize the independently solved point. Re-optimizing the complete
    # ill-conditioned LP here can move tiny market flows even with fixed costs.
    # Every original row, bound, CES function and economic objective is checked
    # before the fixed point is exposed through Gurobi's result API.
    A = model.getA().tocsr()
    rhs = np.array(model.RHS)
    senses = np.array(model.Sense)
    original_lower = np.array(model.LB)
    original_upper = np.array(model.UB)
    x = np.maximum(original_lower, np.minimum(original_upper, x))
    lhs = A@x
    errors = np.where(senses == '=', abs(lhs-rhs),
                      np.where(senses == '<', np.maximum(lhs-rhs, 0.), np.maximum(rhs-lhs, 0.)))
    denominator = np.maximum.reduce([np.ones(len(rhs)), abs(rhs), abs(A)@abs(x)])
    replay = float((errors/denominator).max(initial=0.))
    candidate_ces = 0.
    for rec in state['records'].values():
        physical = x[rec['qd'].index]+rec['bio']
        cost, hd, hi = rec['account'].hicks(x[rec['pd'].index], x[rec['pm'].index])
        mass=x[rec['source_pool']['mass'].index] if rec.get('source_pool') else 1.
        h=hd+hi*mass
        expected = (cost, hi*mass/h*physical, physical/h)
        actual = (x[rec['price'].index], x[rec['imports'].index], x[rec['composite'].index])
        denominators = (max(cost, 1e-8), max(physical, 1e-6), max(expected[2], 1e-6))
        candidate_ces = max(candidate_ces, *(abs(a-b)/d for a, b, d in zip(actual, expected, denominators)))
    if state.get('source_pools'):
        from trade_source_model import source_pool_residuals
        pool_error,_=source_pool_residuals(state,lambda var:float(x[var.index]))
        candidate_ces=max(candidate_ces,pool_error)
    audit['candidate_original_relative_error'] = replay
    audit['candidate_original_ces_residual'] = float(candidate_ces)
    audit['candidate_maximum_absolute_row_violation'] = float(errors.max(initial=0.))
    worst = int(np.argmax(errors)) if len(errors) else None
    audit['candidate_worst_row'] = model.getConstrs()[worst].ConstrName if worst is not None else None
    if destination:
        destination.write_text(json.dumps(audit, indent=2))
        with destination.with_name('land_selected_point.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['variable', 'value'])
            writer.writerows((var.VarName, float(value)) for var, value in zip(variables, x))
    candidate_ces_passed = candidate_ces <= CES_TOL
    if native:
        from response_nonlinear import ces_original_residuals
        # Apply the SAME physical-unit tolerances as the native primary audit.
        # A relative error alone overweights almost-zero trade quantities.
        candidate_ces_passed = all(row['passed'] for row in ces_original_residuals(
            model, cache['response_options'], value=lambda v: float(x[v.index])))
        audit['candidate_native_ces_passed'] = candidate_ces_passed
    sos_passed=all(sum(abs(x[v.index])>model.Params.IntFeasTol for v in model.getSOS(s)[1])<=1
                   for s in model.getSOSs() if model.getSOS(s)[0]==gp.GRB.SOS_TYPE1)
    native_error=0.
    if native:
        for constraint in model.getGenConstrs():
            target,ops,data,parents=model.getGenConstrNLAdv(constraint)
            children=[[] for _ in ops]
            for k,parent in enumerate(parents):
                if parent>=0:children[parent].append(k)
            expected=_native_expression(ops,data,children,x,math)
            native_error=max(native_error,abs(x[target.index]-expected)/max(1.,abs(x[target.index])))
    audit.update(candidate_original_sos_passed=bool(sos_passed),candidate_native_expression_relative_error=float(native_error))
    if replay > 1e-8 or not candidate_ces_passed or not sos_passed or native_error>1e-9:
        if destination:
            destination.write_text(json.dumps(audit, indent=2))
        raise RuntimeError('Selected land point fails original equations before result materialization')
    # Mixed raw rows include tonnes, hectares, kcal, dollars and kg feed. This
    # tolerance is ONLY for reading a completely fixed, independently verified
    # point. It is never used by the primary/secondary optimizers or acceptance.
    loading_tolerance = max(1e-9, 4.*float(errors.max(initial=0.)))
    if loading_tolerance > 1e-2:
        if destination:
            from solver_model_export import export_failure_model
            export_failure_model(model, destination.with_name('land_materialization_failure.lp'))
        raise RuntimeError('Selected point exceeds the bounded absolute result-loading tolerance')
    cache['land_source_selection_bounds'] = [(v, float(lo), float(hi))
        for v, lo, hi in zip(variables, original_lower, original_upper)]
    cache['land_source_selection_original_bounds'] = {
        v.index: (float(lo), float(hi)) for v, lo, hi in zip(variables, original_lower, original_upper)}
    cache['land_source_selection_constraints'] = []
    cache['land_source_selection_objective'] = (primary, sense)
    cache['land_source_selection_loading_parameters'] = {
        key: getattr(model.Params, key) for key in ('FeasibilityTol', 'Presolve', 'Method')}
    for var, value in zip(variables, x):
        var.LB = var.UB = float(value)
    model.update()
    economic, substituted = clean_fixed_objective(model, primary)
    model.setObjective(economic, sense)
    model.Params.FeasibilityTol = loading_tolerance
    model.Params.Presolve = 0
    model.Params.Method = 0
    # An old native MIP start can be accepted inside the loading tolerance,
    # moving small fixed land flows away from the independently solved point.
    model.NumStart = 0
    model.reset()
    audit['materialization'] = dict(method='fixed_verified_point',
        absolute_row_loading_tolerance=loading_tolerance, original_replay_tolerance=1e-8,
        original_ces_tolerance='configured_native_physical_units' if native else CES_TOL,
        scientific_acceptance_tolerances_changed=False,
        substituted_fixed_cost_terms=len(substituted))
    if destination:
        destination.write_text(json.dumps(audit, indent=2))
    status = optimize_budgeted(model, phase='land-source-verified-point-materialization')
    if status != gp.GRB.OPTIMAL:
        raise RuntimeError(f'Land-source result materialization failed: status={status}')
    x = np.array(model.X)
    lhs = A@x
    residual = np.where(senses == '=', abs(lhs-rhs),
                        np.where(senses == '<', np.maximum(lhs-rhs, 0.), np.maximum(rhs-lhs, 0.)))
    denominator = np.maximum.reduce([np.ones(len(rhs)), abs(rhs), abs(A)@abs(x)])
    bound = np.maximum(np.maximum(original_lower-x, x-original_upper), 0.)/np.maximum(1., abs(x))
    original_error = max(float((residual/denominator).max(initial=0.)), float(bound.max(initial=0.)))
    final_cost = float(primary.getValue())
    termwise = math.fsum(primary.getCoeff(i)*(x[primary.getVar(i).index]-before[primary.getVar(i).index])
                         for i in range(primary.size()))
    activity_delta = float(max((abs(x[i]-before[i]) for i in activity), default=0.))
    ces_residual, _ = ces_error(state)
    audit.update(status=int(model.Status), primary_after=final_cost,
                 primary_delta=final_cost-primary_value, primary_termwise_delta=termwise,
                 max_activity_delta_scaled=float(activity_delta),
                 maximum_original_relative_error=original_error, original_ces_residual=ces_residual,
                 constraint_violation=float(model.ConstrVio), bound_violation=float(model.BoundVio))
    ces_passed = bool(ces_residual <= CES_TOL)
    if native:
        from response_nonlinear import audit_nonlinear_solution
        validation = audit_nonlinear_solution(model)
        audit['native_validation'] = validation
        ces_passed = validation['passed']
    audit['accepted'] = bool(original_error <= 1e-8 and ces_passed
                         and max(abs(final_cost-primary_value), abs(termwise)) <= cost_tolerance
                         and activity_delta <= 1e-5)
    if destination:
        destination.write_text(json.dumps(audit, indent=2))
    if not audit['accepted']:
        raise RuntimeError(f'Land-source original-model acceptance failed: {audit}')
    state['converged'] = True
    cache['land_source_selection_audit'] = audit
    if native and output:
        import pandas as pd
        pd.DataFrame(audit['stages']).to_csv(Path(output)/'land_selection_audit.csv', index=False)
    logger.info('[LINEAR][LAND-SOURCE] affine selection accepted; cost delta=%s; original error=%s',
                audit['primary_delta'], original_error)
    return audit
