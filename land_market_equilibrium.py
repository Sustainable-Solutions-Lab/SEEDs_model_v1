"""Solve national land/commodity complementarity blocks and clear the shared CES trade pools.

This supplies numerical coordinates only. The caller reconstructs all original variables,
audits the complete original equations, then runs the original Gurobi market and land stages.
"""
import ctypes
import importlib.util
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import lstsq
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits


def land_path_runtime():
    """Use the local installation or an explicitly supplied PATH runtime."""
    root = Path(__file__).resolve().parent / '.seeds_runtime' / (platform.system()+'-'+platform.machine().lower())
    metadata = root / 'libraries.json'
    configured = os.environ.get('PATH_CAPI_LIBPATH')
    if not configured and not metadata.is_file():
        return None
    if importlib.util.find_spec('path_capi_python') is None and (root/'python').is_dir():
        sys.path.insert(0, str(root/'python'))
    from path_capi_python import PATHLoader
    if configured:
        loader = PATHLoader.from_environment()
    else:
        filenames = json.loads(metadata.read_text())
        loader = PATHLoader(root/filenames['path'], root/filenames['lusol'])
    runtime = loader.load()
    license_string = os.environ.get('PATH_LICENSE_STRING')
    if not license_string and (root/'LICENSE').is_file():
        match = re.search(r'setenv PATH_LICENSE_STRING "([^"]+)"', (root/'LICENSE').read_text())
        if match is None:
            raise ValueError('PATH license instructions changed; set PATH_LICENSE_STRING explicitly')
        license_string = match.group(1)
    if license_string:
        runtime.path.License_SetString.argtypes = [ctypes.c_char_p]
        runtime.path.License_SetString(license_string.encode())
    return runtime


def country_land_market(*, model, residual, reconstruction, labels, coordinates, pool_columns,
                        start, lower, upper, runtime, seconds, output=None, nearby=None):
    import casadi as ca
    from path_capi_python import JacobianStructure, PATHLoader, solve_nonlinear_mcp
    cache = model._nzf_cache
    feedback = cache['price_feedback']
    network = feedback['resource_network']
    cn = {name: i for i, name in enumerate(coordinates)}
    names = {v.VarName: v.index for v in model.getVars()}
    labels_by_name = {label: i for i, label in enumerate(labels)}
    number = len(start)
    x = ca.SX.sym('country_land_state', number)
    policy = ca.SX.sym('carbon_price_fraction')
    # PATH reads its local subproblem precision through this documented environment option.
    os.environ.setdefault('PATH_CAPI_OPTIONS', 'convergence_tolerance 1e-10;major_iteration_limit 80;time_limit 2;output no')
    native = reconstruction.expand()(x)
    equations = residual.expand()(x)
    values = [None] * number
    identities = {}
    lo, hi = lower.copy(), upper.copy()
    assigned = set()
    split_columns = set()
    carbon = cache['luc_gross_cost_expression']
    carbon_cost = {}
    for k in range(carbon.size()):
        name = carbon.getVar(k).VarName
        carbon_cost[name] = carbon_cost.get(name, 0.) + carbon.getCoeff(k)
    allocation = {v.VarName for v in feedback['allocation_variables']}
    world = np.array(pool_columns, dtype=int)
    world_location = {j:i for i,j in enumerate(world)}
    sense = dict(zip(model.getAttr('ConstrName'),model.getAttr('Sense')))
    for label, rent in network.row_rents.items():
        i = cn[rent.VarName]
        identities[i] = label
        if sense[label] == '=':
            # In gross-flow accounting these two reporting deltas have no cost
            # or independent physical use. Their free equality multipliers are zero.
            if not label.startswith(('luc_d_crop_def[', 'luc_d_grass_def[')):
                return start, dict(status='coupled_resource_equality', row=label)
            values[i] = x[i]
        else:
            values[i] = native[names[rent.VarName.replace('Rent[','Slack[')]]
            lo[i] = 0.
    for name in allocation.intersection(cn):
        i = cn[name]
        low = network.lower_rents.get(name)
        high = network.upper_rents.get(name)
        if low is None and high is None:
            return start, dict(status='unmapped_allocation', variable=name)
        gradient = (native[low.index] if low is not None else 0.) - (native[high.index] if high is not None else 0.)
        values[i] = gradient + (policy-1.) * carbon_cost.get(name,0.) / feedback['allocation_currency_units'][name]
    for k,j in enumerate(world):
        label = f'pool_projection[{k}]'
        values[j] = equations[labels_by_name[label]]
        assigned.add(label)
    for key, rec in cache['armington_ces']['records'].items():
        bracket = '[' + ','.join(map(str,key)) + ']'
        split = 'ces_production_split'+bracket
        net = 'net_resource_return'+str(key)
        surplus = 'primary_surplus_zero_value'+str(key)
        domestic = cn.get('Pc'+bracket)
        producer = cn.get('Ps'+bracket)
        jointly_priced = (split in labels_by_name and net in labels_by_name and surplus not in labels_by_name
                          and domestic is not None and producer is not None)
        positions = ((net, domestic if jointly_priced else producer), (surplus, domestic),
                     (split, producer if jointly_priced else domestic))
        for label,j in positions:
            if label not in labels_by_name:
                continue
            if j is None or values[j] is not None:
                return start, dict(status='unsupported_national_price_layout', row=label)
            values[j] = equations[labels_by_name[label]]
            if label == split:
                split_columns.add(j)
            assigned.add(label)
    unmatched = [label for label in labels if label not in assigned and not label.startswith('PhysicalResource')]
    if unmatched:
        return start, dict(status='additional_market_equations', sample=unmatched[:3])
    economic = np.array([not (n.startswith('PhysicalResource') or n in allocation) for n in coordinates])
    for i, value in enumerate(values):
        if value is None:
            # Structural-zero prices and a bounded processing quantity can be
            # underdetermined. Retain a starting coordinate and replay every original bound.
            values[i] = x[i] - start[i]
    F = ca.vertcat(*values)
    system = ca.Function('land_mcp', [x,policy], [F])
    ir,jc = system.sparsity_jac(0,0).get_triplet()
    structure = sparse.csr_matrix((np.ones(len(ir)),(ir,jc)),shape=(number,number))
    groups = {}
    for i, name in enumerate(coordinates):
        if i in world_location:
            continue
        match = re.search(r"'([0-9]{3})",identities.get(i,name))
        if match is None:
            return start, dict(status='shared_national_allocation', variable=name)
        groups.setdefault(match.group(1), []).append(i)
    blocks = []
    for country, row_ids in groups.items():
        ids = np.array(row_ids)
        cols = np.unique(structure[ids].indices)
        linked = np.intersect1d(cols, world)
        all_cols = np.r_[ids,linked]
        if len(np.setdiff1d(cols,all_cols)):
            return start, dict(status='cross_country_physical_coupling',country=country)
        expr = F[ids]
        derivative = ca.jacobian(expr,x[all_cols])
        func = ca.Function('country'+country,[x[all_cols],policy],[expr])
        jac = ca.Function('dcountry'+country,[x[all_cols],policy],[derivative])
        ri,ci = map(np.asarray,derivative.sparsity().get_triplet())
        local = ci<len(ids)
        ri,ci = ri[local],ci[local]
        counts=np.bincount(ci,minlength=len(ids))
        pattern=JacobianStructure((1+np.r_[0,np.cumsum(counts)[:-1]]).tolist(),
                                   counts.tolist(),(1+ri).tolist())
        blocks.append((country,ids,linked,func,jac,ri,ci,pattern))
    if not PATHLoader.check_license(runtime,max(len(b[1]) for b in blocks),max(b[-1].nnz for b in blocks)):
        raise RuntimeError('PATH license cannot solve the largest national block; check the local runtime installation')
    world_value = ca.Function('trade_land',[x,policy],[F[world]])
    world_jac = ca.Function('dtrade_land',[x,policy],[ca.jacobian(F[world],x)])
    ordinary = np.array([not label.startswith('ces_production_split[') for label in labels])
    economic_rows = np.array([not label.startswith('PhysicalResource') for label in labels])
    # Price equations are equalities even if a numerical price coordinate reaches its limit.
    trade_and_price = ca.Function('land_price_equalities',[x],[equations[np.flatnonzero(economic_rows)]])
    split_mask = np.array([i in split_columns for i in range(number)])
    start_time = time.monotonic()
    trace = []
    z = np.clip(start,lo,hi)
    completed = 0.
    # A zero-price equilibrium is a useful initial economic state. The independent
    # native validation below always applies the FULL requested policy.
    initial_step = min(1.,100./max(1.,max(cache.get('land_carbon_price_knots',{}).values(),default=0.)))
    step = initial_step
    nearby_report = {}
    if nearby is not None:
        # A matching variable order alone cannot identify diets, yields or trade shocks.
        # Check the *current* national equations at the donor price before continuing.
        donor, fraction = nearby
        candidate = np.clip(donor,lo,hi)
        raw = np.asarray(system(candidate,fraction)).ravel()
        gap = np.max(abs(candidate - np.clip(candidate-raw,lo,hi)))
        equations_error = np.max(abs(np.asarray(trade_and_price(candidate))))
        usable = bool(gap < 2e-6 and equations_error < 2e-6)
        nearby_report = dict(used=usable, fraction=fraction, natural_error=float(gap),
                             trade_price_error=float(equations_error))
        if usable:
            z, completed = candidate, fraction
    target = completed
    last = z.copy()
    # Reserve half of the unchanged budget for the established zero-price route on failure.
    retry_base = bool(completed)
    deadline = start_time + (seconds / 2 if retry_base else seconds)
    status = 'time_limit'
    with threadpool_limits(limits=1):
        while time.monotonic()-start_time < seconds:
            beginning = len(trace)
            for iteration in range(55):
                if time.monotonic() >= deadline:
                    break
                local_error = 0.
                local_ordinary = 0.
                worst_country = None
                directional = []
                merit_weights=np.ones(number)
                for country,ids,linked,func,jac,ri,ci,pattern in blocks:
                    q=z[ids].copy()
                    given=z[linked]
                    low,high=lo[ids],hi[ids]
                    def derivative(y):
                        arg=np.r_[y,given]
                        matrix=np.asarray(jac(arg,target))
                        for j in np.flatnonzero(~np.isfinite(matrix).all(axis=0)):
                            h=max(1e-9,abs(arg[j])*1e-8)
                            trial=arg.copy()
                            trial[j]+=h
                            matrix[:,j]=((np.asarray(func(trial,target))-np.asarray(func(arg,target)))/h).ravel()
                        return matrix
                    diagonal=np.diag(derivative(q)[:,:len(q)])
                    weight=np.ones(len(ids))
                    priced=economic[ids]
                    weight[priced]=np.where(diagonal[priced]<0.,-1.,1.)/np.maximum(1.,abs(diagonal[priced]))
                    merit_weights[ids]=weight
                    def evaluate(y):
                        return np.asarray(func(np.r_[y,given],target)).ravel()*weight
                    raw=evaluate(q)
                    error=q-np.clip(q-raw,low,high)
                    if np.linalg.norm(error)>1e-10:
                        solution=solve_nonlinear_mcp(runtime,n=len(q),lb=np.maximum(low,-1e20),ub=np.minimum(high,1e20),
                            x0=q,callback_f=evaluate,callback_jac=lambda y:(weight[:,None]*derivative(y))[ri,ci],
                            jacobian_structure=pattern,output=False)
                        trial=np.clip(np.asarray(solution.x),low,high)
                        residual_at_trial=evaluate(trial)
                        trial_error=trial-np.clip(trial-residual_at_trial,low,high)
                        if np.linalg.norm(trial_error)<np.linalg.norm(error):
                            q,raw,error=trial,residual_at_trial,trial_error
                    def natural(y):
                        return y - np.clip(y - evaluate(y), low, high)
                    def jacobian(y):
                        matrix = derivative(y) * weight[:, None]
                        forcing = y - evaluate(y)
                        active = np.flatnonzero((forcing <= low) | (forcing >= high))
                        matrix[active] = 0.
                        matrix[active,active] = 1.
                        return matrix
                    if abs(error).max() > 4e-9:
                        for _ in range(10):
                            jac_local = jacobian(q)[:,:len(q)]
                            scaling = 1. / np.maximum(np.linalg.norm(jac_local,axis=0),1e-10)
                            direction = lstsq(jac_local*scaling,-error,cond=1e-11,lapack_driver='gelsy')[0]*scaling
                            best = np.linalg.norm(error)
                            choice = None
                            for scale_step in (1.,.5,.25,.125,.03,.01,.001):
                                trial = np.clip(q+scale_step*direction,low,high)
                                trial_error = natural(trial)
                                score = np.linalg.norm(trial_error)
                                if score < best:
                                    best,choice = score,(trial,trial_error)
                            if choice is None or best >= np.linalg.norm(error)*(1.-1e-8):
                                break
                            q,error = choice
                    if abs(error).max() > 1e-6:
                        scaling = 1. / np.maximum(np.linalg.norm(jacobian(q)[:,:len(q)],axis=0),1e-9)
                        correction = least_squares(natural,q,jac=lambda v:jacobian(v)[:,:len(q)],method='dogbox',
                            bounds=(low,high),x_scale=scaling,ftol=1e-13,xtol=1e-13,gtol=1e-14,max_nfev=50)
                        if np.linalg.norm(correction.fun) < np.linalg.norm(error):
                            q,error = correction.x,correction.fun
                    z[ids]=q
                    if abs(error).max() > local_error:
                        local_error = float(abs(error).max())
                        worst_country = country
                    local_ordinary=max(local_ordinary,np.max(abs(error[~split_mask[ids]]),initial=0.))
                    matrix=jacobian(q)
                    size=len(q)
                    local_jac=matrix[:,:size]
                    scale=1./np.maximum(np.linalg.norm(local_jac,axis=0),1e-10)
                    response=lstsq(local_jac*scale,-np.column_stack([error,matrix[:,size:]]),
                                   cond=1e-10,lapack_driver='gelsy')[0]*scale[:,None]
                    directional.append((ids,linked,response))
                g=np.asarray(world_value(z,target)).ravel()
                G=world_jac(z,target).sparse().tocsr()
                S=G[:,world].toarray()
                rhs=-g.copy()
                for ids,linked,response in directional:
                    cols=[world_location[c] for c in linked]
                    S[:,cols]+=G[:,ids]@response[:,1:]
                    rhs-=G[:,ids]@response[:,0]
                step_world=lstsq(S,rhs,cond=1e-10,lapack_driver='gelsy')[0]
                direction=np.zeros(number)
                direction[world]=step_world
                for ids,linked,response in directional:
                    direction[ids]=response[:,0]+response[:,1:]@step_world[[world_location[c] for c in linked]]
                trace.append(dict(fraction=target,iteration=iteration,national_max=float(local_error),
                                  trade_max=float(abs(g).max()),ordinary_national=float(local_ordinary),worst_country=worst_country))
                current_raw=np.asarray(residual(z)).ravel() if target==1. else None
                if target==1. and np.max(abs(current_raw[ordinary]),initial=0.)<1e-10 and np.max(abs(current_raw),initial=0.)<2e-6:
                    break
                if target!=1. and max(local_ordinary,abs(g).max())<2e-9 and local_error<1e-6:
                    break
                def merit(trial):
                    if target==1.:
                        return np.linalg.norm(np.asarray(residual(trial)).ravel())
                    raw=merit_weights*np.asarray(system(trial,target)).ravel()
                    natural=trial-np.clip(trial-raw,lo,hi)
                    return np.hypot(np.linalg.norm(natural[~economic]), np.linalg.norm(np.asarray(trade_and_price(trial)).ravel()))
                # The world step may cross a national supply or land bound.
                before=merit(z)
                choice=z
                best=before
                for ratio in (1.,.5,.25,.125,.05,.01,.001):
                    trial=np.clip(z+ratio*direction,lo,hi)
                    score=merit(trial)
                    if score<best:
                        best,choice=score,trial
                z=choice
                if iteration>=4 and best>=before*(1-1e-9):
                    break
            last_step=trace[-1] if len(trace)>beginning else {}
            closed=(max(last_step.get('ordinary_national',1.),last_step.get('trade_max',1.))<2e-8
                    and last_step.get('national_max',1.)<1e-6)
            if target==1.:
                actual=np.asarray(residual(z)).ravel()
                if np.max(abs(actual[ordinary]),initial=0.)<3e-10 and np.max(abs(actual),initial=0.)<2e-6:
                    status='current_policy_candidate'
                    break
            if closed and target != 1.:
                last=z.copy()
                completed=target
                target = min(1.,target+step) if target < 1. else max(1.,target-step)
                step=min(1.,step*1.5)
            elif abs(target-completed)>0.002 and time.monotonic() < deadline:
                step=abs(target-completed)/2
                target=(target+completed)/2
                z=last.copy()
            elif retry_base:
                nearby_report['fallback_to_base'] = True
                retry_base = False
                deadline = start_time + seconds
                z = np.clip(start,lo,hi)
                last = z.copy()
                completed = target = 0.
                step = initial_step
            else:
                if time.monotonic() < deadline:
                    status='national_or_trade_residual'
                break
    report=dict(status=status,nations=len(blocks),trade_coordinates=len(world),seconds=time.monotonic()-start_time,
                completed_fraction=1. if status=='current_policy_candidate' else completed,iterations=len(trace))
    if nearby_report:
        report['nearby_start'] = nearby_report
    terminal=np.asarray(residual(z)).ravel()
    report['largest_original_equation']=labels[int(abs(terminal).argmax())]
    report['largest_original_residual']=float(abs(terminal).max())
    report['largest_original_non_split_residual']=float(abs(terminal[ordinary]).max())
    if output:
        import pandas as pd
        pd.DataFrame(trace).to_csv(Path(output)/'land_carbon_market_iterations.csv',index=False)
    return z,report
