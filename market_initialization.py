"""Construct a native-model starting point from this run's reference data.

Both response forms use the same sparse market root and physical feasibility
step. This is numerical initialization, never an optimization certificate.
A matching published numerical point can initialize the SCI reference case.
Every point is checked against the current original equations before native optimization.
"""
from __future__ import annotations

from collections import deque
from itertools import count
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import gurobipy as gp
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares, linprog
from scipy.optimize._numdiff import group_columns
from scipy.sparse.linalg import lsmr, spsolve
from config_paths import get_data_path
from run_settings import settings as get_setting


def _repair_nonfinite_colored_entries(data, rows, cols, forward, ca, x, y):
    """Retry only nonfinite colored entries with unmixed forward AD directions.

    At a valid zero-price face, reverse AD can multiply a zero adjoint by an
    infinite derivative of an unused CES auxiliary. The physical residual's
    forward derivative can still be finite. This is an exact AD retry, not a
    finite-difference approximation or a replacement of an original equation.
    Genuine nonfinite forward entries remain visible to the caller's checks.
    """
    bad = np.flatnonzero(~np.isfinite(data))
    if not len(bad):
        return
    columns = np.unique(cols[bad])
    width = forward.size2_in(2)
    for start in range(0, len(columns), width):
        chosen = columns[start:start + width]
        seed = sparse.csc_matrix((np.ones(len(chosen)),
            (chosen, np.arange(len(chosen)))), shape=(len(x), width))
        derivative = np.asarray(forward(x, y, ca.DM(seed)))
        for k, column in enumerate(chosen):
            entries = bad[cols[bad] == column]
            data[entries] = derivative[rows[entries], k]


class _ReferenceSparseJacobian:
    """Mixed forward/reverse coloring avoids a dense global CES derivative."""

    def __init__(self, function, ca, batch=16):
        self.function = function
        self.ca = ca
        self.shape = function.sparsity_jac(0, 0).shape
        rows, cols = function.sparsity_jac(0, 0).get_triplet()
        self.rows = np.asarray(rows, dtype=int)
        self.cols = np.asarray(cols, dtype=int)
        pattern = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=self.shape)
        dense = np.diff(pattern.indptr) > 96
        forward_groups = group_columns(pattern[~dense])
        reverse_groups = np.full(self.shape[0], -1, dtype=int)
        if dense.any():
            reverse_groups[dense] = group_columns(pattern[dense].T)
        self.forward_groups, self.reverse_groups = forward_groups, reverse_groups
        self.forward, self.reverse = function.forward(batch), function.reverse(1)
        self.blocks = []
        for kind, groups, size, width, entries in (
                ('forward', forward_groups, self.shape[1], batch, np.flatnonzero(~dense[self.rows])),
                ('reverse', reverse_groups, self.shape[0], 1, np.flatnonzero(dense[self.rows]))):
            indices = self.cols if kind == 'forward' else self.rows
            for start in range(0, int(groups.max(initial=-1)) + 1, width):
                ids = np.flatnonzero((groups >= start) & (groups < start + width))
                seed = sparse.csc_matrix((np.ones(len(ids)), (ids, groups[ids] - start)), shape=(size, width))
                selected = entries[(groups[indices[entries]] >= start) & (groups[indices[entries]] < start + width)]
                self.blocks.append((kind, start, ca.DM(seed), selected))

    def __call__(self, x, y):
        data = np.empty(len(self.rows))
        for kind, start, seed, entries in self.blocks:
            if kind == 'forward':
                derivative = np.asarray(self.forward(x, y, seed))
                data[entries] = derivative[self.rows[entries], self.forward_groups[self.cols[entries]] - start]
            else:
                derivative = np.asarray(self.reverse(x, y, seed))
                data[entries] = derivative[self.cols[entries], self.reverse_groups[self.rows[entries]] - start]
        _repair_nonfinite_colored_entries(data, self.rows, self.cols, self.forward, self.ca, x, y)
        return sparse.csc_matrix((data, (self.rows, self.cols)), shape=self.shape)


class _SparseJacobian:
    """Mixed forward/reverse coloring avoids a dense global CES derivative."""

    def __init__(self, function, ca, batch=16):
        preparing=time.monotonic()
        self.reference_probe=_ReferenceSparseJacobian(function,ca,batch)
        self.original_function,self.ca,self.reference_batch=function,ca,batch
        self.reference_rows=None
        self.reference_fallback=None
        function=function.expand()
        self.expanded_preparation_seconds=time.monotonic()-preparing
        self.function = function
        self.ca = ca
        self.shape = function.sparsity_jac(0, 0).shape
        rows, cols = function.sparsity_jac(0, 0).get_triplet()
        self.rows = np.asarray(rows, dtype=int)
        self.cols = np.asarray(cols, dtype=int)
        pattern = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=self.shape)
        dense = np.diff(pattern.indptr) > 96
        forward_groups = group_columns(pattern[~dense])
        reverse_groups = np.full(self.shape[0], -1, dtype=int)
        if dense.any():
            reverse_groups[dense] = group_columns(pattern[dense].T)
        self.forward_groups, self.reverse_groups = forward_groups, reverse_groups
        self.forward, self.reverse = function.forward(batch), function.reverse(1)
        self.blocks = []
        for kind, groups, size, width, entries in (
                ('forward', forward_groups, self.shape[1], batch, np.flatnonzero(~dense[self.rows])),
                ('reverse', reverse_groups, self.shape[0], 1, np.flatnonzero(dense[self.rows]))):
            indices = self.cols if kind == 'forward' else self.rows
            for start in range(0, int(groups.max(initial=-1)) + 1, width):
                ids = np.flatnonzero((groups >= start) & (groups < start + width))
                seed = sparse.csc_matrix((np.ones(len(ids)), (ids, groups[ids] - start)), shape=(size, width))
                selected = entries[(groups[indices[entries]] >= start) & (groups[indices[entries]] < start + width)]
                self.blocks.append((kind, start, ca.DM(seed), selected))

    def __call__(self, x, y):
        if self.reference_fallback is not None:
            result=self.reference_fallback(x,y)
            if not np.isfinite(result.data).all():
                raise ValueError('Original colored derivative is nonfinite: '+self.function.name())
            return result
        evaluating=time.monotonic()
        data = np.empty(len(self.rows))
        for kind, start, seed, entries in self.blocks:
            if kind == 'forward':
                derivative = np.asarray(self.forward(x, y, seed))
                data[entries] = derivative[self.rows[entries], self.forward_groups[self.cols[entries]] - start]
            else:
                derivative = np.asarray(self.reverse(x, y, seed))
                data[entries] = derivative[self.cols[entries], self.reverse_groups[self.rows[entries]] - start]
        _repair_nonfinite_colored_entries(data, self.rows, self.cols, self.forward, self.ca, x, y)
        result=sparse.csc_matrix((data,(self.rows,self.cols)),shape=self.shape)
        elapsed=time.monotonic()-evaluating
        if self.reference_rows is not None:
            ids,derivative,keep,place=self.reference_rows
            row_reference=derivative(x,np.asarray(y).ravel()[ids])
            if not np.isfinite(row_reference.data).all():
                raise ValueError('Original row derivative is nonfinite: '+self.function.name())
            result=(keep@result+place@row_reference).tocsc()
        if self.reference_probe is not None:
            evaluating=time.monotonic();reference=self.reference_probe(x,y);old_elapsed=time.monotonic()-evaluating
            delta=(result-reference).tocoo();reference_data=np.asarray(reference[delta.row,delta.col]).ravel()
            discrepancy=(float(np.max(abs(delta.data)/np.maximum(1.,abs(reference_data)))) if delta.nnz else 0.)
            diagnostic=dict(function=self.function.name(),shape=self.shape,nonzeros=result.nnz,build_seconds=self.expanded_preparation_seconds,
                expanded_seconds=elapsed,original_seconds=old_elapsed,maximum_relative_difference=discrepancy)
            if not np.isfinite(reference.data).all():
                raise ValueError('Original colored derivative is nonfinite: '+str(diagnostic))
            finite_expanded=np.isfinite(result.data).all()
            zero_complementarity_direction=False
            if finite_expanded and discrepancy>1e-10 and hasattr(self,'semismooth_complementarity_rows'):
                # At a zero complementarity corner, minimum/FB expressions can
                # select different limiting derivatives after roundoff. A different search
                # direction is allowed ONLY in known zero complementarity rows.
                # Every line-search merit still uses the original function, and
                # all native expressions, physical rows and bounds are replayed.
                bad=abs(delta.data)>1e-10*np.maximum(1.,abs(reference_data))
                differing=np.unique(delta.row[bad]);original_y=np.asarray(y).ravel()
                expanded_y=np.asarray(self.function(x)).ravel()
                zero_complementarity_direction=bool(len(differing) and all(
                    int(r) in self.semismooth_complementarity_rows
                    and abs(original_y[r])<=1e-12 and abs(expanded_y[r])<=1e-12
                    for r in differing))
                if zero_complementarity_direction:
                    diagnostic['zero_complementarity_direction_rows']=len(differing)
                    diagnostic['zero_complementarity_direction_sample']=[self.semismooth_complementarity_rows[int(r)] for r in differing[:5]]
            if not finite_expanded or (discrepancy>1e-10 and not zero_complementarity_direction):
                diagnostic['action']='expanded_rejected_use_original_colored_AD'
                self.reference_fallback=self.reference_probe
                if finite_expanded:
                    differing=np.unique(delta.row[abs(delta.data)>1e-10*np.maximum(1.,abs(reference_data))])
                    if 0<len(differing)<self.shape[0]:
                        # Preserve the original derivative on every differing row.
                        # One rounding-sensitive row must not make all verified
                        # rows repeat the much slower original graph on every step.
                        z=self.ca.MX.sym('reference_row_coordinates',self.shape[1])
                        original_rows=self.ca.Function('original_rows_'+self.function.name(),
                            [z],[self.original_function(z)[differing]])
                        row_derivative=_ReferenceSparseJacobian(original_rows,self.ca,self.reference_batch)
                        row_started=time.monotonic()
                        checked=row_derivative(x,np.asarray(y).ravel()[differing])
                        target=reference[differing,:]
                        change=(checked-target).tocoo()
                        target_data=np.asarray(target[change.row,change.col]).ravel()
                        row_difference=(float(np.max(abs(change.data)/np.maximum(1.,abs(target_data)))) if change.nnz else 0.)
                        diagnostic['row_reference_seconds']=time.monotonic()-row_started
                        diagnostic['row_reference_maximum_difference']=row_difference
                        if np.isfinite(checked.data).all() and row_difference<=1e-10:
                            mask=np.ones(self.shape[0]);mask[differing]=0.
                            keep=sparse.diags(mask,format='csr')
                            place=sparse.csr_matrix((np.ones(len(differing)),(differing,np.arange(len(differing)))),shape=(self.shape[0],len(differing)))
                            self.reference_rows=(differing,row_derivative,keep,place)
                            self.reference_fallback=None
                            diagnostic['action']='original_derivative_on_differing_rows'
                            diagnostic['original_derivative_rows']=len(differing)
                            result=(keep@result+place@checked).tocsc()
                if self.reference_fallback is not None:result=reference
            else:
                diagnostic['action']=('expanded_zero_complementarity_search_direction'
                    if zero_complementarity_direction else 'expanded_verified')
            print('[EXPANDED-COLORED-JACOBIAN] '+json.dumps(diagnostic),flush=True)
            self.reference_probe=None
        return result


def _native_expression(ops, data, children, values, math_api):
    """Evaluate an actual Gurobi tree, symbolically or independently numerically."""
    node = [None] * len(ops)
    for k in range(len(ops) - 1, -1, -1):
        op, ch = ops[k], children[k]
        if op == gp.GRB.OPCODE_CONSTANT:
            node[k] = float(data[k])
        elif op == gp.GRB.OPCODE_VARIABLE:
            node[k] = values[data[k].index]
        elif op == gp.GRB.OPCODE_PLUS:
            node[k] = sum(node[i] for i in ch)
        elif op == gp.GRB.OPCODE_MULTIPLY:
            node[k] = math.prod(node[i] for i in ch)
        elif op == gp.GRB.OPCODE_DIVIDE:
            node[k] = node[ch[0]] / node[ch[1]]
        elif op == gp.GRB.OPCODE_EXP:
            node[k] = math_api.exp(node[ch[0]])
        elif op == gp.GRB.OPCODE_LOG:
            node[k] = math_api.log(node[ch[0]])
        elif op == gp.GRB.OPCODE_SQUARE:
            node[k] = node[ch[0]] ** 2
        elif op == gp.GRB.OPCODE_POW:
            node[k] = node[ch[0]] ** node[ch[1]]
        elif op == gp.GRB.OPCODE_SQRT:
            node[k] = math_api.sqrt(node[ch[0]])
        elif op == gp.GRB.OPCODE_MINUS:
            node[k] = node[ch[0]] - node[ch[1]]
        elif op == gp.GRB.OPCODE_UMINUS:
            node[k] = -node[ch[0]]
        else:
            raise ValueError(f'Unsupported native initialization operator: {op}')
    return node[0]


def _sos_failures(model, point) -> int:
    """Count unsupported groups and SOS1 violations, including non-land market choices."""
    failures = 0
    for group in model.getSOSs():
        kind, members, _ = model.getSOS(group)
        if kind != gp.GRB.SOS_TYPE1 or sum(1 for v in members if abs(point[v.index]) > 1e-9) > 1:
            failures += 1
    return failures


def _balance_rounded_bound_rents(point, matrix, rhs, rows, network, lower, upper, feasibility_tol):
    """Restore zero rent at clearly slack allocation bounds while preserving marginal production costs."""
    bound_rents = {v.index for v in (*network.lower_rents.values(), *network.upper_rents.values())}
    free = {v.index for v in network.row_rents.values()}
    zero = []
    for _, rent, slack in network.complementarity_pairs:
        price, available = point[rent.index], point[slack.index]
        if available != 0.:
            free.discard(rent.index)
        if (rent.index in bound_rents and 0. < abs(price) <= feasibility_tol
                and available > feasibility_tol and abs(price * available) > 1e-9):
            zero.append(rent.index)
    if not zero:
        return point, []
    trial = point.copy()
    trial[zero] = 0.
    columns = sorted(free)
    if columns:
        equations = [i for i, name in enumerate(rows)
                     if name.startswith(('PhysicalResourceAllocationStationarity[', 'resource_marginal_cost('))]
        system = matrix[equations][:, columns].tocsr()
        active = system.getnnz(axis=1) > 0
        system = system[active]
        if system.nnz:
            original = matrix[np.asarray(equations)[active]]
            error = rhs[np.asarray(equations)[active]] - original @ trial
            scale = 1. / np.maximum(np.sqrt(np.asarray(system.power(2).sum(axis=0)).ravel()), 1e-14)
            correction = lsmr(system.multiply(scale), error, atol=1e-15, btol=1e-15, maxiter=1400)[0] * scale
            trial[columns] = np.clip(trial[columns] + correction, lower[columns], upper[columns])
    return trial, zero


def _priced_reference_supply_rebuild(changed, seed, reconstructed, names, reference_log, current_log, *, quantity_scale=1.):
    """Certify supply changes at fixed quotes against the two actual priced-market supply equations."""
    import pandas as pd

    variables = [names[i] for i in changed]
    if not all(name.startswith('Qs[') for name in variables):
        raise ValueError('Market reference changes a non-supply coordinate during reconstruction')
    fields = ['country', 'commodity', 'year', 'response_kind', 'response_form', 'price_basis',
              'reference_quantity', 'nonprice_shift']
    pair = []
    account_sets = []
    for folder in (reference_log, current_log):
        ledger = pd.read_csv(Path(folder)/'response_input_accounts.csv.gz', usecols=lambda name: name in fields or name=='fixed_supply_t')
        if 'fixed_supply_t' not in ledger:  # Historical releases used entirely price-responsive supply.
            ledger['fixed_supply_t'] = 0.
        ledger = ledger.loc[ledger.response_kind.eq('supply')].copy()
        ledger.index = 'Qs[' + ledger.country + ',' + ledger.commodity + ',' + ledger.year.astype(str) + ']'
        if not ledger.index.is_unique or not pd.Index(variables).isin(ledger.index).all():
            raise ValueError('Market reference lacks uniquely matched supply accounts')
        account_sets.append(ledger.index)
        pair.append(ledger.loc[variables])
    if not account_sets[0].symmetric_difference(account_sets[1]).empty:
        raise ValueError('Market reference and current supply account identities differ')
    previous, current = pair
    jointly_priced = previous.reference_quantity.gt(0.) & current.reference_quantity.gt(0.)
    if not (previous.response_form.eq('constant_elasticity').all() and current.response_form.eq('constant_elasticity').all()
            and previous.loc[jointly_priced,'price_basis'].equals(current.loc[jointly_priced,'price_basis'])
            and current.loc[jointly_priced,'price_basis'].notna().all()):
        raise ValueError('Market reference supply functions or price identities differ')
    coef = [frame[['reference_quantity','nonprice_shift','fixed_supply_t']].to_numpy(dtype=float) for frame in pair]
    if any(not np.isfinite(value).all() or np.any(value[:,[0,2]] < 0.) or np.any(value[:,1]<=0.) for value in coef):
        raise ValueError('Missing or invalid factor in market reference supply equations')
    source = np.asarray([seed[name] for name in variables])
    old_reference, old_shift, old_fixed = coef[0].T
    new_reference, new_shift, new_fixed = coef[1].T
    responsive = old_reference>0.
    old_residual = source-old_fixed/quantity_scale
    if np.any((~responsive)&(new_reference>0.)) or np.any(abs(old_residual[~responsive])>1e-9*np.maximum(1.,abs(source[~responsive]))):
        raise ValueError('Market reference has no priced residual supply to explain the current account')
    expected = new_fixed/quantity_scale
    expected[responsive] += old_residual[responsive]*(new_reference[responsive]/old_reference[responsive])*(new_shift[responsive]/old_shift[responsive])
    error = abs(reconstructed[changed] - expected) / np.maximum(1.,abs(source))
    if np.any(expected == source) or not np.isfinite(error).all() or np.any(error > 1e-9):
        raise ValueError('Market reference drift is not explained by the current exogenous supply factors')
    return {'accounts':len(variables), 'maximum_scaled_equation_error':float(error.max())}


def initialize_native_market(model, logger):
    """Set Start only after exact equations, physical rows and bounds replay.

auto applies to the static-feed, source-CES model with no feedback or with
crop-residue/all-feed feedback. Other formulations retain their native solver. A supported but
unsuccessful root/land search records its diagnostics and continues with that
same native solver; it never certifies infeasibility or relaxes a constraint.
"""
    cache = model._nzf_cache
    if 'market_initialization' in cache:
        return cache['market_initialization']
    options = cache['response_options']
    state = cache.get('armington_ces', {})
    feedback = cache.get('price_feedback', {})
    full_resources = (feedback.get('mode') == 'resource_trade_network'
        and not feedback['quota_network'].row_rents
        and options.market_feed_price_feedback == 'none')
    residue_feedback = feedback.get('mode') in {'crop_residue', 'feed_resources'} or full_resources
    report = dict(status='not_applicable', response_form=options.main_model_response_form,
                  starting_point_source='current_model_reference', formal_acceptance=False,
                  model_constraints_changed=False, history=[])
    cache['market_initialization'] = report
    output = Path(cache['output_dir']) if cache.get('output_dir') else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    if options.native_market_initialization == 'off':
        report['reason'] = 'disabled_in_cfg'
    elif not state.get('native_nonlinear') or not state.get('source_pools'):
        report['reason'] = 'requires_native_source_ces'
    elif (feedback and not residue_feedback) or cache.get('processing_feed_state'):
        report['reason'] = 'endogenous_resource_or_processing_decisions_use_native_solver'
    else:
        report['status'] = 'constructing'
    if output:
        (output / 'market_initialization.json').write_text(json.dumps(report, indent=2))
    if report['status'] != 'constructing':
        logger.info('[MARKET-INIT] %s', report)
        return report
    if importlib.util.find_spec('casadi') is None:
        raise ImportError('Native market initialization requires CasADi. Install requirements_native.txt '
                          'in this Python environment, or explicitly set native_market_initialization=off.')
    from land_market_start import land_market_starts

    started = time.monotonic()
    model.update()
    variables = model.getVars()
    names = [v.VarName for v in variables]
    land_options = cache.get('land_accounting_options', {})
    land_market = (full_resources and not cache.get('joint_residue_state')
                   and (land_options.get('carbon_spec') or {}).get('metric') == 'discounted_annual')
    prices = cache.get('land_carbon_price_knots', {})
    priced_land = (land_market and any(prices.values())
                   and not any(item[0] is not None for item in cache.get('forest_target_sources', {}).values()))
    starts = (None,)
    if (land_market and options.nonlinear and getattr(model, '_diagnostic_initialization_seed', None) is None
            and getattr(model, '_land_market_candidate', None) is None
            and (not any(prices.values()) or (priced_land and get_setting('initialization', 'priced_starts')))):
        starts = land_market_starts(
            Path(get_data_path('land_starts')), f'{model.Fingerprint & 0xffffffff:08x}', names,
            model, report, prices=prices if priced_land else None,
            allow_nearby=not priced_land or get_setting('initialization', 'nearby_prices'))

    attempts = []
    for start in starts:
        current = dict(report, history=[])
        if start is not None:
            receipt = start.receipt()
            current.update(start_selection=receipt, start_attempts=attempts)
            logger.info('[MARKET-INIT] level=%s method=%s source=%s current=%s', start.level,
                        receipt['method'], start.fingerprint, report['initial_model_fingerprint'])
            if output:
                (output / 'market_initialization.json').write_text(json.dumps(current, indent=2))
        _initialize_attempt(model, logger, variables, names, current, start, started, output,
                            full_resources, residue_feedback, priced_land)
        verified = current['starting_point_verified']
        if start is not None:
            attempts.append(dict(receipt, status=current['status'], verified=verified,
                                 elapsed_seconds=time.monotonic() - started))
        if output:
            (output / 'market_initialization.json').write_text(json.dumps(current, indent=2))
        if verified or start is None or start.level == 4:
            cache['market_initialization'] = current
            if not verified:
                logger.warning('[MARKET-INIT] no verified starting point (%s); retaining original native solver and diagnostics', current['status'])
            return current
        logger.warning('[MARKET-INIT] rejected level=%s source=%s status=%s; trying next start',
                       start.level, start.fingerprint, current['status'])


def _initialize_attempt(model, logger, variables, names, report, start, started, output,
                        full_resources, residue_feedback, priced_land):
    """Build fresh numerical coordinates per attempt. Only verified values reach the solver."""
    import casadi as ca

    cache = model._nzf_cache
    options = cache['response_options']
    state = cache['armington_ces']
    feedback = cache.get('price_feedback', {})
    land_options = cache.get('land_accounting_options', {})
    reduced_resource_search = full_resources and bool(cache.get('joint_residue_state'))
    resource_minimum = full_resources and getattr(model, '_diagnostic_resource_ncp_minimum', reduced_resource_search)
    seed = getattr(model, '_diagnostic_initialization_seed', None)
    resume_stage = getattr(model, '_diagnostic_initialization_resume_stage', None)
    land_candidate = getattr(model, '_land_market_candidate', None)
    continuation = start is not None and start.level == 3
    if start is not None and start.level in (1, 2):
        land_candidate = seed = dict(zip(names, start.values, strict=True))
        resume_stage = feedback['mode']
        if not priced_land:
            report['calibrated_land_base_start'] = dict(file=start.fingerprint + '.npz',
                                                        fingerprint=int(start.fingerprint, 16))
    published_sci = reduced_resource_search and bool(options.bioenergy_sci_package_sha256)
    if seed is None and published_sci:
        fingerprint = model.Fingerprint
        start_directory = Path(get_data_path('bioenergy_starts'))
        start_file = start_directory / f'{fingerprint & 0xffffffff:08x}.npz'
        report['initial_model_fingerprint'] = f'{fingerprint & 0xffffffff:08x}'
        if not start_file.is_file():
            start_file = start_directory / 'medium_2d_2080.npz'
        if start_file.is_file():
            with np.load(start_file, allow_pickle=False) as saved:
                if (int(saved['fingerprint']) & 0xffffffff) == (fingerprint & 0xffffffff):
                    name_hash = hashlib.sha256('\n'.join(names).encode()).hexdigest()
                    values_in_order = saved['value']
                    if (name_hash != str(saved['name_sha256']) or values_in_order.shape != (len(names),)
                            or not np.isfinite(values_in_order).all()):
                        raise ValueError(f'Invalid numerical starting point in {start_file}')
                    seed = dict(zip(names, values_in_order, strict=True))
                    resume_stage = feedback['mode']
                    resource_minimum = False
                    report['published_sci_start'] = dict(file=start_file.name, fingerprint=fingerprint)
                    if 'original_equations_verified' in saved and bool(saved['original_equations_verified'].item()):
                        land_candidate = seed
    nearby_seed = None
    land_runtime=None
    if priced_land and land_candidate is None:
        from land_market_equilibrium import land_path_runtime
        land_runtime=land_path_runtime()
        if land_runtime is None:
            report['land_country_initializer']='PATH runtime unavailable; using native initialization'
    if continuation:
        nearby_seed = dict(zip(names, start.values, strict=True))
        if land_runtime is None:
            seed = nearby_seed
            resume_stage = feedback['mode']
    if (land_runtime is not None and seed is None and (start is None or continuation)
            and land_options.get('market_reference_log')):
        import pandas as pd
        folder=Path(land_options['market_reference_log'])
        saved=folder/'primary_market_solution.csv'
        if saved.is_file():
            saved_values=pd.read_csv(saved,float_precision='round_trip').set_index('variable').value
            previous=pd.read_csv(folder/'Diagnostics/physical_resource_price_units.csv').set_index('row')
            seed={v.VarName:saved_values.get(v.VarName,v.Start if v.Start<1e100 else min(max(0.,v.LB),v.UB)) for v in variables}
            for row in feedback['resource_network'].audit:
                label=row['row']
                if label in previous.index and previous.at[label,'sense']==row['sense']:
                    seed[row['rent_name']]=saved_values[previous.at[label,'rent_name']]*previous.at[label,'rent_currency_per_original_unit']/row['rent_currency_per_original_unit']
            resume_stage=feedback['mode']
            report['land_reference_start']=str(folder)
    if (not continuation and full_resources and seed and land_candidate is None and land_runtime is None and feedback.get('allocation_operating_costs')
            and (cache.get('land_accounting_options', {}).get('carbon_spec') or {}).get('metric') == 'discounted_annual'):
        from land_market_start import conditional_land_start
        seed, report['conditional_land_start'] = conditional_land_start(model, feedback, seed)
        logger.info('[MARKET-INIT] conditional land allocation: %s', report['conditional_land_start'])
    index = {name: i for i, name in enumerate(names)}
    rows = model.getAttr('ConstrName')
    row_index = {name: i for i, name in enumerate(rows)}
    matrix = model.getA().tocsr()
    rhs, senses = np.asarray(model.RHS), np.asarray(model.Sense)
    lower, upper = np.asarray(model.LB), np.asarray(model.UB)
    quantity_scale = float(cache['qty_scale'])
    builder = cache['response_equations']
    records = state['records']
    anchors = state.get('import_only_supply_prices', {})
    if residue_feedback:
        anchors = dict(anchors)
        anchors.update({key:dict(price=feedback['domestic'][key], imported=imported, mass=mass)
                        for key,(_,imported,mass) in feedback['import_only_prices'].items()})
    anchor_ids = {r['price'].index for r in anchors.values()}
    price_ids = sorted({v.index for v in cache['Pc'].values() if v.LB < v.UB and v.index not in anchor_ids})
    if residue_feedback:
        price_ids = sorted(set(price_ids) | {v.index for v in feedback['producer'].values()
            if isinstance(v, gp.Var) and v.VarName.startswith('Ps[') and v.LB < v.UB})
    surplus_items = cache.get('primary_product_surplus', {}).get('items', {})
    zero_price_ids = {item['price'].index for item in surplus_items.values()}
    # Use p**a as the coordinate at positive cross-power boundaries; direct
    # differentiation of p**a is singular at p=0 for 0<a<1. This is a monotone
    # reparameterization of the same price interval, not a changed elasticity.
    zero_price_powers={i:1. for i in zero_price_ids}
    zero_consumer_to_domestic={item['price'].index:item['price'].index for item in surplus_items.values()}
    for key,item in surplus_items.items():
        zero_consumer_to_domestic[records[key]['price'].index]=item['price'].index
    for rec in builder.records:
        for other,term in rec['cross_terms'].items():
            if term.get('zero_positive_cross') and term['variable'].index in zero_consumer_to_domestic:
                i=zero_consumer_to_domestic[term['variable'].index]
                zero_price_powers[i]=min(zero_price_powers[i],float(rec['cross'][other]))
    bounded_names = {f"Qs[{r['country']},{r['commodity']},{r['year']}]"
                     for r in builder.reference_accounts.values()
                     if r.get('response_kind') == 'supply' and
                     (r.get('bounded_processing_throughput') or r.get('processing_activity_bounded'))}
    free_supply = [i for i, name in enumerate(names) if name in bounded_names and lower[i] < upper[i]]
    pools = sorted(state['source_pools'].items())
    rents = list(feedback['resource_network'].row_rents.values()) if residue_feedback else []
    if full_resources:
        network=feedback['resource_network']
        rents += list(network.lower_rents.values())+list(network.upper_rents.values())
    all_resource_rents=list(rents)
    exclusive = network.exclusive_upper_rents if full_resources else {}
    eliminate_bound_rents=full_resources and (bool(exclusive) or getattr(model,'_diagnostic_eliminate_bound_rents',reduced_resource_search or land_runtime is not None or land_candidate is not None))
    report['automatic_resource_initialization']=('reduced_semismooth' if reduced_resource_search else 'existing_market_route')
    if eliminate_bound_rents:rents=list(network.row_rents.values())
    paired_bound_rents={}
    if full_resources and not eliminate_bound_rents and not getattr(model,'_diagnostic_separate_bound_rents',False):
        for name,lower_rent in network.lower_rents.items():
            if name in network.upper_rents:
                paired_bound_rents[network.upper_rents[name].index]=lower_rent
        lower_ids={v.index for v in paired_bound_rents.values()}
        rents=[v for v in rents if v.index not in lower_ids]
    report['coupled_lower_upper_rent_coordinates']=len(paired_bound_rents)
    # A variable with distinct finite lower/upper bounds cannot have both
    # bound rents positive at a KKT point. One signed coordinate selects the
    # same exact branches, avoiding a false least-squares stationary point
    # with both rents positive. All original SOS1 pairs are replayed later.
    # Proportional resource rows identify a combined scarcity return, not
    # separate multipliers. Choose one representation for initialization;
    # retain every original physical row/SOS and audit all of them below.
    redundant_rents = set()
    directions = {}
    if residue_feedback:
        for label, rent in feedback['resource_network'].row_rents.items():
            j = row_index[label]
            row = matrix.getrow(j)
            magnitude = max(abs(rhs[j]), float(abs(row.data).max(initial=0.)), 1e-300)
            signature = (tuple(row.indices), tuple(np.round(row.data/magnitude, 12)),
                         round(float(rhs[j]/magnitude), 12), senses[j])
            if (signature in directions and senses[j]!='=' and
                    (not full_resources or getattr(model,'_diagnostic_merge_proportional_resource_rents',False))):
                # A positive proportional duplicate admits the same combined
                # marginal cost with one multiplier zero. Retain the original
                # physical row/SOS and verify them independently after solving.
                redundant_rents.add(rent.index)
            else:
                directions[signature] = rent.index
        report['redundant_resource_rent_coordinates'] = [v.VarName for v in rents if v.index in redundant_rents]
    rent_offset = len(price_ids) + 3 * len(pools) + len(free_supply)
    z = ca.MX.sym('market_coordinates', rent_offset + len(rents))
    values = {i: float(lower[i]) for i in range(len(names)) if lower[i] == upper[i]}
    processing = cache.get('bioenergy_first_processing', {})
    crop_references = {var.index:processing['reference'][key] for key,var in processing.get('activities',{}).items()}
    dedicated = cache.get('energy_crop_land_trade_state') or {}
    crop_references.update({var.index:dedicated['contract']['demand'][key]/quantity_scale
                            for key,var in dedicated.get('processing',{}).items()})
    process_ids = [i for i in crop_references if i not in values]
    process_coordinates = ca.MX.sym('national_energy_crop_processing', len(process_ids))
    for k,i in enumerate(process_ids):
        values[i] = process_coordinates[k]
    # The SCI reference is an initial area, in the land variable's own units.
    # Origin allocation remains free in both Newton and the native market.
    initial_physical = dict(crop_references)
    area_contract = dedicated.get('contract', {})
    initial_physical.update({dedicated['area'][key].index: area / dedicated['land_scale']
                             for key, area in area_contract.get('starting_area_ha',area_contract.get('reference_area_ha',{})).items()})
    reference_prices = {r['pd'].index: r['account'].domestic_price for r in records.values()}
    if residue_feedback:
        reference_prices.update({v.index:reference_prices.get(feedback['domestic'][key].index, 1.)
            for key,v in feedback['producer'].items() if isinstance(v, gp.Var)})
    z0 = [(float(np.clip(reference_prices[i], lower[i], upper[i]))/reference_prices[i])**zero_price_powers[i] if i in zero_price_ids
          else math.log(np.clip(reference_prices.get(i, 1.), lower[i], upper[i])) for i in price_ids]
    zl = [0. if i in zero_price_ids else math.log(lower[i]) for i in price_ids]
    zu = [(upper[i]/reference_prices[i])**zero_price_powers[i] if i in zero_price_ids else math.log(upper[i]) for i in price_ids]
    coordinates = {i: k for k, i in enumerate(price_ids)}
    for i, k in coordinates.items():
        values[i] = reference_prices[i]*z[k]**(1./zero_price_powers[i]) if i in zero_price_ids else ca.exp(z[k])
    if full_resources:
        # With trade quotas disabled, the existing full network has Pe=Pc and
        # Pm=Pw exactly. Substitute those identities before evaluating CES;
        # retain their original rows for the independent native replay.
        for key,exported in feedback['export'].items():
            domestic=feedback['domestic'][key]
            values[exported.index]=values[domestic.index]
            if domestic.index in coordinates:coordinates[exported.index]=coordinates[domestic.index]
    pool_values, projection_info = {}, []
    for number, (key, pool) in enumerate(pools):
        a = pool['account']
        k = len(price_ids) + 3 * number
        source_ids = [v.index for v in pool['prices']]
        logs = ca.vertcat(*[ca.log(values[i]) for i in source_ids])
        world, mass = ca.exp(z[k + 1]), ca.exp(z[k + 2])
        q0 = max(float(pool['iterate']['quantity']), 1. / quantity_scale)
        quantity = q0 * z[k]
        hicks = ca.DM(a.shares) * ca.exp(a.sigma * (z[k + 1] - logs))
        for field, expression in [('world', world), ('mass', mass), ('quantity', quantity)]:
            values[pool[field].index] = expression
        pool_values[key] = dict(world=world, mass=mass, quantity=quantity,
                               shares=dict(zip(a.regions, ca.vertsplit(hicks))))
        zl.extend([pool['quantity'].LB/q0, math.log(pool['world'].LB), math.log(pool['mass'].LB)])
        zu.extend([pool['quantity'].UB/q0, math.log(pool['world'].UB), math.log(pool['mass'].UB)])
        z0.extend([1., math.log(a.reference_price), 0.])
        projection_info.append((source_ids, k + 1, k + 2, np.asarray(a.shares), a.sigma))
    for number, i in enumerate(free_supply):
        unit = max(upper[i], 1e-9)
        values[i] = unit * z[len(price_ids) + 3 * len(pools) + number]
        zl.append(lower[i] / unit)
        zu.append(upper[i] / unit)
        z0.append((lower[i] + upper[i]) / (2. * unit))
    if full_resources:
        for key,imported in feedback['imported'].items():
            values[imported.index]=values[feedback['world'][key[1:]].index]
    for rec in anchors.values():
        values[rec['price'].index] = values[rec['imported'].index] / values[rec['mass'].index]
    for number, rent in enumerate(rents):
        coordinate=z[rent_offset+number]
        if rent.index in paired_bound_rents:
            values[rent.index]=ca.fmax(coordinate,0.)
            values[paired_bound_rents[rent.index].index]=ca.fmax(-coordinate,0.)
        else:values[rent.index]=coordinate
        # Trial multipliers may cross zero while finding the NCP root. The
        # cancellation-safe Fischer-Burmeister equations impose nonnegativity
        # at their root; the original native bounds are independently checked
        # before any starting point is accepted. Constraining trial multipliers
        # here can trap the Newton search on a wrong active resource face.
        z0.append(0.)
        zl.append(-np.inf)
        zu.append(np.inf)
    eliminated_stationarity_rows=set()
    retirement_ids = [index[name] for pair in exclusive for name in pair]
    retirement_flow = ca.MX.sym('retirement_flow', len(retirement_ids))
    values.update({i:retirement_flow[k] for k,i in enumerate(retirement_ids)})
    if eliminate_bound_rents:
        # At fixed row rents, bound multipliers follow directly from the
        # ORIGINAL linear allocation stationarity row. For a finite box,
        # positive gradient is the lower rent and negative gradient the upper
        # rent; its two original complementarity conditions enforce the box VI.
        # One-sided multipliers remain signed during the search. Their original
        # nonnegativity and SOS conditions are never removed from acceptance.
        for pair, closed_rents in exclusive.items():
            gradients = []
            for name, closed in zip(pair,closed_rents):
                low, high = network.lower_rents[name], network.upper_rents[name]
                j = row_index[low.VarName.replace('LowerRent[','AllocationStationarity[')]
                row = matrix.getrow(j)
                excluded = {low.index,high.index,closed.index}
                gradients.append((rhs[j]-sum(float(c)*values[i] for i,c in zip(row.indices,row.data)
                                              if i not in excluded))/float(matrix[j,low.index]))
            first, second = (values[index[name]] for name in pair)
            first_closed = ca.logic_or(first < second, ca.logic_and(first == second, gradients[0] < gradients[1]))
            values[closed_rents[0].index] = ca.if_else(first_closed,ca.fmax(-gradients[0],0.),0.)
            values[closed_rents[1].index] = ca.if_else(first_closed,0.,ca.fmax(-gradients[1],0.))
        for name in sorted(set(network.lower_rents)|set(network.upper_rents)):
            low=network.lower_rents.get(name);high=network.upper_rents.get(name)
            target=low if low is not None else high
            stationarity=target.VarName.replace('LowerRent[','AllocationStationarity[').replace('UpperRent[','AllocationStationarity[')
            j=row_index[stationarity];row=matrix.getrow(j)
            bound_ids={v.index for v in (low,high) if v is not None}
            rhs_without_bounds=rhs[j]-sum(float(c)*values[i] for i,c in zip(row.indices,row.data) if i not in bound_ids)
            if low is not None and high is not None:
                gradient=rhs_without_bounds/float(matrix[j,low.index])
                values[low.index]=ca.fmax(gradient,0.)
                values[high.index]=ca.fmax(-gradient,0.)
            else:values[target.index]=rhs_without_bounds/float(matrix[j,target.index])
            eliminated_stationarity_rows.add(j)
        report['eliminated_resource_bound_rents']=len(all_resource_rents)-len(rents)
        report['eliminated_allocation_stationarity_rows']=len(eliminated_stationarity_rows)
    if residue_feedback:
        for key, producer in feedback['producer'].items():
            if not isinstance(producer, gp.Var):
                continue
            cost = 0.
            if key in feedback['resource_costs']:
                charge, expression = feedback['resource_costs'][key]
                cost = expression.getConstant() + sum(expression.getCoeff(k)*values[expression.getVar(k).index]
                                                     for k in range(expression.size()))
                values[charge.index] = cost
            if key in feedback.get('joint_return_bounds', {}):
                premium, shortfall = feedback['joint_return_bounds'][key]
                # This reduced solver is entered only when trade-quota and
                # endogenous purchased-feed price adjustments are absent.
                marginal = values[feedback['domestic'][key].index] - cost
                values[shortfall.index] = ca.fmax(0., producer.LB - marginal)
                values[premium.index] = values[producer.index] - producer.LB
            if producer.index not in values:
                values[producer.index] = values[feedback['domestic'][key].index] - cost

    used_rows = set(eliminated_stationarity_rows)

    def affine(target, row):
        coefficients = matrix.getrow(row)
        missing = [names[i] for i in coefficients.indices if i != target and i not in values]
        if missing:
            raise ValueError(f'Unresolved market inputs for {rows[row]}: {missing[:10]}')
        used_rows.add(row)
        return (rhs[row] - sum(float(c) * values[i] for i, c in zip(coefficients.indices, coefficients.data)
                               if i != target)) / float(matrix[row, target])

    # First-order supply comes directly from the constructed affine equations.
    if not options.nonlinear:
        for key in records:
            label = ','.join(map(str, key))
            target = cache['Qs'][key].index
            if target not in values:
                row = row_index.get(f'supply[{label}]', row_index.get(f'supply_structural_zero[{label}]'))
                if row is None:
                    raise ValueError(f'Missing first-order supply equation: {key}')
                extension = builder.first_order_supply.get(key)
                if extension is not None:
                    raw = extension['constant'] + sum(co*values[var.index]
                        for var,co in extension['terms'])
                    p = extension['ratio_factor']*values[extension['price'].index] + extension['ratio_offset']
                    b = raw/extension['reference_scaled'] - extension['own_elasticity']*p
                    values[extension['intercept'].index] = b
                    values[extension['distance'].index] = 1.-p
                    values[extension['adjustment'].index] = ca.fmax(b,0.)*ca.fmax(1.-p,0.)**2
                values[target] = affine(target, row)

    # Calibrated national prices in the same units as the actual model.
    national = {}
    zero_consumer_cost_factors = {i:1. for i in zero_consumer_to_domestic}
    for key, rec in records.items():
        a, pool = rec['account'], pool_values[key[1:]]
        pd, pm = values[rec['pd'].index], pool['world']
        if a.domestic == 0.:
            cost, hd, hm = pm, 0., 1.
        elif a.imports == 0.:
            cost, hd, hm = pd, 1., 0.
        elif rec.get('zero_domestic_boundary'):
            volume_share = a.domestic/a.quantity
            share = volume_share*a.domestic_price/a.price
            p, q = pd/a.domestic_price, pm/a.import_price
            part = p/(p+q)
            power_part=part**(a.sigma-1.)
            price_id=rec['pd'].index
            if price_id in zero_price_powers and zero_price_powers[price_id]<1.:
                # Cancel the price-power composition before differentiating
                # the mixed CES zero boundary, just as for physical shares.
                power_part=(reference_prices[price_id]/a.domestic_price/(p+q))**(a.sigma-1.)*z[coordinates[price_id]]**((a.sigma-1.)/zero_price_powers[price_id])
            weight = share*(1.-part)**(a.sigma-1.)+(1.-share)*power_part
            if price_id in zero_price_ids:
                zero_consumer_cost_factors[rec['price'].index]=a.price/a.domestic_price*(1.-part)*weight**(-1./(a.sigma-1.))
            factor = weight**(-a.sigma/(a.sigma-1.))
            cost = a.price*p*(1.-part)*weight**(-1./(a.sigma-1.))
            hd, hm = volume_share*(1.-part)**a.sigma*factor, (1.-volume_share)*part**a.sigma*factor
        else:
            volume_share = a.domestic / a.quantity
            share = volume_share * a.domestic_price / a.price
            ld, lm = ca.log(pd / a.domestic_price), ca.log(pm / a.import_price)
            power = 1. - a.sigma
            if abs(power) < 1e-8:
                log_cost = share * ld + (1. - share) * lm
            else:
                terms = ca.vertcat(math.log(share) + power * ld, math.log1p(-share) + power * lm)
                anchor = ca.mmax(terms)
                log_cost = (anchor + ca.log(ca.sum1(ca.exp(terms - anchor)))) / power
            cost = a.price * ca.exp(log_cost)
            hd, hm = volume_share * ca.exp(a.sigma * (log_cost - ld)), (1. - volume_share) * ca.exp(a.sigma * (log_cost - lm))
        values[rec['price'].index] = cost
        log_index = index.get(f'ces_log_index{key}')
        if log_index is not None:
            values[log_index] = ca.log(cost / a.price)
        if rec.get('zero_domestic_boundary') and a.domestic > 0. and a.imports > 0.:
            # Cancel the common Hicks factor before differentiation. For
            # 1 < sigma < 2 its derivative is infinite at zero domestic price,
            # although the physical domestic share has a finite derivative.
            # Keeping that factor in numerator and denominator creates 0*inf
            # cancellation and NaN Jacobians at a valid surplus boundary.
            domestic_weight = volume_share*(1.-part)**a.sigma
            import_weight = (1.-volume_share)*part**a.sigma
            physical_share = domestic_weight/(domestic_weight+import_weight*pool['mass'])
        else:
            physical_share = hd/(hd+hm*pool['mass'])
        national[key] = (physical_share, hd+hm*pool['mass'])

    for term in builder.logs.values():
        if term['logarithm_encoding'] == 'inverse_producer_price':
            values[term['log'].index] = ca.log(values[term['variable'].index]) + math.log(term['factor']/term['reference'])
    # Native response records contain actual wedges, normalization and taxes.
    # They also retain zero-output and capacity-only account semantics.
    if options.nonlinear:
        for rec in builder.records:
            target = rec['output'].index
            if target in values:
                continue
            if rec['reference']==0:
                values[target] = rec['fixed_supply_t']/quantity_scale
                continue
            terms = [(rec['own'], rec['own_term'])] + [(rec['cross'][j], term) for j, term in rec['cross_terms'].items()]
            exponent=0.;positive_factor=1.
            for co,term in terms:
                if term.get('zero_positive_cross'):
                    i=zero_consumer_to_domestic.get(term['variable'].index)
                    if i is not None:
                        positive_factor*=(reference_prices[i]*term['factor']/term['reference']*zero_consumer_cost_factors[term['variable'].index])**co*z[coordinates[i]]**(co/zero_price_powers[i])
                    else:
                        positive_factor*=(values[term['variable'].index]*term['factor']/term['reference'])**co
                else:
                    exponent+=co*ca.log((values[term['variable'].index]*term['factor']+term['wedge']-term['tax'])/term['reference'])
            values[target] = rec['reference']*rec['shift']/quantity_scale*ca.exp(exponent)*positive_factor
            if rec['fixed_supply_t']:
                values[target] += rec['fixed_supply_t']/quantity_scale
    for key, item in cache.get('first_order_food_floor', {}).get('items', {}).items():
        raw = affine(item['affine'].index, row_index['first_order_food_affine[' + ','.join(map(str, key)) + ']'])
        values[item['affine'].index], values[item['market'].index] = raw, ca.fmax(0., raw)
    topup = cache.get('nutrition_topup', {})
    for country in topup.get('countries', {}).values():
        for key in country['keys']:
            item = topup['items'][key]
            target = item['market'].index
            values[target] = affine(target, row_index['nutrition_market_food[' + ','.join(map(str, key)) + ']'])
        ratio = sum(topup['items'][key]['nutrient'] * quantity_scale / country['target'] *
                    values[topup['items'][key]['market'].index] for key in country['keys'])
        fraction = ca.fmax(0., 1. / ratio - 1.)
        values[country['ratio'].index], values[country['fraction'].index] = ratio, fraction
        for key in country['keys']:
            item = topup['items'][key]
            food = values[item['market'].index]
            values[item['extra'].index], values[item['actual'].index] = food * fraction, food * (1. + fraction)
    # BIO coproduct credit is an optional original allocation variable. Pick
    # its available-use face for initialization before constructing grain demand:
    # credit=min(potential,gross feed). This adds no equation/bound to the model.
    # All original credit bounds and gross-feed caps are replayed independently.
    seeded_credits=0
    for key,credit in cache.get('feed_credit_scaled_by_key',{}).items():
        if not isinstance(credit,gp.Var) or credit.index in values:continue
        label=','.join(map(str,key))+']'
        cap=affine(credit.index,row_index['feed_credit_gross_cap['+label])
        processing_cap=row_index.get('feed_credit_processing_cap['+label)
        if processing_cap is not None:
            cap=ca.fmin(cap,affine(credit.index,processing_cap))
            used_rows.discard(processing_cap)
        values[credit.index]=ca.fmin(float(upper[credit.index]),ca.fmax(0.,cap))
        seeded_credits+=1
    if seeded_credits:
        report['bounded_coproduct_credit_initialization']=dict(accounts=seeded_credits,
            policy='available_coproduct_up_to_actual_gross_feed',original_model_unchanged=True)
    for key, rec in records.items():
        household = cache['Qd'][key].index
        label = ','.join(map(str,key))+']'
        values[household] = affine(household, row_index['demand['+label])
        if rec['qd'].index != household:
            values[rec['qd'].index] = affine(rec['qd'].index, row_index['bioenergy_market_use['+label])
        pool, (share, total) = pool_values[key[1:]], national[key]
        demand = values[rec['qd'].index] + rec['bio']
        domestic = share * demand
        for field, expression in [('domestic', domestic), ('imports', demand - domestic),
                                  ('exports', pool['shares'].get(key[0], 0.) * pool['quantity']),
                                  ('composite', demand / total)]:
            values[rec[field].index] = expression
        if key in surplus_items:
            # Reconstruct from the actual balance and mark that identity as
            # eliminated, just like every other affine definition. Its full
            # original row remains in physical/native acceptance below.
            target = surplus_items[key]['quantity'].index
            values[target] = affine(target, row_index['ces_production_split[' + ','.join(map(str,key)) + ']'])

    # Project global trade volume from the exact clear identity. Keep this
    # small (one row per commodity) function separate from the market graph;
    # expanding its shared import sums into every export row makes automatic
    # differentiation needlessly dense. The derivative is composed below.
    trade_projection_terms = []
    for key, pool in pools:
        imported = sum(values[rec['imports'].index] for account, rec in records.items() if account[1:] == key)
        q0 = max(float(pool['iterate']['quantity']), 1. / quantity_scale)
        trade_projection_terms.append(imported / (pool_values[key]['mass'] * q0))

    # Substitute the remaining native and affine auxiliary definitions once.
    native, native_deps = [], []
    input_to_native = [[] for _ in names]
    for j, con in enumerate(model.getGenConstrs()):
        target, ops, data, parents = model.getGenConstrNLAdv(con)
        children = [[] for _ in ops]
        deps = set()
        for k, parent in enumerate(parents):
            if parent >= 0:
                children[parent].append(k)
            if ops[k] == gp.GRB.OPCODE_VARIABLE:
                deps.add(data[k].index)
        native.append((target.index, ops, data, children))
        native_deps.append(deps)
        for i in deps:
            input_to_native[i].append(j)
    # Choose physical allocation decisions before propagating auxiliary
    # definitions. Resource slacks are affine outputs of those decisions,
    # not extra degrees of freedom whose definition residuals must be solved.
    core_allocations=(sorted({index[name] for name in
        set(network.lower_rents)|set(network.upper_rents) if index[name] not in values})
        if full_resources else [])
    energy_balance_pivots={}
    if full_resources and getattr(model,'_diagnostic_eliminate_energy_balances',False):
        # Exact affine substitution of one production coordinate per global
        # parent-energy balance. Every original row, nonnegative bound and
        # resource/SOS condition remains in the independent point audit.
        weights={}
        for account in cache.get('joint_residue_state',{}).values():
            energy=account['energy_kg'];limit=account['limit']
            if energy.size()==1:
                weights[energy.getVar(0).index]=limit.gross_reference_kg*limit.removal_fraction
        pivot_seed = seed or {}
        for j,name in enumerate(rows):
            if (senses[j]!='=' or not name.startswith('feed_source_available[')
                    or ',crop_residue,energy_balance:' not in name):continue
            candidates=[i for i in matrix.getrow(j).indices if i in core_allocations
                        and names[i].startswith('residue_energy_production[')]
            if not candidates:continue
            pivot=max(candidates,key=lambda i:(float(pivot_seed.get(names[i],0.)),weights.get(i,0.),-i))
            energy_balance_pivots[pivot]=j
        core_allocations=[i for i in core_allocations if i not in energy_balance_pivots]
    core_land=ca.MX.sym('physical_core_allocation',len(core_allocations))
    for k,i in enumerate(core_allocations):values[i]=core_land[k]
    for pivot,j in energy_balance_pivots.items():values[pivot]=affine(pivot,j)
    if energy_balance_pivots:
        report['eliminated_global_energy_balances']=[dict(row=rows[j],variable=names[i])
                                                    for i,j in energy_balance_pivots.items()]
    unknown_rows = np.array([sum(i not in values for i in matrix.indices[matrix.indptr[j]:matrix.indptr[j + 1]]) for j in range(len(rows))])
    unknown_native = np.array([sum(i not in values for i in deps) for deps in native_deps])
    transpose = matrix.tocsc()
    queue = deque([('row', j) for j in range(len(rows)) if senses[j] == '=' and unknown_rows[j] == 1] +
                  [('nl', j) for j in range(len(native)) if unknown_native[j] == 0])
    done_native = set()
    while queue:
        kind, j = queue.popleft()
        if kind == 'row':
            if unknown_rows[j] != 1:
                continue
            target = next(i for i in matrix.getrow(j).indices if i not in values)
            expression = affine(target, j)
        else:
            if j in done_native:
                continue
            target, ops, data, children = native[j]
            expression = _native_expression(ops, data, children, values, ca)
            done_native.add(j)
            if target in values:
                continue
        values[target] = expression
        for row in transpose.indices[transpose.indptr[target]:transpose.indptr[target + 1]]:
            unknown_rows[row] -= 1
            if senses[row] == '=' and unknown_rows[row] == 1:
                queue.append(('row', int(row)))
        for row in input_to_native[target]:
            unknown_native[row] -= 1
            if unknown_native[row] == 0:
                queue.append(('nl', row))
    if len(done_native) != len(native):
        missing = [names[native[j][0]] for j in range(len(native)) if j not in done_native]
        raise ValueError(f'Native initialization has unresolved equations: {missing[:20]}')
    unresolved = [i for i in range(len(names)) if i not in values]
    extra_land = ca.MX.sym('physical_auxiliary_allocation', len(unresolved))
    for k, i in enumerate(unresolved):values[i]=extra_land[k]
    rest=process_ids+retirement_ids+core_allocations+unresolved
    land=ca.vertcat(process_coordinates,retirement_flow,core_land,extra_land)
    coordinates_all = ca.vertcat(z, land)
    report['independent_physical_allocations']=len(core_allocations)
    report['remaining_physical_auxiliary_coordinates']=len(unresolved)
    x = np.r_[z0, np.clip([initial_physical.get(i,0.) for i in rest], lower[rest], upper[rest])]
    lbx, ubx = np.r_[zl, lower[rest]], np.r_[zu, upper[rest]]
    reconstruction = ca.Function('market_reconstruction', [coordinates_all], [ca.vertcat(*[values[i] for i in range(len(names))])])
    initial_point = np.asarray(reconstruction(x)).ravel()
    if not np.isfinite(initial_point).all():
        raise ValueError('Reference initialization produces nonfinite quantities; inspect the current model inputs')
    active = np.array([j for j in range(len(rows)) if j not in used_rows])
    scale = 1. / np.maximum.reduce([np.ones(len(active)), abs(rhs[active]), np.asarray(abs(matrix[active]) @ abs(initial_point))])
    # Quantities are often stored in million tonnes. Giving every small
    # country's equation a unit-million denominator hides it in a least-squares
    # step and makes the global price system poorly conditioned. Use each
    # current reference account's own quantity, with a one-tonne floor.
    market_units, world_units = {}, {}
    for key, rec in records.items():
        # This row balances domestic production with domestic sales/exports.
        # Large imports belong to the separate use equation: scaling by total
        # Qd hides errors for tiny producers with very large imported feed.
        unit = max(abs(initial_point[cache['Qs'][key].index]),
                   abs(initial_point[rec['domestic'].index])+abs(initial_point[rec['exports'].index]),
                   1. / quantity_scale)
        market_units['ces_production_split[' + ','.join(map(str, key)) + ']'] = unit
        world_key = 'clear[' + ','.join(map(str, key[1:])) + ']'
        world_units[world_key] = world_units.get(world_key, 0.) + unit
    market_units.update(world_units)
    for k, j in enumerate(active):
        if rows[j] in market_units:
            scale[k] = 1. / market_units[rows[j]]
    all_rows = ca.DM(scale) * (ca.DM(matrix[active]) @ reconstruction(coordinates_all) - ca.DM(rhs[active]))
    market_selected = np.array([k for k, j in enumerate(active) if rows[j].startswith(
        ('ces_production_split[', 'net_resource_return') if residue_feedback else ('ces_production_split[',))])
    processing_families = ('bioenergy_global_processing[',)
    if process_ids:
        processing_rows = [k for k,j in enumerate(active) if rows[j].startswith(processing_families)]
        market_selected = np.union1d(market_selected, np.asarray(processing_rows, dtype=int))
        report['bioenergy_processing_equalities'] = len(processing_rows)
    selected=market_selected
    if full_resources:
        resource_equalities={name for name in feedback['resource_network'].row_rents
                             if senses[row_index[name]]=='='}
        market_members=set(market_selected)
        selected=np.array([k for k,j in enumerate(active) if k in market_members
            or (senses[j]=='=' and (rows[j] in resource_equalities or rows[j].startswith('PhysicalResource')))])
    residual_labels = [rows[active[k]] for k in selected]
    surplus_terms = []
    for key, item in surplus_items.items():
        unit = market_units['ces_production_split[' + ','.join(map(str,key)) + ']']
        # The same monotone power must measure price complementarity too.
        # Using p instead of p**a would make a small positive cross-power
        # look zero-valued long before its household effect approaches zero.
        a = z[coordinates[item['price'].index]]
        b = values[item['quantity'].index]/unit
        surplus_terms.append(ca.sqrt(a*a+b*b+2e-28)-a-b)
        residual_labels.append('primary_surplus_zero_value'+str(key))
    # For strictly positive CES supply, log(Qs)-log(sales) has the same
    # balance root, but retains a useful derivative when net producer prices
    # are near zero. The symmetric arithmetic mean retains the physical
    # derivative at equality and makes |log balance| >= |quantity balance|.
    # Weighting by sales alone instead tends to zero as sales vanish even
    # when production stays positive, creating a false boundary minimum.
    # Zero-boundary accounts retain their original balance.
    positive_supply={r['output'].index for r in builder.records
        if r['kind']=='supply' and r.get('own_term') is not None
        and not any(t.get('zero_positive_cross') for t in r['cross_terms'].values())}
    root_rows=[all_rows[k] for k in selected];log_balances=[]
    if residue_feedback and options.nonlinear:
        for number,k in enumerate(selected):
            name=rows[active[k]]
            if not name.startswith('ces_production_split['):continue
            supply_index=index.get('Qs['+name[len('ces_production_split['):])
            if supply_index not in positive_supply:continue
            q=values[supply_index]
            supply_coefficient=float(matrix[active[k],supply_index])
            sales=q-all_rows[k]/(scale[k]*supply_coefficient)
            positive=ca.logic_and(q>0.,sales>0.)
            # Safe inactive operands prevent 0*NaN in differentiated branches.
            logarithmic=ca.log(ca.if_else(q>0.,q,1.))-ca.log(ca.if_else(sales>0.,sales,1.))
            root_rows[number]=ca.if_else(positive,supply_coefficient*scale[k]*.5*(q+sales)*logarithmic,all_rows[k]);log_balances.append(name)
    report['positive_supply_log_balance_count']=len(log_balances)
    root_rows=ca.vertcat(*root_rows)
    root_terms = [root_rows, *surplus_terms]
    fb_root_terms = [root_rows, *surplus_terms]
    if residue_feedback:
        rent_effects = {rent.index:0. for rent in all_resource_rents}
        for key, (_, expression) in feedback['resource_costs'].items():
            producer = feedback['producer'][key]
            if not isinstance(producer,gp.Var) or producer.index not in coordinates:
                continue
            price_unit = reference_prices[producer.index]
            for number in range(expression.size()):
                var = expression.getVar(number)
                if var.index in rent_effects:
                    rent_effects[var.index] = max(rent_effects[var.index],abs(expression.getCoeff(number))/price_unit)
        if output:
            (output/'resource_root_scaling.json').write_text(json.dumps([
                dict(variable=rent.VarName,net_return_reference_effect=rent_effects[rent.index],
                     complementarity_rent_scale=rent_effects[rent.index] or 1.) for rent in all_resource_rents],indent=2))
        for label, rent, slack in feedback['resource_network'].complementarity_pairs:
            # Full-network bound/forage multipliers can have very small direct
            # producer-price effects while remaining important to stationarity.
            # Do not suppress those original dual conditions in the root norm.
            rent_scale=rent_effects[rent.index] or 1.
            if full_resources:rent_scale=max(1.,rent_scale)
            a, b = values[rent.index]*rent_scale, values[slack.index]
            if full_resources:
                # Rationalize Fischer-Burmeister on its positive-sum branch:
                # sqrt(a*a+b*b+2e-28)-a-b loses small slack/derivative terms
                # when the other coordinate is large. The negative branch
                # keeps its ordinary expression and a safe inactive denominator.
                norm=ca.sqrt(a*a+b*b+2e-28)
                denominator=ca.if_else(a+b>0.,norm+a+b,1.)
                ncp=ca.if_else(a+b>0.,2.*(1e-28-a*b)/denominator,norm-a-b)
            else:
                ncp=ca.sqrt(a*a+b*b+2e-28)-a-b
            fb_ncp=ncp
            if resource_minimum:
                # Semismooth minimum map has exactly the same complementarity
                # roots. This diagnostic changes the search function only;
                # every original row, multiplier bound and SOS1 is replayed.
                ncp=ca.fmin(a,b)
                report['resource_complementarity_search']='minimum_map'
            if full_resources and getattr(model,'_diagnostic_resource_ncp_branch',False):
                # Same min(a,b) values, with the rent derivative at a=b.
                # The average derivative at a=b=0 can hold an unused resource
                # on its zero-quantity face even when extra supply is feasible.
                ncp=ca.if_else(a<=b,a,b)
                report['resource_complementarity_search']='branch_selected_minimum_map'
            root_terms.append(a if rent.index in redundant_rents else ncp)
            fb_root_terms.append(a if rent.index in redundant_rents else fb_ncp)
            residual_labels.append(label)
    for number,pair in enumerate(exclusive):
        # One national use must be zero even when both resource prices are zero.
        overlap = ca.fmin(*(values[index[name]] for name in pair))
        root_terms.append(overlap)
        fb_root_terms.append(overlap)
        residual_labels.append(f'PhysicalResourceRetirementComplementarity[{number}]')
    final_residual = ca.Function('market_root', [coordinates_all], [ca.vertcat(*root_terms)])
    fb_residual=(ca.Function('market_root_fb',[coordinates_all],[ca.vertcat(*fb_root_terms)])
                 if resource_minimum else None)
    # Enter residue pricing from this run's ordinary market root, not from a
    # reference point that can simultaneously violate many residue balances.
    # The warm stage pins all scarcity rents to zero and is never accepted as
    # a physical solution. The second stage restores every exact price/balance.
    root_stages = []
    if resume_stage is not None and (not seed
            or resume_stage!=feedback.get('mode')):
        raise ValueError('Resource continuation requires a complete retained point and matching equation stage')
    report['retained_resource_stage']=resume_stage
    if residue_feedback and resume_stage is None:
        warm_terms = [all_rows[market_selected], *surplus_terms, z[rent_offset:]]
        root_stages.append(('market_without_residue_rents', ca.Function(
            'market_reference_root', [coordinates_all], [ca.vertcat(*warm_terms)])))
    original_residual=ca.Function('original_market_root',[coordinates_all],[ca.vertcat(all_rows[selected],*root_terms[1:])])
    if full_resources and resume_stage is None:
        # First close the smaller, established crop/livestock feed market.
        # This is only an initialization stage; every remaining physical row
        # and every full-network complementarity pair must still pass below.
        feed_ids={rent.index for label,rent in network.row_rents.items()
                  if label.startswith('feed_source_available[')}
        feed_selected=market_selected
        if any(name.startswith(('residue_energy_production[','residue_feed_origin[')) for name in network.lower_rents):
            # A traded residue pool has allocation decisions and equality rents.
            # Its prepass must close energy balance and stationarity, not just
            # feed-cap complementarity with freely movable source quantities.
            for bound_rents in (network.lower_rents,network.upper_rents):
                feed_ids.update(rent.index for name,rent in bound_rents.items()
                                if name.startswith(('residue_feed_origin[','residue_energy_production[')))
            feed_equalities={name for name in network.row_rents
                             if name.startswith('feed_source_available[') and senses[row_index[name]]=='='}
            members=set(market_selected)
            for k,j in enumerate(active):
                stationarity=(rows[j].startswith('PhysicalResourceAllocationStationarity[')
                              and set(matrix.getrow(j).indices)<=feed_ids)
                if rows[j] in feed_equalities or stationarity:members.add(k)
            feed_selected=np.array(sorted(members),dtype=int)
            report['feed_prepass_residue_trade_equalities']=len(feed_equalities)
            report['feed_prepass_residue_stationarity_rows']=len(feed_selected)-len(market_selected)-len(feed_equalities)
        feed_ncp=[term for term,(_,rent,_) in zip(root_terms[1+len(surplus_terms):],network.complementarity_pairs)
                  if rent.index in feed_ids]
        retained=ca.MX(coordinates_all)
        for k,rent in enumerate(rents):
            if rent.index not in feed_ids:retained[rent_offset+k]=0.
        expression=ca.substitute(ca.vertcat(all_rows[feed_selected],*surplus_terms,*feed_ncp),coordinates_all,retained)
        root_stages.append(('feed_before_full_resources',ca.Function('feed_reference_root',[coordinates_all],[expression])))
    root_stages.append((feedback['mode'] if residue_feedback else 'market',original_residual))
    if residue_feedback and options.nonlinear:
        root_stages.append(('log_supply_polishing',final_residual))
    columns = np.r_[np.arange(len(price_ids)),
                    np.arange(rent_offset, rent_offset + len(rents))].astype(int)
    if full_resources:
        columns=np.r_[columns,np.arange(len(z0),len(x))].astype(int)
    trade_projection = ca.Function('trade_projection', [coordinates_all], [ca.vertcat(*trade_projection_terms)])
    trade_jacobian = _SparseJacobian(trade_projection, ca)
    trade_columns = len(price_ids) + 3*np.arange(len(pools))
    retained = np.ones(len(x)); retained[trade_columns] = 0.
    trade_retained = sparse.diags(retained,format='csr')
    trade_placement = sparse.csr_matrix((np.ones(len(pools)),(trade_columns,np.arange(len(pools)))),shape=(len(x),len(pools)))

    def project(point, derivative=False):
        projected = point.copy()
        eliminated = {j for _, wp, wm, _, _ in projection_info for j in (wp, wm)}
        keep = np.array([j for j in range(len(point)) if j not in eliminated])
        pr, pc, pv = [keep], [keep], [np.ones(len(keep))]
        for ids, wp, wm, weights, sigma in projection_info:
            logs = np.array([point[coordinates[i]] if i in coordinates else math.log(float(values[i])) for i in ids])
            power = 1. - sigma
            terms = np.log(weights) + power * logs
            anchor = terms.max()
            cost = float(weights @ logs) if abs(power) < 1e-8 else float((anchor + math.log(np.exp(terms - anchor).sum())) / power)
            hlogs = np.log(weights) + sigma * (cost - logs)
            anchor_h = hlogs.max()
            mass = float(anchor_h + math.log(np.exp(hlogs - anchor_h).sum()))
            projected[wp], projected[wm] = cost, mass
            if derivative:
                shares = np.exp(terms - anchor); shares /= shares.sum()
                h = np.exp(hlogs - anchor_h); h /= h.sum()
                live = np.array([k for k, i in enumerate(ids) if i in coordinates])
                pc_ids = np.array([coordinates[ids[k]] for k in live])
                pr.extend([np.full(len(live), wp), np.full(len(live), wm)])
                pc.extend([pc_ids, pc_ids]); pv.extend([shares[live], sigma * (shares[live] - h[live])])
        trade = trade_projection(projected)
        projected[trade_columns] = np.asarray(trade).ravel()
        if derivative:
            price_projection = sparse.csr_matrix((np.concatenate(pv), (np.concatenate(pr), np.concatenate(pc))), shape=(len(point), len(point)))
            return (trade_retained + trade_placement @ trade_jacobian(projected, trade)) @ price_projection
        return projected

    def restore_coordinates(seed, x):
        # The coordinates include log prices, scale-dependent quantities and signed bound rents.
        needed = [names[i] for i in price_ids+free_supply+rest]
        needed += [v.VarName for _,pool in pools for v in [pool['quantity'],pool['world'],pool['mass']]]
        needed += [rent.VarName for rent in rents]
        assert all(name in seed and math.isfinite(seed[name]) for name in needed), 'Diet continuation seed lacks current coordinates'
        for i,k in coordinates.items():
            price=float(np.clip(seed[names[i]],lower[i],upper[i]))
            x[k]=(price/reference_prices[i])**zero_price_powers[i] if i in zero_price_ids else math.log(price)
        for number,(_,pool) in enumerate(pools):
            k=len(price_ids)+3*number;q0=max(float(pool['iterate']['quantity']),1./quantity_scale)
            x[k]=seed[pool['quantity'].VarName]/q0
            x[k+1]=math.log(seed[pool['world'].VarName]);x[k+2]=math.log(seed[pool['mass'].VarName])
        for number,i in enumerate(free_supply):x[len(price_ids)+3*len(pools)+number]=seed[names[i]]/max(upper[i],1e-9)
        for number,rent in enumerate(rents):
            x[rent_offset+number]=seed[rent.VarName]-(seed[paired_bound_rents[rent.index].VarName] if rent.index in paired_bound_rents else 0.)
        for k,i in enumerate(rest):x[len(z0)+k]=np.clip(seed[names[i]],lower[i],upper[i])
        return np.clip(x,lbx,ubx), len(needed)

    if start is not None and start.values is not None:
        if any(start.values[pool[field].index] <= 0 for _, pool in pools for field in ('world','mass')):
            report.update(status='invalid_log_coordinates', starting_point_verified=False)
            return
    if seed is None:
        x=project(x)
    else:
        x, restored_count = restore_coordinates(seed, x)
        # Restore independent coordinates without replacing a retained raw pool
        # state. Only future food demand changes across diet continuation steps.
        seed_point=np.asarray(reconstruction(x)).ravel()
        saved_ids=[i for i,n in enumerate(names) if n.startswith(('Pc[','Ps[','Pw[','Qs[','Exports[','ImportMass[','ImportIndexTotal[','FeedResourceRent[')) and n in seed]
        drift=max((abs(seed_point[i]-seed[names[i]])/max(1.,abs(seed[names[i]])) for i in saved_ids),default=0.)
        report['restored_coordinate_max_relative_change']=float(drift)
        if drift > 1e-7 and not (continuation and land_runtime is None):
            if start is not None and start.level in (1, 2):
                report.update(status='incompatible_reconstruction', starting_point_verified=False)
                return
            reference_log = report.get('land_reference_start')
            if not reference_log:
                raise ValueError('Diet continuation seed changes non-demand market coordinates')
            changed = [i for i in saved_ids if abs(seed_point[i]-seed[names[i]]) > 1e-7*max(1.,abs(seed[names[i]]))]
            if set(changed).intersection(free_supply):
                raise ValueError('Market reference changes an independent supply coordinate')
            report['priced_reference_supply_rebuild'] = _priced_reference_supply_rebuild(
                changed, seed, seed_point, names, reference_log, output, quantity_scale=quantity_scale)
        root_stages=[(feedback['mode'] if residue_feedback else 'market',original_residual)]
        if residue_feedback and options.nonlinear:
            root_stages.append(('log_supply_polishing',final_residual))
        report['starting_point_source']='preceding_diet_path_point_not_current_acceptance'
        report['diet_seed_coordinates']=restored_count
        if resume_stage and options.nonlinear:
            # A retained complete-resource point can be continued directly in
            # the already defined equivalent log-supply equations. Acceptance
            # below still replays the original native model and physical rows.
            root_stages=[('log_supply_polishing',final_residual)]
            report['starting_point_source']=('published_sci_reference_point' if 'published_sci_start' in report
                                             else 'retained_resource_point_equivalent_log_supply')
    if continuation:
        report['starting_point_source'] = 'nearby_land_market_continuation'
    primary_resource_stage='log_supply_polishing' if options.nonlinear else feedback.get('mode')
    if resource_minimum:root_stages.append(('fischer_burmeister_polishing',fb_residual))
    coordinate_names = [names[i] for i in price_ids]
    coordinate_names.extend(pool[field].VarName for _,pool in pools for field in ('quantity','world','mass'))
    coordinate_names.extend(names[i] for i in free_supply)
    coordinate_names.extend(rent.VarName for rent in rents)
    if full_resources:coordinate_names.extend(names[i] for i in rest)
    joint_runtime = None
    joint_bio_search = reduced_resource_search and options.nonlinear and published_sci and eliminate_bound_rents
    if joint_bio_search and land_candidate is None:
        from land_market_equilibrium import land_path_runtime
        from land_market_start import ResidueOriginAllocation
        joint_runtime = land_path_runtime()
        feed_allocation = ResidueOriginAllocation(model,matrix,rows,names)
        physical_column = {idx:len(z0)+k for k,idx in enumerate(rest)}
        def feed_update(point):
            changed, diagnostic = feed_allocation.assign(np.asarray(reconstruction(point)).ravel())
            trial = point.copy()
            for idx, value in changed.items():
                if idx in physical_column:
                    trial[physical_column[idx]]=value
            return trial, diagnostic
        if seed is None:
            reference_file=Path(getattr(model,'_bio_economic_start_file',
                Path(get_data_path('bioenergy_starts')) / 'medium_economic_coordinates.npz'))
            with np.load(reference_file) as stored:
                previous=dict(zip(stored['variable'],stored['value'],strict=True))
                rent_values=dict(zip(zip(stored['row'],stored['sense'],strict=True),stored['currency_per_row_unit'],strict=True))
                feed_rents_per_tdm = {}
                if 'rent_currency_per_original_unit' in stored:
                    # All feed resource rows use 100 currency units/tDM per unit
                    # of the dimensionless rent. The solver row can represent a
                    # different number of tonnes in the two source models.
                    for row, sense, value, old_unit in zip(stored['row'],stored['sense'],
                            stored['currency_per_row_unit'],stored['rent_currency_per_original_unit'],strict=True):
                        if row.startswith(('feed_source_available[','grazing_source_available[')):
                            if not np.isfinite(old_unit) or old_unit <= 0.:
                                raise ValueError(f'Invalid source rent unit for {row}: {old_unit}')
                            feed_rents_per_tdm[row,sense] = 100. * value / old_unit
                missing_feed_units = []
                report['economic_reference_sha256']=str(stored['source_sha256'])
                report['economic_reference_file']=str(reference_file.resolve())
            for i in price_ids:
                if names[i] in previous:
                    price=float(np.clip(previous[names[i]],lower[i],upper[i]))
                    x[coordinates[i]]=((price/reference_prices[i])**zero_price_powers[i] if i in zero_price_ids else math.log(price))
            for k,i in enumerate(free_supply):
                if names[i] in previous:
                    x[len(price_ids)+3*len(pools)+k]=previous[names[i]]/max(upper[i],1e-9)
            rent_units={entry['rent_name']:entry for entry in network.audit}
            for k,rent in enumerate(rents):
                entry=rent_units[rent.VarName]
                key = entry['row'], entry['sense']
                if key in feed_rents_per_tdm:
                    x[rent_offset+k] = feed_rents_per_tdm[key] / 100.
                elif ('feed_origin:' in key[0] or 'origin_balance:' in key[0]) and rent_values.get(key,0.) != 0.:
                    # Older optional starts have no source-unit audit. The market
                    # must determine this row's rent from the current equations.
                    x[rent_offset+k] = 0.
                    missing_feed_units.append(key[0])
                else:
                    x[rent_offset+k] = rent_values.get(key,0.) / entry['rent_currency_per_original_unit']
            report['feed_rent_reference_units'] = dict(physical_tdm_rows=len(feed_rents_per_tdm),
                    nonzero_legacy_rows_initialized_at_zero=missing_feed_units)
            for i in rest:
                if names[i] in previous and i not in process_ids:
                    x[physical_column[i]]=previous[names[i]]
            # A certified solution can use different national processors from
            # the input reference. Carry its feasible distribution forward,
            # scaling each feedstock only to the current global throughput.
            processing_groups={}
            for key,activity in processing.get('activities',{}).items():
                if activity.index in physical_column:
                    processing_groups.setdefault(processing['contract']['sites'][key].market_target,[]).append(activity)
            for group,sites in processing_groups.items():
                amounts=np.array([max(0.,previous.get(v.VarName,crop_references[v.index])) for v in sites])
                if amounts.sum()>0.:
                    amounts*=processing['contract']['targets'][group]/quantity_scale/amounts.sum()
                    for v,amount in zip(sites,amounts):
                        x[physical_column[v.index]]=amount
            x=project(np.clip(x,lbx,ubx))
            root_stages=[(primary_resource_stage,final_residual)]
            if resource_minimum:
                root_stages.append(('fischer_burmeister_polishing',fb_residual))
            report['starting_point_source']='named_economic_coordinates_repriced_for_current_policy'
        x,report['initial_residue_assignment']=feed_update(x)
    deadline = options.native_initialization_time_limit
    extensions = []
    report['budget_extensions'] = extensions
    report['trade_volume_initialization'] = 'algebraic_from_global_imports_and_source_mass'

    def budget_exhausted(merit):
        nonlocal deadline
        elapsed = time.monotonic() - started
        if continuation and elapsed >= .5 * options.native_initialization_time_limit:
            report['status'] = 'nearby_start_budget'
            return True
        # Reduced zero-rent/feed systems are warm-ups, not necessary physical
        # equilibria. Reserve at least half the original budget for the full
        # system instead of spending all of it on an optional slow prepass.
        if (full_resources and stage in {'market_without_residue_rents','feed_before_full_resources'}
                and time.monotonic()-stage_started >= .25*options.native_initialization_time_limit):
            report['status']='provisional_stage_budget'
            report['provisional_stage_budget_seconds']=.25*options.native_initialization_time_limit
            return True
        if (full_resources and options.nonlinear and stage==feedback.get('mode')
                and time.monotonic()-stage_started >= .25*options.native_initialization_time_limit):
            report['status']='equivalent_resource_stage_budget'
            return True
        if full_resources and resource_minimum and stage==primary_resource_stage:
            # Do not spend the whole segment repeating a stalled minimum map.
            # Compare best merit across a wall-time window, so nonmonotone
            # trial fluctuations do not count as progress. This only moves
            # the retained point to the already bounded equivalent FB stage;
            # it never accepts a point or changes an original equation.
            window=min(60.,.25*options.native_initialization_time_limit)
            history=[r for r in report['history'] if r.get('stage')==stage
                     and 'merit' in r and r.get('accepted',True)]
            earlier=[r['merit'] for r in history if r.get('seconds',0.)<=elapsed-window]
            recent=[r['merit'] for r in history if r.get('seconds',0.)>elapsed-window]
            if time.monotonic()-stage_started>=1.5*window and earlier and len(recent)>=3:
                before=min(earlier);best=min([merit]+recent)
                progress=(before-best)/max(abs(before),1e-30)
                if progress<1e-3:
                    report['status']='minimum_map_progress_stalled'
                    report['minimum_progress_switch']=dict(window_seconds=window,
                        best_merit_before=before,best_recent_merit=best,
                        relative_improvement=progress,retained_current_point=True,
                        original_equations_and_gates_unchanged=True)
                    return True
        if elapsed <= deadline:
            return False
        # Measure a wall-time window, so faster derivatives do not shrink
        # the continuation evidence to only a few seconds.
        accepted_steps = [r for r in report['history'] if r.get('stage') == stage
                          and 'merit' in r and r.get('accepted',True)]
        recent = [r for r in accepted_steps
                  if r.get('seconds',0.) >= elapsed-min(60.,options.native_initialization_time_limit)]
        if len(recent) >= 2:
            before = recent[0]['merit']
        elif len(recent) == 1 and len(accepted_steps) >= 2:
            # The last accepted step can itself take longer than the window.
            before = accepted_steps[-2]['merit']
        else:
            before = merit
        progress = (before-merit)/max(abs(before),1e-30)
        if len(extensions) < options.native_initialization_resume_max_rounds and progress >= .01:
            deadline += options.native_initialization_time_limit
            extensions.append(dict(elapsed_seconds=elapsed,recent_merit_reduction=progress,
                                   new_deadline_seconds=deadline,reason='continuing_improving_market_root'))
            logger.info('[MARKET-INIT] continuing same root; recent merit reduction=%.6g; budget=%.1fs',progress,deadline)
            return False
        report['budget_stop_stage'] = stage
        report['budget_stop_reason'] = ('continuation_budget_exhausted' if
            len(extensions) >= options.native_initialization_resume_max_rounds else 'no_recent_progress')
        report['status']='initialization_budget'
        return True

    if output:
        np.save(output / 'market_initialization_coordinates.npy', x)

    def allocate_at_fixed_market(*, allow_full=False, label='final'):
        nonlocal x
        fixed=ca.MX(ca.DM(x));fixed[len(z0):]=land
        expression=reconstruction(fixed)
        jac=ca.Function('physical_jacobian_'+label,[land],[ca.jacobian(expression,land)])(x[len(z0):]).sparse().tocsr()
        point=np.asarray(reconstruction(x)).ravel();origin=point-jac@x[len(z0):]
        physical=sparse.vstack([matrix@jac,jac],format='csr');const=np.r_[matrix@origin,origin]
        low=np.r_[np.where(senses=='<',-np.inf,rhs),lower]-const
        high=np.r_[np.where(senses=='>',np.inf,rhs),upper]-const
        dynamic=np.diff(physical.indptr)>0
        excess=np.maximum.reduce([np.zeros(len(low)),low,-high])
        reference=np.r_[np.maximum.reduce([np.ones(len(rhs)),abs(rhs),np.asarray(abs(matrix)@abs(point))]),np.maximum(1.,abs(point))]
        bad=np.flatnonzero(~dynamic&(excess/reference>1e-9));labels=rows+['bound:'+name for name in names]
        result_report=dict(status='market_closed',fixed_physical_max_relative_violation=float((excess[~dynamic]/reference[~dynamic]).max(initial=0.)),
            fixed_physical_violations=[dict(constraint=labels[i],relative_violation=float(excess[i]/reference[i]))
                for i in sorted(bad,key=lambda j:excess[j]/reference[j],reverse=True)[:20]])
        if result_report['fixed_physical_max_relative_violation']>1e-9:
            result_report['status']='fixed_market_resource_violation'
        elif label=='final' and any(extra is not None and min(abs(point[extra.index]),abs(point[growth.index])) > 1e-9
                for extra,growth,*_ in cache.get('forest_target_sources',{}).values()):
            from land_selection_solver import reconcile_retirement_at_fixed_market
            allocation,detail = reconcile_retirement_at_fixed_market(model,physical,low,high,dynamic,jac,origin,
                lower[rest],upper[rest],rest)
            result_report['forest_target_allocation'] = detail
            if allocation is None:
                result_report['status'] = 'forest_target_allocation_failed'
            else:
                x[len(z0):]=allocation
                point=np.asarray(reconstruction(x)).ravel()
        elif len(rest) and (not full_resources or allow_full):
            eq=dynamic&(low==high);top=dynamic&np.isfinite(high)&~eq;bottom=dynamic&np.isfinite(low)&~eq
            solved=linprog(np.zeros(len(rest)),A_eq=physical[eq],b_eq=low[eq],
                A_ub=sparse.vstack([physical[top],-physical[bottom]],format='csr'),b_ub=np.r_[high[top],-low[bottom]],
                bounds=np.column_stack([lower[rest],upper[rest]]),method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':120.})
            result_report['physical_solver_message']=solved.message
            if solved.success:
                x[len(z0):]=solved.x;point=np.asarray(reconstruction(x)).ravel()
            else:
                result_report['status']='physical_allocation_failed'
                if output:
                    stem='physical_allocation' if label=='final' else label+'_physical_allocation'
                    sparse.save_npz(output/(stem+'_matrix.npz'),physical[dynamic])
                    np.savez_compressed(output/(stem+'_bounds.npz'),low=low[dynamic],high=high[dynamic],variable_lower=lower[rest],variable_upper=upper[rest])
                    (output/(stem+'_labels.json')).write_text(json.dumps(dict(rows=[labels[i] for i in np.flatnonzero(dynamic)],
                        variables=[names[i] for i in rest],source='all original affine inequalities and derived-variable bounds at the current nonlinear market',
                        quantity_scale=quantity_scale,land_scale=float(cache['land_scale'])),indent=2))
        return point,result_report

    resource_columns=columns.copy()
    physical_coordinates=set(range(len(z0),len(x)))
    if full_resources:
        feed_rent_indices={rent.index for label,rent in network.row_rents.items() if label.startswith('feed_source_available[')}
        physical_coordinates.update(rent_offset+k for k,rent in enumerate(rents) if rent.index not in feed_rent_indices)
    if land_runtime is not None:
        root_stages=[('log_supply_polishing' if options.nonlinear else feedback['mode'],
                      final_residual if options.nonlinear else original_residual)]
    if land_candidate is not None:
        if set(land_candidate) != set(names):
            raise ValueError('A land-market candidate must cover every variable of the current model')
        report['status'] = 'supplied_candidate_pending_original_replay'
        report['starting_point_source'] = ('published_sci_reference_point' if 'published_sci_start' in report
                                           else 'named_land_market_candidate')
        root_stages = []
    for stage, residual in root_stages:
        stage_started=time.monotonic()
        if stage=='fischer_burmeister_polishing':
            # One bounded change of numerical merit after a stalled minimum
            # map. Retain this run's best point and the original model. Each
            # method has the configured segment budget; progress-based extra
            # rounds remain bounded by the existing resume policy.
            prior_deadline=deadline
            deadline=max(deadline,time.monotonic()-started+options.native_initialization_time_limit)
            report['equivalent_ncp_fallback']=dict(trigger=report['status'],
                from_map='minimum',to_map='fischer_burmeister',retained_current_point=True,
                previous_deadline_seconds=prior_deadline,new_deadline_seconds=deadline,
                original_equations_and_gates_unchanged=True)
            report['resource_complementarity_search']='minimum_map_then_fischer_burmeister'
            logger.info('[MARKET-INIT] retaining current point for equivalent Fischer-Burmeister search')
        stage_labels=residual_labels
        if stage=='market_without_residue_rents':
            stage_labels=[rows[active[k]] for k in market_selected]+['primary_surplus_zero_value'+str(key) for key in surplus_items]+['zero_resource_rent['+rent.VarName+']' for rent in rents]
        elif stage=='feed_before_full_resources':
            stage_labels=[rows[active[k]] for k in feed_selected]+['primary_surplus_zero_value'+str(key) for key in surplus_items]+[label for label,rent,_ in network.complementarity_pairs if rent.index in feed_ids]
        # Scarcity rents are identically zero in this provisional market-only
        # stage. Including their active lower-bound coordinates in its Newton
        # system let roundoff-sized negative rent steps force the global step
        # to zero. Keep that exact known zero face, then restore every original
        # rent/allocation coordinate for the full physical-resource stage.
        if full_resources and stage=='market_without_residue_rents':
            x[rent_offset:rent_offset+len(rents)]=0.
            columns=np.arange(len(price_ids),dtype=int)
        else:
            columns=resource_columns
        jacobian = _SparseJacobian(residual, ca)
        def newton():
            nonlocal x
            report['status'] = 'iteration_limit'
            for iteration in count():
                y = residual(x); error = np.asarray(y).ravel()
                maximum, merit = float(abs(error).max(initial=0.)), float(error @ error) / 2.
                record = dict(stage=stage, iteration=iteration, maximum_market_residual=maximum, merit=merit, seconds=time.monotonic() - started)
                largest = int(np.argmax(abs(error))) if len(error) else None
                if largest is not None:
                    record['largest_residual_equation'] = stage_labels[largest]
                report['history'].append(record)
                logger.info('[MARKET-INIT] stage=%s iteration=%s max_residual=%.4g seconds=%.1f', stage, iteration, maximum, record['seconds'])
                if maximum < 1e-12:
                    report['status'] = 'market_closed'
                    break
                if budget_exhausted(merit):
                    break
                if iteration >= 8 and merit > .995 * report['history'][-5]['merit']:
                    report['status'] = 'newton_stalled'
                    break
                jac = (jacobian(x, y) @ project(x, derivative=True))[:, columns].tocsr()
                jac.eliminate_zeros()
                live = np.flatnonzero(np.asarray(abs(jac).sum(axis=0)).ravel() > 0.)
                equations = np.flatnonzero(np.diff(jac.indptr) > 0)
                constant = np.setdiff1d(np.arange(len(error)), equations)
                if abs(error[constant]).max(initial=0.) > 1e-12:
                    report['status'] = 'constant_market_equation_violation'
                    break
                reduced = jac[equations][:, live].tocsc()
                step_direction = (spsolve(reduced, -error[equations]) if reduced.shape[0] == reduced.shape[1]
                                  else lsmr(reduced, -error[equations], atol=1e-12, btol=1e-12)[0])
                if not np.isfinite(step_direction).all():
                    report['status'] = 'singular_market_jacobian'
                    break
                direction = np.zeros(len(x)); direction[columns[live]] = step_direction
                largest_step = int(np.argmax(abs(step_direction))) if len(step_direction) else None
                if largest_step is not None:
                    record.update(largest_newton_coordinate=coordinate_names[columns[live[largest_step]]],
                                  largest_newton_direction=float(step_direction[largest_step]))
                # A distant Newton extrapolation in log prices can hit an artificial
                # coordinate bound before it reaches the root's basin. Limit each
                # numerical step to one log unit; this does not narrow model bounds.
                log_step = step_direction[columns[live] < rent_offset]
                step = (min(1., 1. / max(1., float(abs(log_step).max(initial=0.))))
                        if options.nonlinear else 1.)
                pos, neg = direction > 0., direction < 0.
                if pos.any():
                    step = min(step, float(np.min(.99 * (ubx[pos] - x[pos]) / direction[pos])))
                if neg.any():
                    step = min(step, float(np.min(.99 * (lbx[neg] - x[neg]) / direction[neg])))
                accepted = False
                for backtrack in range(30):
                    trial = project(x + step * direction)
                    trial_error = np.asarray(residual(trial)).ravel()
                    trial_merit = float(trial_error @ trial_error) / 2.
                    if np.all(trial >= lbx - 1e-10) and np.all(trial <= ubx + 1e-10) and np.isfinite(trial_merit) and trial_merit < merit:
                        x, accepted = trial, True
                        break
                    step *= .5
                record.update(step=step, backtracks=backtrack, accepted=accepted)
                if output:
                    np.save(output / 'market_initialization_coordinates.npy', x)
                    (output / 'market_initialization.json').write_text(json.dumps(report, indent=2))
                if not accepted:
                    report['status'] = 'line_search_stalled'
                    break

        if residue_feedback and stage != 'market_without_residue_rents':
            report['status'] = 'resource_iteration'
            # Bound-aware steps in the same market equations. Keep world-price
            # coordinates explicit here to avoid a dense projected Jacobian.
            # The QP is only a numerical step, never a model relaxation or an
            # acceptance result; native equations and bounds are replayed below.
            root_dimension=len(x) if full_resources else len(z0)
            projected_resource=bool(getattr(model,'_diagnostic_project_trade_in_resource_root',reduced_resource_search))
            report['resource_trade_projection_method']='exact_algebraic_elimination' if projected_resource else 'explicit_pool_coordinates'
            w = ca.MX.sym('reduced_market', root_dimension)
            full = w if full_resources else ca.vertcat(w, ca.DM(x[root_dimension:]))
            pool_terms = [w[trade_columns] - trade_projection(full)]
            for ids, wp, wm, weights, sigma in projection_info:
                logs = ca.vertcat(*[w[coordinates[i]] if i in coordinates else math.log(float(values[i])) for i in ids])
                power = 1.-sigma
                terms = ca.DM(np.log(weights)) + power*logs
                anchor = ca.mmax(terms)
                cost = (ca.dot(ca.DM(weights), logs) if abs(power)<1e-8 else
                        (anchor+ca.log(ca.sum1(ca.exp(terms-anchor))))/power)
                hlogs = ca.DM(np.log(weights)) + sigma*(cost-logs)
                anchor_h = ca.mmax(hlogs)
                mass = anchor_h+ca.log(ca.sum1(ca.exp(hlogs-anchor_h)))
                pool_terms.extend([w[wp]-cost, w[wm]-mass])
            g = residual(full) if projected_resource else ca.vertcat(residual(full), *pool_terms)
            g_function = ca.Function('reduced_all_'+stage,[w],[g])
            used_equations = np.unique(g_function.sparsity_jac(0,0).get_triplet()[0])
            constant_rows = np.setdiff1d(np.arange(g.numel()),used_equations)
            constant_error = np.asarray(g_function(x[:root_dimension])).ravel()[constant_rows]
            if abs(constant_error).max(initial=0.) > 1e-12:
                report['status'] = 'constant_market_equation_violation'
            else:
                logger.info('[MARKET-INIT] reduced NLP stage=%s variables=%s equations=%s',stage,root_dimension,len(used_equations))
                # Reuse numerical colored derivatives instead of expanding a
                # complete symbolic Jacobian for IPOPT at global scale.
                limited_g = ca.Function('limited_g_'+stage,[w],[g[used_equations]])
                if joint_bio_search and land_candidate is None and stage==primary_resource_stage:
                    from bio_market_equilibrium import solve_bio_market
                    joint_g=ca.Function('joint_country_world_resources',[w],[ca.vertcat(residual(full),*pool_terms)])
                    live_rows=np.unique(joint_g.sparsity_jac(0,0).get_triplet()[0])
                    joint_labels=list(stage_labels)+[f'pool_projection[{i}]' for i in range(3*len(pools))]
                    pool_indices=list(trade_columns)+[i for _,wp,wm,_,_ in projection_info for i in (wp,wm)]
                    joint_rows=ca.Function('joint_bio_live',[w],[joint_g(w)[live_rows]])
                    x, joint_report=solve_bio_market(model=model,coordinate_names=coordinate_names,
                        coordinates=coordinates_all,values=values,names=names,residual=joint_rows,
                        labels=[joint_labels[i] for i in live_rows],pool_columns=pool_indices,start=x,
                        lower=lbx,upper=ubx,runtime=joint_runtime,seconds=.5*options.native_initialization_time_limit,
                        feed_update=feed_update,logger=logger)
                    report['joint_bio_market']=joint_report
                    if output:
                        (output/'joint_bio_market.json').write_text(json.dumps(joint_report,indent=2))
                    logger.info('[MARKET-INIT] joint BIO market: %s',joint_report['status'])
                    if joint_report['status']=='target_reached' and np.max(abs(np.asarray(residual(x))))<1e-10:
                        report['status']='joint_market_pending_original_replay'
                        break
                if land_runtime is not None and not projected_resource:
                    from land_market_equilibrium import country_land_market
                    all_labels=list(stage_labels)+[f'pool_projection[{i}]' for i in range(g.numel()-len(stage_labels))]
                    pools_in_order=list(trade_columns)+[i for _,wp,wm,_,_ in projection_info for i in (wp,wm)]
                    nearby = None
                    if nearby_seed is not None:
                        donor, _ = restore_coordinates(nearby_seed, x.copy())
                        nearby = (donor, report['priced_land_start']['price_fraction'])
                    x, land_report=country_land_market(model=model,residual=limited_g,reconstruction=reconstruction,
                        nearby=nearby,
                        labels=[all_labels[i] for i in used_equations],coordinates=coordinate_names,pool_columns=pools_in_order,
                        start=x,lower=lbx,upper=ubx,runtime=land_runtime,seconds=options.native_initialization_time_limit * (.5 if continuation else 1.),
                        output=output)
                    report['national_land_market']=land_report
                    logger.info('[MARKET-INIT] national land/commodity markets: %s',land_report)
                    if land_report['status']=='current_policy_candidate':
                        report['status']='national_land_candidate_pending_original_replay'
                        break
                limited_jac = _SparseJacobian(limited_g, ca)
                if full_resources:
                    # Both minimum and cancellation-safe FB have a numerical
                    # corner at zero rent/slack. Expanded and original AD can
                    # select different limiting directions there. The existing
                    # check admits this only on named, near-zero NCP rows; all
                    # ordinary/nonzero discrepancies still use original AD.
                    ncp_labels={label for label,_,_ in network.complementarity_pairs}
                    limited_jac.semismooth_complementarity_rows={int(k):stage_labels[int(j)]
                        for k,j in enumerate(used_equations)
                        if int(j)<len(stage_labels) and stage_labels[int(j)] in ncp_labels}
                mcp_step=getattr(model,'_diagnostic_linearized_resource_step',None)
                if mcp_step is not None and full_resources and stage=='log_supply_polishing':
                    ab=ca.vertcat(*[ca.vertcat(values[r.index],values[b.index])
                                   for _,r,b in network.complementarity_pairs])
                    mcp_values=ca.Function('resource_mcp_values',[coordinates_all],[ab])
                    mcp_jac=_SparseJacobian(mcp_values,ca)
                    ncp_start=len(residual_labels)-len(network.complementarity_pairs)
                    mcp_equations=(used_equations<ncp_start)|(used_equations>=len(residual_labels))
                else:mcp_step=None
                reduced_solver=getattr(model,'_diagnostic_reduced_root_solver',None)
                if reduced_solver is not None and stage=='log_supply_polishing':
                    solved_point,solver_report=reduced_solver(
                        residual=limited_g,jacobian=limited_jac,initial=x[:root_dimension].copy(),
                        lower=lbx[:root_dimension],upper=ubx[:root_dimension],
                        labels=stage_labels,used_equations=used_equations,logger=logger)
                    x[:root_dimension]=solved_point
                    report['reduced_root_solver']=solver_report
                damping = 1e-3
                nonmonotone_window=int(getattr(model,'_diagnostic_nonmonotone_window',5 if reduced_resource_search else 1))
                merit_window=deque(maxlen=nonmonotone_window)
                best_merit=math.inf;best_raw=None
                # Homotopy in the reduced residual only. Its Jacobian is unchanged.
                # Take two damped predictor steps, then solve the unshifted system.
                # PATH has its own continuation in the actual carbon price.
                donor_error = None
                if continuation and land_runtime is None:
                    donor_error = np.asarray(limited_g(x[:root_dimension])).ravel()
                    if not np.isfinite(donor_error).all():
                        report.update(status='nonfinite_donor_residual', starting_point_verified=False)
                        return
                    # Trade prices, source mass and pool volumes are dependent on the
                    # current domestic prices. Recompute them before taking Newton steps.
                    projected = project(x)
                    if np.all((lbx <= projected) & (projected <= ubx)):
                        trial_error = np.asarray(limited_g(projected)).ravel()
                        if np.linalg.norm(trial_error) < np.linalg.norm(donor_error):
                            report['continuation_trade_projection'] = dict(
                                before=float(abs(donor_error).max()), after=float(abs(trial_error).max()))
                            x, donor_error = projected, trial_error
                    report['continuation_fractions'] = []
                if nonmonotone_window>1:report['nonmonotone_memory']=nonmonotone_window
                for iteration in count():
                    raw=np.clip(x[:root_dimension],lbx[:root_dimension],ubx[:root_dimension])
                    if projected_resource:
                        raw=project(np.r_[raw,x[root_dimension:]])[:root_dimension]
                    if joint_bio_search and stage==primary_resource_stage:
                        # The full market prices each source in its original KKT rows. After
                        # output changes, retain its conditional origin assignment if it
                        # also improves the current joint price and quantity residual.
                        reassigned, assignment = feed_update(raw)
                        if assignment['reassigned_groups']:
                            old_error=np.asarray(limited_g(raw)).ravel()
                            new_error=np.asarray(limited_g(reassigned)).ravel()
                            if new_error@new_error<=old_error@old_error:
                                raw=reassigned
                                report['last_residue_reassignment']=dict(iteration=iteration,**assignment)
                    x[:root_dimension]=raw;error=np.asarray(limited_g(raw)).ravel()
                    offset = 0.
                    fraction = 1.
                    if donor_error is not None and iteration <= 2:
                        fraction = (.5, .75, 1.)[iteration]
                        report['continuation_fractions'].append(fraction)
                        offset = (1. - fraction) * donor_error
                        error = error - offset
                        merit_window.clear()
                        best_merit, best_raw = math.inf, None
                    maximum=float(abs(error).max(initial=0.));merit=float(error@error)/2.
                    merit_window.append(merit);merit_reference=max(merit_window)
                    if merit<best_merit:best_merit,best_raw=merit,raw.copy()
                    record=dict(stage=stage,method='bounded_linearized_market_step',iteration=iteration,
                        maximum_market_residual=maximum,merit=merit,seconds=time.monotonic()-started)
                    if donor_error is not None:
                        record['target_fraction'] = fraction
                    raw_largest=int(used_equations[np.argmax(abs(error))])
                    record['largest_residual_equation']=(stage_labels[raw_largest] if raw_largest<len(stage_labels) else f'pool_projection[{raw_largest-len(stage_labels)}]')
                    report['history'].append(record)
                    logger.info('[MARKET-INIT] raw Newton %s iter=%s max=%.6g merit=%.6g',stage,iteration,maximum,merit)
                    if maximum<1e-12:
                        if fraction < 1.:
                            continue
                        report['status']='market_closed';break
                    if budget_exhausted(merit):
                        break
                    jac=limited_jac(raw,limited_g(raw)).tocsr()
                    if projected_resource:
                        jac=(jac@project(np.r_[raw,x[root_dimension:]],derivative=True)[:root_dimension,:root_dimension]).tocsr()
                    jac.eliminate_zeros()
                    step_direction=None
                    if mcp_step is not None and maximum>1e-5:
                        ab=np.asarray(mcp_values(raw)).ravel()
                        step_direction=mcp_step(raw=raw,error=error,jacobian=jac,
                            complementarity=ab,complementarity_jacobian=mcp_jac(raw,ab),
                            equation_mask=mcp_equations,lower=lbx[:root_dimension],upper=ubx[:root_dimension],
                            coordinate_names=coordinate_names,record=record)
                    if step_direction is not None:
                        live=np.arange(root_dimension);reduced=jac.tocsc()
                    else:
                        live=np.flatnonzero(np.asarray(abs(jac).sum(axis=0)).ravel()>0.)
                        reduced=jac[:,live].tocsc()
                        inverse_norm=1./np.maximum(np.sqrt(np.asarray(reduced.power(2).sum(axis=0)).ravel()),1e-30)
                        if full_resources:
                            # Flat, slack physical directions can have roundoff-sized
                            # Jacobian columns. Unit-normalizing those columns caused
                            # trillion-unit allocation steps. Cap the preconditioner
                            # at the current coordinate scale; this changes only the
                            # numerical step metric, never native variable bounds.
                            coordinate_scale=np.maximum(1.,abs(raw[live]))
                            # The flat-direction safeguard belongs to physical
                            # allocation/land multipliers. Market prices, bounded
                            # processing outputs and feed scarcity coordinates use
                            # their ordinary column norm, as in the feed-only root.
                            # Capping those too made valid small market derivatives
                            # produce thousands of tiny steps in the full network.
                            physical=np.array([col in physical_coordinates for col in live])
                            capped=physical&(inverse_norm>coordinate_scale)
                            record['flat_column_scaling_capped']=int(capped.sum())
                            if not getattr(model,'_diagnostic_physical_trust_region',False):
                                inverse_norm[capped]=coordinate_scale[capped]
                        scaled=(reduced@sparse.diags(inverse_norm)).tocsc()
                        logarithmic={coordinates[i] for i in price_ids if i not in zero_price_ids}|{k for _,wp,wm,_,_ in projection_info for k in (wp,wm)}
                        lo=lbx[:root_dimension][live]-raw[live];hi=ubx[:root_dimension][live]-raw[live]
                        for k,col in enumerate(live):
                            if col in logarithmic:lo[k]=max(lo[k],-1.);hi[k]=min(hi[k],1.)
                            if (full_resources and col in physical_coordinates
                                    and getattr(model,'_diagnostic_physical_trust_region',False)):
                                # Bound the actual local move instead of suppressing
                                # real small derivatives in the least-squares metric.
                                # These are step limits only, not native model bounds.
                                radius=max(1.,abs(raw[col]))
                                lo[k]=max(lo[k],-radius);hi[k]=min(hi[k],radius)
                        if full_resources and getattr(model,'_diagnostic_physical_trust_region',False):
                            report['physical_step_metric']='column_norm_with_relative_local_bounds'
                        linear_started=time.monotonic()
                        step_direction=None
                        if maximum < 1e-4 or projected_resource:
                            # Barrier QPs have an absolute precision floor near a
                            # zero-price face. A scaled minimum-norm correction
                            # resolves dependent rent directions without inverting
                            # a singular square Jacobian.
                            # Respect the same adaptive regularization as the
                            # bounded QP. Ignoring damping here repeats long Newton
                            # directions after backtracking has already rejected them.
                            # Apply this metric to the full physical-allocation root;
                            # the established market/feed-only zero-price polishing
                            # keeps its unregularized minimum-norm correction.
                            correction = lsmr(scaled, -error, damp=math.sqrt(damping) if full_resources else 0.,
                                              atol=1e-8 if projected_resource else 1e-14,
                                              btol=1e-8 if projected_resource else 1e-14,
                                              maxiter=300 if projected_resource else max(500, min(10000, scaled.shape[1])))
                            step_direction = np.clip(inverse_norm*correction[0], lo, hi)
                            record.update(polishing='scaled_minimum_norm', linear_iterations=int(correction[2]),
                                linear_seconds=time.monotonic()-linear_started,
                                linear_residual=float(np.linalg.norm(reduced@step_direction+error)))
                            # Clipping an unconstrained Newton step can destroy
                            # descent. Resolve the actual bounded subproblem when
                            # clipping/weak directions leave most of its residual.
                            descent=float(error@(reduced@step_direction))
                            record['linearized_directional_derivative']=descent
                            if ((projected_resource and descent>=-1e-12*max(1.,float(error@error)))
                                    or (not projected_resource and record['linear_residual']>.1*np.linalg.norm(error))):
                                step_direction=None
                        if step_direction is None:
                            # Normalize every local residual to order one.
                            # Rescaling delta and the full quadratic objective
                            # by the same positive unit preserves its minimizer,
                            # while avoiding an absolute QP accuracy floor.
                            step_unit=maximum
                            qp=gp.Model('bounded_market_newton_step');qp.Params.OutputFlag=0;qp.Params.Threads=1
                            qp.Params.Method=2;qp.Params.BarConvTol=1e-10;qp.Params.TimeLimit=30.
                            # Zero is feasible for this step and costs ||error/unit||^2/2.
                            # With positive damping, an improving minimizer cannot have
                            # ||delta|| > ||error/unit||/sqrt(damping). This exact bound
                            # removes huge scaled native bounds without excluding the
                            # bounded least-squares optimum or changing model domains.
                            radius=float(np.linalg.norm(error/step_unit)/math.sqrt(damping))
                            delta=qp.addMVar(len(live),lb=np.maximum(lo/(step_unit*inverse_norm),-radius),ub=np.minimum(hi/(step_unit*inverse_norm),radius))
                            record['qp_objective_improvement_radius']=radius
                            errors=qp.addMVar(len(error),lb=-gp.GRB.INFINITY)
                            qp.addConstr(errors==scaled@delta+error/step_unit)
                            record['damping'] = damping
                            qp.setObjective(.5*(errors@errors)+.5*damping*(delta@delta))
                            qp.optimize()
                            # A numeric barrier failure is not physical infeasibility:
                            # this convex step always admits delta=0. Retry the exact
                            # same QP once with dual simplex, retaining its first status.
                            if qp.Status==gp.GRB.NUMERIC and qp.SolCount==0:
                                record['qp_numeric_retry']=dict(first_status=int(qp.Status),method='dual_simplex',time_limit_seconds=30.)
                                if output:
                                    qp.write(str(output/f'qp_numeric_{stage}_{iteration}.mps'))
                                qp.reset();qp.Params.Method=1;qp.Params.TimeLimit=30.
                                qp.optimize()
                                record['qp_numeric_retry']['retry_status']=int(qp.Status)
                            if projected_resource and qp.Status==gp.GRB.TIME_LIMIT and qp.SolCount==0:
                                record['qp_budget_extension']=dict(first_status=int(qp.Status),initial_seconds=30.,extended_seconds=120.)
                                qp.Params.TimeLimit=120.
                                qp.optimize()
                                record['qp_budget_extension']['final_status']=int(qp.Status)
                            if full_resources and qp.Status in {gp.GRB.NUMERIC,gp.GRB.TIME_LIMIT,gp.GRB.INF_OR_UNBD} and qp.SolCount==0:
                                # A zero step is feasible here, including when a numeric
                                # retry reports INF_OR_UNBD. A tiny regularizer can
                                # leave the Newton QP numerically singular even after
                                # a method retry. Retain the current nonlinear point
                                # and retry this numerical step once with stronger
                                # regularization; original model rows/bounds stay fixed.
                                previous_damping=damping
                                damping=min(1e4,max(1e-3,4.*damping))
                                record['qp_regularized_retry']=dict(first_status=int(qp.Status),
                                    previous_damping=previous_damping,new_damping=damping,
                                    method='barrier',time_limit_seconds=120.,retained_nonlinear_point=True)
                                retry_radius=float(np.linalg.norm(error/step_unit)/math.sqrt(damping))
                                delta.LB=np.maximum(delta.LB,-retry_radius)
                                delta.UB=np.minimum(delta.UB,retry_radius)
                                qp.setObjective(.5*(errors@errors)+.5*damping*(delta@delta))
                                qp.reset();qp.Params.Method=2;qp.Params.TimeLimit=120.
                                qp.optimize()
                                record['qp_regularized_retry'].update(final_status=int(qp.Status),solutions=int(qp.SolCount))
                            record.update(matrix_shape=list(reduced.shape),linear_seconds=time.monotonic()-linear_started,qp_status=qp.Status,qp_solutions=qp.SolCount)
                            if qp.SolCount==0:
                                report['status']='bounded_newton_step_has_no_solution'
                                if output:
                                    qp.write(str(output/'failed_bounded_market_step.mps'))
                                    sparse.save_npz(output/'failed_bounded_market_jacobian.npz',scaled)
                                    np.savez(output/'failed_bounded_market_step.npz',error=error/step_unit,lo=delta.LB,hi=delta.UB,damping=damping)
                                qp.dispose();break
                            step_direction=step_unit*inverse_norm*delta.X
                            if step_unit!=1.:record['polishing']='bounded_rescaled_linearized_market_step'
                            record['linear_residual']=float(np.linalg.norm(reduced@step_direction+error));qp.dispose()
                    if not np.isfinite(step_direction).all():
                        report['status']='nonfinite_bounded_newton_step';break
                    direction=np.zeros(root_dimension);direction[live]=step_direction
                    step=1.;accepted=False
                    for backtrack in range(30):
                        trial=np.clip(raw+step*direction,lbx[:root_dimension],ubx[:root_dimension])
                        if projected_resource:
                            trial=project(np.r_[trial,x[root_dimension:]])[:root_dimension]
                        trial_error=np.asarray(limited_g(trial)).ravel() - offset
                        trial_merit=float(trial_error@trial_error)/2.
                        projected_bounds_ok=(not projected_resource or
                            (np.all(trial>=lbx[:root_dimension]-1e-10) and np.all(trial<=ubx[:root_dimension]+1e-10)))
                        # A finite nonmonotone window can cross a kink without
                        # weakening any final equation/bound acceptance test.
                        # Preserve the best point if this diagnostic search stops.
                        decrease=(1e-4*step*max(0.,-float(error@(reduced@step_direction)))
                                  if nonmonotone_window>1 else 0.)
                        if projected_bounds_ok and np.isfinite(trial_merit) and trial_merit<merit_reference-decrease:
                            x[:root_dimension]=trial;accepted=True;break
                        step*=.5
                    predicted_error=error+step*(reduced@step_direction)
                    predicted_reduction=merit_reference-float(predicted_error@predicted_error)/2.
                    ratio=(merit_reference-trial_merit)/predicted_reduction if predicted_reduction>0. else 0.
                    if nonmonotone_window>1:record['nonmonotone_merit_reference']=merit_reference
                    record.update(accepted=accepted,step=step,backtracks=backtrack,
                        actual_predicted_reduction_ratio=ratio,
                        largest_step_coordinate=coordinate_names[live[int(np.argmax(abs(step_direction)))]],
                        largest_step_direction=float(step_direction[np.argmax(abs(step_direction))]))
                    if step<.25 or ratio<.25:
                        damping=min(1e4,4.*damping)
                    elif step==1. and ratio>.75:
                        damping=max(1e-14,.33*damping)
                    if output:
                        np.save(output/'market_initialization_coordinates.npy',x)
                        (output/'market_initialization.json').write_text(json.dumps(report,indent=2))
                    if not accepted:
                        report['status']='raw_newton_line_search_stalled';break
                if nonmonotone_window>1 and report['status']!='market_closed' and best_raw is not None:
                    x[:root_dimension]=best_raw
                    if output:np.save(output/'market_initialization_coordinates.npy',x)
                    report['retained_best_nonmonotone_merit']=best_merit

        else:
            newton()

            # A price on its bound can block a Newton direction for every country.
            # The bounded trust-region method handles those active coordinates without
            # reducing the whole step to zero. It searches the same market equations.
            if report['status'] in {'newton_stalled', 'line_search_stalled', 'singular_market_jacobian'}:
                base = x.copy()

                def trust_residual(trial):
                    point = base.copy(); point[columns] = trial; point = project(point)
                    value = np.asarray(residual(point)).ravel()
                    maximum = float(abs(value).max(initial=0.))
                    report['history'].append(dict(stage=stage, method='bounded_trust_region', accepted=False, maximum_market_residual=maximum,
                                                  merit=float(value @ value)/2.,seconds=time.monotonic() - started))
                    logger.info('[MARKET-INIT] trust_region max_residual=%.4g', maximum)
                    return value

                def trust_jacobian(trial):
                    point = base.copy(); point[columns] = trial; point = project(point)
                    return (jacobian(point, residual(point)) @ project(point, derivative=True))[:, columns].tocsr()

                def stop_trust(intermediate_result):
                    point = base.copy(); point[columns] = intermediate_result.x; point = project(point)
                    report['history'].append(dict(stage=stage,method='bounded_trust_region_accepted',accepted=True,
                        maximum_market_residual=float(abs(intermediate_result.fun).max(initial=0.)),
                        merit=float(intermediate_result.fun @ intermediate_result.fun)/2.,seconds=time.monotonic()-started))
                    if output:
                        np.save(output / 'market_initialization_coordinates.npy', point)
                        (output / 'market_initialization.json').write_text(json.dumps(report, indent=2))
                    # A modest residual is sufficient to return to the fast sparse
                    # Newton root. StopIteration is scipy's documented callback stop;
                    # its returned point is retained for polishing or diagnosis.
                    if (abs(intermediate_result.fun).max(initial=0.) < .02 or
                            budget_exhausted(float(intermediate_result.fun @ intermediate_result.fun)/2.)):
                        raise StopIteration

                result = least_squares(trust_residual, x[columns], jac=trust_jacobian,
                                       bounds=(lbx[columns], ubx[columns]), method='trf', tr_solver='lsmr',
                                       # The callback enforces the configured wall budget.
                                       # A small fixed evaluation cap stopped the global
                                       # deep case while it still had time and progress.
                                       x_scale='jac', max_nfev=1000, ftol=1e-12, xtol=1e-12, gtol=1e-12,
                                       tr_options={'atol': 1e-8, 'btol': 1e-8, 'maxiter': 200}, callback=stop_trust)
                x[columns] = result.x; x = project(x)
                report['trust_region_message'] = result.message
                report['status'] = 'market_closed' if abs(result.fun).max(initial=0.) < 1e-12 else 'trust_region_not_closed'
                if report['status'] != 'market_closed' and abs(result.fun).max(initial=0.) < .02:
                    newton()

        report.setdefault('root_stages', []).append(dict(stage=stage,status=report['status'],seconds=time.monotonic()-started))
        if stage=='feed_before_full_resources' and report['status']=='market_closed':
            candidate,allocation=allocate_at_fixed_market(allow_full=True,label='feed_first')
            product=max((abs(candidate[r.index]*candidate[q.index]) for _,r,q in network.complementarity_pairs),default=0.)
            allocation['full_complementarity_max_product']=float(product)
            report['feed_first_physical_allocation']=allocation
            if allocation['status']=='market_closed' and product<=1e-9:
                report['full_physical_start_from_current_feed_market']=True
                break
            # Keep the current prices/feed returns, and any feasible affine
            # allocation. The full network now adjusts land/trade scarcity.
        if stage==feedback.get('mode') and residue_feedback and options.nonlinear:
            if report['status']=='market_closed':break
            if (report['status']=='equivalent_resource_stage_budget'
                    or (resource_minimum and report['status'] in {'raw_newton_line_search_stalled','initialization_budget'})
                    or (report['status']=='raw_newton_line_search_stalled' and maximum<1e-3)):
                report['equivalent_supply_polishing_started']=True
                logger.info('[MARKET-INIT] retained resource point enters equivalent log-supply equations')
                continue
        if (full_resources and stage in {'market_without_residue_rents','feed_before_full_resources'}
                and report['status'] != 'market_closed' and report['status'] != 'initialization_budget'):
            # These reduced systems only provide an initial point. Resource
            # scarcity can change prices/production enough to make their roots
            # unavailable even when the complete physical system is feasible.
            # Retain the failed prepass point and its explicit status, then try
            # the next equation stage; only the full original replay may accept.
            report['root_stages'][-1]['continued_to_full_system']=True
            logger.info('[MARKET-INIT] provisional stage=%s status=%s; retain point and continue full resource initialization',stage,report['status'])
            continue
        if resource_minimum and stage==primary_resource_stage:
            if report['status']=='market_closed':break
            if report['status'] in {'initialization_budget','raw_newton_line_search_stalled','minimum_map_progress_stalled'}:
                logger.info('[MARKET-INIT] minimum-map search stopped (%s); retain state for one equivalent-map continuation',report['status'])
                continue
        if report['status'] != 'market_closed':
            break
    residual = final_residual

    if residue_feedback and report['status']=='market_closed':
        # A strictly slack resource has zero scarcity rent in the original
        # complementarity system. The scaled root can leave tiny signed rents;
        # restore that exact branch only within the native feasibility tolerance.
        # Reconstruct dependents, then replay all original rows, bounds and native
        # expressions below. No physical limit or acceptance threshold changes.
        before=np.asarray(reconstruction(x)).ravel()
        rent_positions={rent.index:rent_offset+k for k,rent in enumerate(rents)}
        rent_positions.update({lower.index:rent_positions[upper] for upper,lower in paired_bound_rents.items()})
        zeroed=[];tolerance=float(model.Params.FeasibilityTol)
        for label,rent,slack in feedback['resource_network'].complementarity_pairs:
            if rent.index not in rent_positions:continue
            value=float(before[rent.index]);available=float(before[slack.index])
            if value!=0. and abs(value)<=tolerance and available>tolerance and lower[rent.index]<=0.<=upper[rent.index]:
                x[rent_positions[rent.index]]=0.
                zeroed.append(dict(variable=rent.VarName,before=value,after=0.,resource_slack=available,row=label))
        report['canonicalized_idle_resource_rents']=zeroed

    # Emission and cost definitions use this scenario's own reference accounts.
    # Transfer independent coordinates only and rebuild every dependent value.
    point=np.asarray(reconstruction(x)).ravel()
    # For an eligible coproduct, a very small cross-price elasticity can put
    # many positive quotes close to one in the power coordinate. Reconcile
    # small return discrepancies using the original monetary equation.
    quote_changes = []
    for key,item in surplus_items.items():
        price = item['price'].index
        row = row_index.get(f'net_resource_return{key}')
        if row is None or price not in coordinates or zero_price_powers[price] >= 1. or point[price] <= 0.:
            continue
        cash = matrix.getrow(row)
        terms = cash.data*point[cash.indices]
        error = math.fsum([*terms,-rhs[row]])
        if abs(error) <= 1e-9*max(1.,abs(rhs[row]),sum(abs(terms))):
            continue
        exact = point[price]-error/float(cash[0,price])
        if not (0. < exact <= upper[price] and abs(exact-point[price]) <=
                model.Params.FeasibilityTol*max(1.,abs(point[price]))):
            continue
        k = coordinates[price]
        trial = x.copy()
        trial[k] = (exact/reference_prices[price])**zero_price_powers[price]
        corrected = np.asarray(reconstruction(trial)).ravel()
        remaining = math.fsum([*(cash.data*corrected[cash.indices]),-rhs[row]])
        if abs(remaining) < abs(error):
            quote_changes.append(dict(variable=names[price],return_before=error,return_after=remaining))
            x,point = trial,corrected
    if quote_changes:
        report['positive_quote_return_corrections'] = quote_changes
    if report['status']=='market_closed':
        point,allocation_report=allocate_at_fixed_market()
        report.update(allocation_report)

    # A retained feasible point can reconstruct an SOS member as e.g. 1e-13
    # instead of exact zero. With a large partner this violates the absolute
    # product gate even though every original equation is accurate. Restore
    # the nearby exact zero face, then independently replay ALL original rows,
    # bounds and nonlinear expressions below. This repairs only this point;
    # it changes neither the model, the resource limit nor an audit tolerance.
    if residue_feedback:
        zeroed_members=[]
        zero_tolerance=min(float(model.Params.FeasibilityTol),1e-9)
        for label,rent,slack in feedback['resource_network'].complementarity_pairs:
            var=min((rent,slack),key=lambda v:abs(point[v.index]))
            value=float(point[var.index])
            if (0.<abs(value)<=zero_tolerance and lower[var.index]<=0.<=upper[var.index]):
                zeroed_members.append(dict(variable=var.VarName,before=value,after=0.,pair=label))
                point[var.index]=0.
        report['canonicalized_resource_point_members']=zeroed_members

    # Independent numeric tree replay, not the symbolic reconstruction used in
    # the root. The final native solve repeats its own physical-unit audit.
    def linear_errors(candidate):
        delta = np.asarray(matrix @ candidate) - rhs
        scale = np.maximum.reduce([np.ones(len(rhs)), abs(rhs), np.asarray(abs(matrix) @ abs(candidate))])
        error = np.where(senses == '=', abs(delta), np.maximum(np.where(senses == '<', delta, -delta), 0.))
        return error, scale

    from joint_product_surplus import marketed_sales_residuals
    violation, relative_scale = linear_errors(point)
    if land_candidate is not None and (np.any(violation > 1e-9 * relative_scale) or
            any(not r['passed'] for r in marketed_sales_residuals(cache,value=lambda var:point[var.index]))):
        # Projecting a complete native start down to price coordinates and back
        # can undo the last correction to a trade balance. Test the supplied
        # dependent quantities on this scenario's own rows before using them.
        supplied = np.fromiter((land_candidate[name] for name in names), dtype=float, count=len(names))
        if np.isfinite(supplied).all():
            original_error, original_scale = linear_errors(supplied)
            if (np.all(original_error <= 1e-9 * original_scale)
                    and all(r['passed'] for r in marketed_sales_residuals(cache,value=lambda var:supplied[var.index]))
                    and np.all(np.maximum(lower-supplied,supplied-upper) <= 1e-9*np.maximum(1.,abs(supplied)))):
                # Native SOS rows also cover market choices outside the land network.
                if not _sos_failures(model, supplied):
                    report['supplied_native_coordinates_replayed'] = dict(
                        reconstructed_linear_maximum=float((violation/relative_scale).max()),
                        supplied_linear_maximum=float((original_error/original_scale).max()),
                        maximum_absolute_projection_change=float(np.max(abs(point-supplied))))
                    point, violation, relative_scale = supplied, original_error, original_scale
    if full_resources and np.all(violation <= 1e-9 * relative_scale):
        trial, zero = _balance_rounded_bound_rents(
            point, matrix, rhs, rows, feedback['resource_network'], lower, upper, float(model.Params.FeasibilityTol))
        if zero:
            trial_error, trial_scale = linear_errors(trial)
            if np.all(trial_error <= 1e-9 * trial_scale):
                report['balanced_slack_bound_rents'] = {names[i]:float(point[i]) for i in zero}
                point, violation, relative_scale = trial, trial_error, trial_scale
    failed_rows = np.flatnonzero(violation > 1e-9 * relative_scale)
    # Woody energy-forest area is the sum of its cropland, grassland and other-land origins.
    # Recover that dependent total when these identities alone prevent the original linear replay.
    if len(failed_rows) and all(rows[j].startswith('bioenergy_plantation_area[') for j in failed_rows):
        area_ids = {area.index for area in dedicated['area'].values()}
        positions = {i:k for k,i in enumerate(rest,start=len(z0))}
        candidate = point.copy()
        changes = {}
        for j in failed_rows:
            row = matrix.getrow(j)
            area, = (i for i in row.indices if i in area_ids)
            source_sum = math.fsum(-a * point[i] for i,a in zip(row.indices,row.data) if i != area)
            total = (rhs[j] + source_sum) / row[0,area]
            if area in positions and lower[area] <= total <= upper[area]:
                candidate[area] = total
                changes[area] = float(total - point[area])
        next_error, next_scale = linear_errors(candidate)
        if changes and np.all(next_error <= 1e-9 * next_scale):
            point, violation, relative_scale = candidate, next_error, next_scale
            for i in changes:
                x[positions[i]] = point[i]
            report['energy_forest_area_corrections_ha'] = {names[i]:change * float(cache['land_scale'])
                for i,change in changes.items()}
    bound = np.maximum.reduce([np.zeros(len(point)), lower - point, point - upper]) / np.maximum(1., abs(point))
    native_error = [abs(point[i] - _native_expression(ops, data, ch, point, math)) / max(1., abs(point[i])) for i, ops, data, ch in native]
    complementarity_error = (max((abs(point[rent.index]*point[slack.index])
        for _,rent,slack in feedback['resource_network'].complementarity_pairs),default=0.) if residue_feedback else 0.)
    from response_nonlinear import ces_original_residuals
    ces_rows = ces_original_residuals(model, options, value=lambda var: float(point[var.index]))
    failed_ces = [row for row in ces_rows if not row['passed']]
    if failed_ces:
        report['failed_original_ces'] = sorted(failed_ces, key=lambda row: row['normalized_residual'], reverse=True)[:20]
    from joint_product_surplus import audit_primary_surplus
    surplus_rows = audit_primary_surplus(cache.get('primary_product_surplus', {}), options,
        value=lambda var:float(point[var.index]))
    surplus_rows.extend(marketed_sales_residuals(cache, value=lambda var:float(point[var.index])))
    report['primary_surplus_equations_passed'] = all(row['passed'] for row in surplus_rows)
    report.update(linear_max_relative_violation=float((violation / relative_scale).max(initial=0.)),
                  bound_max_relative_violation=float(bound.max(initial=0.)), native_max_relative_violation=max(native_error, default=0.),
                  ces_equations_passed=not failed_ces,
                  residue_complementarity_max_residual=float(complementarity_error),
                  residue_price_equations=len(rents),
                  native_equations=len(native), linear_constraints=len(rows), variable_count=len(names),
                  seconds=time.monotonic() - started)
    # Numerical search termination is not a physical feasibility test.
    # The full original replay below is authoritative; retain the search stop
    # reason even if a precision-limited step already satisfies every gate.
    retirement_overlap = max((min(abs(point[extra.index]),abs(point[growth.index]))
        for extra,growth,*_ in cache.get('forest_target_sources',{}).values() if extra is not None),default=0.)
    if cache.get('forest_target_sources'):
        report['maximum_retirement_sos_overlap'] = float(retirement_overlap)
    for pair,(ra,rb) in exclusive.items():
        a,b = (point[index[name]] for name in pair)
        for left,right in ((a,point[ra.index]),(b,point[rb.index]),(point[ra.index],point[rb.index])):
            retirement_overlap=max(retirement_overlap,min(abs(left),abs(right)))
            complementarity_error=max(complementarity_error,abs(left*right))
    if exclusive:
        report['maximum_retirement_price_sos_overlap'] = float(retirement_overlap)
        report['residue_complementarity_max_residual'] = float(complementarity_error)
    if start is not None:
        report['sos_failures'] = _sos_failures(model, point)
    passed = (np.isfinite(point).all() and retirement_overlap <= 1e-9
              and not report.get('sos_failures') and np.isfinite(native_error).all()
              and (not report.get('continuation_fractions') or report['continuation_fractions'][-1] == 1.)
              and report['linear_max_relative_violation'] <= 1e-9
              and report['bound_max_relative_violation'] <= 1e-9
              and report['native_max_relative_violation'] <= 1e-9 and report['ces_equations_passed']
              and complementarity_error <= 1e-9 and report['primary_surplus_equations_passed'])
    if passed and report['status']!='market_closed':
        report['numerical_search_stop_status']=report['status']
        report['status']='original_equations_verified'
    report['starting_point_verified'] = bool(passed)
    if not passed and (start is None or start.level == 4) and cache.get('land_accounting_options',{}).get('nonmarket_feed',{}).get('match_residues'):
        # A trial diet needs the same point's domestic and import quotes and source mass,
        # as well as its harvest and residue use. The solver decides acceptance separately.
        if np.isfinite(point).all():
            cache['residue_feed_trial_coordinates'] = dict(zip(names,point,strict=True))
        else:
            report['unavailable_residue_feed_trial'] = 'nonfinite_initial_market_coordinates'

    if output:
        import pandas as pd
        pd.DataFrame(dict(variable=names, value=point)).to_csv(output / 'market_initialization_point.csv', index=False)
        pd.DataFrame(dict(equation=residual_labels,residual=np.asarray(residual(x)).ravel())).to_csv(
            output / 'market_initialization_market_residuals.csv',index=False)
        pd.DataFrame(dict(constraint=rows, absolute_violation=violation, relative_violation=violation / relative_scale)).sort_values(
            'relative_violation', ascending=False).head(100).to_csv(output / 'market_initialization_violations.csv', index=False)
    if passed:
        model.setAttr('Start', variables, point.tolist())
        state['verified_initial_point'] = dict(zip(names, map(float, point)))
        logger.info('[MARKET-INIT] verified starting point; original native optimization and acceptance still required')
