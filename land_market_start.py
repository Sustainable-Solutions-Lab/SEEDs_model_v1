"""Numerical starting points and conditional allocation for the land market."""
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Iterator
from zipfile import BadZipFile

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class MarketStart:
    level: int
    values: np.ndarray | None = None
    fingerprint: str | None = None
    sha256: str | None = None
    distance: float | None = None

    def receipt(self) -> dict:
        method = {1: 'exact', 2: 'compatible', 3: 'continuation', 4: 'cold'}[self.level]
        return dict(level=self.level, method=method, source_fingerprint=self.fingerprint,
                    sha256=self.sha256, scaled_distance=self.distance)


def land_market_starts(directory: Path, fingerprint: str, names: list[str], model,
                       report: dict, *, prices: dict | None = None,
                       allow_nearby: bool = True) -> Iterator[MarketStart]:
    """Only the caller's full native replay may install a Start. No output directory is read."""
    order = hashlib.sha256('\n'.join(names).encode()).hexdigest()
    report.update(initial_model_fingerprint=fingerprint, variable_order_sha256=order)
    if prices is not None:
        from priced_market_starts import select_priced_start
        point, selection = select_priced_start(directory, fingerprint, names, prices,
                                                allow_nearby=allow_nearby)
        report['priced_land_start'] = selection
        if point is not None:
            start = MarketStart(1 if selection['selection'] == 'exact' else 2,
                                np.array([point[n] for n in names]), selection['fingerprint'],
                                selection['sha256'])
            if selection['price_fraction'] == 1.:
                yield start
            if allow_nearby:
                yield replace(start, level=3)
        yield MarketStart(4)
        return

    # Zero-carbon cases can have the same variable order as a priced policy.
    # Keep the two input families separate, including on a fingerprint miss.
    catalog = directory / 'priced_starts.json'
    priced = set(json.loads(catalog.read_text(encoding='utf-8'))) if catalog.is_file() else set()
    rejected = report['skipped_starts'] = []
    files = [p for p in directory.glob('*.npz') if re.fullmatch('[0-9a-f]{8}', p.stem)
             and p.stem not in priced]
    files.sort(key=lambda p: (p.stem != fingerprint, p.name))
    seen = set()
    candidates = []
    matrix = None
    for path in files:
        raw = path.read_bytes()
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                if str(data['name_sha256']) != order:
                    rejected.append(dict(file=path.name, reason='variable_order'))
                    continue
                key = data['fingerprint'].item()
                if not isinstance(key, int) or f'{key & 0xffffffff:08x}' != path.stem:
                    raise ValueError('stored fingerprint differs from file name')
                values = data['value']
                if (values.shape != (len(names),) or values.dtype.kind not in 'fiu'
                        or not np.isfinite(values).all()):
                    raise ValueError('invalid coordinate count, type or values')
        except (BadZipFile, EOFError, KeyError, ValueError) as exc:
            rejected.append(dict(file=path.name, reason=f'{type(exc).__name__}: {exc}'))
            continue
        values = values.astype(float, copy=False)
        vector_digest = hashlib.sha256(values.tobytes()).digest()
        if vector_digest in seen:
            rejected.append(dict(file=path.name, reason='duplicate_coordinates'))
            continue
        seen.add(vector_digest)
        candidate = MarketStart(1 if path.stem == fingerprint else 2, values, path.stem,
                                hashlib.sha256(raw).hexdigest())
        if candidate.level == 1:
            yield candidate

        # Rank by violations on this model, not by names, file dates or fingerprint distance.
        # This inexpensive screen cannot certify nonlinear equations or SOS constraints.
        if matrix is None:
            matrix = model.getA().tocsr()
            rhs, senses = np.asarray(model.RHS), np.asarray(model.Sense)
            lower, upper = np.asarray(model.LB), np.asarray(model.UB)
        delta = matrix @ values - rhs
        scale = np.maximum(np.maximum(1., abs(rhs)), abs(matrix) @ abs(values))
        error = np.where(senses == '=', abs(delta), np.where(senses == '<', delta, -delta))
        bounds = np.maximum(lower - values, values - upper) / np.maximum(1., abs(values))
        distance = max(float((error / scale).max(initial=0.)), float(bounds.max(initial=0.)))
        if np.isfinite(distance):
            candidates.append(replace(candidate, distance=distance))
        else:
            rejected.append(dict(file=path.name, reason='nonfinite_distance'))
    candidates.sort(key=lambda c: c.distance)
    for candidate in candidates:
        if candidate.level == 2 and candidate.distance <= 1e-9:
            yield candidate
    if candidates and allow_nearby:
        yield replace(candidates[0], level=3)
    yield MarketStart(4)


class ResidueOriginAllocation:
    """Reassign existing domestic straw across admissible feed origins at a given market point."""
    def __init__(self, model, matrix, rows, names):
        ids = np.flatnonzero([n.startswith('residue_feed_origin[') for n in names])
        source = np.flatnonzero([r.startswith('feed_source_available[') for r in rows])
        source = source[matrix[source][:, ids].getnnz(axis=1) > 0]
        incidence = matrix[source][:,ids].astype(bool)
        count, label = connected_components(bmat([[None, incidence],[incidence.T,None]],format='csr'),directed=False)
        lower, upper = np.asarray(model.LB), np.asarray(model.UB)
        rhs, senses = np.asarray(model.RHS), np.asarray(model.Sense)
        self.groups = []
        for k in range(count):
            idx = ids[label[len(source):] == k]
            selected = source[label[:len(source)] == k]
            if not len(selected):
                continue
            block = matrix[selected]
            a = block[:,idx]
            bounds = [(lower[i], None if upper[i] >= 1e29 else upper[i]) for i in idx]
            eq = senses[selected] == '='
            sign = np.where(senses[selected] == '>', -1., 1.)
            self.groups.append((idx, selected, block, a, bounds, eq, sign, rhs[selected]))

    def assign(self, point):
        """Return only feasible repairs. Other groups retain their point and an explicit LP status."""
        changes, failed = {}, []
        solved = 0
        for idx, selected, block, a, bounds, eq, sign, rhs in self.groups:
            delta = np.asarray(block@point-rhs)
            error = np.where(eq, abs(delta), np.maximum(0., sign*delta))
            if error.max() <= 1e-10:
                continue
            needed = a@point[idx]-delta
            result = linprog(np.ones(len(idx)), A_eq=a[eq], b_eq=needed[eq],
                A_ub=a[~eq].multiply(sign[~eq,None]), b_ub=sign[~eq]*needed[~eq],
                bounds=bounds, method='highs', options={'primal_feasibility_tolerance':1e-10})
            if not result.success:
                failed.append(dict(rows=selected.tolist(),status=int(result.status),message=result.message))
                continue
            changes.update(zip(idx,result.x))
            solved += 1
        return changes, dict(reassigned_groups=solved, unresolved_groups=failed, groups=len(self.groups))


def conditional_land_start(model, feedback, seed):
    """At the supplied output, solve the same physical resource LP used by the market KKT.

    Its primal and dual are only starting values. An infeasible trial output may occur
    during initialization, and the full native market then retains its original start.
    """
    network = feedback['resource_network']
    allocation = feedback['allocation_variables']
    units = feedback['allocation_currency_units']
    matrix = model.getA().tocsr()
    variables = model.getVars()
    rows = model.getConstrs()
    row_by_name = {r.ConstrName:r for r in rows}
    selected = [row_by_name[r['row']].index for r in network.audit]
    ids = [v.index for v in allocation if v.LB != v.UB]
    var_names = [variables[i].VarName for i in ids]
    scale = float(model._nzf_cache['land_scale'])
    costs = np.array([feedback['allocation_operating_costs'].get(n,0.)/scale for n in var_names])
    resource = matrix[selected]
    given = np.array([v.LB if v.LB==v.UB else seed.get(v.VarName,0.) for v in variables])
    given[ids] = 0.
    rhs = np.array([rows[j].RHS for j in selected]) - resource @ given
    A = resource[:,ids]
    senses = np.array([rows[j].Sense for j in selected])
    equality = senses=='='
    sign = np.where(senses=='>', -1., 1.)
    bounds = [(None if variables[i].LB < -1e29 else variables[i].LB,
               None if variables[i].UB > 1e29 else variables[i].UB) for i in ids]
    result = linprog(costs,A_ub=A[~equality].multiply(sign[~equality,None]),
        b_ub=sign[~equality]*rhs[~equality], A_eq=A[equality], b_eq=rhs[equality],
        bounds=bounds, method='highs', options={'primal_feasibility_tolerance':1e-9,
                                                'dual_feasibility_tolerance':1e-9})
    info=dict(status=int(result.status),message=result.message,rows=len(selected),allocations=len(ids))
    if not result.success:
        return seed, info
    point = dict(seed)
    point.update(zip(var_names,result.x))
    dual = np.zeros(len(selected))
    dual[equality] = -result.eqlin.marginals
    dual[~equality] = -result.ineqlin.marginals
    for entry, value in zip(network.audit,dual):
        point[entry['rent_name']] = value*scale/entry['rent_currency_per_original_unit']
    for k,name in enumerate(var_names):
        if name in network.lower_rents:
            point[network.lower_rents[name].VarName] = result.lower.marginals[k]*scale/units[name]
        if name in network.upper_rents:
            point[network.upper_rents[name].VarName] = -result.upper.marginals[k]*scale/units[name]
    info['annual_operating_cost_at_trial_output'] = result.fun*scale
    return point, info
