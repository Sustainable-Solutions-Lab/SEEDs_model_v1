"""Country operating optima and independent continuous bounds for forest retirement choices."""
from dataclasses import dataclass
from itertools import product
import math
import re

import gurobipy as gp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from retirement_dual_bounds import finite_box_dual, finite_resource_bounds


@dataclass
class RetirementFaces:
    lower: list
    upper: list
    binding: list
    certificates: list
    allocation: sparse.csr_matrix
    equalities: sparse.csr_matrix
    target: np.ndarray
    inequalities: sparse.csr_matrix
    bounds: np.ndarray
    weights: np.ndarray
    implied_endpoints: list
    physical_box: np.ndarray

    def lower_bound(self, objective, intercept, previous_limits, seconds):
        """Relax the national branch indicators to mixing weights and verify a dual land bound."""
        coefficients = np.asarray(self.allocation.T @ objective).ravel()
        inequalities = self.inequalities
        limits = np.zeros(inequalities.shape[0])
        if previous_limits:
            locks = sparse.csr_matrix(np.stack([row for row, _ in previous_limits]))
            inequalities = sparse.vstack((inequalities, locks @ self.allocation), format='csr')
            limits = np.r_[limits, [value for _, value in previous_limits]]
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            with gp.Model('continuous_country_retirement_hull', env=env) as lp:
                lp.Params.Threads = 2
                lp.Params.TimeLimit = seconds
                lp.Params.Method = 1
                lp.Params.NumericFocus = 2
                lp.Params.FeasibilityTol = lp.Params.OptimalityTol = 1e-9
                y = lp.addMVar(len(coefficients), lb=self.bounds[:, 0], ub=self.bounds[:, 1],
                               obj=coefficients)
                equal = lp.addMConstr(self.equalities, y, '=', self.target)
                below = lp.addMConstr(inequalities, y, '<', limits)
                lp.optimize()
                initial_status = int(lp.Status)
                if initial_status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD) and lp.Runtime < seconds:
                    # The presolver can discard nearly dependent scaled country rows. Recheck
                    # the identical hull directly before treating it as physically infeasible.
                    remaining = seconds - lp.Runtime
                    lp.reset()
                    lp.Params.Presolve = 0
                    lp.Params.TimeLimit = remaining
                    lp.optimize()
                if lp.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f'Country retirement hull has no verified continuous optimum, status {lp.Status}')
                de, di = equal.Pi, below.Pi
                low, high = np.maximum(y.RC, 0.), np.minimum(y.RC, 0.)
                stationarity = coefficients - self.equalities.T @ de - inequalities.T @ di - low - high
                if max(abs(stationarity), default=0.) > 1e-8 or max(di, default=0.) > 1e-8:
                    raise RuntimeError('Country retirement hull dual fails its signed stationarity equations')
                left, right = self.bounds.T
                finite_left, finite_right = np.isfinite(left), np.isfinite(right)
                if max(low[~finite_left], default=0.) > 1e-8 or min(high[~finite_right], default=0.) < -1e-8:
                    raise RuntimeError('Country retirement hull dual prices an unbounded variable')
                bound = math.fsum([intercept, *(de*self.target), *(di*limits),
                    *(low[finite_left]*left[finite_left]), *(high[finite_right]*right[finite_right])])
                explicit = finite_box_dual(coefficients,(self.equalities,inequalities),(self.target,limits),
                    (de,np.minimum(di,0.)),self.physical_box,intercept=intercept)
                if not np.isfinite(explicit):
                    raise RuntimeError('Country retirement hull has no finite directional dual bound')
                record = dict(lower=explicit, original_numeric_dual=bound, outward_correction=bound-explicit,
                    implied_physical_endpoints=len(self.implied_endpoints),primal=intercept+lp.ObjVal,
                    dual_stationarity=float(max(abs(stationarity), default=0.)),
                    country_accounts=len(self.certificates), country_modes=len(self.weights),
                    variables=lp.NumVars, rows=lp.NumConstrs)
                if initial_status != gp.GRB.OPTIMAL:
                    record['direct_lp_recheck'] = dict(initial_status=initial_status, status=int(lp.Status),
                                                      presolve=0, budget_seconds=remaining)
                return explicit, record


def country_retirement_faces(matrix, target, senses, bounds, reference, costs, names, pairs, row_prices):
    """Disaggregate the fixed-output allocation after pricing its shared equality constraints.

    Conditional national allocation problems have at most the agricultural land-class
    retirement pairs actually present in that country. Their union includes every
    national choice. If one globally feasible reference lies on each national cheapest
    face, the sum of the national lower bounds is attainable at the observed shared
    rents. Every global cost minimizer therefore uses national operating optima.
    """
    matrix = matrix.tocsr()
    physical_box, implied = finite_resource_bounds(matrix,target,senses,bounds)
    if not np.isfinite(physical_box).all():
        return None, 'Some resource allocation directions have no implied physical bound'
    names = list(names)
    matched = [re.search(r"'(\d{3}),", name) for name in names]
    if not all(matched):
        return None, 'Allocation variable country unresolved'
    countries = np.array([match.group(1) for match in matched])
    national = []
    for row in range(matrix.shape[0]):
        sources = set(countries[matrix.indices[matrix.indptr[row]:matrix.indptr[row+1]]])
        national.append(next(iter(sources)) if len(sources) == 1 else None)
    national = np.array(national, dtype=object)
    shared = np.array([i for i, country in enumerate(national) if country is None], dtype=int)
    if np.any(senses[shared] != '='):
        return None, 'Shared country allocations include an inequality'
    # Adding shared equalities to the objective preserves every global comparison.
    local_cost = costs + np.asarray(matrix[shared].T @ row_prices[shared]).ravel()
    certificates, blocks, row_senses = [], [], []
    common = [[], [], []]
    quantity_indices, weight_indices, weight_countries = [], [], []
    settings = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
    for country_index, country in enumerate(sorted(set(countries))):
        ids = np.flatnonzero(countries == country)
        rows = np.flatnonzero(national == country)
        local = matrix[rows][:, ids].tocsr()
        which = {col:i for i,col in enumerate(ids)}
        local_pairs = [(which[i], which[j]) for i, j in pairs if i in which]
        equal = senses[rows] == '='
        signs = np.where(senses[rows][~equal] == '>', -1., 1.)
        c = local_cost[ids]
        unit = max(1., max(abs(c),default=0.))
        low, high = bounds[ids].T
        modes = []
        for pattern in product((0, 1), repeat=len(local_pairs)):
            limits = bounds[ids].copy()
            closed = [pair[side] for pair, side in zip(local_pairs, pattern)]
            limits[closed, :] = -reference[ids[closed], None]
            result = linprog(c/unit, A_eq=local[equal], b_eq=target[rows[equal]],
                A_ub=local[~equal].multiply(signs[:, None]), b_ub=target[rows[~equal]]*signs,
                bounds=limits, method='highs', options=settings)
            if result.status == 2:
                continue
            if not result.success:
                raise RuntimeError(f'Conditional national retirement for {country} {pattern}: {result.message}')
            de, di = result.eqlin.marginals, result.ineqlin.marginals
            ls, us = result.lower.marginals, result.upper.marginals
            residual = c/unit - local[equal].T@de - local[~equal].T@(di*signs) - ls - us
            if max(abs(residual),default=0.) > 1e-8:
                raise RuntimeError(f'Invalid national operating dual for {country} {pattern}')
            cash_margin = max(1e-6, 1e-12*unit)
            finite_l,finite_u=np.isfinite(limits[:,0]),np.isfinite(limits[:,1])
            dual=unit*math.fsum([*(de*target[rows[equal]]),*(di*signs*target[rows[~equal]]),
                *(ls[finite_l]*limits[finite_l,0]),*(us[finite_u]*limits[finite_u,1])])
            raw_dual=dual
            proved=np.maximum(limits[:,0],physical_box[ids,0]),np.minimum(limits[:,1],physical_box[ids,1])
            dual=finite_box_dual(c,(local[equal],local[~equal].multiply(signs[:,None])),
                (target[rows[equal]],target[rows[~equal]]*signs),(de,np.minimum(di,0.)),np.column_stack(proved),dual_unit=unit)
            local_lower = set(np.flatnonzero((ls*unit>cash_margin) & (low==limits[:,0])).tolist()) | set(closed)
            local_upper = set(np.flatnonzero((us*unit<-cash_margin) & (high==limits[:,1])).tolist())
            active = set(np.flatnonzero(~equal)[-di*unit>cash_margin].tolist())
            coords = [*map(abs, low[list(local_lower)]), *map(abs, high[list(local_upper)]),
                      *map(abs,target[rows[list(active)]])]
            modes.append(dict(pattern=pattern, cost=math.fsum(c*result.x), dual=dual, raw_dual=raw_dual, lower=local_lower,
                upper=local_upper, binding=active, reference_face_error=max([0., *coords]),
                reference_branch=all(abs(reference[ids[k]])<1e-9 for k in closed)))
        if not modes:
            return None, f'No local operating optimum for {country}'
        best = min(m['cost'] for m in modes)
        # Retain numerically indistinguishable branches, including exact country ties.
        allowed = [m for m in modes if m['dual'] <= best+1.]
        joint = [m for m in allowed if m['reference_branch']]
        if (not joint or abs(best) > 0.01 or min(m['reference_face_error'] for m in joint)>1e-8
                or any(abs(m['cost']-m['dual'])>0.01 for m in modes)):
            return None, f'The original market does not simultaneously attain national operating optima in {country}'
        for dest, key, index in zip(common,['lower','upper','binding'],[ids,ids,rows]):
            dest.extend(index[sorted(set.intersection(*(m[key] for m in allowed)))].tolist())
        certificates.append(dict(country=country,enumerated=2**len(local_pairs),feasible=len(modes),
            optimal_candidates=len(allowed),minimum=best,lower=min(m['dual'] for m in modes),
            reference_face_error=min(m['reference_face_error'] for m in joint),
            maximum_dual_outward_correction=max(m['raw_dual']-m['dual'] for m in modes),
            excluded_margin=min((m['dual']-best for m in modes if m['dual']>best+1.),default=None)))
        eye = sparse.eye(len(ids),format='csr')
        il = np.flatnonzero(np.isfinite(low) & (low>-1e20))
        iu = np.flatnonzero(np.isfinite(high) & (high<1e20))
        for mode in allowed:
            bind = sorted(mode['binding'])
            other = [i for i in range(len(rows)) if i not in mode['binding']]
            lb, ub = sorted(mode['lower']), sorted(mode['upper'])
            L = sparse.vstack((local[other],local[bind],-eye[il],eye[iu],eye[lb],eye[ub]),format='csr')
            h = np.r_[target[rows[other]],target[rows[bind]],-low[il],high[iu],low[lb],high[ub]]
            blocks.append(sparse.hstack((L,sparse.csr_matrix(-h[:,None])),format='csr'))
            row_senses.extend([*senses[rows[other]], *['=']*len(bind), *['<']*(len(il)+len(iu)),
                               *['=']*(len(lb)+len(ub))])
            quantity_indices.extend(ids.tolist())
            weight_indices.append(len(quantity_indices))
            quantity_indices.append(-1)
            weight_countries.append(country_index)
    source = np.array(quantity_indices)
    q = np.flatnonzero(source>=0)
    weights = np.array(weight_indices)
    merge = sparse.csr_matrix((np.ones(len(q)),(source[q],q)),shape=(len(names),len(source)))
    weight_sum = sparse.csr_matrix((np.ones(len(weights)),(weight_countries,weights)),shape=(len(certificates),len(source)))
    block = sparse.block_diag(blocks,format='csr')
    signs = np.array(row_senses)
    exact = signs == '='
    E = sparse.vstack((block[exact],weight_sum,matrix[shared]@merge),format='csr')
    b = np.r_[np.zeros(sum(exact)),np.ones(len(certificates)),target[shared]]
    U = block[~exact].multiply(np.where(signs[~exact]=='>',-1.,1.)[:,None]).tocsr()
    limits = np.zeros((len(source),2))
    limits[q,0] = np.minimum(0.,bounds[source[q],0])
    limits[q,1] = np.maximum(0.,bounds[source[q],1])
    limits[weights,1] = 1.
    absolute_box=limits.copy()
    absolute_box[q,0]=np.minimum(0.,physical_box[source[q],0])
    absolute_box[q,1]=np.maximum(0.,physical_box[source[q],1])
    return RetirementFaces(*common,certificates,merge,E,b,U,limits,weights,implied,absolute_box), None
