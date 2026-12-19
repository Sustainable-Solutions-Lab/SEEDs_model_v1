"""Directed finite-domain lower bounds for floating-point LP dual solutions."""
from fractions import Fraction
import math

import numpy as np


def finite_resource_bounds(matrix, rhs, senses, original):
    """Bound free endpoints using physical rows, retaining a source row for each new endpoint."""
    bounds = original.copy()
    witnesses = []
    while True:
        before = len(witnesses)
        for i in range(matrix.shape[0]):
            start, end = matrix.indptr[i:i+2]
            js = matrix.indices[start:end]
            if np.isfinite(bounds[js]).all():
                continue
            coeff = matrix.data[start:end]
            for sign in ((1, -1) if senses[i] == '=' else ((1,) if senses[i] == '<' else (-1,))):
                nonzero = coeff != 0.
                cols, co = js[nonzero], coeff[nonzero]*sign
                upper_side = co > 0
                lower = bounds[cols, (~upper_side).astype(int)]
                missing = np.flatnonzero(~np.isfinite(lower))
                if len(missing) > 1:
                    continue
                candidates = missing if len(missing) else np.flatnonzero(~np.isfinite(bounds[cols, upper_side.astype(int)]))
                candidates = [k for k in candidates if not np.isfinite(bounds[cols[k], int(upper_side[k])])]
                if not candidates:
                    continue
                terms = [Fraction(float(a))*Fraction(float(b)) if math.isfinite(b) else 0
                         for a, b in zip(co, lower)]
                remainder = Fraction(float(rhs[i]))*sign - sum(terms)
                for k in candidates:
                    j, side = int(cols[k]), int(upper_side[k])
                    exact = (remainder+terms[k])/Fraction(float(co[k]))
                    outward = math.nextafter(float(exact), math.inf if side else -math.inf)
                    if (side and bounds[j,0] > outward) or (not side and bounds[j,1] < outward):
                        continue
                    bounds[j,side] = outward
                    witnesses.append((j, side, i))
        if len(witnesses) == before:
            return bounds, witnesses


def finite_box_dual(cost, matrices, right, multipliers, bounds, *, dual_unit=1., intercept=0.):
    """Evaluate the Lagrangian lower bound exactly on the bounded box and round it down.

    An inequality multiplier must already have the minimizing sign. Its exact binary
    representation is retained. Each nonzero stationarity remainder is minimized
    over the original physical interval. This remains a lower bound even when the
    solver basis and its reported reduced costs are inexact.
    """
    gradient = [Fraction(float(x)) for x in cost]
    value = Fraction(float(intercept))
    unit = Fraction(float(dual_unit))
    for matrix, target, dual in zip(matrices, right, multipliers):
        matrix = matrix.tocsr()
        for i in np.flatnonzero(dual):
            multiplier = Fraction(float(dual[i]))*unit
            value += multiplier*Fraction(float(target[i]))
            start, end = matrix.indptr[i:i+2]
            for j, a in zip(matrix.indices[start:end], matrix.data[start:end]):
                gradient[j] -= multiplier*Fraction(float(a))
    for coefficient, (low, high) in zip(gradient, bounds):
        if coefficient:
            endpoint = low if coefficient > 0 else high
            if not math.isfinite(endpoint):
                return -math.inf
            value += coefficient*Fraction(float(endpoint))
    return math.nextafter(float(value), -math.inf)
