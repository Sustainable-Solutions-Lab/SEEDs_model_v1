"""Certify activity faces of small independent fixed-output resource markets."""
from fractions import Fraction
import gzip
import json
import math

import numpy as np
from scipy.sparse.csgraph import connected_components


def _exact_resource_lp(matrix, bounds, objective):
    """Maximize c*x for A*x <= b and x >= 0 using two-phase Bland simplex."""
    nr, nc = len(bounds), len(objective)
    table = [[Fraction(0)]*(nc+2) for _ in range(nr+2)]
    basic = list(range(nc,nc+nr))
    nonbasic = list(range(nc))+[-1]
    for i, row in enumerate(matrix):
        table[i][:nc] = row
        table[i][nc] = Fraction(-1)
        table[i][-1] = bounds[i]
    table[nr][:nc] = [-v for v in objective]
    table[nr+1][nc] = Fraction(1)

    def pivot(row, column):
        divisor = table[row][column]
        for i, entries in enumerate(table):
            if i == row or not entries[column]:
                continue
            multiple = entries[column]/divisor
            for j, value in enumerate(table[row]):
                if j != column and value:
                    entries[j] -= multiple*value
            entries[column] = -multiple
        table[row] = [v/divisor for v in table[row]]
        table[row][column] = 1/divisor
        basic[row], nonbasic[column] = nonbasic[column], basic[row]

    def simplex(phase):
        prices = nr+1 if phase==1 else nr
        while True:
            choices = [j for j, name in enumerate(nonbasic) if table[prices][j]<0 and (phase==1 or name!=-1)]
            if not choices:
                return True
            col = min(choices,key=nonbasic.__getitem__)
            allowed = [i for i in range(nr) if table[i][col]>0]
            if not allowed:
                return False
            row = min(allowed,key=lambda i:(table[i][-1]/table[i][col],basic[i]))
            pivot(row,col)

    lowest = min(range(nr),key=bounds.__getitem__) if nr else None
    if lowest is not None and bounds[lowest] < 0:
        pivot(lowest,nc)
        if not simplex(1) or table[nr+1][-1]!=0:
            return None
        if -1 in basic:
            row = basic.index(-1)
            choices = [j for j in range(nc+1) if table[row][j]]
            if choices:
                pivot(row,min(choices,key=nonbasic.__getitem__))
    if not simplex(2):
        raise ValueError('The physical resource component has an unbounded operating-cost objective')
    primal = [Fraction(0)]*nc
    dual = [Fraction(0)]*nr
    for row, name in enumerate(basic):
        if 0<=name<nc:
            primal[name] = table[row][-1]
    for column, name in enumerate(nonbasic):
        if name>=nc:
            dual[name-nc] = table[nr][column]
    reduced = [sum(a[j]*y for a,y in zip(matrix,dual))-v for j,v in enumerate(objective)]
    if (any(x<0 for x in (*primal,*dual,*reduced))
            or any(sum(a*x for a,x in zip(row,primal))>b for row,b in zip(matrix,bounds))
            or sum(v*x for v,x in zip(objective,primal))!=sum(b*y for b,y in zip(bounds,dual))):
        raise ArithmeticError('The physical resource component failed exact primal and dual verification')
    return primal,dual,reduced


def resource_cost_faces(full, rhs, sense, columns, lb, ub, point, costs, witness, destination):
    """Return certified rows/bounds or a local cash upper bound on every least-cost solution."""
    physical = full[:,columns].tocsr()
    # Work in physical row/column incidence. Multiplying by its transpose can form
    # dense cliques for one world delivery row with thousands of suppliers.
    from scipy import sparse
    incidence = physical.astype(bool)
    count, labels = connected_components(sparse.bmat([[None,incidence],[incidence.T,None]],format='csr'),directed=False)
    row_ids, col_ids = np.split(labels,[physical.shape[0]])
    local = {col:i for i,col in enumerate(columns)}
    material_rows, lower, upper, cash = [], [], [], []
    receipts = []
    for part in range(count):
        cols = np.flatnonzero(col_ids==part)
        rows = np.flatnonzero(row_ids==part)
        if not len(cols) or not np.any(costs[cols]):
            continue
        record = dict(columns=cols.tolist(),rows=rows.tolist())
        receipts.append(record)
        solution = None
        # The 190-country carbon-price controls have at most 19 variables per
        # connected component. Large internationally traded systems use a cash
        # witness rather than a dense rational tableau.
        if len(cols)<=24:
            variables = []
            offset = {}
            for j in cols:
                if np.isfinite(lb[columns[j]]):
                    offset[j] = Fraction(lb[columns[j]])
                    variables.append((j,1))
                elif np.isfinite(ub[columns[j]]):
                    offset[j] = Fraction(ub[columns[j]])
                    variables.append((j,-1))
                else:
                    offset[j] = Fraction(0)
                    variables.extend(((j,1),(j,-1)))
            inequalities, limits, tags = [], [], []
            for row in rows:
                target = Fraction(rhs[row])
                coefficients = {}
                a,b = full.indptr[row:row+2]
                for col,val in zip(full.indices[a:b],full.data[a:b]):
                    if not val:
                        continue
                    if col in local:
                        j = local[col]
                        coefficients[j] = Fraction(val)
                        target -= coefficients[j]*offset[j]
                    else:
                        target -= Fraction(val)*Fraction(point[col])
                row_signs = (1,-1) if sense[row]=='=' else ((1,) if sense[row]=='<' else (-1,))
                for sign in row_signs:
                    inequalities.append([sign*t*coefficients.get(j,0) for j,t in variables])
                    limits.append(sign*target)
                    tags.append(('row',row))
            for j in cols:
                if np.isfinite(lb[columns[j]]) and np.isfinite(ub[columns[j]]):
                    inequalities.append([Fraction(t if j==k else 0) for k,t in variables])
                    limits.append(Fraction(ub[columns[j]])-offset[j])
                    tags.append(('upper',j))
            objective = [-t*Fraction(costs[j]) for j,t in variables]
            solution = _exact_resource_lp(inequalities,limits,objective)
        if solution is None:
            rates = costs[cols]
            change = math.fsum(rates*witness[cols])
            mass = math.fsum(abs(rates*point[columns[cols]])) + math.fsum(abs(rates*witness[cols]))
            rounding = 8.*math.ulp(mass)
            cash.append((cols,change+rounding))
            record.update(method='feasible_component_cost',delta_cost=change,roundoff=rounding)
            continue
        primal,dual,reduced = solution
        record.update(method='exact_resource_optimum',primal=list(map(str,primal)),dual=list(map(str,dual)))
        # Weakening the certificate by omitting multipliers <= 1 USD per
        # native row or bound unit avoids choosing among rounding-level ties.
        for (kind,i),value in zip(tags,dual):
            if value>1 and kind=='row' and sense[i]!='=':
                material_rows.append(i)
            elif value>1 and kind=='upper':
                upper.append(i)
        for (j,sign),value in zip(variables,reduced):
            if value>1:
                (lower if sign==1 else upper).append(j)
    if destination:
        with gzip.open(destination/'cost_component_proofs.json.gz','wt',encoding='utf-8') as stream:
            json.dump(receipts,stream,separators=(',',':'))
    return sorted(set(material_rows)),sorted(set(lower)),sorted(set(upper)),cash
