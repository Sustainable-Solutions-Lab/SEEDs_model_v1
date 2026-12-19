"""Conservative linear feed constraints for the original IPCC net-energy curve.

The actual ration DE/GE chooses conversion efficiency. Net requirements are
independent physical-cohort totals, including growth and maternal production.
The named fixed-DI scenario remains available separately.
"""
import numpy as np
import pandas as pd
from dmi_energy_calibration import energy_requirement

POLICY = 'IPCC2019_actual_ration_DI_conservative_GE_DE_chords_v1'
DI_GRID = tuple(np.linspace(.50, .85, 15))
NE_KEYS = ('net_energy_maintenance_MJ', 'net_energy_growth_MJ')


def _needs(budget):
    m, g = (float(budget[k]) for k in NE_KEYS)
    if not np.isfinite([m, g]).all() or min(m, g) < 0 or m + g <= 0:
        raise ValueError('Independent positive physical net-energy requirements required')
    return m, g


def required_gross_energy(budget, digestibility):
    m, g = _needs(budget)
    return energy_requirement(m, 0., g, 0., 0., 0., digestibility)[0]


def certify_curve_domain(lo, hi):
    """Analytic sign certificate for the complete interval, not sampled points.

    P=q*REM and Q=q*REG are increasing, positive, concave cubic polynomials.
    h=1/GE=P*Q/(M*Q+G*P) is a weighted harmonic mean of P and Q, hence
    concave and increasing for M,G>=0. Thus GE'<0 and GE*GE''-2*GE'^2>=0.
    The parametric boundary (GE(q), q*GE(q)) therefore has nonnegative
    curvature in GE--DE coordinates. Adjacent chords overestimate required
    DE between their endpoints. Above the largest required GE, q>=lo alone
    guarantees energy sufficiency; below the smallest GE is forbidden.
    """
    if not np.isfinite([lo, hi]).all() or not .50 <= lo < hi <= .85:
        raise ValueError('Joint energy domain must stay within declared .50-.85')
    rows = []
    for name, a, b, c, d in [('REM', .1126, -.4092, 1.123, -.254),
                            ('REG', .1308, -.516, 1.164, -.374)]:
        p = lambda q: a*q**3 + b*q**2 + c*q + d
        first = lambda q: 3*a*q*q + 2*b*q + c
        second = lambda q: 6*a*q + 2*b
        # Second derivative is linear and negative at both endpoints;
        # the first derivative is then decreasing and P is increasing.
        if max(second(lo), second(hi)) >= 0 or first(hi) <= 0 or p(lo) <= 0:
            raise ValueError('IPCC curve convexity certificate failed')
        rows.append(dict(efficiency=name, lower_DI=lo, upper_DI=hi,
                         minimum_denominator=p(lo), minimum_first=first(hi),
                         maximum_second=max(second(lo), second(hi))))
    return pd.DataFrame(rows)


def joint_energy_constraints(options, budget, *, group, grid=DI_GRID):
    """Return option coefficients, mean constraints, absolute constraints, proof.

    All constraints use actual MJ. No resource quantities enter this function.
    maintenance NE includes maintenance, activity, lactation, work, pregnancy;
    growth NE uses its separate IPCC efficiency, never the maintenance one.
    """
    o = options.copy()
    q = np.asarray(grid, float)
    if len(q) < 2 or not np.isfinite(q).all() or (np.diff(q) <= 0).any():
        raise ValueError('Increasing explicit digestibility grid required')
    certificate = certify_curve_domain(float(q[0]), float(q[-1]))
    if o.empty or not o.group.eq(group).all():
        raise ValueError('One physical group is required')
    v = o[['gross_energy', 'digestible_energy']].to_numpy(float)
    if not np.isfinite(v).all() or (v[:, 0] <= 0).any() or (v[:, 1] < 0).any() or (v[:, 1] > v[:, 0]).any():
        raise ValueError('Actual material GE and DE required')
    ge = np.array([required_gross_energy(budget, x) for x in q])
    de = q*ge
    absolute = [dict(group=group, nutrient='gross_energy', lower=ge[-1],
                     upper=np.inf, source_id=POLICY+';highest_quality_GE_floor')]
    segments = []
    for i in range(len(q)-1):
        slope = (de[i+1]-de[i])/(ge[i+1]-ge[i])
        intercept = de[i]-slope*ge[i]
        col = f'joint_IPCC_DE_chord_{i:02d}'
        o[col] = o.digestible_energy-slope*o.gross_energy
        if (o[col] < 0).any() or intercept <= 0:
            raise ValueError('Material outside nonnegative joint-energy coefficient domain')
        absolute.append(dict(group=group, nutrient=col, lower=intercept,
                             upper=np.inf, source_id=POLICY+f';segment={i}'))
        segments.append(dict(group=group, segment=i, lower_DI=q[i], upper_DI=q[i+1],
                             slope=slope, intercept_MJ=intercept,
                             lower_DI_GE_MJ=ge[i], upper_DI_GE_MJ=ge[i+1], **{k:budget[k] for k in NE_KEYS}))
    offset = float(o.gross_energy.max())+1.
    o['joint_DI_floor'] = o.digestible_energy-q[0]*o.gross_energy+offset
    o['joint_DI_ceiling'] = q[-1]*o.gross_energy-o.digestible_energy+offset
    means = [dict(group=group, nutrient=n, lower=offset,
                  upper=max(offset, float(o[n].max())), source_id=POLICY+';declared_equation_domain')
             for n in ['joint_DI_floor','joint_DI_ceiling']]
    return o, pd.DataFrame(means), pd.DataFrame(absolute), pd.DataFrame(segments), certificate


def audit_actual_ration_energy(diet, budget, *, group, grid=DI_GRID):
    """Hard original-equation replay at actual diet quality, after optimization."""
    d = diet[diet.group.eq(group)]
    ge = float((d.dm_kg*d.gross_energy).sum())
    de = float((d.dm_kg*d.digestible_energy).sum())
    q = de/ge if ge > 0 else np.nan
    m, g = _needs(budget)
    domain = bool(np.isfinite(q) and grid[0]-1e-10 <= q <= grid[-1]+1e-10)
    need = required_gross_energy(budget, min(max(q, grid[0]), grid[-1])) if domain else np.inf
    pct=q*100
    rem=1.123-.004092*pct+.00001126*pct*pct-25.4/pct if domain else np.nan
    reg=1.164-.00516*pct+.00001308*pct*pct-37.4/pct if domain else np.nan
    return dict(group=group, policy=POLICY, actual_DI=q, supplied_GE_MJ=ge,
                supplied_DE_MJ=de, required_GE_at_actual_DI_MJ=need,
                required_maintenance_DE_MJ=m/rem if domain else np.inf,
                required_growth_DE_MJ=g/reg if domain else np.inf,
                **{k:budget[k] for k in NE_KEYS},
                relative_energy_margin=ge/need-1 if np.isfinite(need) else np.nan,
                passes=bool(domain and ge+1e-6+1e-9*need >= need))
