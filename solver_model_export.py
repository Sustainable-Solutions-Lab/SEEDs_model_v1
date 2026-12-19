"""Full-precision solver snapshots with stable names for reproducible failures."""
from pathlib import Path
import json


def replay_reported_conflict(path, time_limit):
    """Check the standalone IIS emitted in LP format, retaining the primary solver status separately."""
    import gurobipy as gp
    if time_limit <= 0.:
        return dict(outcome='diagnostic_budget_exhausted')
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.start()
        with gp.read(str(path),env=env) as isolated:
            isolated.Params.Threads = 1
            isolated.Params.FeasibilityTol = 1e-9
            isolated.Params.IntFeasTol = 1e-9
            isolated.Params.TimeLimit = time_limit
            isolated.optimize()
            receipt = dict(status=int(isolated.Status), solutions=int(isolated.SolCount),
                           seconds=float(isolated.Runtime), outcome='no_verified_standalone_witness')
            if isolated.SolCount:
                receipt['maximum_violation'] = float(isolated.MaxVio)
                if receipt['maximum_violation'] <= 1e-9:
                    receipt['outcome'] = 'exported_subsystem_has_feasible_point'
            return receipt


def export_failure_model(model, path):
    """Keep a readable LP and an MPS copy with an exact original-name mapping.

    LP nonlinear constants can lose precision. MPS preserves the coefficients,
    but spaces in names make Gurobi anonymize them. Rename only a copy, using
    explicit IDs so consumers need not assume that file readers retain order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.update()
    model.write(str(path.with_suffix('.lp')))
    snapshot = model.copy()
    names = {}
    for kind, prefix, objects, attribute in (
        ('variables', 'v', snapshot.getVars(), 'VarName'),
        ('linear_constraints', 'l', snapshot.getConstrs(), 'ConstrName'),
        ('quadratic_constraints', 'q', snapshot.getQConstrs(), 'QCName'),
        ('general_constraints', 'g', snapshot.getGenConstrs(), 'GenConstrName'),
    ):
        names[kind] = {}
        for index, item in enumerate(objects):
            identifier = prefix + str(index)
            names[kind][identifier] = getattr(item, attribute)
            setattr(item, attribute, identifier)
    snapshot.update()
    snapshot.write(str(path.with_suffix('.mps')))
    path.with_suffix('.names.json').write_text(
        json.dumps(names, ensure_ascii=False, indent=2), encoding='utf-8')
    snapshot.dispose()
    return [path.with_suffix(suffix).name for suffix in ('.lp', '.mps', '.names.json')]
