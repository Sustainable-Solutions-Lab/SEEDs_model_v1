"""Bounded continuation of the same native model, with inspectable checkpoints.

The files preserve a restart point, not a serialized branch-and-bound tree.
In-process continuation retains the model; no reset or formulation change occurs.
"""
from pathlib import Path
import csv
import hashlib
import json
import math


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) and abs(value) < 1e100 else None


def _save_checkpoint(model, directory, quality, options):
    from solver_model_export import export_failure_model
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory.parent / 'model.mps'
    if not snapshot.exists():
        export_failure_model(model, snapshot)
        model.write(str(directory.parent / 'parameters.prm'))
    files = [snapshot, snapshot.with_suffix('.names.json'), directory.parent / 'parameters.prm']
    if model.SolCount:
        point = directory / 'point.csv'
        with point.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['variable', 'value'])
            writer.writerows((v.VarName, float(v.X)) for v in model.getVars())
        files.append(point)
    record = dict(quality, options=options.as_dict(),
                  model_fingerprint=int(model.Fingerprint),
                  restart_scope='full model and incumbent; search tree remains in live process only',
                  files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path = directory / 'checkpoint.json'
    path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    return str(path)


def solve_with_progress(model, options, logger, phase, audit):
    """Return diagnostics after optimality or an explicit continuation decision.

    Each TimeLimit is one slice. Progress in either incumbent or bound permits
    continuation. An unfinished root gets one extra slice before judging stalls.
    Invalid incumbents and suspect numerical certificates are never continued.
    """
    import gurobipy as gp
    cache = model._nzf_cache
    calls = cache.setdefault('native_phase_calls', {})
    calls[phase] = calls.get(phase, 0) + 1
    output = cache.get('output_dir')
    directory = (Path(output) / 'native_checkpoints' / phase / f'call_{calls[phase]:03d}') if output else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    attempts = []
    samples = []
    events = []
    elapsed = 0.
    previous = None
    for attempt in range(options.nonlinear_resume_max_rounds + 1):
        last_sample = -math.inf
        first_sample = None

        def callback(active, where):
            nonlocal last_sample, first_sample
            if where == gp.GRB.Callback.MESSAGE:
                message = active.cbGet(gp.GRB.Callback.MSG_STRING).strip()
                if ('Numerical trouble encountered' in message or 'Warning: very big Kappa' in message or
                        ('Crossover changed status from ' in message and ' to Infeasible' in message)):
                    events.append(message)
            elif where == gp.GRB.Callback.MIP:
                runtime = float(active.cbGet(gp.GRB.Callback.RUNTIME))
                if runtime - last_sample < 30.:
                    return
                last_sample = runtime
                row = dict(attempt=attempt + 1, elapsed_seconds=elapsed + runtime,
                           objective=_finite(active.cbGet(gp.GRB.Callback.MIP_OBJBST)),
                           objective_bound=_finite(active.cbGet(gp.GRB.Callback.MIP_OBJBND)),
                           node_count=float(active.cbGet(gp.GRB.Callback.MIP_NODCNT)))
                if first_sample is None:
                    first_sample = row
                samples.append(row)
                if directory:
                    with (directory / 'progress.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')

        # Reusing the same model is essential: reset/rebuild would discard search.
        model.Params.TimeLimit = options.nonlinear_time_limit
        model.optimize(callback)
        elapsed += float(model.Runtime)
        quality = dict(status=int(model.Status), solution_count=int(model.SolCount),
                       runtime_seconds=elapsed, last_slice_runtime_seconds=float(model.Runtime),
                       node_count=float(model.NodeCount),
                       phase=phase, response_form=options.main_model_response_form,
                       implementation_version=options.implementation_version)
        if model.SolCount:
            quality.update(objective=_finite(model.ObjVal), objective_bound=_finite(model.ObjBound),
                           gap=_finite(model.MIPGap) if model.IsMIP else None)
        else:
            quality['objective_bound'] = _finite(model.ObjBound)
        # Persist before the independent auditor: an auditor failure must leave
        # the model and point inspectable, and must propagate to the caller.
        checkpoint = None
        quality.update(accepted=False, audit_status='pending' if model.SolCount else 'no_incumbent')
        if model.Status == gp.GRB.TIME_LIMIT and directory:
            checkpoint = _save_checkpoint(model, directory / f'slice_{attempt + 1:03d}', quality, options)
            quality['checkpoint'] = checkpoint
        cache['native_continuation_state'] = dict(quality)
        if model.SolCount:
            quality['validation'] = audit(model)
            quality['audit_status'] = 'complete'
        rejected = (any('very big Kappa' in event for event in events) and
                    any('Crossover changed status from ' in event and ' to Infeasible' in event for event in events))
        quality.update(numerical_events=list(events), numerical_certificate_rejected=rejected,
                       accepted=(model.Status == gp.GRB.OPTIMAL and not rejected and
                                 quality.get('validation', {}).get('passed', False)))
        baseline = previous or first_sample or {}
        scale = max(abs(quality.get('objective') or quality.get('objective_bound') or 0.), 1.)
        gains = []
        for field, direction in [('objective', -model.ModelSense), ('objective_bound', model.ModelSense)]:
            before, after = baseline.get(field), quality.get(field)
            if before is not None and after is not None:
                gains.append(direction * (after - before) / scale)
        # Finding the first incumbent is meaningful progress even without a bound.
        progress = max([0., *gains, 1. if baseline.get('objective') is None and model.SolCount else 0.])
        if model.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD) and any(
                'Numerical trouble encountered' in event for event in events):
            decision = 'infeasibility_after_numerical_warning'
        elif rejected:
            decision = 'numerical_certificate_requires_method_review'
        elif model.Status != gp.GRB.TIME_LIMIT:
            decision = 'solver_terminal_status'
        elif model.SolCount and not quality['validation']['passed']:
            decision = 'invalid_incumbent_requires_method_review'
        elif attempt >= options.nonlinear_resume_max_rounds:
            decision = 'continuation_budget_exhausted'
        elif progress >= options.nonlinear_resume_min_progress:
            decision = 'resume_same_model'
        elif previous is None and quality['node_count'] <= 1.:
            # NodeCount includes an interrupted root (1); callback completed-node
            # counts may still be zero. Allow one more slice for root LP/cuts.
            decision = 'resume_root_search_once'
        else:
            decision = 'stalled_requires_method_review'
        row = dict(quality, attempt=attempt + 1, normalized_progress=progress, decision=decision)
        if checkpoint:
            saved = json.loads(Path(checkpoint).read_text(encoding='utf-8'))
            saved.update(row)
            Path(checkpoint).write_text(json.dumps(saved, indent=2, allow_nan=False), encoding='utf-8')
        attempts.append(row)
        quality.update(continuation_decision=decision, attempts=list(attempts), progress_samples=list(samples))
        cache['native_continuation_state'] = quality
        if directory:
            (directory / 'status.json').write_text(json.dumps(quality, indent=2, allow_nan=False), encoding='utf-8')
        logger.info('[NATIVE] phase=%s slice=%s status=%s elapsed=%.2fs objective=%s bound=%s gap=%s progress=%.6g decision=%s',
                    phase, attempt + 1, model.Status, elapsed, quality.get('objective'),
                    quality.get('objective_bound'), quality.get('gap'), progress, decision)
        if not decision.startswith('resume_'):
            break
        previous = quality
    return quality
