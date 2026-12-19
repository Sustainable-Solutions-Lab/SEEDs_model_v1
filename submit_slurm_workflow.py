"""Submit SEEDS workflows from a Slurm login node."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from config_paths import get_code_root, get_data_path
from run_settings import freeze_settings, settings, MODEL_DIR, ROOT_ENV, SERVER_LAYOUT


@dataclass(frozen=True)
class Workflow:
    output: str
    worker: str
    merger: str
    batches: int
    cpus: int
    samples: int = 0
    panel_summary: str = ""


SCHEDULER = settings("slurm")


def _workflow(key, worker, merger, summary="") -> Workflow:
    options = SCHEDULER[key]
    return Workflow(settings("outputs", key), worker, merger, options["batches"],
                    options["cpus"], options["samples"], summary)


WORKFLOWS = {
    "s50": _workflow("s50", "S5_0_1_sensitivity_mc_levels_batches.py",
                      "S5_0_2_merge_sensitivity_mc_levels_batches.py"),
    "s51": _workflow("s51", "S5_1_1_sensitivity_mc_variable_effect_batches.py",
                      "S5_1_3_merge_variable_effect_batches.py"),
    "s53": _workflow("s53", "S5_3_1_sensitivity_panel_yield_ef_batches.py",
                      "S5_3_3_merge_panel_yield_ef_batches.py", "S5_3_2_panel_data_summary.py"),
    "s53v2": _workflow("s53v2", "S5_3_1_sensitivity_panel_yield_ef_batches_v2.py",
                      "S5_3_3_merge_panel_yield_ef_batches_v2.py", "S5_3_2_panel_data_summary_v2.py"),
    "s55": _workflow("s55", "S5_5_2_Region-Item-Process_Importance_Gen_batches.py",
                      "S5_5_3_Region-Item-Process_Importance_merge_batches.py"),
    "s56": _workflow("s56", "S5_6_1_max_emission_reduction_potential_batches.py",
                      "S5_6_2_merge_batches.py"),
    "s57": _workflow("s57", "S5_7_1_strategy_endpoint_rerun_max_reduction_potential_batches.py",
                      "S5_7_2_strategy_endpoint_rerun_merge_batches.py"),
    "s58": _workflow("s58", "S5_8_1_country_strategy_map_sensitivity_batches.py",
                      "S5_8_2_country_strategy_map_merge_batches.py"),
    "s59": _workflow("s59", "S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py",
                      "S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py"),
}


def run_base(cpus: int) -> None:
    import S4_0_main as model
    from model_run_status import scientific_solver_rejection, validate_run_for_resume

    model._apply_cli_run_mode(["BASE"])
    model.CFG["linear_solver_threads"] = cpus
    options = model.resolve_model_options(model.CFG)
    output = model._default_market_output_root(options) / "BASE"
    model.main()
    validation = validate_run_for_resume(output, expected_scenario_id="BASE")
    if not validation.allowed:
        raise SystemExit(f"BASE failed validation: {validation.reason} ({output})")
    rejection = scientific_solver_rejection(
        validation.payload, expected_form=options.main_model_response_form, require_current_audit=True,
    )
    if rejection:
        raise SystemExit(f"BASE failed scientific acceptance: {rejection} ({output})")


def workflow_commands(key: str, args: argparse.Namespace, output: Path) -> tuple[list[str], list[str]]:
    """Build the worker body and the merge commands using the model's CLI contracts."""
    spec = WORKFLOWS[key]
    output_flag = {"s57": "--out-dir", "s59": "--output-root"}.get(key, "--output-dir")
    shared = [output_flag, str(output), "--total-batches", str(args.total_batches)]
    worker = [spec.worker, *shared, "--resume"]
    merge = [spec.merger, *shared, "--strict"]
    worker_exports = {}
    index_arg = ' --batch-index "$batch_index"'
    if key in {"s50", "s51"}:
        prefix = "MCLEVELS" if key == "s50" else "VAREFFECT"
        sample_key = "SAMPLES" if key == "s50" else "SAMPLES_PER_LEVEL"
        worker_exports = {
            f"{prefix}_BATCH_ENABLED": "1",
            f"{prefix}_TOTAL_BATCHES": str(args.total_batches),
            f"{prefix}_{sample_key}": str(args.samples),
            f"{prefix}_RESUME": "1",
        }
        worker = [spec.worker]
        if key == "s50":
            worker.extend([output_flag, str(output)])
        else:
            worker_exports["VAREFFECT_OUTPUT_DIR"] = str(output)
        index_arg = ""
    elif spec.panel_summary:
        worker.extend(["--batch-enabled", "--keep-existing-runs", "--stop-on-error"])
    elif key == "s55":
        worker.extend(["--samples", str(args.samples), "--no-postprocess"])
        merge = [spec.merger, *shared, "--samples", str(args.samples)]
    elif key == "s56":
        worker.extend(["--keep-existing-runs", "--threads", str(args.cpus)])
    elif key == "s57":
        worker.extend(["--shapley", "--keep-existing-run-dirs", "--stop-on-error", "--threads", str(args.cpus)])
        merge.append("--shapley")
    elif key == "s58":
        worker.extend(["--keep-existing-runs", "--stop-on-error", "--threads", str(args.cpus)])
    elif key == "s59":
        selection = ["--mode", args.mode, "--cases", args.cases]
        worker.extend([*selection, "--no-clear-existing-runs", "--stop-on-error", "--threads", str(args.cpus)])
        merge.extend([*selection, "--plot"])

    worker_body = ['batch_index="${1:-${SLURM_ARRAY_TASK_ID:?missing batch index}}"']
    if worker_exports:
        worker_body.extend(f"export {name}={shlex.quote(value)}" for name, value in worker_exports.items())
        worker_body.append(f'export {prefix}_BATCH_INDEX="$batch_index"')
    worker_body.append(f"exec {args.python_command} {shlex.join(worker)}{index_arg}")

    merge_commands = [merge]
    if key == "s58":
        merged = output / settings("workflows","S5_8_2_country_strategy_map_merge_batches")["merged_subdir"]
        merge_commands.append(["S5_8_3_prepare_country_dominant_mitigation_intervention.py",
                               "--input-dir", str(merged), "--output-dir", str(merged / "figure3d"),
                               "--metric", "domestic", "--strict", "--plot"])
    if spec.panel_summary:
        merge_commands.append([spec.panel_summary, "--output-dir", str(output)])
    merge_body = [f"{args.python_command} {shlex.join(command)}" for command in merge_commands]
    return worker_body, merge_body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("base", "s54", *WORKFLOWS))
    parser.add_argument("--generate-only", action="store_true", help="Write and inspect the job plan without submitting.")
    parser.add_argument("--merge-only", action="store_true", help="Submit the merge for existing completed batches.")
    parser.add_argument("--check-python", action="store_true", help="Check S5.4 Python dependencies in one job.")
    parser.add_argument("--check-excel", action="store_true", help="Also read the dictionary and DMI reference in that job.")
    parser.add_argument("--output-dir", type=Path, help="Workflow output directory. For BASE, the results root.")
    parser.add_argument("--base-reference-dir", type=Path, help="Shared S5.4 BASE directory.")
    parser.add_argument("--python", help="Explicit Python executable. Omit to use the job's Conda environment.")
    parser.add_argument("--cpus", type=int, default=os.environ.get("CPUS_PER_TASK"))
    parser.add_argument("--total-batches", type=int, default=os.environ.get("TOTAL_BATCHES"))
    parser.add_argument("--start-batch", type=int, default=os.environ.get("START_BATCH", "1"))
    parser.add_argument("--samples", type=int, help="MC sample count. For S5.1, the count per level.")
    parser.add_argument("--mode", choices=("exact", "quick"), help="S5.9 mode. Defaults to exact.")
    parser.add_argument("--cases", help="S5.9 bioenergy cases. Defaults to low,medium,high.")
    args = parser.parse_args()
    key = args.workflow
    # Full MC uses the same standalone jobs from either entry point.
    if key == "s54":
        forwarded = sys.argv[1:].copy()
        forwarded.remove(key)
        return subprocess.call(["bash", str(MODEL_DIR / "submit_sbatch_S5_4_fullmc.sh"), *forwarded])
    if args.check_python or args.check_excel:
        parser.error("--check-python and --check-excel are only valid for S5.4")
    if args.base_reference_dir is not None:
        parser.error("--base-reference-dir is only valid for S5.4")
    spec = WORKFLOWS.get(key)
    args.cpus = args.cpus if args.cpus is not None else (spec.cpus if spec else SCHEDULER["base_cpus"])
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    if key != "s59" and (args.mode is not None or args.cases is not None):
        parser.error("--mode and --cases apply to S5.9")
    if args.samples is not None and (spec is None or not spec.samples):
        parser.error("--samples applies to S5.0, S5.1, S5.4 and S5.5")
    if spec:
        args.mode = args.mode or SCHEDULER["bioenergy_mode"]
        args.cases = args.cases or SCHEDULER["bioenergy_cases"]
        if key == "s59":
            cases = [case.strip() for case in args.cases.split(",")]
            if len(set(cases)) != len(cases) or any(case not in {"low", "medium", "high"} for case in cases):
                parser.error("--cases must contain distinct low, medium or high case names")
            args.cases = ",".join(cases)
        if args.total_batches is None:
            args.total_batches = SCHEDULER["quick_batches"] if key == "s59" and args.mode == "quick" else spec.batches
        if not 1 <= args.start_batch <= args.total_batches:
            parser.error("--start-batch must be between 1 and --total-batches")
        if key == "s58" and args.total_batches > 190:
            parser.error("S5.8 can have at most 190 country batches")
        if key == "s59":
            max_batches = 11 if args.mode == "quick" else 512
            if args.total_batches > max_batches:
                parser.error(f"--total-batches cannot exceed {max_batches} in {args.mode} mode")
        args.samples = args.samples if args.samples is not None else spec.samples
        if spec.samples and (args.samples < 1 or (key != "s51" and args.samples < args.total_batches)):
            parser.error("--samples must be positive and must cover all batches for S5.0, S5.4 and S5.5")
    elif args.merge_only or args.total_batches is not None or args.start_batch != 1:
        parser.error("BASE runs as one job without batch or merge options")

    inherited_output = os.environ.get("NZF_OUTPUT_DIR")
    default_root = settings("roots", "SLURM_ROOT")
    results_root = Path(inherited_output or default_root).expanduser().resolve()
    if key == "s58" and not args.output_dir and os.environ.get("OUTPUT_ROOT"):
        args.output_dir = Path(os.environ["OUTPUT_ROOT"])
    if args.output_dir:
        output = args.output_dir.expanduser().resolve()
        results_root = output.parent if spec else output
    elif key == "s59":
        output = results_root / f"{spec.output}_{args.mode.title()}"
    elif spec:
        # Use the same explicit workflow directory as local workers, resolving
        # OUTPUT_ROOT tokens against the cluster location before expanding them.
        os.environ["NZF_OUTPUT_DIR"] = str(results_root)
        module = ("S5_5_1_Region-Item-Process_Importance_Gen" if key == "s55"
                  else Path(spec.worker).stem.replace("_batches",""))
        work = settings("workflows", module)
        configured = work.get("variable_effect",work).get("output_dir")
        if configured:
            output = Path(configured).expanduser()
            if not output.is_absolute():
                output = Path(get_code_root()) / output
            output = output.resolve()
            results_root = output.parent
        elif key == "s58" and not (inherited_output or os.environ.get("NZF_SLURM_OUTPUT_DIR")):
            results_root = Path(SCHEDULER["s58_default_root"])
            output = results_root / settings("outputs", "s58_prepare")
        else:
            output = results_root / spec.output
    else:
        output = results_root
    os.environ["NZF_OUTPUT_DIR"] = str(results_root)

    sbatch = shutil.which("sbatch")
    if not args.generate_only and not sbatch:
        parser.error("sbatch is missing from PATH; submit on a Slurm login node")
    if SERVER_LAYOUT:
        # The compute node resolves Python after activating Conda. The login
        # node's interpreter is only used to generate and submit these scripts.
        args.python_command = '"$job_python" -B'
    elif args.python:
        python = shutil.which(str(Path(args.python).expanduser()))
        if not python:
            parser.error(f"Python executable not found: {args.python}")
        args.python_command = shlex.join([os.path.abspath(python), "-B"])
    else:
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
        if not args.generate_only and (not conda or not shutil.which(conda)):
            parser.error("Conda is missing from PATH; load it on the login node or set --python")
        args.python_command = shlex.join([conda or "conda", "run", "--no-capture-output",
                                         "-n", os.environ.get("CONDA_ENV", SCHEDULER["conda_env"]), "--", "python", "-B"])

    files = ([spec.worker, spec.merger, spec.panel_summary] if spec else ["S4_0_main.py"])
    if key == "s58":
        files.append("S5_8_3_prepare_country_dominant_mitigation_intervention.py")
    required = [MODEL_DIR / name for name in files if name] + [
        Path(get_data_path("dict_v3_path")), Path(get_data_path("scenario_config_xlsx"))]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("required files are missing:\n" + "\n".join(missing))

    scheduler = output / "scheduler"
    scheduler.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{key}_", dir=scheduler))
    logs = run_dir / "logs"
    logs.mkdir()
    time_limits = {name: SCHEDULER[name] for name in ("time_limit", "merge_time_limit")}
    time_limits = {name: os.environ.get(name.upper(), value) for name, value in time_limits.items()}
    env = {variable: settings("roots", name) for name, variable in ROOT_ENV.items()}
    env.update(NZF_CODE_ROOT=get_code_root(), **freeze_settings(run_dir, time_limits=time_limits))
    if spec and spec.panel_summary:
        env["PANEL_OUTPUT_DIR"] = str(output)
    header = ["#!/bin/bash"]
    if SERVER_LAYOUT:
        # Shell startup files and Conda activation hooks may read unset variables.
        # Activate separately in each job, including merge-only submissions.
        header.append("set -eo pipefail")
        if conda_sh := os.environ.get("CONDA_SH"):
            header.append(f"source {shlex.quote(conda_sh)}")
        else:
            header.extend([
                'if [[ -r "$HOME/.bashrc" ]]; then source "$HOME/.bashrc"; fi',
                'if ! declare -F conda >/dev/null; then',
                '    if ! command -v "${CONDA_EXE:-conda}" >/dev/null; then',
                '        echo "[ERROR] Conda unavailable on $(hostname). Submit with CONDA_SH=/path/to/etc/profile.d/conda.sh" >&2',
                '        exit 1',
                '    fi',
                '    conda_base="$("${CONDA_EXE:-conda}" info --base)"',
                '    source "$conda_base/etc/profile.d/conda.sh"',
                'fi',
            ])
        conda_env = os.environ.get("CONDA_ENV") or SCHEDULER["conda_env"]
        header.append(f"conda activate {shlex.quote(conda_env)}")
        # <home>/Food/Code and <home>/1.tools are on the same shared filesystem.
        license_file = (os.environ.get("LICENSE_FILE") or os.environ.get("GRB_LICENSE_FILE")
                        or str(Path(get_code_root()).parent.parent / "1.tools/licenses/gurobi.lic"))
        header.extend([
            f"export GRB_LICENSE_FILE={shlex.quote(license_file)}",
            'if [[ ! -f "$GRB_LICENSE_FILE" || ! -r "$GRB_LICENSE_FILE" ]]; then',
            '    echo "[ERROR] $(hostname) cannot read GRB_LICENSE_FILE=$GRB_LICENSE_FILE" >&2',
            '    exit 1',
            'fi',
            (f"job_python={shlex.quote(args.python)}" if args.python else
             'job_python="${CONDA_PREFIX:?missing CONDA_PREFIX after conda activate}/bin/python"'),
            'echo "[SEEDS] host=$(hostname) conda=$CONDA_DEFAULT_ENV python=$job_python GRB_LICENSE_FILE=$GRB_LICENSE_FILE"',
        ])
    header.append("set -euo pipefail")
    header.extend(f"export {name}={shlex.quote(value)}" for name, value in env.items())
    header.append(f"cd -- {shlex.quote(str(MODEL_DIR))}")

    if spec:
        worker_body, merge_body = workflow_commands(key, args, output)
        scripts = {"merge": merge_body}
        if not args.merge_only:
            scripts["batch"] = worker_body
    else:
        base_args = shlex.join([Path(__file__).name, "_run-base", str(args.cpus)])
        scripts = {"base": [f"{args.python_command} {base_args}"]}
    for stage, body in scripts.items():
        (run_dir / f"{stage}.sh").write_text("\n".join([*header, *body, ""]), encoding="utf-8")

    common = [sbatch or "sbatch", "--parsable", "--export=ALL", "--nodes=1", "--ntasks=1",
              f"--partition={os.environ.get('PARTITION', SCHEDULER['partition'])}", f"--qos={os.environ.get('QOS', SCHEDULER['qos'])}",
              f"--chdir={MODEL_DIR}"]
    stages = []

    def add_stage(name: str, script: str, *, array: str = "", after: tuple[str, ...] = (), single_batch: bool = False) -> None:
        log_id = "%A_%a" if array else "%j"
        limit = time_limits["merge_time_limit" if script == "merge" else "time_limit"]
        command = [
            *common, f"--job-name={key}_{name}", f"--cpus-per-task={args.cpus}",
            f"--time={limit}",
            f"--output={logs / (name + '_' + log_id + '.out')}",
            f"--error={logs / (name + '_' + log_id + '.err')}",
        ]
        if array:
            command.append(f"--array={array}")
        script_args = [str(run_dir / f"{script}.sh")]
        if single_batch:
            script_args.append("1")
        stages.append({"name": name, "after": after, "options": command, "script": script_args})

    if not spec:
        add_stage("base", "base")
    elif args.merge_only:
        add_stage("merge", "merge")
    else:
        start = args.start_batch
        after = ()
        if spec.samples and start == 1:
            # Only batch 1 is allowed to build a missing matching BASE.
            add_stage("batch_1", "batch", single_batch=True)
            start = 2
            after = ("batch_1",)
        if start <= args.total_batches:
            batch_range = f"{start}-{args.total_batches}" if start < args.total_batches else str(start)
            add_stage("batches", "batch", array=batch_range, after=after)
            after = ("batches",)
        add_stage("merge", "merge", after=after)

    plan = run_dir / "submission_plan.json"
    plan.write_text(json.dumps(stages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{key}] output={output}", flush=True)
    print(f"[{key}] submission plan={plan}", flush=True)
    if args.generate_only:
        return 0

    job_ids = {}
    receipt = run_dir / "submitted_jobs.tsv"
    for stage in stages:
        dependency = []
        if stage["after"]:
            ids = ":".join(job_ids[name] for name in stage["after"])
            dependency = [f"--dependency=afterok:{ids}", "--kill-on-invalid-dep=yes"]
        result = subprocess.run(
            [*stage["options"], *dependency, *stage["script"]], stdout=subprocess.PIPE, text=True,
        )
        stdout = result.stdout.strip()
        if result.returncode:
            print(f"[{key}] sbatch failed for {stage['name']} (exit {result.returncode}): {stdout}",
                  file=sys.stderr)
            print(f"[{key}] plan={plan}; submission receipts={receipt}", file=sys.stderr)
            return result.returncode
        job_id = stdout.partition(";")[0]
        if not job_id.isascii() or not job_id.isdigit():
            raise SystemExit(f"[{key}] unexpected sbatch reply for {stage['name']}: {stdout!r}; see {plan}")
        job_ids[stage["name"]] = job_id
        with receipt.open("a", encoding="utf-8") as handle:
            handle.write(f"{stage['name']}\t{stdout}\n")
        print(f"[{key}] submitted {stage['name']} as {job_id}", flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_run-base"]:
        run_base(int(sys.argv[2]))
    else:
        raise SystemExit(main())
