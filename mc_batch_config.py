"""Bind an S5.4 batch, its draws and its CSV layout to the merge inputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path


FILENAME = "batch_configuration.json"
CSV_KEYS = ("status_csv", "draws_csv", "success_summary_csv", "success_process_csv",
            "success_weighted_elements_csv", "success_realized_ruminant_csv", "success_land_balance_csv")


def record_batch(directory: Path, *, config: dict, batch: dict, sample_indices: list[int],
                 experiment: str, sheet: str, workbook: str, seed: int, variables: int) -> None:
    """Refuse a changed resume before the worker rebuilds any CSVs."""
    target = directory / FILENAME
    files = {key: config[key] for key in CSV_KEYS}
    if len(set(files.values())) != len(files) or any(
            not name or Path(name).is_absolute() or ".." in Path(name).parts for name in files.values()):
        raise ValueError(f"Invalid or overlapping Monte Carlo CSV names: {files}")
    if not sample_indices:
        raise ValueError("Empty Monte Carlo batch. Reduce total_batches or raise samples.")
    payload = {
        "experiment_fingerprint": experiment, "batch_tag": batch["tag"], "batch_count": batch["count"],
        "assignment": batch["assignment"], "sample_ids": [i + 1 for i in sample_indices],
        "samples": config["samples"], "seed": seed, "workbook": str(workbook), "sheet": sheet,
        "variables": variables, "files": files,
    }
    if config["resume"] and target.is_file() and json.loads(target.read_bytes()) != payload:
        raise ValueError(f"Resume settings differ from {target}. Use a new output directory.")
    directory.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_batches(root: Path, tags: list[str], config: dict) -> None:
    """Validate new-format coverage before creating or replacing merged results."""
    records = [root / tag / FILENAME for tag in tags]
    if not any(path.is_file() for path in records):
        return  # Historical runs use the existing response and CSV identity checks.
    covered = set()
    identities = set()
    expected_files = {key: config[key] for key in CSV_KEYS}
    for tag, path in zip(tags, records, strict=True):
        record = json.loads(path.read_bytes())
        if (record["batch_tag"] != tag or record["batch_count"] != len(tags)
                or record["files"] != expected_files):
            raise ValueError(f"Batch count, tag or CSV layout differs from {path}")
        identities.add((record["experiment_fingerprint"], record["samples"]))
        with (path.parent / config["status_csv"]).open(encoding="utf-8-sig", newline="") as stream:
            ids = []
            for row in csv.DictReader(stream):
                if (row["experiment_fingerprint"] != record["experiment_fingerprint"]
                        or row["batch_tag"] != tag or int(row["batch_count"]) != len(tags)):
                    raise ValueError(f"Status does not belong to {path}")
                ids.append(int(row["sample_id"]))
        if sorted(ids) != record["sample_ids"] or covered.intersection(ids):
            raise ValueError(f"Missing, duplicate or misplaced sample IDs in {tag}")
        covered.update(ids)
    if len(identities) != 1 or covered != set(range(1, record["samples"] + 1)):
        raise ValueError("Strict merge requires one experiment with every requested sample exactly once")
