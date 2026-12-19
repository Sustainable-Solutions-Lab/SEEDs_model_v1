"""Figure 4a-h from a single S5.4 design. Do not combine standalone S5.0 and S5.5 samples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

from figure4_data import DRIVERS, KINDS, baseline, collect, pool
from S5_3_5_figure2_references import DEFAULTS, POOLED_COUNTS

TARGETS = {k: DEFAULTS[k] for k in POOLED_COUNTS}
LEGACY_PANELS = {"yield": "e", "emission_factor": "f", "luc_land_intensity": "g", "ruminate_intake": "h"}
MIN_ESS = 50
BANDWIDTH = 2.


def importance(data: pd.DataFrame, levels: dict, panels: str = "abcd"):
    """S5.0 / M4f v3 absolute standardized local slopes, using the same samples in each panel."""
    y = data.emissions_gt.to_numpy(float)
    targets = np.unique([*np.arange(-3., 61.), *levels.values()])
    rows, diagnostics = [], []
    for panel in panels:
        fields = [c for c in data if c.startswith(panel + "|")]
        x = data[fields].to_numpy(float)
        if not fields or not np.isfinite(x).all():
            raise ValueError(f"Missing predictors for panel {panel}")
        if panel == "a" and set(fields) != {"a|" + k for k in KINDS.values()}:
            raise ValueError("Expected the nine S5.4 intervention draws")
        for target in targets:
            w = np.exp(-.5 * ((y - target) / BANDWIDTH) ** 2)
            ess = w.sum() ** 2 / (w @ w) if w.sum() > 0 and (w @ w) > 0 else 0.
            diag = dict(panel=panel, target_gt=target, n=len(y), effective_n=ess, sigma_gt=BANDWIDTH)
            diagnostics.append(diag)
            if ess < MIN_ESS or not y.min() <= target <= y.max():
                diag["status"] = "insufficient_support"
                continue
            w /= w.sum()
            centered = x - w @ x
            sd = np.sqrt(w @ (centered ** 2))
            keep = sd > 1e-12 * np.maximum(1., np.abs(x).max(axis=0))
            z = y - w @ y
            if not keep.any() or np.sqrt(w @ (z ** 2)) <= 1e-12:
                diag["status"] = "no_variation"
                continue
            weighted = centered[:, keep] / sd[keep] * np.sqrt(w[:, None])
            outcome = z * np.sqrt(w) / np.sqrt(w @ (z ** 2))
            beta, _, rank, _ = np.linalg.lstsq(weighted, outcome, rcond=None)
            diag.update(n_predictors=int(keep.sum()), rank=int(rank),
                        weighted_r2=1. - float(np.sum((outcome - weighted @ beta) ** 2)))
            if rank < keep.sum() or np.abs(beta).sum() <= 1e-12:
                diag["status"] = "not_identifiable"
                continue
            diag["status"] = "estimated"
            coeff = np.zeros(len(fields))
            coeff[keep] = beta
            for name, slope in zip(fields, coeff):
                rows.append(dict(panel=panel, target_gt=target, category=name[2:], beta=slope,
                                 share_pct=100 * abs(slope) / np.abs(beta).sum()))
    return pd.DataFrame(rows, columns=["panel", "target_gt", "category", "beta", "share_pct"]), pd.DataFrame(diagnostics)


def distributions(data: pd.DataFrame, levels: dict):
    """Rank all accepted outcomes first. Plotting bounds never select quartile members."""
    y = data.emissions_gt
    edges = np.arange(min(-3, np.floor(y.min())), max(60, np.ceil(y.max())) + 1)
    points, summary, curves = [], [], []
    for panel, (driver, _, _) in DRIVERS.items():
        if not np.isfinite(data[driver]).all() or data[driver].nunique() < 2:
            raise ValueError(f"Missing or constant driver {driver}")
        ranked = data.sort_values([driver, "sample_id"]).reset_index(drop=True)
        # A documented secondary key handles ties at the quartile boundaries.
        for quartile, loc in enumerate(np.array_split(np.arange(len(ranked)), 4), start=1):
            group = ranked.iloc[loc]
            values = group[driver]
            outcomes = group.emissions_gt
            points.append(group[["sample_id", "emissions_gt", driver]].rename(columns={driver: "value"})
                          .assign(panel=panel, quartile=quartile))
            stats = dict(panel=panel, driver=driver, quartile=quartile, n=len(group),
                         favorable=quartile == (4 if panel == "e" else 1),
                         min_value=values.min(), mean_value=values.mean(), max_value=values.max(),
                         tied_lower_boundary=bool(loc[0] and ranked.at[loc[0]-1, driver] == values.iloc[0]),
                         mean_emissions_gt=outcomes.mean(), median_emissions_gt=outcomes.median())
            for label, threshold in levels.items():
                stats["below_" + label + "_pct"] = 100 * (outcomes < threshold).mean()
            summary.append(stats)
            raw, _ = np.histogram(outcomes, bins=edges)
            # Reflect at the histogram edges so the smoothed counts still sum to n.
            smooth = gaussian_filter1d(raw.astype(float), sigma=2., mode="reflect")
            curves.append(pd.DataFrame(dict(panel=panel, quartile=quartile, emissions_gt=edges[:-1] + .5,
                                            count=raw, smoothed_count=smooth)))
    return pd.concat(points, ignore_index=True), pd.DataFrame(summary), pd.concat(curves, ignore_index=True)


def legacy(folder: Path):
    """Re-read the actual regression workbook and the archived per-panel plotting CSV."""
    path = folder / "Fig9/Figure9_regression_importance_v3.1.xlsx"
    parts, sizes = [], {}
    with pd.ExcelFile(path) as book:
        for panel, sheet in zip("abcd", ("Strategy", "Process", "Item", "Region")):
            wide = book.parse(sheet + "_pct_smoothed")
            # Some sheets also contain manual annotations to the right of a blank divider.
            width = next((i for i, c in enumerate(wide) if str(c).startswith("Unnamed:")), len(wide.columns))
            table = wide.iloc[:, :width].set_index("Emis")
            if not np.allclose(table.sum(axis=1), 100.) or not np.isfinite(table).all().all():
                raise ValueError(f"Invalid legacy {sheet} percentages")
            sizes[panel] = int(book.parse(sheet + "_long").n_samples.unique().item())
            parts.append(table.reset_index().melt("Emis", var_name="category", value_name="share_pct")
                         .rename(columns={"Emis": "target_gt"}).assign(panel=panel))
    raw = pd.read_csv(folder / "Fig5/panel_samples_quartile_v2.csv",
                      usecols=["panel", "sample_id", "emissions_2080_gt", "metric_display"])
    if set(raw.panel) != set(LEGACY_PANELS) or raw.duplicated(["panel", "sample_id"]).any():
        raise ValueError("Unexpected legacy PALE panel coverage")
    by_id = raw.groupby("sample_id").emissions_2080_gt
    if not by_id.size().eq(4).all() or not np.allclose(by_id.max(), by_id.min()):
        raise ValueError("The archived lower panels have different outcomes for the same sample")
    data = raw.pivot(index="sample_id", columns="panel", values="metric_display")
    data = data.rename(columns={k: DRIVERS[v][0] for k, v in LEGACY_PANELS.items()})
    data["emissions_gt"] = by_id.first()
    sizes.update(dict.fromkeys(DRIVERS, len(data)))
    return data.reset_index(), pd.concat(parts, ignore_index=True), sizes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("collect", "merge", "legacy", "check-base"))
    parser.add_argument("--root", type=Path, help="S5.4 root containing batches/ or old Plot/ for --mode legacy")
    parser.add_argument("--base-reference-dir", type=Path)
    parser.add_argument("--batch-index", type=int, default=1)
    parser.add_argument("--total-batches", type=int, default=200)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--partial", action="store_true", help="Only a,b,e-h from fast outputs")
    parser.add_argument("--publication", action="store_true", help="Require a complete 20,000-draw design and reference support")
    parser.add_argument("--target-15c", type=float, default=TARGETS["1.5°C"])
    parser.add_argument("--target-2c", type=float, default=TARGETS["2°C"])
    args = parser.parse_args(argv)
    if args.mode != "check-base" and args.root is None:
        parser.error("Specify --root")
    if args.mode in ("collect", "check-base") and not args.base_reference_dir:
        parser.error("Specify --base-reference-dir")
    if not 1 <= args.batch_index <= args.total_batches:
        parser.error("Invalid batch range")
    if args.publication and (args.partial or args.mode != "merge"):
        parser.error("Only full merged output can be used for publication")
    if args.mode == "check-base":
        print(json.dumps(baseline(args.base_reference_dir), indent=2))
        return
    if args.mode == "collect":
        collect(args.root, args.base_reference_dir, args.batch_index, args.total_batches, args.partial)
        return
    old = args.mode == "legacy"
    if old and (not args.output_dir or args.partial):
        parser.error("Use --output-dir for standalone historical diagnostics")
    out = args.output_dir or args.root / ("figure4_partial" if args.partial else
                                          "figure4_publication" if args.publication else "figure4")
    out.mkdir(parents=True, exist_ok=True)
    if not np.isfinite([args.target_15c, args.target_2c]).all() or args.target_15c >= args.target_2c:
        raise ValueError("Invalid emission references")
    if old:
        data, shares, sizes = legacy(args.root)
        ref = pd.read_csv(args.root / "Fig5/targets.csv").set_index("label")
        levels = {"1.5°C": ref.at["1.5D", "emission_gt"], "2°C": ref.at["2D", "emission_gt"],
                  "Current": ref.at["Current", "emission_gt"]}
        info = dict(source="historical panels, mixed cohorts and denominators", counts=sizes,
                    current_used_for_preview_gt=float(levels["Current"]), reference_method="nearest historical grid")
        prefix = "Figure4_historical_diagnostic"
    else:
        data, status = pool(args.root, args.total_batches, args.partial, out)
        levels = {"1.5°C": args.target_15c, "2°C": args.target_2c, "Current": data.current_gt.iloc[0]}
        if (len(data) < 80 or not np.isfinite(data.emissions_gt).all() or data.emissions_gt.nunique() < 2):
            raise ValueError("At least 80 accepted, varying outcomes are needed. Review sample_audit.csv.")
        with threadpool_limits(limits=1):
            shares, diag = importance(data, levels, "ab" if args.partial else "abcd")
        diag.to_csv(out / "regression_diagnostics.csv", index=False)
        support = diag[diag.target_gt.isin(levels.values())]
        if shares.empty or not (diag.status == "estimated").groupby(diag.panel).sum().ge(2).all():
            raise ValueError("Insufficient identifiable local fits. See regression_diagnostics.csv")
        if args.publication and (len(status) != 20000 or not support.status.eq("estimated").all()):
            raise ValueError("Publication requires 20,000 attempted draws and identifiable fits at all references")
        info = dict(source="S5.4", attempted=len(status), accepted=len(data), excluded=len(status)-len(data),
                    status_counts=status.run_status.value_counts().to_dict(), response=data.response.iloc[0],
                    experiment_fingerprint=data.experiment_fingerprint.iloc[0], base_run_id=data.base_run_id.iloc[0],
                    panels="abefgh" if args.partial else "abcdefgh", partial=args.partial,
                    calibration="2020 common BASE", food_basis="human food kcal", minimum_effective_n=MIN_ESS,
                    missing_reference_fits=len(support[support.status.ne("estimated")]))
        prefix = "Figure4" if args.publication else "Figure4_fast_preview" if args.partial else "Figure4_preview"
    info.update(below_plot=int((data.emissions_gt < -3).sum()), above_plot=int((data.emissions_gt > 60).sum()))
    points, summary, curves = distributions(data, levels)
    if old:
        comparison = []
        for panel, group in points.groupby("panel"):
            quartile = 4 if panel == "e" else 1
            values = group.loc[group.quartile.eq(quartile), "emissions_gt"]
            for label, updated in (("1.5°C", args.target_15c), ("2°C", args.target_2c)):
                for source, threshold in (("historical", levels[label]), ("updated", updated)):
                    below = int((values < threshold).sum())
                    comparison.append(dict(panel=panel, quartile=quartile, n=len(values), reference=label,
                                           thresholds=source, target_gt=threshold, n_below=below,
                                           below_pct=100 * below / len(values)))
        pd.DataFrame(comparison).to_csv(out / "historical_threshold_check.csv", index=False)
    if not np.allclose(shares.groupby(["panel", "target_gt"]).share_pct.sum(), 100., atol=1e-8, rtol=0):
        raise ValueError("Importance shares fail to sum to 100 percent")
    shares.to_csv(out / "importance.csv", index=False)
    selected = []
    for label, target in levels.items():
        actual = shares.loc[(shares.target_gt - target).abs().idxmin(), "target_gt"] if old else target
        selected.append(shares[shares.target_gt.eq(actual)].assign(reference=label, reference_gt=target))
    pd.concat(selected).to_csv(out / "importance_at_references.csv", index=False)
    points.to_csv(out / "quartile_membership.csv", index=False)
    summary.to_csv(out / "quartile_summary.csv", index=False)
    curves.to_csv(out / "emission_histograms.csv", index=False)
    (out / "audit.json").write_text(json.dumps(dict(info, levels_gt=levels), indent=2, ensure_ascii=False) + "\n")
    from SP_M4_Figure4 import render
    render(shares, summary, curves, levels, info, out, prefix)
    print(f"[Figure 4] {prefix} -> {out}")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
