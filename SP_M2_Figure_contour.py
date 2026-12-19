"""Figure 2 a-i. Plot actual PALE ratios or an explicitly marked legacy diagnostic."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

from figure2_data import PANELS
from S5_3_5_figure2_references import AR6, DEFAULTS, POOLED_COUNTS, STUDY, ensemble_means

COLORS = {"1.5°C": "#43194f", "2°C": "#244e94", "Current": "#08735c",
          "RCP4.5": "#e6531f", "RCP8.5": "#9b0639"}
# Values in the working draft are checkpoints only. Never condition a surface on them.
CHECKS = {("e", 0, 0): 17.9, ("e", -60, 0): 10.9, ("e", 0, -60): 13.8,
          ("e", -60, -60): 9.0, ("f", 0, 0): 30., ("h", -60, -60): 2.4,
          ("d", -60, -60): 6., ("g", -60, -60): .3}


def history(path):
    raw = pd.read_csv(path, low_memory=False)
    data = raw.loc[raw.plot_data_status.eq("observed") & raw.run_status.isin(["ok", "resumed"])
                   & raw.target_year.eq(2080)].copy()
    if "is_interpolated" in data and data.is_interpolated.astype(str).str.lower().isin(["true", "1", "1.0"]).any():
        raise ValueError("Observed rows cannot be labelled interpolated")
    panel_keys = {v: k for k, v in PANELS.items()}
    data["panel"] = [panel_keys[pair] for pair in zip(data.forest_area_change_pct,
                                                       data.ruminant_kcal_share_cap_pct)]
    center = data.loc[data.panel.eq("e") & data.yield_change_pct.eq(0)
                      & data.emission_factor_change_pct.eq(0)]
    if len(center) != 1:
        raise ValueError("Legacy preview requires one observed e control")
    for axis, col in (("x_pct", "pale_ag_intensity_gt_per_kcal"), ("y_pct", "pale_l_per_a_ha_per_kcal")):
        ref = center[col].item()
        if not ref > 0:
            raise ValueError("Invalid legacy reference")
        data[axis] = 100 * (data[col] / ref - 1)
    data["emissions_gt"] = data.pale_total_emissions_gt_co2eq_yr
    if not np.allclose(data.emissions_gt, data.afolu_emissions_gt_co2eq_yr):
        raise ValueError("Legacy AFOLU totals differ from reported PALE totals")
    print(f"[Figure 2] legacy diagnostic: included {len(data)}, excluded {len(raw)-len(data)}")
    return data[["scenario_id", "panel", "x_pct", "y_pct", "emissions_gt"]]


def load_points(paths):
    columns = ["label", "panel", "x_pct", "y_pct", "emissions_gt", "food_basis", "source"]
    if not paths:
        return pd.DataFrame(columns=columns)
    points = pd.concat([pd.read_csv(path)[columns] for path in paths], ignore_index=True)
    if (points[columns].isna().any().any() or points.label.duplicated().any()
            or not points.label.isin({**STUDY, **AR6}).all() or not points.panel.isin(PANELS).all()
            or not points.food_basis.eq("human_food_kcal").all()
            or not points.source.astype(str).str.strip().ne("").all()
            or not np.isfinite(points[["x_pct", "y_pct", "emissions_gt"]]).all().all()
            or (points[["x_pct", "y_pct"]].abs() > 60).any().any()):
        raise ValueError("Each benchmark needs a unique label, panel, visible coordinates, emissions and source")
    return points


def surface(data, grid):
    # Multiple solved controls can land at the same realized coordinates.
    stats = data.groupby(["x_pct", "y_pct"], as_index=False).emissions_gt.mean()
    xy = stats[["x_pct", "y_pct"]].to_numpy()
    if len(xy) < 3 or np.linalg.matrix_rank(xy - xy[0]) < 2:
        raise ValueError("At least three non-collinear observations per panel are required")
    interpolator = LinearNDInterpolator(xy, stats.emissions_gt, fill_value=np.nan)
    z = interpolator(*np.meshgrid(grid, grid))
    if not np.isfinite(z).any():
        raise ValueError("No supported area in the plotted PALE domain")
    return z


def render(data, points, levels, out, legacy=False, publication=False):
    if (set(data.panel) != set(PANELS) or data.scenario_id.duplicated().any()
            or not np.isfinite(data[["x_pct", "y_pct", "emissions_gt"]]).all().all()):
        raise ValueError("Expected nine panels with unique runs and finite coordinates and emissions")
    grid = np.arange(-60, 61)
    norm = Normalize(0, 65)
    cmap = matplotlib.colormaps["Spectral_r"].copy()
    cmap.set_bad("#edf0f2")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none",
                         "axes.linewidth": .8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 3, figsize=(10.7, 10.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=.14, right=.834, top=.89, bottom=.14, hspace=.092, wspace=.092)
    ticks = np.arange(-60, 61, 20)
    rows, audits, grids = [], [], []
    for j, pct in enumerate((1, 13, 25)):
        axes[0, j].set_title(f"{pct}% ruminant calories" + (" (current)" if pct == 13 else ""),
                             color="#911a41", weight="bold", pad=10, size=10)
    for i, text in enumerate(("−30% forest area", "Current forest area", "+30% forest area")):
        axes[i, 0].set_ylabel(text, color="#54438b", weight="bold", size=10, labelpad=8)
    renderer = fig.canvas.get_renderer()
    for ax, panel in zip(axes.flat, PANELS):
        sub = data.loc[data.panel.eq(panel)]
        z = surface(sub, grid)
        rows.append(dict(panel=panel, observed=len(sub), supported_grid_fraction=np.isfinite(z).mean(),
                         min_gt=sub.emissions_gt.min(), max_gt=sub.emissions_gt.max(),
                         min_x=sub.x_pct.min(), max_x=sub.x_pct.max(), min_y=sub.y_pct.min(), max_y=sub.y_pct.max()))
        grids.append(pd.DataFrame(dict(panel=panel, x_pct=np.tile(grid, len(grid)),
                                       y_pct=np.repeat(grid, len(grid)), interpolated_gt=z.ravel())))
        for (letter, x, y), reference in CHECKS.items():
            if panel == letter:
                value = z[y+60, x+60]
                audits.append(dict(panel=panel, x_pct=x, y_pct=y, draft_gt=reference,
                                   surface_gt=value, difference_gt=value-reference,
                                   support="interpolated" if np.isfinite(value) else "outside_hull"))
        im = ax.pcolormesh(grid, grid, z, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
        ax.set(xticks=ticks, yticks=ticks, xlim=(-60, 60), ylim=(-60, 60), aspect="equal")
        ax.tick_params(length=3, pad=3, labelsize=8)
        ax.apply_aspect()
        frame = ax.get_window_extent().padded(-3)
        letter = ax.text(.045, .945, panel, transform=ax.transAxes, va="top", size=12, weight="bold",
                         zorder=7, color="#142637", path_effects=[pe.withStroke(linewidth=2, foreground="white")])
        occupied = [letter.get_window_extent(renderer).padded(2)]
        local_points = points.loc[points.panel.eq(panel)]
        for point in local_points.itertuples():
            marker, = ax.plot(point.x_pct, point.y_pct, "o", ms=5, color="white" if point.label in STUDY else "#ffe191",
                              mec="#252e48", mew=.9, zorder=5)
            occupied.append(marker.get_window_extent(renderer).padded(1))
        for point in local_points.itertuples():
            local = point.label in STUDY
            label = f"{point.label} {STUDY[point.label][1]}" if local else point.label.replace(" [", "\n[")
            label = label.replace("Sustainable demand", "Sustainable\ndemand")
            annotation = ax.annotate(label, (point.x_pct, point.y_pct), textcoords="offset points", xytext=(0, 0),
                                     fontsize=7.6, weight="bold", zorder=6, annotation_clip=False,
                                     color="white" if local else "#101c26", path_effects=[pe.withStroke(
                                         linewidth=1.6, foreground="#1c3048" if local else "white")])
            side = 1 if point.x_pct <= 0 else -1
            for dx, dy in [(side*6, 0), (-side*6, 0), (0, 6), (0, -6),
                           (side*6, 6), (side*6, -6), (-side*6, 6), (-side*6, -6)]:
                annotation.set_position((dx, dy))
                annotation.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
                annotation.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")
                box = annotation.get_window_extent(renderer).padded(1)
                if frame.contains(*box.p0) and frame.contains(*box.p1) and not any(box.overlaps(b) for b in occupied):
                    occupied.append(box)
                    break
            else:
                raise ValueError(f"No clear label placement for {point.label} in {panel}")
        for label, value in levels.items():
            if np.nanmin(z) < value < np.nanmax(z):
                lines = ax.contour(grid, grid, z, levels=[value], colors=[COLORS[label]], linewidths=1.3)
                if not legacy:
                    labels = ax.clabel(lines, fmt={value: label}, fontsize=7.5, inline=False)
                    for item in labels:
                        box = item.get_window_extent(renderer).padded(2)
                        if not frame.contains(*box.p0) or not frame.contains(*box.p1) or any(
                                box.overlaps(b) for b in occupied):
                            item.set_visible(False)
                        else:
                            occupied.append(box)
                            item.set_path_effects([pe.withStroke(linewidth=2, foreground="#ffffffed")])
    cax = fig.add_axes([.862, .365, .017, .38])
    bar = fig.colorbar(im, cax=cax, extend="both", ticks=np.arange(0, 61, 10))
    bar.set_label("Annual land-related GHG emissions\n(Gt CO₂-eq per year)", size=10, labelpad=9)
    fig.text(.488, .08, "Change in production emission intensity, E$_{AP}$/A (%)", ha="center", size=11)
    fig.text(.035, .515, "Change in production land intensity, L/A (%)", va="center", rotation=90, size=11)
    handles = [Line2D([0], [0], color=COLORS[k], lw=2, label=f"{k}   {v:.2f}") for k, v in levels.items()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.842, .237), frameon=False,
               fontsize=8.4, handlelength=1.65, labelspacing=.85)
    title = "Land-related emissions in 2080"
    note = "Relative to 2020    •    A = annual human food energy    •    Grey indicates no interpolation support"
    if legacy:
        title = "Historical S5.3 diagnostic    /    2080 control reference"
        note = "Food-energy proxy relative to the 2080 e control    •    Grey indicates no interpolation support"
    elif not publication:
        title += "    /    Analysis preview"
    fig.text(.14, .955, title, ha="left", fontsize=14, weight="bold", color="#82233b" if legacy else "#192d45")
    fig.text(.488, .033, note, ha="center", size=9, color="#465765")
    prefix = "legacy_preview" if legacy else "Figure2" if publication else "Figure2_preview"
    fig.savefig(out / f"{prefix}.png", dpi=260)
    fig.savefig(out / f"{prefix}.pdf", dpi=300)
    fig.savefig(out / f"{prefix}.svg", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "panel_coverage.csv", index=False)
    pd.DataFrame(audits).to_csv(out / "draft_checkpoints.csv", index=False)
    pd.concat(grids).to_csv(out / "surface_grid.csv", index=False)
    data.to_csv(out / "observed_points.csv", index=False)
    print(f"[Figure 2] {prefix} saved to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--results", type=Path, help="Merged S5_3_4 output")
    group.add_argument("--legacy", type=Path, help="Historical S5.3 plot-ready CSV, diagnostic only")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points", type=Path, action="append", default=[])
    parser.add_argument("--ensemble", type=Path, action="append", default=[])
    parser.add_argument("--publication", action="store_true", help="Require all scenario points and ensemble levels")
    parser.add_argument("--target-15c", type=float)
    parser.add_argument("--target-2c", type=float)
    parser.add_argument("--rcp45", type=float)
    parser.add_argument("--rcp85", type=float)
    args = parser.parse_args(argv)
    if args.legacy:
        if args.points or args.publication:
            parser.error("Legacy food-energy ratios cannot be combined with current benchmarks")
        data = history(args.legacy)
        current, base_label = 13.2, "legacy plotting preset"
    else:
        data = pd.read_csv(args.results)
        if (data.empty or not data.planned_points.eq(len(data)).all()
                or not data.status.eq("accepted").all() or not data.year.eq(2080).all()
                or not data.food_basis.eq("human_food_kcal").all()
                or data[["run_id", "experiment", "draw", "panel"]].isna().any().any()
                or data.run_id.duplicated().any() or data.experiment.nunique() != 1
                or data.duplicated(["draw", "panel"]).any()
                or not data.groupby("draw").size().eq(len(PANELS)).all()
                or not np.allclose(data.current_gt, data.current_gt.iloc[0], rtol=1e-7)):
            raise ValueError("Use a single complete verified 2080 Figure 2 merge")
        if args.publication and not data.kind.eq("uniform").any():
            parser.error("An anchors-only pilot cannot represent a Monte Carlo ensemble")
        current, base_label = data.current_gt.iloc[0], "2020 model accounts"
    points = load_points(args.points)
    levels = dict(DEFAULTS, Current=current)
    sources = {k: "prior plotting preset" for k in levels}
    sources["Current"] = base_label
    for label, count in POOLED_COUNTS.items():
        sources[label] = f"2080 ensemble n={count} (net AFOLU incl. LUC, CO2 + CH4 + N2O, SCI + project SCI/AR6, 2026-12-19)"
    if args.ensemble:
        summary = ensemble_means(pd.concat([pd.read_csv(p) for p in args.ensemble], ignore_index=True))
        for label in summary.index:
            levels[label] = summary.at[label, "mean"]
            basis = " (net AFOLU incl. LUC, CO2 + CH4 + N2O)" if label in POOLED_COUNTS else ""
            sources[label] = f"2080 ensemble n={summary.at[label, 'count']}{basis}"
    for label, value in zip(DEFAULTS, (args.target_15c, args.target_2c, args.rcp45, args.rcp85)):
        if value is not None:
            levels[label], sources[label] = value, "command line"
    if not np.isfinite(list(levels.values())).all() or not (levels["1.5°C"] < levels["2°C"]
                                                            and levels["RCP4.5"] < levels["RCP8.5"]):
        parser.error("Require finite levels with 1.5°C below 2°C and RCP4.5 below RCP8.5")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    missing = sorted(set(STUDY).union(AR6).difference(points.label))
    pd.DataFrame({"missing_label": missing}).to_csv(out / "missing_labels.csv", index=False)
    pd.DataFrame([dict(label=k, emissions_gt=levels[k], source=sources[k]) for k in COLORS]).to_csv(
        out / "contour_levels.csv", index=False)
    points.to_csv(out / "annotations.csv", index=False)
    if not points.empty:
        # Scenario checks use the reported runs, never the surface value at a marker.
        checkpoints = points[points.label.isin(STUDY)].copy()
        bounds = {"S1": (20.9, 20.9), "S2": (9.6, 10.5), "S3": (9.6, 10.5), "S4": (9.6, 10.5),
                  "S5": (7.9, 7.9), "S6": (15.2, 15.2), "S7": (.5, .5)}
        checkpoints["draft_low_gt"] = checkpoints.label.map({k: lo for k, (lo, hi) in bounds.items()})
        checkpoints["draft_high_gt"] = checkpoints.label.map({k: hi for k, (lo, hi) in bounds.items()})
        checkpoints.to_csv(out / "study_checkpoints.csv", index=False)
    if args.publication and (missing or any(not sources[k].startswith("2080 ensemble") for k in DEFAULTS)):
        parser.error("Missing benchmark sources or 2080 ensembles. See missing_labels.csv and contour_levels.csv")
    render(data, points, {k: levels[k] for k in COLORS}, out, legacy=bool(args.legacy),
           publication=args.publication)


if __name__ == "__main__":
    main()
