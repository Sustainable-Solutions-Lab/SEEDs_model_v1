"""Render the S5.9 MACC workbook, optionally with the validated S5.8 country map."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from config_paths import get_results_base
from figure3_results import COST, PRICE, KINDS, STRATEGY_METADATA

SHEET_SPECS = [("low_Bio", "a. Low bioenergy"), ("medium_Bio", "b. Medium bioenergy"),
               ("high_Bio", "c. High bioenergy")]
LEGACY_COLUMNS = ["Reduce ruminate", "Reduce waste", "Yield rate", "Feed efficiency",
                  "Enteric fermentation management", "Manure management", "Crop residue+soil management",
                  "Rice cultivation", "Fertilizer efficiency"]
BLUE, PURPLE, INK = "#38577E", "#673971", "#172E3E"


def _prepare_sheet(frame):
    """Read an original S5.7 workbook without inventing climate or price annotations."""
    aliases = {STRATEGY_METADATA[k]["display_name"]: k for k in KINDS}
    aliases.update(zip(LEGACY_COLUMNS, KINDS))
    frame = frame.rename(columns=aliases)
    base = frame[frame.Price_USD_per_Ton.eq("Baseline emission")]
    if len(base) != 1:
        raise ValueError("Expected one baseline emission row")
    value = base.iloc[0][KINDS + ["Wood harvest+Fire"]].astype(float)
    numeric = frame[~frame.Price_USD_per_Ton.isin(["Baseline emission", "Max abatement"])]
    table = numeric[KINDS].astype(float).copy()
    table[COST] = numeric.Price_USD_per_Ton.astype(float)
    if not np.isfinite(table).all().all() or not np.isfinite(value).all() or not table[COST].is_unique:
        raise ValueError("Missing or duplicate MACC data")
    table["baseline_gt"] = value.sum()
    table["remaining_gt"] = value.sum() - table[KINDS].sum(axis=1)
    return table.sort_values(COST)


def _draw_panel(ax, data, notes, title, deployment, limits):
    x = data[COST].to_numpy(float)
    baseline = float(data.baseline_gt.iloc[0])
    if (len(x) < 2 or x[0] != 0 or x[-1] != 1000 or not (np.diff(x) > 0).all()
            or not np.isfinite(data[[*KINDS, "baseline_gt", "remaining_gt", COST]]).all().all()
            or (data[KINDS] < -1e-9).any().any() or (data[KINDS].diff() < -1e-9).any().any()
            or not np.allclose(baseline - data[KINDS].sum(axis=1), data.remaining_gt, rtol=0, atol=1e-8)):
        raise ValueError(f"Invalid cost axis or unbalanced stack for {title}")
    upper = np.full_like(x, baseline)
    for kind in KINDS:
        lower = upper - data[kind].to_numpy(float)
        ax.fill_between(x, upper, lower, color=STRATEGY_METADATA[kind]["color"],
                        edgecolor="white", linewidth=.4)
        upper = lower
    ax.fill_between(x, upper, 0, color="#e0e3e7")
    ax.axhline(baseline, color=INK, lw=.95, ls=(0, (5, 3)))
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=26)
    ax.text(0, 1.03, deployment, transform=ax.transAxes, fontsize=8.1, color="#546779")
    ax.set(xlim=(0, 1000), ylim=limits, xticks=np.arange(0, 1001, 200))
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("${x:.0f}"))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=7, integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.3, color=INK, length=4)
    ax.set_xlabel("Abatement cost (US$ per t CO₂-eq)", fontsize=9, labelpad=6)
    if notes.empty:
        return
    for label, color in [("2°C", BLUE), ("1.5°C", PURPLE)]:
        target, = notes.loc[notes.pathway.eq(label), "target_gt"].unique()
        ax.axhline(target, color=color, linestyle=(0, (6, 3)), linewidth=1)
        ax.text(1.012, target, label, transform=ax.get_yaxis_transform(), va="center",
                color=color, fontsize=8, weight="bold")
    for row in notes.loc[notes.pathway.eq("1.5°C")].to_dict("records"):
        level = row[COST]
        if row["cdr_gap_gt"] > 0:
            xpos = min(level, 990)
            ax.annotate("", (xpos, row["remaining_gt"]), (xpos, row["target_gt"]),
                        arrowprops=dict(arrowstyle="|-|", lw=.95, color=INK, shrinkA=0, shrinkB=0))
        price = row[PRICE]
        if row["price_status"] == "target_not_reached_within_grid":
            price_text = "outside grid"
        elif pd.isna(price):
            price_text = "not run"
        else:
            price_text = ("≈" if str(row["price_status"]).startswith("interpolated") else "") + f"US${price:,.0f}"
        ax.text(.01 if level == 200 else .54, -.205,
                f"At US${level:,.0f}\nCDR gap  {row['cdr_gap_gt']:.2f} Gt\nLand price  {price_text}",
                transform=ax.transAxes, va="top", color=INK, fontsize=8.1, linespacing=1.45)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-xlsx", type=Path)
    parser.add_argument("--sheets")
    parser.add_argument("--titles")
    parser.add_argument("--country-data", type=Path)
    parser.add_argument("--output-stem", default="Figure3_abc")
    parser.add_argument("--y-max", type=float)
    parser.add_argument("--dpi", type=int, default=380)
    args = parser.parse_args(argv)
    root = Path(get_results_base())
    out = root / "Plot" / "Fig3"
    out.mkdir(parents=True, exist_ok=True)
    path = args.input_xlsx or root / "Plot/Fig4/Figure4_v2.xlsx"
    with pd.ExcelFile(path) as workbook:
        sheets = (args.sheets.split(",") if args.sheets else
                  [s for s in workbook.sheet_names if not s.startswith("_")])
        titles = args.titles.split(",") if args.titles else [dict(SHEET_SPECS).get(s, s) for s in sheets]
        if len(titles) != len(sheets) or not sheets:
            raise ValueError("Provide one title per requested sheet")
        current = "_curve" in workbook.sheet_names
        if current:
            curves = workbook.parse("_curve")
            annotations = workbook.parse("_brackets")
            provenance = workbook.parse("_provenance").set_index("sheet")
        panels = []
        for sheet, title in zip(sheets, titles):
            if current:
                data = curves[curves.sheet.eq(sheet)].sort_values(COST)
                notes = annotations[annotations.sheet.eq(sheet)]
                meta = provenance.loc[sheet]
                if len(notes) != 4 or data.empty:
                    raise ValueError(f"Incomplete Figure 3 source data for {sheet}")
                fields = [f"BASE {data.baseline_gt.iloc[0]:.2f} Gt"]
                if pd.notna(meta.get("primary_target_ej_yr")):
                    fields.append(f"{meta.primary_target_ej_yr:.1f} EJ/yr target")
                if pd.notna(meta.get("dedicated_cropland_share_pct")):
                    fields.append(f"{meta.dedicated_cropland_share_pct:.1f}% dedicated")
                panels.append((data, notes, title, "  ·  ".join(fields)))
            else:
                panels.append((_prepare_sheet(workbook.parse(sheet)), pd.DataFrame(), title, ""))

    if args.country_data:
        import SP_M3d_Figure_country_dominant_mitigation_intervention as geo
        source = geo._load_source(args.country_data)
        joined, audit = geo.prepare_geometry_join(source,
            pd.read_excel(geo.DEFAULT_REGION_DICTIONARY, sheet_name="region"),
            geo.gpd.read_file(geo.DEFAULT_WORLD_SHAPEFILE))
        audit.to_csv(out / "figure3d_geometry_join_audit.csv", index=False)
        if not audit.geometry_matched.all():
            raise ValueError("Unmatched model countries in Figure 3d. See geometry join audit.")
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42,
                         "text.parse_math": False, "axes.labelcolor": INK, "axes.edgecolor": INK})
    top = max(t[0].baseline_gt.max() for t in panels)
    low = min(0, min(t[0].remaining_gt.min() for t in panels))
    if current:
        top = max(top, annotations.target_gt.max())
        low = min(low, annotations.target_gt.min())
    bottom = min(0, np.floor(low) - (low < 0))
    ytop = max(np.ceil(top + .3), args.y_max or 0)
    height = 13.3 if args.country_data else 7.4
    fig = plt.figure(figsize=(12.6, height), facecolor="white")
    def rect(x, y, w, h):
        return [x, 1 - (y+h)/height, w, h/height]
    count = len(panels)
    for i, panel in enumerate(panels):
        ax = fig.add_axes(rect(.063 + i*.94/count, .76, .94/count - .064, 3.64))
        _draw_panel(ax, *panel, (bottom, ytop))
        if i == 0:
            ax.set_ylabel("Remaining GHG emissions (Gt CO₂-eq per year)", fontsize=9, labelpad=8)
    if current:
        caption = ("1.5°C CDR gap (Eₗᵤ/L) in Gt CO₂/yr   ·   Land price in US$/t CO₂-eq from partial-package reruns   ·   Grey shows remaining emissions")
        if set(provenance.run_mode) == {"quick"}:
            caption = "DIAGNOSTIC ONLY    ·    Scaled singleton estimates    ·    " + caption
        fig.text(.062, 1-5.94/height, caption, color="#445b6f", fontsize=8)
    groups = [("A/P", KINDS[:2]), ("L/A", KINDS[2:4]), (r"$E_{\mathrm{AP}}/A$", KINDS[4:7]), ("", KINDS[7:])]
    for i, (name, kinds) in enumerate(groups):
        x = [.063, .261, .486, .781][i]
        fig.text(x, 1-6.27/height, name, parse_math=True, color=INK, weight="bold", fontsize=8.2)
        for j, kind in enumerate(kinds):
            y = 6.48 + j*.285
            fig.add_artist(Rectangle((x, 1-(y+.11)/height), .013, .135/height,
                                     facecolor=STRATEGY_METADATA[kind]["color"], transform=fig.transFigure))
            fig.text(x+.018, 1-y/height, STRATEGY_METADATA[kind]["display_name"], va="top", fontsize=8.6, color=INK)
    if args.country_data:
        ax = fig.add_axes(rect(.061, 7.48, .88, 5.38))
        geo.draw_country_map(ax, joined, "d. Intervention with the largest domestic mitigation potential", legend=False)
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(out / f"{args.output_stem}.{ext}", dpi=args.dpi, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)
    print(f"[Figure 3] {out / args.output_stem}")


if __name__ == "__main__":
    main()
