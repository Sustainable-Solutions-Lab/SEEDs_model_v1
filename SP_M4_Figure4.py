"""Render the eight Figure 4 panels using already audited numerical tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from figure4_data import DIMS, DRIVERS, KINDS


BANDS = ["#426841", "#f09ca3", "#931642", "#e87346", "#22afce", "#81ccb2",
         "#ffbb59", "#0069ab", "#5d519c", "#c8e8c1", "#a3a1a3"]
CURVES = ["YlOrBr", "BuGn", "Purples", "RdPu"]
LABELS = {
    "Emission intensity": "Reduce emission intensity", "Reduce Ruminate": "Reduce ruminant intake",
    "Improve fertilizer efficiency": "Improve nitrogen efficiency",
    "Rest of South-Southeast Asia": "Rest of South & Southeast Asia",
    "Rest of Latin America & Caribbean": "Rest of Latin America & Caribbean",
}
ORDER = {
    "a": list(KINDS.values()),
    "b": ["Ag land abandonment", "De/Reforestation", "Enteric fermentation", "Manure management and application"],
    "c": ["Cattle and buffalo", "Other meat and dairy", "Maize", "Sugar and oil crops", "Rice"],
    "d": ["Rest of Africa", "Rest of South-Southeast Asia", "D. R. Congo", "China", "Rest of Latin America & Caribbean"],
}
COLORS = {"a": range(9), "b": [3, 2, 8, 7, 6, 4, 1, 5, 9, 0, 10],
          "c": [8, 7, 2, 3, 5, 6, 1, 0, 9, 4, 10], "d": [2, 5, 0, 8, 3, 6, 1, 4, 7, 9, 10]}


def render(shares, summary, curves, levels, info, out, prefix):
    old = "counts" in info
    title = {"Figure4_historical_diagnostic": "Historical diagnostic  /  Different sample sets and definitions",
             "Figure4_fast_preview": "Fast-output preview  /  Six panels",
             "Figure4_preview": "Monte Carlo preview", "Figure4": "Figure 4"}[prefix]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.edgecolor": "#44515b", "axes.linewidth": .75})
    fig = plt.figure(figsize=(15.6, 10.3), facecolor="white")
    grid = fig.add_gridspec(2, 4, left=.059, right=.986, top=.878, bottom=.151, hspace=1.20, wspace=.235)
    fig.text(.059, .953, title, fontsize=14, weight="bold", color="#253743")
    colors = ["#00845c", "#146cbb", "#38424b"]
    handles = [Line2D([], [], ls="--", color=color, label=f"{name}   {level:.2f}")
               for (name, level), color in zip(levels.items(), colors)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.989, .976), ncol=3,
               frameon=False, fontsize=10, handlelength=2.3, columnspacing=1.4)
    note = ("Archived regression shares and quartiles. The historical thresholds are shown for comparison only."
            if old else f"{info['accepted']:,} accepted of {info['attempted']:,} attempted draws. "
            f"{info['below_plot'] + info['above_plot']:,} lie outside the plotted range and remain in the statistics. "
            "Gaps indicate unsupported fits.")
    fig.text(.059, .926, note, color="#44515b", fontsize=10)
    ymax = curves.loc[curves.emissions_gt.between(-3, 60), "smoothed_count"].max() * 1.08
    for row, panels in enumerate((DIMS, DRIVERS)):
        for j, panel in enumerate(panels):
            ax = fig.add_subplot(grid[row, j])
            group = shares[shares.panel.eq(panel)]
            title = DRIVERS[panel][1] if row else DIMS[panel] + " importance"
            ax.set_title(f"{panel}   {title}", loc="left", pad=9, fontsize=11, weight="bold")
            if row == 0 and group.empty:
                ax.set_axis_off()
                ax.text(.5, .5, "Detailed country and commodity\naccounts required", color="#566872",
                        ha="center", va="center", transform=ax.transAxes)
                continue
            if old:
                ax.text(1, 1.055, f"n = {info['counts'][panel]:,}", ha="right", transform=ax.transAxes,
                        fontsize=8, color="#566872")
            ax.set_xlim(-3, 60)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
            ax.tick_params(axis="both", length=3, labelsize=8)
            for i, (level, color) in enumerate(zip(levels.values(), colors)):
                ax.axvline(level, color=color, ls=(3*i, (3, 3)), lw=1, alpha=.86, zorder=4)
            if not row:
                table = group.pivot(index="target_gt", columns="category", values="share_pct").sort_index()
                table = table.rename(columns=LABELS)
                if panel == "a":
                    table = table.rename(columns={"Crop residue management": KINDS["crop_soil_management_ratio"]})
                avg = table.loc[np.isclose(table.index, np.round(table.index))].mean()
                main = avg.drop("Other", errors="ignore").nlargest(10).index.tolist()
                order = [c for c in ORDER[panel] if c in main] + [c for c in main if c not in ORDER[panel]]
                rest = table.columns.difference(main)
                if len(rest):
                    table["Other"] = table[rest].sum(axis=1)
                    order.append("Other")
                palette = [BANDS[10 if c == "Other" else COLORS[panel][i]] for i, c in enumerate(order)]
                # Never connect two sides of a skipped target range.
                for loc in np.split(np.arange(len(table)), np.flatnonzero(np.diff(table.index) > 1.00001) + 1):
                    sub = table.iloc[loc]
                    ax.stackplot(sub.index.to_numpy(), sub[order].to_numpy().T, colors=palette, linewidth=0)
                ax.set_ylim(0, 100)
                if not j:
                    ax.set_ylabel("Relative importance (%)")
                labels = [Patch(facecolor=color, label=c) for c, color in zip(order, palette)]
                ax.legend(handles=labels, loc="upper left", bbox_to_anchor=(-.01, -.125), frameon=False,
                          fontsize=8.5, labelspacing=.27, handlelength=1.15, borderaxespad=0.)
            else:
                curve = curves[curves.panel.eq(panel)]
                stats = summary[summary.panel.eq(panel)].sort_values("quartile")
                ax.set_ylim(0, ymax)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#e0e6e8", lw=.6)
                if not j:
                    ax.set_ylabel("Simulations per 1 Gt bin")
                for stat, color in zip(stats.itertuples(), plt.get_cmap(CURVES[j])(np.linspace(.88, .37, 4))):
                    line = curve[curve.quartile.eq(stat.quartile)]
                    ax.plot(line.emissions_gt, line.smoothed_count, lw=2.2, color=color,
                            label=f"Q{stat.quartile}   {stat.mean_value:.3g}")
                leg = ax.legend(loc="upper center", bbox_to_anchor=(.5, -.115), frameon=False, ncol=2,
                                fontsize=9, handlelength=1.6, title=f"Quartile mean ({DRIVERS[panel][2]})")
                leg.get_title().set_color("#44515b")
    fig.text(.524, .028, "Annual net land-related GHG emissions in 2080 (Gt CO₂-eq/yr)",
             fontsize=11, weight="bold", ha="center")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"{prefix}.{ext}", dpi=200)
    plt.close(fig)
