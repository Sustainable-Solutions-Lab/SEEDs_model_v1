"""Reproduce Figure 1c-e and isolate the historical N2O unit effect without editing inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from S5_3_6_figure2_ensemble import GASES, KEY, SERIES

YEARS = [f"Y{year}" for year in range(2020, 2101, 10)]
PANELS = {"c": "", "d": "|Land", "e": "|Agriculture"}
N2O = "Emissions|N2O|AFOLU"
CHILDREN = [N2O + PANELS[p] for p in ("d", "e")]


def n2o_scale(targets):
    anchors = targets.loc[targets.Region.eq("World") & targets.Variable.isin([N2O, *CHILDREN])]
    if not anchors.Unit.eq("kt N2O/yr").all() or len(anchors) != 3 or not anchors.Variable.is_unique:
        raise ValueError("Expected three distinct World AFOLU N2O anchors in kt N2O/yr")
    values = anchors.set_index("Variable")[["target_2010", "target_2020"]]
    components = values.loc[CHILDREN].sum(min_count=2)
    for factor in (1, 1000):
        if np.allclose(values.loc[N2O], components * factor, rtol=1e-9, atol=1e-9):
            return factor
    raise ValueError("Unresolved N2O discrepancy between parent and components at the two anchors")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harmonized", required=True, type=Path)
    ap.add_argument("--ar6-world", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cols = [*SERIES, "Y2010", *YEARS]
    raw_names = {col[1:]: col for col in cols[len(SERIES):]}
    chunks = pd.read_csv(args.ar6_world, usecols=[*SERIES, *raw_names], chunksize=40000)
    ar6 = pd.concat([d.loc[d.Region.eq("World") & d.Variable.isin(CHILDREN)] for d in chunks])
    ar6 = ar6.rename(columns=raw_names)
    results, checks = [], []
    with pd.ExcelFile(args.harmonized) as book:
        for group in ("1.5D", "2D"):
            targets = book.parse(group + "_targets_final")
            factor = n2o_scale(targets)
            annual = book.parse(group + "_harmonized")
            summary = book.parse(group + "_summary_amount")
            raw = book.parse(group, usecols=cols)
            raw = pd.concat([raw[raw.Variable.isin(CHILDREN)], ar6], ignore_index=True)
            annual = annual.loc[annual.Region.eq("World")].drop_duplicates([*KEY, "Variable"], keep="last")
            annual = annual.loc[annual.filter(regex=r"^Y\d{4}$").abs().gt(1e-12).any(axis=1)]
            # Reconstruct the archived calibration before testing a different historical scale.
            parts = annual.loc[annual.Variable.isin(CHILDREN), cols].merge(
                raw, on=SERIES, how="left", suffixes=("", "_raw"), validate="one_to_one")
            expected = parts.Variable.map(targets.loc[targets.Region.eq("World")].set_index("Variable").target_2020)
            if not np.allclose(parts.Y2020, expected) or not parts.Y2020_raw.gt(0).all():
                raise ValueError(f"Missing source series or inconsistent N2O anchors in {group}")
            for year in YEARS:
                beta = (2100 - int(year[1:])) / 80
                model = parts[year + "_raw"]
                # Supplementary AR6 records lacking 2010 use a declining offset.
                slope = np.where(parts.Y2010_raw.isna(), 1., model / parts.Y2020_raw)
                replay = model + beta * slope * (expected - parts.Y2020_raw)
                if not np.allclose(parts[year], replay, rtol=1e-9, atol=1e-9):
                    raise ValueError(f"Unable to reproduce {group} N2O calibration in {year}")
                parts[year] = beta * slope * (factor - 1) * expected * GASES[N2O][1]
            checks.append(dict(group=group, component_scale=factor, n2o_series=len(parts),
                               offset_series=int(parts.Y2010_raw.isna().sum())))
            for panel, suffix in PANELS.items():
                item = "Emissions|CO2eq|AFOLU" + suffix
                units = {k + suffix: unit for k, (unit, _) in GASES.items()}
                rows = annual.loc[annual.Variable.isin(units)].copy()
                if not rows.Unit.eq(rows.Variable.map(units)).all():
                    raise ValueError(f"Invalid gas unit in {group} panel {panel}")
                # The paper uses available gases for the parent, all three for Land,
                # and requires CH4 and N2O for Agriculture. Keep each panel's own set.
                present = rows.groupby(KEY).Variable.agg(set)
                required = set(units) if panel == "d" else set()
                if panel == "e":
                    required = set(units) - {"Emissions|CO2|AFOLU|Agriculture"}
                keep = present[present.map(required.issubset)].index
                weights = rows.Variable.map({k + suffix: v[1] for k, v in GASES.items()})
                amounts = rows[YEARS].mul(weights, axis=0).set_index([rows.Model, rows.Scenario])
                totals = amounts.groupby(level=KEY).sum().loc[keep]
                totals = totals.mask(amounts.isna().groupby(level=KEY).any().loc[keep])
                corrected = totals
                if panel != "c":
                    delta = parts[parts.Variable.eq(N2O + suffix)].set_index(KEY)[YEARS]
                    corrected = totals + delta.loc[keep]
                saved = summary.loc[summary.Variable.eq(item) & summary.Stat.eq("average")
                                    & summary.Region.eq("World") & summary.Unit.eq("Mt CO2eq/yr"), YEARS]
                if len(saved) != 1 or not np.allclose(saved.iloc[0] / 1000, totals.mean(), atol=1e-10, rtol=1e-10):
                    raise ValueError(f"Figure 1{panel} {group} differs from the archived plotting data")
                for year in YEARS:
                    results.append(dict(panel=panel, group=group, year=int(year[1:]), n=int(totals[year].count()),
                                        workbook_gt=saved.iloc[0][year] / 1000, replay_gt=totals[year].mean(),
                                        n2o_rescaled_gt=corrected[year].mean()))
    frame = pd.DataFrame(results)
    frame.to_csv(out / "figure1_panel_audit.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "figure1_n2o_check.csv", index=False)
    print(frame.loc[frame.year.eq(2080)].to_string(index=False))


if __name__ == "__main__":
    main()
