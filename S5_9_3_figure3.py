"""Rebuild Figure 3 from solved S5.9 panels and, optionally, the S5.8 country runs."""
import argparse
from pathlib import Path

import S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves as chain
from figure3_results import add_reference_args, references


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=chain.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source", choices=["merged", "serial"], default="merged")
    parser.add_argument("--mode", choices=["quick", "exact"], default="exact")
    parser.add_argument("--cases", default="low,medium,high")
    parser.add_argument("--country-dir", type=Path, help="S5.8 merged or serial directory with country_strategy_long.csv")
    prices = parser.add_mutually_exclusive_group()
    prices.add_argument("--solve-prices", action="store_true", help="Run the two partial packages per panel, then plot")
    prices.add_argument("--prices-only", action="store_true", help="Only run the selected panels' 1.5°C price grids")
    prices.add_argument("--use-prices", action="store_true", help="Require matching completed S5.7.3 price grids")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--land-price-grid", default="")
    add_reference_args(parser)
    args = parser.parse_args(argv)
    targets = references(args)
    cases = chain.parse_cases(args.cases)
    if args.threads < 1 or not cases:
        parser.error("Supply positive threads and at least one case")
    if not args.prices_only and cases != chain.PANEL_CASES:
        parser.error("Figure 3 requires low, medium and high in order. Use --prices-only for a subset.")
    if args.land_price_grid and not (args.solve_prices or args.prices_only):
        parser.error("--land-price-grid requires --solve-prices or --prices-only")
    if args.prices_only and args.country_dir:
        parser.error("--prices-only does not use country data")
    root = chain.resolve_output_root(args.output_root)
    panels = {}
    checks = []
    for case in cases:
        panel = (root / case.scenario / "merged" if args.source == "merged"
                 else chain._panel_stage(root, args.mode) / case.scenario)
        chain._validate_panel(panel, case, mode=args.mode, rows=checks)
        panels[case.scenario] = panel
    failed = [c for c in checks if c["status"] == "FAIL"]
    if failed:
        raise ValueError(f"Cannot use incomplete or invalid S5.9 panels: {failed}")
    if args.solve_prices or args.prices_only:
        chain._run_cdr(root, cases, checks, mode=args.mode, panel_dirs=panels, targets=[args.target_15c],
                       land_price_grid=args.land_price_grid, threads=args.threads, stop_on_error=True)
        if args.prices_only:
            return
    country_data = None
    if args.country_dir:
        import S5_8_3_prepare_country_dominant_mitigation_intervention as country
        destination = root / "05_figure3d"
        country.main(["--input-dir", str(args.country_dir), "--output-dir", str(destination),
                      "--metric", "domestic", "--strict", "--plot"])
        country_data = destination / "figure3d_country_dominant_intervention.csv"
    book, maximum = chain._combine_workbooks(root, cases, mode=args.mode, panel_dirs=panels,
        targets=targets, priced_targets=[args.target_15c] if (args.solve_prices or args.use_prices) else [])
    png, svg = chain._run_plot(root, book, cases, mode=args.mode, max_baseline=maximum, country_data=country_data)
    print(f"[Figure 3] {book}\n[Figure 3] {png}\n[Figure 3] {svg}")


if __name__ == "__main__":
    main()
