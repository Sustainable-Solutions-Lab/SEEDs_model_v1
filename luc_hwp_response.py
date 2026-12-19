"""Annual harvested-wood accounting with explicit activity and within-year timing.

Historical emission-factor accounts remain quantity * EF (kt CO2 per m3).
Countries without a historical EF use an immediate-emission fraction and three
first-order harvested-wood product pools. Parameters come from the caller; this
module does not calibrate wood density, carbon fractions, or allocation shares.
It does not infer annual harvest from an endpoint quantity or initialize legacy
product stocks. Pool accounting starts with zero stocks at start_year.
"""

import math
from collections import defaultdict

from luc_carbon_response import ResponseSpec, simulate_cohorts


TC_TO_KTCO2 = (44.0 / 12.0) / 1000.0
POOL_NAMES = ("short", "medium", "long")


def _number(value, name, *, positive=False, allow_negative=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not bool")
    try:
        value = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value) or (value <= 0 if positive else value < 0 and not allow_negative):
        qualifier = " and positive" if positive else ("" if allow_negative else " and nonnegative")
        raise ValueError(f"{name} must be finite{qualifier}")
    return value


def _year(value, name):
    value = _number(value, name, positive=True)
    if value != int(value):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _country(value):
    # The caller maps ISO codes and normalizes M49 identifiers. Preserve that
    # representation (including any apostrophe prefix) in returned records.
    if not isinstance(value, str) or not value.strip():
        raise ValueError("M49_Country_Code must be a nonempty normalized string")
    return value.strip()


def _sum(values, name):
    try:
        result = math.fsum(sorted(values))
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite numeric range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _parameters(params):
    if params is None:
        raise ValueError("Theoretical HWP accounting requires explicit wood parameters")
    required = ("rho_wood", "cf_wood", "pi_agb", "frac_HWP", "alloc_HWP", "hl_HWP")
    missing = [key for key in required if key not in params]
    if missing:
        raise ValueError("Missing HWP parameters: " + ", ".join(missing))
    parsed = {key: _number(params[key], key, positive=True)
              for key in ("rho_wood", "cf_wood", "pi_agb")}
    for key in ("cf_wood", "pi_agb"):
        if parsed[key] > 1:
            raise ValueError(f"{key} must not exceed one")
    parsed["frac_HWP"] = _number(params["frac_HWP"], "frac_HWP")
    if parsed["frac_HWP"] > 1:
        raise ValueError("frac_HWP must lie in [0, 1]")
    for key in ("alloc_HWP", "hl_HWP"):
        if not hasattr(params[key], "keys") or set(params[key]) != set(POOL_NAMES):
            raise ValueError(f"{key} must have exactly short, medium and long keys")
        parsed[key] = {pool: _number(params[key][pool], f"{key}.{pool}",
                                     positive=(key == "hl_HWP"))
                       for pool in POOL_NAMES}
    allocation_sum = math.fsum(parsed["alloc_HWP"].values())
    if not math.isclose(allocation_sum, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"alloc_HWP shares must sum to one; received {allocation_sum}")
    # Do not silently renormalize input shares.
    return parsed


def simulate_hwp(roundwood_rows, *, start_year, end_year, timing,
                 historical_efs=None, params=None,
                 missing_year_policy="require_annual", historical_ef_basis="gross_emissions"):
    """Return records, annual diagnostics, final balances and metadata.

    Input is an iterable of dictionaries or a DataFrame with columns
    M49_Country_Code (already normalized string), year, roundwood_m3. Duplicate
    country-year quantities are summed. No rows may fall outside the explicit
    accounting period. Historical EFs are kt CO2 per m3 keyed by the same
    normalized country strings. They are nonnegative by default. Explicit
    ``signed_net_bookkeeping`` retains source net fluxes, including removals;
    these historical Q * EF proxies are not marginal harvest-removal factors.

    ``require_annual`` requires an explicit value, including explicit zeros,
    for every country/year using theoretical HWP accounting. ``endpoint_pulse``
    is an explicitly selected compatibility scenario: omitted years mean zero
    new harvest, never an inferred interpolation. Pools still decay every year.
    It is a scenario label; supplied non-endpoint rows are also retained.

    Historical-EF countries require no pool state. Missing years are not
    inferred: their annual flux fields are None and no emissions record is
    produced. Provided quantities always give exactly quantity * EF.

    ``records`` uses the existing emissions schema and kt CO2. ``annual`` is
    complete for every input country and year; its carbon fields are tC and
    emission fields end in _kt_co2. ``balances`` contains carbon conservation
    diagnostics only for theoretical countries. Existing pre-start HWP stocks
    are not reconstructed. All quantities, including very small fluxes, remain.
    """
    start_year, end_year = _year(start_year, "start_year"), _year(end_year, "end_year")
    if end_year < start_year:
        raise ValueError("end_year must be >= start_year")
    if timing not in {"start_of_year", "uniform_within_year"}:
        raise ValueError("timing must be start_of_year or uniform_within_year")
    if missing_year_policy not in {"require_annual", "endpoint_pulse"}:
        raise ValueError("missing_year_policy must be require_annual or endpoint_pulse")
    if historical_ef_basis not in {"gross_emissions", "signed_net_bookkeeping"}:
        raise ValueError("historical_ef_basis must be gross_emissions or signed_net_bookkeeping")
    if roundwood_rows is None:
        roundwood_rows = []
    elif hasattr(roundwood_rows, "to_dict"):
        roundwood_rows = roundwood_rows.to_dict("records")

    grouped = defaultdict(list)
    row_count = 0
    for row in roundwood_rows:
        country = _country(row["M49_Country_Code"])
        year = _year(row["year"], "roundwood year")
        if not start_year <= year <= end_year:
            raise ValueError(f"Roundwood year {year} for {country} is outside {start_year}–{end_year}")
        quantity = _number(row["roundwood_m3"], f"roundwood_m3 for {country}/{year}")
        grouped[country, year].append(quantity)
        row_count += 1
    quantities = {key: _sum(values, f"roundwood sum for {key}") for key, values in grouped.items()}
    countries = sorted({country for country, _ in quantities})
    efs = {}
    for key, value in (historical_efs or {}).items():
        key = _country(key)
        efs[key] = _number(value, f"historical wood EF for {key}",
                           allow_negative=historical_ef_basis == "signed_net_bookkeeping")
    theoretical = [country for country in countries if country not in efs]
    calibrated = [country for country in countries if country in efs]
    horizon = range(start_year, end_year + 1)
    missing = {country: [year for year in horizon if (country, year) not in quantities]
               for country in countries}
    incomplete = {country: missing[country] for country in theoretical if missing[country]}
    if incomplete and missing_year_policy == "require_annual":
        details = "; ".join(f"{country}: " + ", ".join(map(str, years))
                            for country, years in incomplete.items())
        raise ValueError("Theoretical HWP accounting requires explicit annual roundwood inputs "
                         f"for {start_year}–{end_year}, including zero-harvest years. "
                         "Missing years — " + details + ". No endpoint path was inferred.")
    warnings = []
    if missing_year_policy == "endpoint_pulse":
        warnings.append("endpoint_pulse explicitly treats omitted theoretical-input years as zero new "
                        "harvest; this is a compatibility scenario, not evidence of no harvest. "
                        "No interpolated annual activity path is inferred.")
    hist_missing = {country: missing[country] for country in calibrated if missing[country]}
    if hist_missing:
        warnings.append("Historical-EF emissions are evaluated only for provided years; omitted "
                        "years have unknown flux, not zero flux.")

    parsed = _parameters(params) if theoretical else None
    pool_annual, pool_balances = {}, []
    harvested = {}
    if theoretical:
        specs = {pool: ResponseSpec("exponential", tau=parsed["hl_HWP"][pool] / math.log(2.0))
                 for pool in POOL_NAMES}
        events = []
        factor = parsed["rho_wood"] * parsed["cf_wood"] * parsed["pi_agb"]
        for country in theoretical:
            for year in horizon:
                carbon = quantities.get((country, year), 0.0) * factor
                if not math.isfinite(carbon):
                    raise ValueError(f"Harvested carbon is not finite for {country}/{year}")
                harvested[country, year] = carbon
                for pool in POOL_NAMES:
                    events.append({"country": country, "channel": pool, "year": year,
                                   "carbon": carbon * parsed["frac_HWP"] * parsed["alloc_HWP"][pool]})
        response = simulate_cohorts(events, specs, start_year=start_year,
                                    end_year=end_year, timing=timing)
        for row in response["annual"]:
            pool_annual.setdefault((row["country"], row["year"]), []).append(row)
        pool_balances = response["balances"]

    records, annual, balances = [], [], []
    for country in countries:
        emitted_tc, inputs_tc, direct_kt = [], [], []
        for year in horizon:
            available = (country, year) in quantities
            quantity = quantities.get((country, year))
            if country in efs:
                flux = quantity * efs[country] if available else None
                if flux is not None and not math.isfinite(flux):
                    raise ValueError(f"Historical-EF flux is not finite for {country}/{year}")
                if flux is not None:
                    direct_kt.append(flux)
                detail = {"country": country, "year": year, "mode": "historical_ef",
                          "historical_ef_basis": historical_ef_basis,
                          "input_available": available, "roundwood_m3": quantity,
                          "historical_ef_flux_kt_co2": flux, "instant_kt_co2": None,
                          "hwp_decay_kt_co2": None, "flux_kt_co2": flux,
                          "cumulative_provided_flux_kt_co2": _sum(direct_kt, "EF flux total"),
                          "committed_tc": None, "cumulative_tc": None, "remaining_tc": None}
            else:
                input_tc = harvested[country, year]
                instant_tc = input_tc * (1.0 - parsed["frac_HWP"])
                pool_rows = pool_annual[country, year]
                decay_tc = _sum([r["flux"] for r in pool_rows], "HWP decay total")
                remaining_tc = _sum([r["remaining"] for r in pool_rows], "HWP remaining total")
                emitted_tc.append(instant_tc + decay_tc)
                inputs_tc.append(input_tc)
                cumulative_tc = _sum(emitted_tc, "cumulative carbon emissions")
                committed_tc = _sum(inputs_tc, "cumulative harvested carbon")
                flux = (instant_tc + decay_tc) * TC_TO_KTCO2
                detail = {"country": country, "year": year, "mode": "theoretical_hwp",
                          "input_available": available, "roundwood_m3": quantity if available else 0.0,
                          "historical_ef_flux_kt_co2": None,
                          "instant_kt_co2": instant_tc * TC_TO_KTCO2,
                          "hwp_decay_kt_co2": decay_tc * TC_TO_KTCO2,
                          "flux_kt_co2": flux, "committed_tc": committed_tc,
                          "cumulative_tc": cumulative_tc, "remaining_tc": remaining_tc,
                          "balance_residual_tc": committed_tc - cumulative_tc - remaining_tc,
                          "pools": {r["channel"]: {"flux_tc": r["flux"], "remaining_tc": r["remaining"]}
                                    for r in pool_rows}}
            annual.append(detail)
            if flux is not None:
                records.append({"M49_Country_Code": country, "year": year,
                                "Process": "Wood harvest", "Item": "Roundwood",
                                "GHG": "CO2", "value": flux})
        if country not in efs:
            balances.append({"country": country, "committed_tc": committed_tc,
                             "cumulative_tc": cumulative_tc, "remaining_tc": remaining_tc,
                             "balance_residual_tc": committed_tc - cumulative_tc - remaining_tc})
    return {"records": records, "annual": annual, "balances": balances,
            "metadata": {"start_year": start_year, "end_year": end_year, "timing": timing,
                         "missing_year_policy": missing_year_policy,
                         "emission_unit": "kt CO2", "carbon_unit": "tC",
                         "theoretical_countries": theoretical, "historical_ef_countries": calibrated,
                         "historical_ef_basis": historical_ef_basis,
                         "historical_ef_interpretation": "historical Q * EF proxy; not marginal harvest CDR",
                         "negative_historical_ef_countries": sorted(c for c in calibrated if efs[c] < 0),
                         "missing_theoretical_years": incomplete, "missing_historical_ef_years": hist_missing,
                         "duplicate_rows_aggregated": row_count - len(quantities),
                         "initial_hwp_stocks": "zero_at_start_year; no pre-start legacy stocks inferred",
                         "parameters": parsed, "pool_balances": pool_balances,
                         "warnings": warnings}}
