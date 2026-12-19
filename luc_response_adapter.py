"""Adapt existing SEEDS annual land drivers to explicit carbon cohorts.

The adapter changes transition response bookkeeping only. Existing-forest sinks,
historical background projections and wood-harvest/HWP calculations are outside
its scope. Carbon-density differences and the legacy shifting input amplitudes
are retained. Response calibration is supplied explicitly by the caller.
"""

from dataclasses import asdict
import json
import math

import pandas as pd

from luc_carbon_response import ResponseSpec, simulate_cohorts
from luc_response_config import validate_response_config
from luc_process_labels import DIRECTION_LABELS


TRANSITIONS = {
    'forest_to_cropland': ('forest', 'cropland', *DIRECTION_LABELS['forest_to_cropland']),
    'forest_to_pasture': ('forest', 'pasture', *DIRECTION_LABELS['forest_to_pasture']),
    'cropland_to_forest': ('cropland', 'forest', *DIRECTION_LABELS['cropland_to_forest']),
    'pasture_to_forest': ('pasture', 'forest', *DIRECTION_LABELS['pasture_to_forest']),
    'grassland_to_cropland': ('pasture', 'cropland', *DIRECTION_LABELS['grassland_to_cropland']),
    'cropland_to_grassland': ('cropland', 'pasture', *DIRECTION_LABELS['cropland_to_grassland']),
    'cropland_to_othernat': ('cropland', 'othernat', *DIRECTION_LABELS['cropland_to_othernat']),
    'pasture_to_othernat': ('pasture', 'othernat', *DIRECTION_LABELS['pasture_to_othernat']),
    'nonforest_to_cropland': ('othernat', 'cropland', *DIRECTION_LABELS['nonforest_to_cropland']),
    'nonforest_to_grassland': ('othernat', 'pasture', *DIRECTION_LABELS['nonforest_to_grassland']),
    'nonforest_to_forest': ('othernat', 'forest', *DIRECTION_LABELS['nonforest_to_forest']),
    'shifting_crop': ('forest', 'cropland', *DIRECTION_LABELS['forest_to_cropland']),
    'shifting_pasture': ('forest', 'pasture', *DIRECTION_LABELS['forest_to_pasture']),
}

ALIASES = {
    "forest_to_cropland": ("forest_to_cropland", "forest_to_cropland_ha"),
    "forest_to_pasture": ("forest_to_pasture", "forest_to_grassland", "forest_to_pasture_ha", "forest_to_grassland_ha"),
    "cropland_to_forest": ("cropland_to_forest", "cropland_to_forest_ha"),
    "pasture_to_forest": ("pasture_to_forest", "grassland_to_forest", "pasture_to_forest_ha", "grassland_to_forest_ha"),
    "grassland_to_cropland": ("grassland_to_cropland", "pasture_to_cropland", "grassland_to_cropland_ha", "pasture_to_cropland_ha", "grass_to_crop_ha"),
    "cropland_to_grassland": ("cropland_to_grassland", "cropland_to_grassland_ha", "crop_to_grass_ha"),
    "nonforest_to_cropland": ("nonforest_to_cropland", "nonforest_to_cropland_ha"),
    "nonforest_to_grassland": ("nonforest_to_grassland", "nonforest_to_grassland_ha"),
    "nonforest_to_forest": ("nonforest_to_forest", "nonforest_to_forest_ha"),
    "cropland_to_othernat": ("cropland_to_othernat", "cropland_to_othernat_ha", "crop_to_othernat_ha"),
    "pasture_to_othernat": ("pasture_to_othernat", "grassland_to_othernat", "pasture_to_othernat_ha", "grassland_to_othernat_ha"),
}
ABS_ALIASES = {
    "crop": ("cropland_abs_ha", "cropland_area_ha", "crop_area_ha"),
    "pasture": ("grassland_abs_ha", "pasture_abs_ha", "grassland_area_ha", "pasture_area_ha"),
}
EMISSION_COLUMNS = ["M49_Country_Code", "year", "Process", "Item", "GHG", "value"]
AUDIT_COMMON = ["M49_Country_Code", "transition", "pool", "channel", "Process", "Item",
                "profile_id", "timing", "response_kind", "response_spec", "response_source",
                "profile_provenance", "config_sha256", "config_path", "schema_version",
                "input_basis", "carbon_unit", "HWP_response", "shifting_amplitude"]


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _row_number(row, aliases, default=0.0, *, nonnegative=False):
    present = [(key, row[key]) for key in aliases if key in row]
    if not present:
        return default
    values = [_number(value, key) for key, value in present]
    first = values[0]
    if any(not math.isclose(value, first, rel_tol=1e-10, abs_tol=1e-10) for value in values[1:]):
        raise ValueError(f"Conflicting aliases for {aliases[0]}")
    if nonnegative and first < 0:
        raise ValueError(f"{aliases[0]} must be nonnegative")
    return first


def _response_spec(raw, params):
    if not isinstance(raw, dict):
        raise ValueError("each pool specification must be a dictionary")
    spec_data = dict(raw)
    source = spec_data.pop("provenance", "")
    parameter = spec_data.pop("tau_parameter", None)
    if parameter is not None:
        if "tau" in spec_data:
            raise ValueError("specify tau or tau_parameter, not both")
        if parameter not in params:
            raise ValueError(f"Missing workbook response parameter: {parameter}")
        spec_data["tau"] = _number(params[parameter], parameter)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("every response specification requires provenance")
    try:
        return ResponseSpec(**spec_data), source
    except TypeError as exc:
        raise ValueError(f"Invalid response specification fields: {sorted(spec_data)}") from exc


def _profiles(config, params):
    validate_response_config(config, params=params)
    if not isinstance(config, dict):
        raise ValueError("response_config must be a dictionary")
    permitted = {"profile_id", "timing", "pools", "transition_overrides", "provenance",
                 "description", "hwp_input_policy", "limitations", "requires_stock_basis_confirmation",
                 "stock_basis_confirmed", "config_sha256", "config_path", "schema_version",
                 "net_delta_scope"}
    unknown = set(config) - permitted
    if unknown:
        raise ValueError(f"Unknown response_config keys: {sorted(unknown)}")
    profile_id = config.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError("response_config requires profile_id")
    timing = config.get("timing")
    if timing not in {"start_of_year", "uniform_within_year"}:
        raise ValueError("response_config requires an explicit input timing")
    if config.get("net_delta_scope") not in (None, "forest_only"):
        raise ValueError("net_delta_scope, when supplied, must be forest_only")
    pools = config.get("pools", {})
    if set(pools) != {"veg", "soil"}:
        raise ValueError("pools must define exactly veg and soil")
    overrides = config.get("transition_overrides", {})
    if not isinstance(overrides, dict) or set(overrides) - set(TRANSITIONS):
        raise ValueError("transition_overrides contains an unknown transition")
    specs, meta = {}, {}
    for transition, (_, _, process, item) in TRANSITIONS.items():
        override = overrides.get(transition, {})
        if not isinstance(override, dict) or set(override) - {"veg", "soil"}:
            raise ValueError(f"Invalid pool override for {transition}")
        for pool in ("veg", "soil"):
            raw = override.get(pool, pools[pool])
            spec, source = _response_spec(raw, params)
            channel = f"{transition}:{pool}"
            specs[channel] = spec
            meta[channel] = {
                "transition": transition, "pool": pool, "channel": channel,
                "Process": process, "Item": item,
                "profile_id": profile_id, "timing": timing,
                "response_kind": spec.kind,
                "response_spec": json.dumps(asdict(spec), sort_keys=True, ensure_ascii=False),
                "response_source": source,
                "profile_provenance": str(config.get("provenance", "")),
                "config_sha256": str(config.get("config_sha256", "")),
                "config_path": str(config.get("config_path", "")),
                "schema_version": config.get("schema_version", 1),
                "carbon_unit": "t C", "HWP_response": "outside_transition_diagnostics",
                "shifting_amplitude": "legacy_formula_unchanged; not newly calibrated",
            }
    return specs, meta


def _run_uniform_transition_response(luc_area_df, *, cveg_by_m49, csoil_by_m49, params,
                            years, response_config, enable_shift, tau_shift,
                            harvest_intensity, shift_area_mode, shift_veg_frac,
                            shift_soil_frac):
    """Return standard emission records and t C cohort diagnostics.

    ``luc_area_df`` must already have normalized M49 codes and annual land flows.
    Gross forest-conversion columns take precedence over net area deltas. For
    every direction and pool, committed carbon is area*(source density-target
    density). Positive/negative directions remain separate channels.

    If nonforest gross transitions coexist with net area columns but forest
    gross columns are missing, their scope is ambiguous and the input is
    rejected, including zero net deltas. Supply the forest gross columns or
    explicitly declare response_config['net_delta_scope']='forest_only'.
    Missing directions in an otherwise supplied gross pair mean zero.

    Multiple country/year rows can partition transition areas. Absolute land
    areas used for shifting are national stocks, so repeated copies must agree
    and are used once; inconsistent copies raise rather than being summed.

    Configuration defines default veg/soil ``pools`` and optional full pool
    replacements under ``transition_overrides``. Each pool specification needs
    provenance. Exponential tau can be numeric or explicitly read from params
    through ``tau_parameter``. No scientific default is introduced here.
    """
    specs, metadata = _profiles(response_config, params)
    year_values = []
    for value in years:
        number = _number(value, "year")
        if number != int(number):
            raise ValueError("years must contain integers")
        if number > 2020:
            year_values.append(int(number))
    if not year_values:
        raise ValueError("cohort response needs at least one future calculation year")
    # SEEDS uses a 2020 historical baseline. Reporting only 2080 must not
    # discard already supplied 2021 cohorts or silently start a fresh 2080 pool.
    start, end = 2021, max(year_values)
    if shift_area_mode not in {"abs", "delta_pos"}:
        raise ValueError("shift_area_mode must be abs or delta_pos")
    tau_shift = _number(tau_shift, "tau_shift")
    harvest_intensity = _number(harvest_intensity, "harvest_intensity")
    shift_fractions = {"veg": _number(shift_veg_frac, "shift_veg_frac"),
                       "soil": _number(shift_soil_frac, "shift_soil_frac")}
    if harvest_intensity < 0 or any(not 0 <= f <= 1 for f in shift_fractions.values()):
        raise ValueError("invalid legacy shifting amplitude parameters")
    if enable_shift and tau_shift <= 0:
        raise ValueError("enabled shifting requires positive tau_shift")
    df = luc_area_df.copy()
    if df.empty:
        df = pd.DataFrame(columns=["M49_Country_Code", "year"])
    if "M49_Country_Code" not in df or "year" not in df:
        raise ValueError("land drivers require M49_Country_Code and year")
    grouped = {}
    for row in df.to_dict("records"):
        country = row["M49_Country_Code"]
        if not isinstance(country, str) or not country.strip():
            raise ValueError("M49 codes must be normalized nonempty strings")
        year = _number(row["year"], "land-driver year")
        if year != int(year):
            raise ValueError("land-driver years must be integers")
        year = int(year)
        if year <= 2020:
            continue
        if not start <= year <= end:
            raise ValueError("land-driver year is outside calculation years")
        grouped.setdefault((country, year), []).append(row)

    events, bases = [], {}
    for (country, year), rows in sorted(grouped.items()):
        if country not in cveg_by_m49 or country not in csoil_by_m49:
            raise ValueError(f"Missing country carbon densities: {country}")
        densities = {}
        for pool, mapping, global_key in (("veg", cveg_by_m49, "cveg"), ("soil", csoil_by_m49, "csoil")):
            local = dict(mapping[country])
            local.setdefault("othernat", params.get(global_key, {}).get("othernat", local.get("pasture")))
            densities[pool] = {land: _number(local.get(land), f"{country}/{pool}/{land} carbon density")
                               for land in ("forest", "cropland", "pasture", "othernat")}
            if any(value < 0 for value in densities[pool].values()):
                raise ValueError("carbon stock densities must be nonnegative")
        areas = {name: [] for name in TRANSITIONS if not name.startswith("shifting_")}
        basis_by_transition = {name: set() for name in areas}
        positive_net = {"crop": [], "pasture": []}
        nonforest_active = {
            name: any(_row_number(row, ALIASES[name], nonnegative=True) > 0 for row in rows)
            for name in ("grassland_to_cropland", "cropland_to_grassland", "cropland_to_othernat", "pasture_to_othernat", "nonforest_to_cropland", "nonforest_to_grassland")
        }
        for row in rows:
            for land, forward, reverse, net_aliases in (
                ("crop", "forest_to_cropland", "cropland_to_forest", ("cropland_ha", "d_cropland_ha")),
                ("pasture", "forest_to_pasture", "pasture_to_forest", ("grassland_ha", "pasture_ha", "d_grassland_ha")),
            ):
                has_gross = any(key in row for key in ALIASES[forward] + ALIASES[reverse])
                related_nonforest = ("grassland_to_cropland", "cropland_to_grassland",
                                     "cropland_to_othernat" if land == "crop" else "pasture_to_othernat",
                                     "nonforest_to_cropland" if land == "crop" else "nonforest_to_grassland")
                if (not has_gross and any(key in row for key in net_aliases)
                        and any(nonforest_active[name] for name in related_nonforest)
                        and response_config.get("net_delta_scope") != "forest_only"):
                    raise ValueError(
                        f"Ambiguous net {land} area plus nonforest gross transitions for {country}/{year}; "
                        "provide forest gross directional columns or explicitly declare net_delta_scope='forest_only'. "
                        "Zero net area does not establish the scope of the supplied delta."
                    )
                if has_gross:
                    forward_area = _row_number(row, ALIASES[forward], nonnegative=True)
                    reverse_area = _row_number(row, ALIASES[reverse], nonnegative=True)
                    basis = "gross_directional_columns"
                    net = forward_area - reverse_area
                else:
                    net = _row_number(row, net_aliases)
                    forward_area, reverse_area = max(net, 0.0), max(-net, 0.0)
                    basis = "signed_delta_fallback"
                areas[forward].append(forward_area)
                areas[reverse].append(reverse_area)
                basis_by_transition[forward].add(basis)
                basis_by_transition[reverse].add(basis)
                positive_net[land].append(net)
            for transition in ("grassland_to_cropland", "cropland_to_grassland", "cropland_to_othernat", "pasture_to_othernat", "nonforest_to_cropland", "nonforest_to_grassland", "nonforest_to_forest"):
                areas[transition].append(_row_number(row, ALIASES[transition], nonnegative=True))
                basis_by_transition[transition].add("gross_directional_columns")
        for transition, values in areas.items():
            area = math.fsum(sorted(values))
            if area == 0:
                continue
            source, target = TRANSITIONS[transition][:2]
            for pool in ("veg", "soil"):
                channel = f"{transition}:{pool}"
                carbon = area * (densities[pool][source] - densities[pool][target])
                events.append(dict(country=country, channel=channel, year=year, carbon=carbon))
                bases.setdefault((country, channel), set()).update(basis_by_transition[transition])

        if enable_shift:
            for land in ("crop", "pasture"):
                if shift_area_mode == "abs":
                    absolute_values = []
                    for row in rows:
                        if any(key in row for key in ABS_ALIASES[land]):
                            absolute_values.append(_row_number(row, ABS_ALIASES[land], nonnegative=True))
                    if not absolute_values:
                        continue
                    absolute = absolute_values[0]
                    if any(not math.isclose(value, absolute, rel_tol=1e-10, abs_tol=1e-8) for value in absolute_values):
                        raise ValueError(f"Repeated national absolute areas disagree for {country}/{year}/{land}")
                    shift_area = absolute / tau_shift
                else:
                    shift_area = max(math.fsum(sorted(positive_net[land])), 0.0) / tau_shift
                if shift_area == 0:
                    continue
                transition = f"shifting_{land}"
                target = "cropland" if land == "crop" else "pasture"
                for pool in ("veg", "soil"):
                    channel = f"{transition}:{pool}"
                    carbon = (densities[pool]["forest"] * shift_fractions[pool] - densities[pool][target]) * shift_area * harvest_intensity
                    events.append(dict(country=country, channel=channel, year=year, carbon=carbon))
                    bases.setdefault((country, channel), set()).add(f"legacy_shifting_{shift_area_mode}")

    simulation = simulate_cohorts(events, specs, start_year=start, end_year=end,
                                  timing=response_config["timing"])
    annual, balances, emission_rows = [], [], []
    for row in simulation["annual"]:
        country, channel = row["country"], row["channel"]
        meta = metadata[channel]
        annual.append({"M49_Country_Code": country, "year": row["year"], **meta,
                       "input_basis": ";".join(sorted(bases[(country, channel)])),
                       "flux_tC": row["flux"], "committed_tC": row["committed"],
                       "cumulative_tC": row["cumulative"], "remaining_tC": row["remaining"]})
        if row["flux"] != 0:
            emission_rows.append({"M49_Country_Code": country, "year": row["year"],
                                  "Process": meta["Process"], "Item": meta["Item"], "GHG": "CO2",
                                  "value": row["flux"] * (44.0 / 12.0) / 1000.0})
    for row in simulation["balances"]:
        country, channel = row["country"], row["channel"]
        balances.append({"M49_Country_Code": country, **metadata[channel],
                         "input_basis": ";".join(sorted(bases[(country, channel)])),
                         "committed_tC": row["committed"], "cumulative_tC": row["cumulative"],
                         "remaining_tC": row["remaining"]})
    emissions = pd.DataFrame(emission_rows, columns=EMISSION_COLUMNS)
    if not emissions.empty:
        emissions = emissions.groupby(EMISSION_COLUMNS[:-1], as_index=False, sort=True)["value"].sum()
    annual_df = pd.DataFrame(annual, columns=AUDIT_COMMON + ["year", "flux_tC", "committed_tC", "cumulative_tC", "remaining_tC"])
    balances_df = pd.DataFrame(balances, columns=AUDIT_COMMON + ["committed_tC", "cumulative_tC", "remaining_tC"])
    return {"emissions": emissions, "carbon_response_annual": annual_df,
            "carbon_response_balances": balances_df,
            "carbon_response_metadata": pd.DataFrame(list(metadata.values()))}


def run_transition_response(luc_area_df, **kwargs):
    """Use each country's declared response in both costs and final emissions."""
    from copy import deepcopy
    config = kwargs['response_config']
    # Check the external table before discarding wrapper metadata. An emptied
    # override map must not silently fall back to the uniform profile.
    if config.get('country_response_table_identity') is not None:
        validate_response_config(config, params=kwargs['params'])
    countries = config.get('country_overrides', {})
    if not countries:
        local = {k:v for k,v in config.items() if k not in (
            'country_overrides', 'country_missing_policy', 'country_response_table_identity')}
        return _run_uniform_transition_response(luc_area_df, **{**kwargs, 'response_config': local})
    validate_response_config(config, params=kwargs['params'])
    for country, transitions in countries.items():
        if set(transitions) - set(TRANSITIONS):
            raise ValueError(f'Unknown country LUC transition: {country}')
    if 'M49_Country_Code' not in luc_area_df:
        raise ValueError('Country response requires M49_Country_Code in land drivers')
    outputs = []
    for country, frame in luc_area_df.groupby('M49_Country_Code', sort=True, dropna=False):
        if country not in countries and config['country_missing_policy'] == 'error':
            raise ValueError(f'Missing country LUC response: {country}')
        local = deepcopy(config)
        for key in ('country_overrides', 'country_missing_policy', 'country_response_table_identity'):
            local.pop(key, None)
        overrides = local.setdefault('transition_overrides', {})
        for transition, pools in countries.get(country, {}).items():
            overrides.setdefault(transition, {}).update(pools)
        result = _run_uniform_transition_response(frame, **{**kwargs, 'response_config': local})
        for name, table in result.items():
            if name == 'carbon_response_metadata':
                table['M49_Country_Code'] = country
            if name != 'emissions':
                table['country_response_basis'] = [
                    'country_override' if row.pool in countries.get(country, {}).get(row.transition, {})
                    else 'explicit_profile_default' for row in table.itertuples()]
                table['country_response_table_sha256'] = (config.get('country_response_table_identity') or {}).get('sha256', '')
        outputs.append(result)
    if not outputs:
        local = {k:v for k,v in config.items() if k not in (
            'country_overrides', 'country_missing_policy', 'country_response_table_identity')}
        return _run_uniform_transition_response(luc_area_df, **{**kwargs, 'response_config': local})
    return {name: pd.concat([result[name] for result in outputs], ignore_index=True)
            for name in outputs[0]}
