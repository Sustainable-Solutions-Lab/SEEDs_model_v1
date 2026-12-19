"""Response-form options and dimensionally explicit supply/food reference math.

No global CFG is read here. Callers resolve options once and pass the immutable
record through model builders, wrappers and provenance. Numeric functions are
independent of Gurobi and are also used for original-equation verification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping
from response_data_provenance import response_input_signature
from resource_cost_prices import reference_sha256

IMPLEMENTATION_VERSION = 'native_market_and_feed_prices_v2_4_44_20261217'
FOOD_DEMAND_REFERENCE_VERSION = 'shared_FBS_reference_zero_preserving_cotton_20261201'


def _implementation_digest() -> str:
    root=Path(__file__).resolve().parent
    names=['model_response.py','run_settings.py','config_paths.py','S1_0_schema.py','priced_market_starts.py','response_nonlinear.py','market_initialization.py','response_pair.py','response_identity.py','base_reference_contract.py',
           'response_excluded.py','model_run_status.py','emission_module_manifest.py','response_diagnostics.py','response_mc.py','response_data_provenance.py',
           'human_food_reporting.py','nutrition_shortfall.py','native_solver_continuation.py','solver_budget.py','linear_demand_cache.py','ces_proximal_solver.py','ces_tangent_reduction.py','land_selection_solver.py','dmi_reference.py','processing_output_reference.py','bioenergy_carbon_accounting.py','bioenergy_physical_contract.py','bioenergy_resource_contract.py','bioenergy_storage_dynamics.py','bioenergy_coproduct_accounting.py','bioenergy_historical_reference.py','bioenergy_sci.py','bioenergy_sci_residues.py','S0_53_prepare_bioenergy_scenarios.py','bioenergy_land_trade.py','energy_plantations.py','joint_residue_resources.py','bioenergy_residue_boundary.py','bioenergy_wood_supply.py','bioenergy_activity_supply.py','production_scope.py','runtime_run_config.py',
           'bioenergy_regional_processing.py','pasture_luc_accounts.py','luc_cost_coefficients.py','land_market_start.py','land_market_equilibrium.py','luc_response_adapter.py','luc_carbon_response.py','luc_conversion_schedule.py','pasture_feed_contract.py','baseline_productivity.py','feed_product_accounts.py','feed_origin_land.py','feed_origin_compatibility.py','forage_origin_accounting.py','crop_production_recovery.py','crop_yield_reference.py','feed_residue_production_link.py',
           'item_dictionary.py','oilcrop_accounts.py','commodity_reference.py','reference_reconciliation.py','seed_demand.py','trade_reference.py','trade_source_ces.py','trade_source_model.py','trade_export_entry.py','trade_export_capacity.py','linear_resource_kkt.py','market_resource_prices.py','joint_product_surplus.py','market_feed_prices.py','red_meat_trade_reference.py','S0_42_Nutrition_scenario_gen.py','armington_ces.py','S2_0_load_data.py','cross_price_categories.py','S3_0_ds_linear_regional.py','S3_3_bioenergy.py','S3_6_scenarios.py','S4_0_main.py']
    names += ['S4_1_results.py', 'S0_41_Scenario_multiplier_bestHisValue_extract.py', 'yield_peer_reference.py', 'feed_efficiency_benchmarks.py', 'residue_feed_matching.py', 'broiler_annual_flows.py','bio_market_equilibrium.py','resource_land_selection.py','resource_cost_faces.py','resource_cost_prices.py','forest_retirement_cost.py','national_retirement_faces.py','retirement_dual_bounds.py','runtime_data_cache.py']
    names.extend(['cotton_joint_accounts.py','cotton_oilcrop_land.py','cotton_result_accounts.py','gce_emissions_complete.py','luc_response_identity.py'])
    values={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names if (root/name).is_file()}
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


class ResponseConfigurationError(ValueError):
    """Incompatible response configuration; never silently falls back."""


class ResponseDataError(ValueError):
    """Missing, unqualified, or out-of-domain response input."""


@dataclass(frozen=True)
class ModelResponseOptions:
    main_model_response_form: str = 'first_order'
    first_order_food_response: str = 'strict'
    first_order_supply_low_price_response: str = 'strict'
    world_price_closure: str = 'arithmetic_mean'
    trade_export_source_reference_mode: str = 'calibrated_only'
    residue_feed_policy: str = 'fixed'
    residue_feed_price_basis: str = 'market_usd2017'
    economic_price_feedback: str = 'none'
    land_cost_coupling: str = 'joint'
    resource_cost_price_basis: str = 'legacy'
    resource_cost_price_reference_path: str | None = None
    resource_cost_price_reference_sha256: str | None = field(default=None, init=False)
    luc_carbon_price_metric: str = 'discounted_annual'
    land_carbon_gross_quote_headroom: float = 100.
    land_carbon_planning_years: int = 50
    land_carbon_real_discount_rate: float = .05
    afforestation_establishment_cost_per_ha: float = 2460.
    afforestation_recurring_cost_per_ha_year: float = 615.
    primary_product_surplus: str = 'strict'
    producer_net_price_floor_ratio: float | None = None
    market_feed_price_feedback: str = 'none'
    demand_method: str = 'nutrition'
    nutrition_anchor_income_mode: str = 'fixed_2020_profile'
    nutrition_shortfall_mode: str = 'strict'
    use_linear_model: bool = True
    zero_price_shutdown_enabled: bool = False
    use_relative_price: bool = False
    price_bounds_mode: str = 'p0_mult'
    price_bounds: tuple[float,float] = (1e-6,1e6)
    price_bounds_p0_mult: tuple[float,float] = (1e-4,10.)
    relative_price_bounds: tuple[float,float] = (.1,10.)
    cross_price_category_mode: str = 'reference_expenditure'
    cross_terms_scale: float | None = None
    cross_terms_top_n: int | None = None
    nutrition_profile: str = 'historical'
    nutrition_profile_sheet: str | int = 0
    ruminant_share_target_mode: str = 'absolute_target'
    eat_lancet_mode: int = 2
    low_land_plant_supplement_cap: float = 0.01
    income_input_basis: str = 'unverified'
    income_parameter_evidence_path: str | None = None
    native_market_initialization: str = 'auto'
    native_initialization_time_limit: float = 600.0
    native_initialization_resume_max_rounds: int = 1
    nonlinear_time_limit: float = 1800.0
    nonlinear_resume_max_rounds: int = 2
    nonlinear_resume_min_progress: float = 1e-5
    nonlinear_optimality_gap: float = 1e-4
    response_iis_time_limit: float = 90.0
    response_relative_tolerance: float = 1e-6
    response_quantity_absolute_tolerance: float = 1e-3
    response_land_absolute_tolerance: float = 1e-3
    response_price_absolute_tolerance: float = 1e-6
    implementation_version: str = IMPLEMENTATION_VERSION
    food_demand_reference_version: str = FOOD_DEMAND_REFERENCE_VERSION
    implementation_source_digest: str = field(default_factory=_implementation_digest,init=False)
    income_parameter_evidence_sha256: str | None = field(default=None,init=False)
    response_input_signature: str = field(default_factory=response_input_signature)
    bioenergy_sci_package_sha256: str | None = None
    bioenergy_plantation_input_sha256: str | None = None
    bioenergy_quantity_basis: str = "input"
    bioenergy_dedicated_crop_supply_mode: str = "eligible_only"
    bioenergy_residue_supply_mode: str = "reference_cap"
    bioenergy_residue_boundary_mode: str = "legacy"
    bioenergy_residue_mix_mode: str = "input"
    bioenergy_residue_trade_mode: str = "domestic_only"
    bioenergy_noncrop_supply_mode: str = "reference_cap"
    bioenergy_noncrop_supply_contract_path: str | None = None
    bioenergy_noncrop_supply_signature: str | None = field(default=None, init=False)
    bioenergy_wood_supply_mode: str = "reference_cap"
    bioenergy_wood_supply_contract_path: str | None = None
    bioenergy_wood_supply_signature: str | None = field(default=None,init=False)
    bioenergy_residue_boundary_path: str | None = None
    bioenergy_residue_boundary_signature: str | None = field(default=None,init=False)
    bioenergy_historical_crop_reference_path: str | None = None
    bioenergy_historical_crop_reference_sha256: str | None = field(default=None,init=False)
    bioenergy_beccs_storage_contract_path: str | None = None
    bioenergy_beccs_source_signature: str | None = field(default=None,init=False)
    bioenergy_geological_storage_contract_path: str | None = None
    bioenergy_geological_storage_signature: str | None = field(default=None,init=False)
    bioenergy_coproduct_contract_path: str | None = None
    bioenergy_coproduct_source_signature: str | None = field(default=None,init=False)

    @property
    def uses_usd2017_price_reference(self) -> bool:
        return self.resource_cost_price_basis == 'usd2017' or self.residue_feed_policy == 'domestic_first'

    def __post_init__(self) -> None:
        if self.uses_usd2017_price_reference:
            object.__setattr__(self, 'resource_cost_price_reference_sha256',
                               reference_sha256(self.resource_cost_price_reference_path))
        for name in ('price_bounds','price_bounds_p0_mult','relative_price_bounds'):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        if self.income_parameter_evidence_path:
            path=Path(self.income_parameter_evidence_path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else 'missing'
            object.__setattr__(self,'income_parameter_evidence_sha256',digest)
        if self.bioenergy_historical_crop_reference_path:
            path=Path(self.bioenergy_historical_crop_reference_path)
            object.__setattr__(self,'bioenergy_historical_crop_reference_sha256',hashlib.sha256(path.read_bytes()).hexdigest())
        from bioenergy_carbon_accounting import storage_contract_signature
        object.__setattr__(self,'bioenergy_beccs_source_signature',
                           storage_contract_signature(self.bioenergy_beccs_storage_contract_path))
        from bioenergy_storage_dynamics import geological_storage_signature
        object.__setattr__(self,'bioenergy_geological_storage_signature',
                           geological_storage_signature(self.bioenergy_geological_storage_contract_path))
        from bioenergy_activity_supply import activity_supply_signature
        object.__setattr__(self,'bioenergy_noncrop_supply_signature',activity_supply_signature(self.bioenergy_noncrop_supply_contract_path))
        from bioenergy_wood_supply import wood_supply_signature
        object.__setattr__(self,'bioenergy_wood_supply_signature',wood_supply_signature(self.bioenergy_wood_supply_contract_path))
        from bioenergy_residue_boundary import boundary_signature
        object.__setattr__(self,'bioenergy_residue_boundary_signature',boundary_signature(self.bioenergy_residue_boundary_path))
        from bioenergy_coproduct_accounting import coproduct_contract_signature
        object.__setattr__(self,'bioenergy_coproduct_source_signature',
                           coproduct_contract_signature(self.bioenergy_coproduct_contract_path))
        _validate_options(self)

    @property
    def nonlinear(self) -> bool:
        return self.main_model_response_form == 'constant_elasticity'

    @property
    def uses_native_solver(self) -> bool:
        # Response shape and solver requirements are separate: linear supply
        # with exact CES/scarcity complementarity is still a nonlinear model.
        return (self.nonlinear or self.economic_price_feedback in {'resource_trade_network','crop_residue','feed_resources'}
                or self.nutrition_shortfall_mode == 'proportional_topup'
                or (not self.nonlinear and (self.first_order_food_response == 'nonnegative'
                    or self.first_order_supply_low_price_response == 'monotone_zero_extension')))

    @property
    def income_responsive(self) -> bool:
        return self.nutrition_anchor_income_mode == 'income_responsive'

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def signature(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()


_OPTION_FIELDS = {name for name,info in ModelResponseOptions.__dataclass_fields__.items()
                  if info.init and name not in {'implementation_version', 'food_demand_reference_version'}}


def resolve_model_options(cfg: Mapping[str, Any] | None = None, *,
                          overrides: Mapping[str, Any] | None = None,
                          explicit: Mapping[str, Any] | None = None,
                          resolved: ModelResponseOptions | None = None) -> ModelResponseOptions:
    """Priority: explicit call > run overrides > CFG > compatibility defaults."""
    if resolved is not None:
        if not isinstance(resolved, ModelResponseOptions):
            raise TypeError('resolved must be ModelResponseOptions')
        if (resolved.implementation_version != IMPLEMENTATION_VERSION
                or resolved.food_demand_reference_version != FOOD_DEMAND_REFERENCE_VERSION
                or resolved.implementation_source_digest != _implementation_digest()):
            raise ResponseConfigurationError('Resolved model options predate current scientific code/reference semantics; resolve them again before running')
        if resolved.bioenergy_historical_crop_reference_path:
            digest=hashlib.sha256(Path(resolved.bioenergy_historical_crop_reference_path).read_bytes()).hexdigest()
            if digest!=resolved.bioenergy_historical_crop_reference_sha256:
                raise ResponseConfigurationError('Resolved historical crop reference contents changed; resolve again')
        if (resolved.uses_usd2017_price_reference and
                resolved.resource_cost_price_reference_sha256 != reference_sha256(resolved.resource_cost_price_reference_path)):
            raise ResponseConfigurationError('Resource cost price reference contents changed; resolve model options again')
        from bioenergy_carbon_accounting import storage_contract_signature
        if resolved.bioenergy_beccs_source_signature != storage_contract_signature(resolved.bioenergy_beccs_storage_contract_path):
            raise ResponseConfigurationError('Resolved BECCS contract/source contents changed; resolve again')
        from bioenergy_storage_dynamics import geological_storage_signature
        if resolved.bioenergy_geological_storage_signature != geological_storage_signature(resolved.bioenergy_geological_storage_contract_path):
            raise ResponseConfigurationError('Resolved geological storage contract/source contents changed; resolve again')
        from bioenergy_residue_boundary import boundary_signature
        from bioenergy_activity_supply import activity_supply_signature
        if resolved.bioenergy_noncrop_supply_signature != activity_supply_signature(resolved.bioenergy_noncrop_supply_contract_path):
            raise ResponseConfigurationError('Noncrop activity source changed after options resolved')
        from bioenergy_wood_supply import wood_supply_signature
        if resolved.bioenergy_wood_supply_signature != wood_supply_signature(resolved.bioenergy_wood_supply_contract_path):
            raise ResponseConfigurationError('Wood physical source contract changed after options resolved')
        if resolved.bioenergy_residue_boundary_signature != boundary_signature(resolved.bioenergy_residue_boundary_path):
            raise ResponseConfigurationError('Residue boundary source changed during model preparation')
        from bioenergy_coproduct_accounting import coproduct_contract_signature
        if resolved.bioenergy_coproduct_source_signature != coproduct_contract_signature(resolved.bioenergy_coproduct_contract_path):
            raise ResponseConfigurationError('Resolved coproduct contract/source contents changed; resolve again')
        return resolved
    from bioenergy_sci import physical_settings
    merged: dict[str, Any] = {}
    for layer in (cfg, overrides, explicit):
        if layer:
            merged.update({k: v for k, v in layer.items() if v is not None})
    return ModelResponseOptions(**{k:v for k,v in physical_settings(merged).items() if k in _OPTION_FIELDS})


def _validate_options(options: ModelResponseOptions) -> None:
    if options.resource_cost_price_basis not in {'usd2017', 'legacy'}:
        raise ResponseConfigurationError('resource_cost_price_basis must be usd2017 or legacy')
    if not options.uses_usd2017_price_reference and options.resource_cost_price_reference_path:
        raise ResponseConfigurationError('A resource cost price reference requires the usd2017 basis')
    if options.bioenergy_noncrop_supply_mode not in {'reference_cap','activity_scaled_historical_use'}:
        raise ResponseConfigurationError('Invalid noncrop supply mode')
    if options.bioenergy_noncrop_supply_mode=='activity_scaled_historical_use':
        if not options.bioenergy_noncrop_supply_contract_path or options.bioenergy_wood_supply_mode!='physical_activity':
            raise ResponseConfigurationError('Noncrop activity supply requires source input and a physical wood replacement market')
    elif options.bioenergy_noncrop_supply_contract_path:
        raise ResponseConfigurationError('Reference noncrop supply cannot silently ignore its source contract')
    if options.bioenergy_wood_supply_mode not in {'reference_cap','physical_activity'}:
        raise ResponseConfigurationError('Invalid wood supply mode')
    if options.bioenergy_wood_supply_mode=='physical_activity':
        if not options.bioenergy_wood_supply_contract_path or options.bioenergy_quantity_basis!='energy_target':
            raise ResponseConfigurationError('Physical wood supply requires a source contract and energy_target quantities')
    elif options.bioenergy_wood_supply_contract_path:
        raise ResponseConfigurationError('Reference wood supply cannot silently ignore a source contract')
    if options.bioenergy_residue_trade_mode not in {'domestic_only','pooled_trade'}:
        raise ResponseConfigurationError('Invalid residue trade mode')
    if options.bioenergy_residue_trade_mode=='pooled_trade' and options.bioenergy_residue_supply_mode!='parent_output':
        raise ResponseConfigurationError('Residue trade requires parent-output physical resource accounts')
    if options.bioenergy_residue_mix_mode not in {'input','source_capacity'}:
        raise ResponseConfigurationError('Invalid residue mix mode')
    if options.bioenergy_residue_mix_mode=='source_capacity' and (options.bioenergy_residue_boundary_mode!='source_consistent' or options.bioenergy_quantity_basis!='energy_target'):
        raise ResponseConfigurationError('Source mix requires source boundary and energy target quantities')
    if options.bioenergy_residue_boundary_mode not in {'legacy','source_consistent'}:
        raise ResponseConfigurationError('Invalid bioenergy residue boundary mode')
    if options.bioenergy_residue_boundary_mode=='source_consistent':
        if not options.bioenergy_residue_boundary_path or options.bioenergy_residue_supply_mode!='parent_output':
            raise ResponseConfigurationError('Source-consistent residue boundary requires a contract and parent_output')
    elif options.bioenergy_residue_boundary_path:
        raise ResponseConfigurationError('Legacy residue mode cannot ignore a supplied contract')
    if options.bioenergy_residue_supply_mode not in {'reference_cap','parent_output'}:
        raise ResponseConfigurationError('bioenergy_residue_supply_mode must be reference_cap or parent_output')
    if options.bioenergy_residue_supply_mode=='parent_output' and options.economic_price_feedback!='resource_trade_network':
        raise ResponseConfigurationError('Parent-output joint residues require resource_trade_network for source-allocation prices')
    if options.bioenergy_dedicated_crop_supply_mode not in {'eligible_only','cropland_trade'}:
        raise ResponseConfigurationError('Unknown bioenergy dedicated crop supply mode')
    if options.bioenergy_quantity_basis not in {'input','energy_target'}:
        raise ResponseConfigurationError('bioenergy_quantity_basis must be input or energy_target')
    if options.first_order_supply_low_price_response not in {'strict', 'monotone_zero_extension'}:
        raise ResponseConfigurationError('first_order_supply_low_price_response must be strict or monotone_zero_extension')
    if options.first_order_food_response not in {'strict', 'nonnegative'}:
        raise ResponseConfigurationError('first_order_food_response must be strict or nonnegative')
    if (not options.nonlinear and options.first_order_food_response == 'nonnegative'
            and options.demand_method != 'nutrition_anchor'):
        raise ResponseConfigurationError('Nonnegative first-order food response requires nutrition_anchor demand')
    if type(options.eat_lancet_mode) is not int or options.eat_lancet_mode not in (1,2):
        raise ResponseConfigurationError('eat_lancet_mode must be 1 (final intake) or 2 (diet preference)')
    if options.ruminant_share_target_mode not in {'absolute_target','upper_bound'}:
        raise ResponseConfigurationError('ruminant_share_target_mode must be absolute_target or upper_bound')
    if require_finite(options.low_land_plant_supplement_cap, 'low_land_plant_supplement_cap') < 0:
        raise ResponseConfigurationError('low_land_plant_supplement_cap must be nonnegative')
    if options.nutrition_shortfall_mode not in {'strict', 'proportional_topup'}:
        raise ResponseConfigurationError('Unknown nutrition_shortfall_mode')
    if options.nutrition_shortfall_mode != 'strict' and options.demand_method != 'nutrition_anchor':
        raise ResponseConfigurationError('Proportional food top-up requires nutrition_anchor demand')
    if options.cross_price_category_mode not in {'reference_expenditure','legacy_repeat'}:
        raise ResponseConfigurationError(f'Unknown cross_price_category_mode: {options.cross_price_category_mode!r}')
    if require_finite(options.land_carbon_gross_quote_headroom, 'land_carbon_gross_quote_headroom') < 1.:
        raise ResponseConfigurationError('Gross quote headroom must be at least one')
    if options.residue_feed_policy not in {'fixed','domestic_first'}:
        raise ResponseConfigurationError('Unknown residue_feed_policy')
    if options.residue_feed_price_basis not in {'market_usd2017', 'reference_usd2017'}:
        raise ResponseConfigurationError('residue_feed_price_basis must be market_usd2017 or reference_usd2017')
    if options.economic_price_feedback not in {'none','resource_trade_network','crop_residue','feed_resources'}:
        raise ResponseConfigurationError('Unknown economic_price_feedback')
    if options.economic_price_feedback != 'none' and options.world_price_closure != 'source_ces_pool':
        raise ResponseConfigurationError('Resource/trade price feedback requires native source_ces_pool')
    if options.primary_product_surplus not in {'strict', 'feed_joint_output'}:
        raise ResponseConfigurationError('primary_product_surplus must be strict or feed_joint_output')
    if options.primary_product_surplus == 'feed_joint_output' and options.economic_price_feedback == 'none':
        raise ResponseConfigurationError('Feed-driven primary surplus requires explicit resource-price feedback')
    if options.producer_net_price_floor_ratio is not None:
        if options.economic_price_feedback not in {'resource_trade_network','crop_residue','feed_resources'}:
            raise ResponseConfigurationError('Producer net-price floor requires resource_trade_network, crop_residue or feed_resources')
        require_positive(options.producer_net_price_floor_ratio, 'producer_net_price_floor_ratio')
    if options.market_feed_price_feedback not in {'none','physical_price_change'}:
        raise ResponseConfigurationError('Unknown market_feed_price_feedback')
    if options.market_feed_price_feedback != 'none' and options.economic_price_feedback != 'resource_trade_network':
        raise ResponseConfigurationError('Market feed price feedback requires resource_trade_network')
    if options.market_feed_price_feedback != 'none' and not options.nonlinear:
        raise ResponseConfigurationError('Physical market-feed price feedback currently requires constant_elasticity; first_order retains its reviewed cross-price terms')
    if options.world_price_closure not in {'arithmetic_mean', 'source_ces_pool'}:
        raise ResponseConfigurationError('Unknown world_price_closure')
    if options.trade_export_source_reference_mode not in {'calibrated_only', 'observed_domestic_entry', 'observed_historical_domestic_entry'}:
        raise ResponseConfigurationError('Unknown trade_export_source_reference_mode')
    if options.trade_export_source_reference_mode != 'calibrated_only' and options.world_price_closure != 'source_ces_pool':
        raise ResponseConfigurationError('Observed export entry requires source_ces_pool world prices')
    if options.main_model_response_form not in {'first_order', 'constant_elasticity'}:
        raise ResponseConfigurationError('main_model_response_form must be first_order or constant_elasticity')
    if options.demand_method not in {'nutrition', 'nutrition_anchor', 'nutrition_band', 'elasticity'}:
        raise ResponseConfigurationError(f'Unknown demand_method: {options.demand_method}')
    if options.nutrition_anchor_income_mode not in {'fixed_2020_profile', 'income_responsive'}:
        raise ResponseConfigurationError('Unknown nutrition_anchor_income_mode')
    if options.income_responsive and options.demand_method != 'nutrition_anchor':
        raise ResponseConfigurationError('income_responsive applies only to demand_method=nutrition_anchor')
    if options.native_market_initialization not in {'auto', 'off'}:
        raise ResponseConfigurationError('native_market_initialization must be auto or off')
    for name in ('native_initialization_time_limit', 'nonlinear_time_limit', 'response_iis_time_limit', 'response_relative_tolerance',
                 'response_quantity_absolute_tolerance', 'response_land_absolute_tolerance', 'response_price_absolute_tolerance'):
        require_positive(getattr(options, name), name)
    for name in ('nonlinear_resume_max_rounds','native_initialization_resume_max_rounds'):
        rounds = getattr(options,name)
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
            raise ResponseConfigurationError(name+' must be a nonnegative integer')
    require_positive(options.nonlinear_resume_min_progress, 'nonlinear_resume_min_progress')
    if require_finite(options.nonlinear_optimality_gap, 'nonlinear_optimality_gap') < 0:
        raise ResponseConfigurationError('nonlinear_optimality_gap cannot be negative')
    if options.uses_native_solver:
        if not options.use_linear_model:
            raise ResponseConfigurationError(f'{options.main_model_response_form} native pricing uses the shared main-model backend; use_linear_model=False is the retired PWL path')
        if options.demand_method == 'nutrition':
            raise ResponseConfigurationError(f'{options.main_model_response_form} native pricing conflicts with nutrition (supply response disabled); explicitly select nutrition_anchor')
        if options.zero_price_shutdown_enabled:
            raise ResponseConfigurationError(f'{options.main_model_response_form} native pricing cannot use zero_price_shutdown_enabled')
        bounds_name = 'relative_price_bounds' if options.use_relative_price else (
            'price_bounds_p0_mult' if options.price_bounds_mode == 'p0_mult' else 'price_bounds')
        bounds = getattr(options, bounds_name)
        if bounds is not None:
            if len(bounds) != 2 or not (0 < float(bounds[0]) < float(bounds[1]) < math.inf):
                raise ResponseConfigurationError(f'{options.main_model_response_form} native pricing needs finite positive increasing {bounds_name}; received {bounds!r}')
    if options.income_responsive and options.income_input_basis not in {'real_gdp_total_ratio', 'real_per_capita_income_ratio'}:
        raise ResponseConfigurationError('income_responsive requires verified income_input_basis: real_gdp_total_ratio or real_per_capita_income_ratio')


def require_finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ResponseDataError(f'{name}: missing/non-numeric value {value!r}') from exc
    if not math.isfinite(result):
        raise ResponseDataError(f'{name}: nonfinite value {value!r}')
    return result


def require_positive(value: Any, name: str) -> float:
    result = require_finite(value, name)
    if result <= 0:
        raise ResponseDataError(f'{name} must be strictly positive; received {result}')
    return result


def per_capita_income_ratio(income_ratio: float, population_ratio: float, basis: str) -> float:
    """Convert a verified REAL GDP total ratio once; never divide per-capita data twice."""
    growth = require_positive(income_ratio, 'income growth ratio')
    population = require_positive(population_ratio, 'population growth ratio')
    if basis == 'real_gdp_total_ratio':
        return growth / population
    if basis == 'real_per_capita_income_ratio':
        return growth
    raise ResponseDataError(f'Unverified income basis: {basis!r}')


def validate_native_reference_prices(nodes: Any, base_year: int) -> None:
    """Reject missing active calibration prices before legacy fallback/aggregation."""
    for node in nodes:
        if int(getattr(node,'year',-1))!=int(base_year):
            continue
        if float(getattr(node,'Q0',0.) or 0.)<=0 and float(getattr(node,'D0',0.) or 0.)<=0:
            continue
        require_positive(getattr(node,'P0',None),
            f'native reference price {(node.country,node.commodity,base_year)}')


def food_income_multiplier(options: ModelResponseOptions, *, income_ratio: float,
                           population_ratio: float, elasticity: float,
                           verified: bool, account: Any = '') -> float:
    if not options.income_responsive:
        return 1.0
    if not verified:
        raise ResponseDataError(f'Income parameter definition unverified for {account}; income/expenditure coefficients require traceable qualification')
    exponent = require_finite(elasticity, f'income elasticity {account}')
    ratio = per_capita_income_ratio(income_ratio, population_ratio, options.income_input_basis)
    return math.exp(exponent * math.log(ratio))


def load_income_parameter_evidence(path: str | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Read explicit per-country/item qualification; no blanket verification switch.

    JSON: {"accounts": [{"country": "'840", "commodity": "Wheat",
    "basis": "real_per_capita_income", "verified": true, "source": "..."}]}.
    An expenditure conversion additionally needs a documented conversion field.
    """
    if not path:
        return {}
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    result = {}
    for row in document.get('accounts', []):
        key = (str(row['country']), str(row['commodity']))
        if key in result:
            raise ResponseDataError(f'Duplicate income qualification: {key}')
        qualified = row.get('verified') is True and row.get('basis') == 'real_per_capita_income' and bool(row.get('source'))
        if row.get('original_basis') == 'expenditure':
            qualified = qualified and bool(row.get('conversion'))
        result[key] = dict(row, verified=bool(qualified))
    return result


def nonprice_supply_shift(yield_elasticity: float, temperature_coefficient: float,
                          yield_multiplier: float, temperature_multiplier: float) -> float:
    values = [require_finite(x, n) for x,n in zip(
        [yield_elasticity, temperature_coefficient, yield_multiplier, temperature_multiplier],
        ['yield coefficient', 'temperature coefficient', 'yield multiplier', 'temperature multiplier'])]
    ey, et, ym, tm = values
    return 1.0 + ey * (ym - 1.0) + et * (tm - 1.0)


def price_response(reference: float, own_ratio: float, own_elasticity: float,
                   cross_ratios: Mapping[str, float], cross_elasticities: Mapping[str, float],
                   *, form: str, nonprice_shift: float = 1.0) -> float:
    """Supply reference is Q0 and shift C; food reference is H=F*h and shift=1.

    This is the unmodified mathematical first-order form. Both scarcity-price
    modes preserve the signed supply intercept; the feedback selector does not
    change the reference-anchored supply law. Slope and tiny-quantity repairs
    remain explicitly reported by the builder.
    """
    base = require_finite(reference, 'reference quantity')
    if base < 0:
        raise ResponseDataError('Reference quantity must be nonnegative')
    shift = require_finite(nonprice_shift, 'nonprice supply shift C')
    if base == 0:
        return 0.0
    own = require_positive(own_ratio, 'own effective price ratio')
    exponent = require_finite(own_elasticity, 'own elasticity')
    pairs = [(require_finite(cross_ratios[k], f'cross price ratio {k}'), require_finite(v, f'cross elasticity {k}'))
             for k,v in cross_elasticities.items() if v != 0]
    for ratio,coefficient in pairs:
        if not (form=='constant_elasticity' and ratio==0. and coefficient>0.):
            require_positive(ratio,'cross effective price ratio')
    if form == 'first_order':
        return base * (shift + exponent*(own-1.0) + math.fsum(e*(r-1.0) for r,e in pairs))
    if form != 'constant_elasticity':
        raise ResponseConfigurationError(f'Unknown response form {form}')
    require_positive(shift, 'nonprice supply shift C')
    if any(r==0. for r,e in pairs):return 0.
    return base * shift * math.exp(exponent*math.log(own) + math.fsum(e*math.log(r) for r,e in pairs))




def first_order_extended_supply_ratio(affine_ratio: float, own_ratio: float,
                                      own_elasticity: float) -> float:
    """Approved low-price extension of an already resolved affine supply row.

    Inputs are dimensionless applied quantities/prices, validated by the builder.
    At p=1, value and all first derivatives match the strict affine expression.
    Only positive zero-price intercepts are tapered; b<=0 retains the strict row.
    """
    b = affine_ratio - own_elasticity * own_ratio
    if b <= 0. or own_ratio >= 1.:
        return affine_ratio
    return own_elasticity * own_ratio + b * own_ratio * (2. - own_ratio)


def residual_record(lhs: float, rhs: float, *, unit: str, options: ModelResponseOptions,
                    account: Any, equation: str) -> dict[str, Any]:
    a = require_finite(lhs, f'{equation} lhs')
    b = require_finite(rhs, f'{equation} rhs')
    atol = {'t': options.response_quantity_absolute_tolerance,
            'ha': options.response_land_absolute_tolerance,
            'price': options.response_price_absolute_tolerance,
            'index': options.response_price_absolute_tolerance,
            't_per_index': options.response_price_absolute_tolerance,
            'normalized_value': options.response_price_absolute_tolerance}[unit]
    tolerance = atol + options.response_relative_tolerance*max(abs(a),abs(b),1.0)
    difference = abs(a-b)
    return dict(account=str(account), equation=equation, unit=unit, lhs=a, rhs=b,
                absolute_residual=difference, tolerance=tolerance,
                normalized_residual=difference/tolerance, passed=bool(difference<=tolerance))
