# SEEDs v1.2 code catalog

This catalog covers 323 source files in the organization repository. The v1.2 model includes 308 Python files and one JavaScript module. The final section lists 14 analysis and test scripts retained from the earlier release. Start with the [model guide](MODEL_GUIDE_en.md) for a first run.

## Find a starting point

| Task | Read in this order |
| --- | --- |
| Check the input package before a solve | [`check_run_config.py`](tools/check_run_config.py) → [`run_settings.py`](run_settings.py) → [`config_paths.py`](config_paths.py) |
| Run BASE and assess its suitability for S5.4 | [`S4_0_main.py`](S4_0_main.py) → [`model_run_status.py`](model_run_status.py) → [`response_identity.py`](response_identity.py) |
| Explain a market response or a failed initialization | [`model_response.py`](model_response.py) → [`market_initialization.py`](market_initialization.py) → [`response_nonlinear.py`](response_nonlinear.py) |
| Trace a change in feed demand to land use | [`S3_2_feed_demand.py`](S3_2_feed_demand.py) → [`residue_feed_matching.py`](residue_feed_matching.py) → [`pasture_luc_accounts.py`](pasture_luc_accounts.py) |
| Understand a world price fallback | [`S0_04_world_price_perUnit_cal.py`](S0_04_world_price_perUnit_cal.py) → [`S0_05_convert_price_to_usd.py`](S0_05_convert_price_to_usd.py) |
| Run one batch and merge completed batches | [S5.4 worker](S5_4_1_monte_carlo_full_variables_batches.py) → [configuration check](mc_batch_config.py) → [merger](S5_4_2_merge_batches.py) |
| Reconstruct a reported emissions total | [`S3_1_emissions_orchestrator_fao.py`](S3_1_emissions_orchestrator_fao.py) → [`emission_module_manifest.py`](emission_module_manifest.py) → [`S4_1_results.py`](S4_1_results.py) |

## Reading an entry

Each heading gives a path relative to the repository root. **Source** opens the whole file. The other links on that line lead to selected definitions or the script entry point. A module without a main guard can perform file operations when imported, especially in S0. Inspect it as text first.

**Imports** and **Imported by** each show up to three direct in-tree Python relationships, including imports inside functions. Calls through wrappers, dynamic loading and data passed on disk can create additional dependencies. **File names** are selected string literals for finding the relevant I/O in the source. The active path and whether a file is read or written depend on the configuration and branch.

## Sections

- [Run settings and provenance](#run-settings-and-provenance) (12)
- [Core model and results](#core-model-and-results) (14)
- [Market response and trade](#market-response-and-trade) (22)
- [Initialization and solver controls](#initialization-and-solver-controls) (9)
- [Production and commodity accounts](#production-and-commodity-accounts) (17)
- [Livestock and nutrition](#livestock-and-nutrition) (19)
- [Feed resources and rations](#feed-resources-and-rations) (35)
- [Land and carbon](#land-and-carbon) (19)
- [Emissions and mitigation costs](#emissions-and-mitigation-costs) (7)
- [Bioenergy](#bioenergy) (15)
- [Sensitivity and Monte Carlo](#sensitivity-and-monte-carlo) (28)
- [Strategies and figures](#strategies-and-figures) (18)
- [Workflow planner](#workflow-planner) (1)
- [Preparing prices and production](#preparing-prices-and-production) (32)
- [Preparing nutrition and scenarios](#preparing-nutrition-and-scenarios) (21)
- [Preparing energy and land inputs](#preparing-energy-and-land-inputs) (26)
- [Specialist input preparation](#specialist-input-preparation) (14)
- [Additional analysis and test scripts](#additional-analysis-and-test-scripts) (14)

## Run settings and provenance

Trace the active configuration from the JSON loader to the files used in a run. Check the reference and status before reusing any saved result.

### `run_settings.py`

Load the shared run JSON and resolve roots, settings and workflow overrides for scripts and workers.

[Source](run_settings.py) (248 lines) · [`code_root`](run_settings.py#L28) · [`settings`](run_settings.py#L227) · [`workflow_config`](run_settings.py#L233)

- Imported by [`S0_40_LUCE_parameter_gen.py`](S0_40_LUCE_parameter_gen.py), [`S1_0_schema.py`](S1_0_schema.py), [`S3_6_scenarios.py`](S3_6_scenarios.py) and 34 more
- File names include `run_config.json`

### `config_paths.py`

Resolve project paths, data aliases and the output root from configuration and environment variables.

[Source](config_paths.py) (56 lines) · [`get_code_root`](config_paths.py#L10) · [`get_data_path`](config_paths.py#L34) · [`get_results_base`](config_paths.py#L38) · [`workflow_output`](config_paths.py#L43)

- Imports [`run_settings.py`](run_settings.py)
- Imported by [`S0_01_elasticity_processor.py`](S0_01_elasticity_processor.py), [`S0_02_elasticity_region_fill.py`](S0_02_elasticity_region_fill.py), [`S0_03_feed_system_cal.py`](S0_03_feed_system_cal.py) and 92 more

### `tools/check_run_config.py`

Inspect the active run settings, workbook and sample assignments without solving the model.

[Source](tools/check_run_config.py) (69 lines) · [`main`](tools/check_run_config.py#L20)

- Imports [`S3_6_scenarios.py`](S3_6_scenarios.py), [`S4_0_main.py`](S4_0_main.py), [`S5_4_1_monte_carlo_full_variables.py`](S5_4_1_monte_carlo_full_variables.py) and 2 more

### `runtime_run_config.py`

Establish the configuration and emissions reporting scope for an individual run.

[Source](runtime_run_config.py) (70 lines) · [`RunConfiguration`](runtime_run_config.py#L16) · [`emission_reporting_years`](runtime_run_config.py#L31) · [`filter_emission_years`](runtime_run_config.py#L47)

- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py) and 3 more

### `runtime_data_cache.py`

Cache repeated table reads within a process or on a compute node.

[Source](runtime_data_cache.py) (291 lines) · [`get_runtime_cache_dir`](runtime_data_cache.py#L69) · [`read_excel_cached`](runtime_data_cache.py#L209) · [`read_csv_cached`](runtime_data_cache.py#L242)

- Imports [`run_settings.py`](run_settings.py)
- Imported by [`S0_50_prepare_bioenergy_history.py`](S0_50_prepare_bioenergy_history.py), [`S0_51_prepare_bioenergy_feedstock_bridge.py`](S0_51_prepare_bioenergy_feedstock_bridge.py), [`S2_0_load_data.py`](S2_0_load_data.py) and 9 more

### `provenance_paths.py`

Resolve source paths consistently across synchronized copies of the project.

[Source](provenance_paths.py) (119 lines) · [`resolve_project_source`](provenance_paths.py#L31) · [`source_sha256`](provenance_paths.py#L104)

- Imports [`config_paths.py`](config_paths.py), [`run_settings.py`](run_settings.py)
- Imported by [`crop_production_recovery.py`](crop_production_recovery.py), [`crop_yield_reference.py`](crop_yield_reference.py), [`dmi_reference.py`](dmi_reference.py) and 5 more
- File names include `energy_plantations.csv`, `feed_origin_compatibility_v1.json`, `residue_feed_matching_v1.json.gz`

### `response_data_provenance.py`

Compute content signatures for the files used to calibrate the response model.

[Source](response_data_provenance.py) (67 lines) · [`file_content_sha256`](response_data_provenance.py#L19) · [`response_input_identity`](response_data_provenance.py#L26) · [`response_input_signature`](response_data_provenance.py#L64)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`config_paths.py`](config_paths.py)
- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`S4_0_main.py`](S4_0_main.py), [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py) and 4 more
- File names include `manifest.json`, `base_joint_accounts.csv`, `conversions.csv`

### `response_identity.py`

Check model form, income treatment, reference settings and result identity when selecting BASE.

[Source](response_identity.py) (177 lines) · [`select_response_base_reference`](response_identity.py#L75) · [`validate_response_base_reference`](response_identity.py#L32) · [`write_response_manifest`](response_identity.py#L96)

- Imports [`base_reference_contract.py`](base_reference_contract.py), [`luc_response_identity.py`](luc_response_identity.py), [`model_response.py`](model_response.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py) and 13 more
- File names include `run_status.json`, `model_response_manifest.json`, `emissions_summary_By_Country_Process_Item.csv`

### `base_reference_contract.py`

Define the accounting and file-content checks for a future BASE counterfactual.

[Source](base_reference_contract.py) (140 lines) · [`reference_content_identity`](base_reference_contract.py#L26) · [`declare_reference_artifacts`](base_reference_contract.py#L36) · [`validate_future_base_reference`](base_reference_contract.py#L81)

- Imports [`luc_response_identity.py`](luc_response_identity.py), [`model_run_status.py`](model_run_status.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`response_identity.py`](response_identity.py), [`response_mc.py`](response_mc.py) and 1 more
- File names include `emissions_summary_By_Country_Process_Item.csv`, `production_summary.csv`, `market_summary.csv`

### `scenario_run_identity.py`

Identify the scenario design and input contents required to resume a completed case.

[Source](scenario_run_identity.py) (138 lines) · [`plain`](scenario_run_identity.py#L19) · [`design_signature`](scenario_run_identity.py#L40) · [`input_content_identity`](scenario_run_identity.py#L57)

- Imports [`model_run_status.py`](model_run_status.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_6_1_max_emission_reduction_potential.py`](S5_6_1_max_emission_reduction_potential.py) and 2 more
- File names include `scenario_design.json`

### `model_run_status.py`

Record run state, solver evidence and completion checks used by scenario and resume workflows.

[Source](model_run_status.py) (786 lines) · [`write_run_status`](model_run_status.py#L233) · [`scientific_solver_rejection`](model_run_status.py#L360) · [`validate_run_for_resume`](model_run_status.py#L406)

- Imports [`luc_response_identity.py`](luc_response_identity.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`S4_0_main.py`](S4_0_main.py) and 11 more
- File names include `run_status.json`

### `batch_run_validation.py`

Verify the provenance of each result before admitting it to a batch merge.

[Source](batch_run_validation.py) (177 lines) · [`text_value`](batch_run_validation.py#L15) · [`run_key`](batch_run_validation.py#L19) · [`read_current_csv`](batch_run_validation.py#L23)

- Imports [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py), [`model_run_status.py`](model_run_status.py), [`response_identity.py`](response_identity.py) and 1 more
- Imported by [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_6_2_merge_batches.py`](S5_6_2_merge_batches.py)
- File names include `batch_run_validation.csv`, `model_response_manifest.json`, `emissions_fast_summary.csv`

## Core model and results

Start with the S4 entry point. Follow a country and item from the dictionary through the market model and into the output tables.

### `S4_0_main.py`

Run BASE, scenarios or the main Monte Carlo experiment. Assemble each case, solve it, reconcile accounts and write the status and results.

[Source](S4_0_main.py) (23,597 lines) · [`main`](S4_0_main.py#L23438) · [`run_one_pipeline`](S4_0_main.py#L23296) · [`_run_one_pipeline_impl`](S4_0_main.py#L9918) · [`build_run_baseline_cache`](S4_0_main.py#L9702) · [`_apply_cli_run_mode`](S4_0_main.py#L23552)

- Imports [`S0_42_Nutrition_scenario_gen.py`](S0_42_Nutrition_scenario_gen.py), [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py) and 75 more
- Imported by [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py), [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py) and 5 more
- File names include `emissions_fast_summary.csv`, `realized_ruminant_intake_share.csv`, `model.log`

### `response_pair.py`

Run paired response cases through the ordinary S4 workflow using common BASE and intervention settings.

[Source](response_pair.py) (129 lines) · [`resolve_profile_path`](response_pair.py#L19) · [`load_pair_profile`](response_pair.py#L36) · [`run_response_pair`](response_pair.py#L49)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py) and 7 more
- Imported by [`S4_0_main.py`](S4_0_main.py)
- File names include `response_pair_summary.json`, `luc_response_profiles.json`, `emissions_fast_summary.csv`

### `S1_0_schema.py`

Define the model universe, node records and scenario settings. The dictionary supplies the process list.

[Source](S1_0_schema.py) (103 lines) · [`Node`](S1_0_schema.py#L11) · [`Universe`](S1_0_schema.py#L40) · [`ScenarioConfig`](S1_0_schema.py#L92)

- Imports [`run_settings.py`](run_settings.py)
- Imported by [`S0_38_Nutrition_profile_recalculated_fromD0.py`](S0_38_Nutrition_profile_recalculated_fromD0.py), [`S0_38_Nutrition_profile_recalculated_fromD0_food.py`](S0_38_Nutrition_profile_recalculated_fromD0_food.py), [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py) and 18 more

### `S2_0_load_data.py`

Load and align production, prices, yields, emissions and drivers against the model dictionary.

[Source](S2_0_load_data.py) (4,692 lines) · [`DataPaths`](S2_0_load_data.py#L70) · [`build_universe_from_dict_v3`](S2_0_load_data.py#L1095) · [`load_production_statistics`](S2_0_load_data.py#L1756) · [`make_nodes_skeleton`](S2_0_load_data.py#L1196)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`broiler_annual_flows.py`](broiler_annual_flows.py) and 13 more
- Imported by [`S0_37_FBS_Demand_base_refill.py`](S0_37_FBS_Demand_base_refill.py), [`S0_38_Nutrition_profile_recalculated_fromD0.py`](S0_38_Nutrition_profile_recalculated_fromD0.py), [`S0_38_Nutrition_profile_recalculated_fromD0_food.py`](S0_38_Nutrition_profile_recalculated_fromD0_food.py) and 26 more
- File names include `Demand_composition.xlsx`, `Trade_CropsLivestock_E_All_Data_NOFLAG_filtered.xlsx`, `Forestry_E_All_Data_NOFLAG.csv`

### `item_dictionary.py`

Read the product definitions and scope rules from the Emis_item dictionary sheet.

[Source](item_dictionary.py) (89 lines) · [`clean`](item_dictionary.py#L23) · [`key`](item_dictionary.py#L29) · [`ItemDictionary`](item_dictionary.py#L35)

- Imports [`oilcrop_accounts.py`](oilcrop_accounts.py), [`runtime_data_cache.py`](runtime_data_cache.py)
- Imported by [`S0_37_FBS_Demand_base_refill.py`](S0_37_FBS_Demand_base_refill.py), [`S0_38_Nutrition_profile_recalculated_fromD0.py`](S0_38_Nutrition_profile_recalculated_fromD0.py), [`S0_42_Nutrition_scenario_gen.py`](S0_42_Nutrition_scenario_gen.py) and 8 more

### `S3_6_scenarios.py`

Read the scenario workbook and apply the selected parameter changes to the model data.

[Source](S3_6_scenarios.py) (1,314 lines) · [`load_scenario_config`](S3_6_scenarios.py#L446) · [`apply_scenario_to_data`](S3_6_scenarios.py#L486) · [`load_mc_specs`](S3_6_scenarios.py#L1069) · [`draw_mc_effects`](S3_6_scenarios.py#L1249)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`config_paths.py`](config_paths.py), [`mc_bound_utils.py`](mc_bound_utils.py) and 2 more
- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py), [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py) and 3 more

### `S3_0_ds_linear_regional.py`

Construct and solve the regional market model. The selected response determines whether it uses nonlinear market equations.

[Source](S3_0_ds_linear_regional.py) (16,908 lines) · [Script entry](S3_0_ds_linear_regional.py#L16855) · [`build_linear_regional_model`](S3_0_ds_linear_regional.py#L5134) · [`solve_linear_regional`](S3_0_ds_linear_regional.py#L13100) · [`solve_with_luc_iteration`](S3_0_ds_linear_regional.py#L745) · [`build_nutrition_demand_map`](S3_0_ds_linear_regional.py#L1818)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_2_feed_demand.py`](S3_2_feed_demand.py) and 45 more
- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_0_ds_emis_mc_full.py`](S3_0_ds_emis_mc_full.py), [`S4_0_main.py`](S4_0_main.py) and 4 more
- File names include `nutrition_missing_report.csv`, `eps_d_distribution.log`, `pc_range_diagnosis.csv`

### `S3_0_ds_emis_mc_full.py`

Implement the combined supply, demand, emissions and mitigation-cost formulation used by the full-model branch.

[Source](S3_0_ds_emis_mc_full.py) (1,255 lines) · [`build_model`](S3_0_ds_emis_mc_full.py#L175) · [`SolveOpt`](S3_0_ds_emis_mc_full.py#L940) · [`ModelCache`](S3_0_ds_emis_mc_full.py#L949)

- Imports [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`config_paths.py`](config_paths.py), [`mc_bound_utils.py`](mc_bound_utils.py) and 1 more
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `S3_1_emissions_orchestrator_fao.py`

Route FAO activities to the corresponding emission calculations and collect their results.

[Source](S3_1_emissions_orchestrator_fao.py) (52 lines) · [`FAOPaths`](S3_1_emissions_orchestrator_fao.py#L12) · [`EmissionsFAO`](S3_1_emissions_orchestrator_fao.py#L19)

- Imported by [`S4_0_main.py`](S4_0_main.py)

### `S3_2_feed_demand.py`

Convert livestock activity and feed coefficients into demand for feed products.

[Source](S3_2_feed_demand.py) (628 lines) · [`FeedDemandOutputs`](S3_2_feed_demand.py#L42) · [`build_feed_demand_from_stock`](S3_2_feed_demand.py#L50)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`pasture_feed_contract.py`](pasture_feed_contract.py) and 1 more
- Imported by [`S0_48_history_emission_summary.py`](S0_48_history_emission_summary.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py) and 1 more

### `S3_3_bioenergy.py`

Prepare bioenergy demand and feedstocks for the linked food and land model.

[Source](S3_3_bioenergy.py) (2,823 lines) · [`BioenergyBundle`](S3_3_bioenergy.py#L252) · [`normalize_m49`](S3_3_bioenergy.py#L295) · [`load_feedstock_parameters`](S3_3_bioenergy.py#L449)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`bioenergy_carbon_accounting.py`](bioenergy_carbon_accounting.py), [`bioenergy_coproduct_accounting.py`](bioenergy_coproduct_accounting.py) and 8 more
- Imported by [`S0_50_prepare_bioenergy_history.py`](S0_50_prepare_bioenergy_history.py), [`S0_51_prepare_bioenergy_feedstock_bridge.py`](S0_51_prepare_bioenergy_feedstock_bridge.py), [`S4_0_main.py`](S4_0_main.py) and 3 more
- File names include `bioenergy_historical_feedstock_use.csv`, `bioenergy_quantity_basis_audit.csv`, `bioenergy_joint_residue_input_ledger.csv`

### `S3_5_land_use_change.py`

Calculate land transitions and their carbon consequences, including land-price feedbacks.

[Source](S3_5_land_use_change.py) (400 lines) · [`LUCConfig`](S3_5_land_use_change.py#L16) · [`compute_luc_areas`](S3_5_land_use_change.py#L32) · [`get_luc_emis`](S3_5_land_use_change.py#L396)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)

### `S4_1_results.py`

Aggregate scenario emissions and export the summary workbook and disaggregated tables.

[Source](S4_1_results.py) (3,446 lines) · [`EmissionsAggregator`](S4_1_results.py#L170) · [`summarize_emissions`](S4_1_results.py#L1814) · [`summarize_market`](S4_1_results.py#L2341) · [`generate_cost_summary`](S4_1_results.py#L3005)

- Imports [`config_paths.py`](config_paths.py), [`processing_output_reference.py`](processing_output_reference.py), [`runtime_data_cache.py`](runtime_data_cache.py)
- Imported by [`S0_48_history_emission_summary.py`](S0_48_history_emission_summary.py), [`S4_0_main.py`](S4_0_main.py), [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py)
- File names include `cost_summary_by_country_measure.csv`, `cost_summary_by_global_measure.csv`, `s4_1_debug_sample.log`

### `emission_module_manifest.py`

Record which emission modules ran and what each module produced.

[Source](emission_module_manifest.py) (167 lines) · [`count_result_rows`](emission_module_manifest.py#L26) · [`new_emission_module_records`](emission_module_manifest.py#L37) · [`mark_emission_module`](emission_module_manifest.py#L55)

- Imported by [`S4_0_main.py`](S4_0_main.py)
- File names include `emission_module_manifest.csv`

## Market response and trade

Read the behavioral equations together with the calibration, allocation and residual checks. Several solver paths share the same underlying accounts.

### `model_response.py`

Resolve response options and evaluate supply and food demand relative to the reference.

[Source](model_response.py) (509 lines) · [`ModelResponseOptions`](model_response.py#L44) · [`resolve_model_options`](model_response.py#L191) · [`food_income_multiplier`](model_response.py#L404) · [`price_response`](model_response.py#L447)

- Imports [`bioenergy_activity_supply.py`](bioenergy_activity_supply.py), [`bioenergy_carbon_accounting.py`](bioenergy_carbon_accounting.py), [`bioenergy_coproduct_accounting.py`](bioenergy_coproduct_accounting.py) and 6 more
- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py) and 15 more

### `baseline_productivity.py`

Apply the same future productivity calibration to BASE and the scenarios that use it.

[Source](baseline_productivity.py) (122 lines) · [`BaselineProductivity`](baseline_productivity.py#L16) · [`load_baseline_productivity`](baseline_productivity.py#L26) · [`apply_shared_crop_yields`](baseline_productivity.py#L73)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `cross_price_categories.py`

Distribute cross-price effects over products while conserving the source category elasticity.

[Source](cross_price_categories.py) (241 lines) · [`CrossPriceCategory`](cross_price_categories.py#L21) · [`trace_cross_price_sources`](cross_price_categories.py#L30) · [`build_price_categories`](cross_price_categories.py#L127)

- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`S4_0_main.py`](S4_0_main.py)

### `linear_demand_cache.py`

Update supported first-order demand rows relative to the cached baseline.

[Source](linear_demand_cache.py) (203 lines) · [`DemandRebuildRequired`](linear_demand_cache.py#L10) · [`plan_demand_updates`](linear_demand_cache.py#L14) · [`apply_demand_updates`](linear_demand_cache.py#L69)

- Imports [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`model_response.py`](model_response.py), [`response_data_provenance.py`](response_data_provenance.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`response_mc.py`](response_mc.py)

### `response_excluded.py`

Clear eligible commodities outside the main system using independent own-price responses.

[Source](response_excluded.py) (176 lines) · [`IndependentDemandPartition`](response_excluded.py#L18) · [`clear_bounded_processing_market`](response_excluded.py#L28) · [`clear_excluded_ce`](response_excluded.py#L79)

- Imports [`model_response.py`](model_response.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`bioenergy_wood_supply.py`](bioenergy_wood_supply.py)

### `response_nonlinear.py`

Construct native nonlinear equations, run the staged solve and check residuals independently.

[Source](response_nonlinear.py) (513 lines) · [`NativeResponseEquations`](response_nonlinear.py#L26) · [`optimize_native`](response_nonlinear.py#L412) · [`audit_nonlinear_solution`](response_nonlinear.py#L342)

- Imports [`joint_product_surplus.py`](joint_product_surplus.py), [`land_selection_solver.py`](land_selection_solver.py), [`market_initialization.py`](market_initialization.py) and 6 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`land_selection_solver.py`](land_selection_solver.py), [`market_initialization.py`](market_initialization.py) and 1 more
- File names include `response_equation_residuals.csv`, `ces_nonlinear_residuals.csv`, `physical_equation_residuals.csv`

### `response_diagnostics.py`

Export reference values, equations and diagnostics specific to the selected market response.

[Source](response_diagnostics.py) (435 lines) · [`export_response_inputs`](response_diagnostics.py#L44) · [`first_order_equation_residuals`](response_diagnostics.py#L95) · [`export_response_diagnostics`](response_diagnostics.py#L143)

- Imports [`model_response.py`](model_response.py), [`nutrition_shortfall.py`](nutrition_shortfall.py), [`response_nonlinear.py`](response_nonlinear.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`residue_feed_matching.py`](residue_feed_matching.py) and 2 more
- File names include `response_equation_residuals.csv`, `ces_nonlinear_residuals.csv`, `physical_equation_residuals.csv`

### `market_balance_diagnostics.py`

Reconstruct market balances consistently for solver, scenario and experiment reports.

[Source](market_balance_diagnostics.py) (469 lines) · [`build_market_balance_diagnostics`](market_balance_diagnostics.py#L132) · [`summarize_market_balance_frame`](market_balance_diagnostics.py#L253) · [`read_market_balance_summary`](market_balance_diagnostics.py#L423)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py) and 2 more
- File names include `commodity_balance_by_commodity.csv`

### `market_feed_prices.py`

Feed purchased feed price changes back into livestock costs relative to the calibration.

[Source](market_feed_prices.py) (100 lines) · [`attach_market_feed_prices`](market_feed_prices.py#L20) · [`audit_market_feed_prices`](market_feed_prices.py#L88)

- Imports [`model_response.py`](model_response.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`market_resource_prices.py`](market_resource_prices.py)
- File names include `market_feed_price_links.csv`, `market_feed_price_unresponsive_accounts.csv`

### `market_resource_prices.py`

Propagate resource and net-trade scarcity prices to native constant-elasticity scenarios.

[Source](market_resource_prices.py) (343 lines) · [`resource_quote_units`](market_resource_prices.py#L17) · [`initialize_market_prices`](market_resource_prices.py#L33) · [`attach_crop_residue_prices`](market_resource_prices.py#L82)

- Imports [`linear_resource_kkt.py`](linear_resource_kkt.py), [`market_feed_prices.py`](market_feed_prices.py), [`model_response.py`](model_response.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`residue_feed_matching.py`](residue_feed_matching.py), [`response_nonlinear.py`](response_nonlinear.py)
- File names include `feed_resource_price_units.csv`, `crop_residue_price_units.csv`, `physical_resource_price_units.csv`

### `armington_ces.py`

Calibrate the domestic and imported CES quantities and integrate them with the sequential linear solver.

[Source](armington_ces.py) (757 lines) · [`CESAccount`](armington_ces.py#L18) · [`balance_reference_accounts`](armington_ces.py#L93) · [`attach_ces_sources`](armington_ces.py#L99)

- Imports [`trade_export_entry.py`](trade_export_entry.py), [`trade_reference.py`](trade_reference.py), [`trade_source_model.py`](trade_source_model.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`ces_proximal_solver.py`](ces_proximal_solver.py), [`trade_source_model.py`](trade_source_model.py)
- File names include `armington_reference_accounts.csv`, `armington_import_entry_parameters.csv`, `armington_future_import_share_audit.csv`

### `ces_proximal_solver.py`

Check the residuals of a local CES solution when the sequential linear iteration stalls.

[Source](ces_proximal_solver.py) (681 lines) · [`ces_error`](ces_proximal_solver.py#L39) · [`linearize_at`](ces_proximal_solver.py#L62) · [`clean_fixed_objective`](ces_proximal_solver.py#L104)

- Imports [`armington_ces.py`](armington_ces.py), [`ces_tangent_reduction.py`](ces_tangent_reduction.py), [`solver_budget.py`](solver_budget.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`land_selection_solver.py`](land_selection_solver.py), [`trade_source_model.py`](trade_source_model.py)
- File names include `ces_proximal_solver.json`

### `ces_tangent_reduction.py`

Reduce the CES tangent linear program and replay its original constraints for verification.

[Source](ces_tangent_reduction.py) (207 lines) · [`solve_reduced_tangent`](ces_tangent_reduction.py#L20)

- Imports [`solver_budget.py`](solver_budget.py)
- Imported by [`ces_proximal_solver.py`](ces_proximal_solver.py), [`land_selection_solver.py`](land_selection_solver.py)

### `joint_product_surplus.py`

Allow unsold nonfood coproducts and enforce the corresponding disposal price conditions.

[Source](joint_product_surplus.py) (112 lines) · [`attach_primary_surplus`](joint_product_surplus.py#L15) · [`marketed_sales_residuals`](joint_product_surplus.py#L51) · [`audit_primary_surplus`](joint_product_surplus.py#L70)

- Imports [`model_response.py`](model_response.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`market_initialization.py`](market_initialization.py), [`response_nonlinear.py`](response_nonlinear.py)
- File names include `primary_product_surplus.csv`, `primary_surplus_eligibility.csv`

### `linear_resource_kkt.py`

Compute scarcity prices from the optimality conditions of the resource allocation network.

[Source](linear_resource_kkt.py) (149 lines) · [`ResourcePriceNetwork`](linear_resource_kkt.py#L17) · [`add_linear_resource_prices`](linear_resource_kkt.py#L27)

- Imported by [`market_resource_prices.py`](market_resource_prices.py)

### `nutrition_shortfall.py`

Apply the configured proportional food top-up and document remaining nutrition gaps.

[Source](nutrition_shortfall.py) (136 lines) · [`attach_first_order_food_floor`](nutrition_shortfall.py#L14) · [`audit_first_order_food_floor`](nutrition_shortfall.py#L47) · [`attach_nutrition_topup`](nutrition_shortfall.py#L67)

- Imports [`model_response.py`](model_response.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`response_diagnostics.py`](response_diagnostics.py), [`response_nonlinear.py`](response_nonlinear.py)

### `resource_cost_prices.py`

Convert costs denominated in 2017 USD to the commodity units used at calibration.

[Source](resource_cost_prices.py) (63 lines) · [`reference_sha256`](resource_cost_prices.py#L18) · [`load_resource_cost_price_reference`](resource_cost_prices.py#L22)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`model_response.py`](model_response.py)

### `trade_export_capacity.py`

Specify additions to future net-export capacity in physical tonnes per year.

[Source](trade_export_capacity.py) (31 lines) · [`normalize_export_capacity_additions`](trade_export_capacity.py#L5)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py)

### `trade_export_entry.py`

Specify prospective trade origins independently of the historical accounts.

[Source](trade_export_entry.py) (172 lines) · [`historical_export_entry_reference`](trade_export_entry.py#L8) · [`complete_observed_market_reference`](trade_export_entry.py#L62) · [`future_export_source_reference`](trade_export_entry.py#L92)

- Imported by [`S4_0_main.py`](S4_0_main.py), [`armington_ces.py`](armington_ces.py)

### `trade_reference.py`

Reconcile uses and gross trade with observed production while minimizing changes to the reference.

[Source](trade_reference.py) (85 lines) · [`calibrate_trade_accounts`](trade_reference.py#L11)

- Imported by [`armington_ces.py`](armington_ces.py), [`reference_reconciliation.py`](reference_reconciliation.py)

### `trade_source_ces.py`

Calculate a cost-consistent mix of suppliers for the aggregate world import pool.

[Source](trade_source_ces.py) (86 lines) · [`SourceCES`](trade_source_ces.py#L18) · [`source_pools_from_ledger`](trade_source_ces.py#L46) · [`nested_physical_mix`](trade_source_ces.py#L76)

- Imported by [`residue_feed_matching.py`](residue_feed_matching.py), [`trade_source_model.py`](trade_source_model.py)

### `trade_source_model.py`

Impose and verify the equations governing the calibrated import pool.

[Source](trade_source_model.py) (274 lines) · [`initialize_source_pools`](trade_source_model.py#L9) · [`attach_source_exports`](trade_source_model.py#L96) · [`pool_values`](trade_source_model.py#L130)

- Imports [`armington_ces.py`](armington_ces.py), [`ces_proximal_solver.py`](ces_proximal_solver.py), [`trade_source_ces.py`](trade_source_ces.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`armington_ces.py`](armington_ces.py), [`ces_proximal_solver.py`](ces_proximal_solver.py) and 2 more
- File names include `import_only_supply_price_references.csv`

## Initialization and solver controls

Locate starting coordinates, diagnose an unsuccessful stage and inspect a saved solver model.

### `market_initialization.py`

Construct and verify a starting point for the native nonlinear market and record the initialization stages.

[Source](market_initialization.py) (2,241 lines) · [`initialize_native_market`](market_initialization.py#L343) · [`_initialize_attempt`](market_initialization.py#L432)

- Imports [`bio_market_equilibrium.py`](bio_market_equilibrium.py), [`config_paths.py`](config_paths.py), [`joint_product_surplus.py`](joint_product_surplus.py) and 5 more
- Imported by [`land_selection_solver.py`](land_selection_solver.py), [`response_nonlinear.py`](response_nonlinear.py)
- File names include `primary_market_solution.csv`, `response_input_accounts.csv.gz`, `medium_2d_2080.npz`

### `priced_market_starts.py`

Select exact or nearby audited land-market coordinates by model identity and variable order.

[Source](priced_market_starts.py) (50 lines) · [`select_priced_start`](priced_market_starts.py#L12)

- Imported by [`land_market_start.py`](land_market_start.py)
- File names include `priced_starts.json`

### `land_market_start.py`

Construct land-market starting coordinates and conditional allocations.

[Source](land_market_start.py) (208 lines) · [`MarketStart`](land_market_start.py#L18) · [`land_market_starts`](land_market_start.py#L31) · [`ResidueOriginAllocation`](land_market_start.py#L116)

- Imports [`priced_market_starts.py`](priced_market_starts.py)
- Imported by [`market_initialization.py`](market_initialization.py)
- File names include `priced_starts.json`

### `land_market_equilibrium.py`

Solve coupled national land and commodity complementarity conditions and clear the shared market.

[Source](land_market_equilibrium.py) (366 lines) · [`land_path_runtime`](land_market_equilibrium.py#L23) · [`country_land_market`](land_market_equilibrium.py#L51)

- Imported by [`market_initialization.py`](market_initialization.py)
- File names include `libraries.json`, `land_carbon_market_iterations.csv`

### `land_selection_solver.py`

Select source land while holding the verified CES market conditions.

[Source](land_selection_solver.py) (478 lines) · [`reconcile_retirement_at_fixed_market`](land_selection_solver.py#L14) · [`select_verified_market_land`](land_selection_solver.py#L86)

- Imports [`ces_proximal_solver.py`](ces_proximal_solver.py), [`ces_tangent_reduction.py`](ces_tangent_reduction.py), [`market_initialization.py`](market_initialization.py) and 6 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`market_initialization.py`](market_initialization.py), [`response_nonlinear.py`](response_nonlinear.py)
- File names include `land_affine_selection.json`, `land_selection_audit.csv`, `land_materialization_failure.lp`

### `install_land_market_runtime.py`

Set up the optional PATH runtime used to initialize the land market.

[Source](install_land_market_runtime.py) (33 lines) · [Script entry](install_land_market_runtime.py#L8)

- File names include `libraries.json`

### `native_solver_continuation.py`

Decide when to continue the same native solve and save checkpoints for inspection.

[Source](native_solver_continuation.py) (163 lines) · [`solve_with_progress`](native_solver_continuation.py#L42)

- Imports [`solver_model_export.py`](solver_model_export.py)
- Imported by [`response_nonlinear.py`](response_nonlinear.py)
- File names include `checkpoint.json`, `point.csv`, `status.json`

### `solver_budget.py`

Account for the shared elapsed-time budget across stages of a first-order solve.

[Source](solver_budget.py) (75 lines) · [`SolveBudgetExceeded`](solver_budget.py#L14) · [`SolveBudget`](solver_budget.py#L19) · [`attach_budget`](solver_budget.py#L46)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`ces_proximal_solver.py`](ces_proximal_solver.py) and 2 more

### `solver_model_export.py`

Export full-precision model snapshots with stable variable names for diagnosis.

[Source](solver_model_export.py) (58 lines) · [`replay_reported_conflict`](solver_model_export.py#L6) · [`export_failure_model`](solver_model_export.py#L29)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`land_selection_solver.py`](land_selection_solver.py), [`native_solver_continuation.py`](native_solver_continuation.py) and 1 more

## Production and commodity accounts

Follow commodity uses, measure conversion and joint outputs. Check which records have evidence for positive domestic production.

### `commodity_reference.py`

Allocate the dictionary-mapped food balance among food, feed, seed and nonfood uses.

[Source](commodity_reference.py) (280 lines) · [`split_scope_factors`](commodity_reference.py#L23) · [`components_from_long`](commodity_reference.py#L102) · [`reference_nonfood`](commodity_reference.py#L178)

- Imports [`item_dictionary.py`](item_dictionary.py), [`oilcrop_accounts.py`](oilcrop_accounts.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py) and 1 more
- Imported by [`S0_37_FBS_Demand_base_refill.py`](S0_37_FBS_Demand_base_refill.py), [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py), [`S2_0_load_data.py`](S2_0_load_data.py) and 2 more

### `cotton_joint_accounts.py`

Reconcile seed cotton, ginning coproducts and traded lint in raw-equivalent units.

[Source](cotton_joint_accounts.py) (138 lines) · [`CottonReference`](cotton_joint_accounts.py#L15) · [`load_cotton_reference`](cotton_joint_accounts.py#L21) · [`cotton_market_history`](cotton_joint_accounts.py#L39)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)
- File names include `manifest.json`, `conversions.csv`, `base_joint_accounts.csv`

### `cotton_oilcrop_land.py`

Share farm area between seed cotton and its cottonseed coproduct.

[Source](cotton_oilcrop_land.py) (94 lines) · [`bind_oilcrop_land`](cotton_oilcrop_land.py#L7) · [`realized_joint_accounts`](cotton_oilcrop_land.py#L71)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py)

### `cotton_result_accounts.py`

Attribute cotton area and output once in S4 land and emission reports.

[Source](cotton_result_accounts.py) (60 lines) · [`crop_fields`](cotton_result_accounts.py#L11) · [`covered_fields`](cotton_result_accounts.py#L41) · [`assert_fertilizer_coverage`](cotton_result_accounts.py#L46)

- Imported by [`S4_0_main.py`](S4_0_main.py)

### `crop_production_recovery.py`

Recover missing crop observations from the specified original FAOSTAT records.

[Source](crop_production_recovery.py) (148 lines) · [`recovery_source_files`](crop_production_recovery.py#L32) · [`load_crop_production_recovery`](crop_production_recovery.py#L44) · [`apply_crop_production_recovery`](crop_production_recovery.py#L102)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py), [`provenance_paths.py`](provenance_paths.py)
- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`feed_bundle_release.py`](feed_bundle_release.py)
- File names include `crop_production_recovery.csv`

### `crop_yield_reference.py`

Estimate missing reference crop yields using the selected source evidence.

[Source](crop_yield_reference.py) (243 lines) · [`yield_reference_source_files`](crop_yield_reference.py#L58) · [`load_crop_yield_reference`](crop_yield_reference.py#L129) · [`apply_crop_yield_reference`](crop_yield_reference.py#L200)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py), [`provenance_paths.py`](provenance_paths.py)
- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`feed_bundle_release.py`](feed_bundle_release.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- File names include `crop_yield_reference.csv`, `crop_yield_reference_donors.csv`, `crop_yield_reference_provenance.json`

### `human_food_reporting.py`

Report physical human food separately from feed, seed and other commodity uses.

[Source](human_food_reporting.py) (48 lines) · [`MissingHumanFoodAccount`](human_food_reporting.py#L5) · [`human_food_quantity`](human_food_reporting.py#L16) · [`country_seed_demand`](human_food_reporting.py#L36)

- Imported by [`S4_0_main.py`](S4_0_main.py)

### `model_scaffold_scope.py`

Exclude reviewed placeholder products that lack observations and preserve the reason for exclusion.

[Source](model_scaffold_scope.py) (386 lines) · [`audit_scaffold_proof`](model_scaffold_scope.py#L195) · [`withdraw_unverified_model_scaffolds`](model_scaffold_scope.py#L270) · [`validated_model_scaffold_keys`](model_scaffold_scope.py#L344)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py), [`product_source_scope.py`](product_source_scope.py), [`provenance_paths.py`](provenance_paths.py)
- Imported by [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py), [`dmi_reference.py`](dmi_reference.py), [`product_source_scope.py`](product_source_scope.py)

### `oilcrop_accounts.py`

Reconcile the model's Oilpalm group with the primary oilcrop mass ledger and excluded crops.

[Source](oilcrop_accounts.py) (214 lines) · [`residual_diet_targets`](oilcrop_accounts.py#L21) · [`fill_missing_oilseed_production`](oilcrop_accounts.py#L66) · [`effective_dictionary`](oilcrop_accounts.py#L104)

- Imported by [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py), [`S0_42_Nutrition_scenario_gen.py`](S0_42_Nutrition_scenario_gen.py), [`S2_0_load_data.py`](S2_0_load_data.py) and 2 more
- File names include `FoodBalanceSheets_E_All_Data_NOFLAG.csv`

### `processing_output_reference.py`

Bound slaughter-processing throughput using historical observations.

[Source](processing_output_reference.py) (67 lines) · [`processing_output_reference`](processing_output_reference.py#L22) · [`validated_processing_output_t`](processing_output_reference.py#L50)

- Imports [`nonresident_livestock.py`](nonresident_livestock.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py), [`resident_parent_activity.py`](resident_parent_activity.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`S4_1_results.py`](S4_1_results.py)

### `product_scope_adapter.py`

Apply reviewed decisions about missing products to market nodes while preserving modeled demand.

[Source](product_scope_adapter.py) (68 lines) · [`fill_future_reference_quantities`](product_scope_adapter.py#L7) · [`apply_reviewed_production_scopes`](product_scope_adapter.py#L36)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py), [`product_source_scope.py`](product_source_scope.py), [`production_scope.py`](production_scope.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `product_source_scope.py`

Exclude reviewed product estimates whose supporting source could not be verified across vintages.

[Source](product_source_scope.py) (279 lines) · [`source_flag`](product_source_scope.py#L57) · [`withdraw_unverified_product_estimates`](product_source_scope.py#L102) · [`validated_excluded_product_keys`](product_source_scope.py#L239)

- Imports [`dmi_inventory.py`](dmi_preparation_20261021/dmi_inventory.py), [`model_scaffold_scope.py`](model_scaffold_scope.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py), [`commodity_reference.py`](commodity_reference.py), [`dmi_reference.py`](dmi_reference.py) and 3 more

### `production_scope.py`

Apply the documented list of resident products excluded from production accounts.

[Source](production_scope.py) (26 lines) · [`resident_production_excluded`](production_scope.py#L6) · [`closed_diet_sales`](production_scope.py#L19)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`product_scope_adapter.py`](product_scope_adapter.py)

### `red_meat_trade_reference.py`

Express red-meat trade and food balances in compatible carcass-equivalent units.

[Source](red_meat_trade_reference.py) (93 lines) · [`align_red_meat_trade_reference`](red_meat_trade_reference.py#L20)

- Imports [`item_dictionary.py`](item_dictionary.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `reference_reconciliation.py`

Reconcile 2020 uses with protected seed demand and verified feed quantities.

[Source](reference_reconciliation.py) (212 lines) · [`ensure_reference_markets`](reference_reconciliation.py#L13) · [`complete_reference_coverage`](reference_reconciliation.py#L41) · [`reconcile_base_accounts`](reference_reconciliation.py#L120)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`commodity_reference.py`](commodity_reference.py), [`item_dictionary.py`](item_dictionary.py) and 1 more
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `seed_demand.py`

Calculate country and crop seed coefficients from the unscaled reference-year uses.

[Source](seed_demand.py) (87 lines) · [`load_seed_reference_components`](seed_demand.py#L9) · [`calibrate_seed_coefficients`](seed_demand.py#L22) · [`assign_seed_coefficients`](seed_demand.py#L69)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`item_dictionary.py`](item_dictionary.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `yield_peer_reference.py`

Estimate a positive reference yield using other producers of the same commodity.

[Source](yield_peer_reference.py) (56 lines) · [`yield_peers`](yield_peer_reference.py#L6) · [`repair_base_yields`](yield_peer_reference.py#L22)

- Imported by [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`broiler_annual_flows.py`](broiler_annual_flows.py)

## Livestock and nutrition

Track animal populations, products, intake and nutrient requirements across species.

### `broiler_annual_flows.py`

Derive annual broiler slaughter and carcass yields from the archived production series.

[Source](broiler_annual_flows.py) (132 lines) · [Script entry](broiler_annual_flows.py#L112) · [`annual_observations`](broiler_annual_flows.py#L20) · [`correct_broiler_accounts`](broiler_annual_flows.py#L42)

- Imports [`config_paths.py`](config_paths.py), [`yield_peer_reference.py`](yield_peer_reference.py)
- Imported by [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py), [`S2_0_load_data.py`](S2_0_load_data.py)
- File names include `Production_Crops_Livestock_annual_slaughter.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG.csv`, `production_reference_2015_2020.csv`

### `chicken_flock_reference.py`

Construct alternative annual chicken flock and energy references independently of the market.

[Source](chicken_flock_reference.py) (216 lines) · [`broiler_flock_from_meat`](chicken_flock_reference.py#L53) · [`layer_flock_from_eggs`](chicken_flock_reference.py#L87) · [`backyard_flock_from_products_young_surplus`](chicken_flock_reference.py#L118)

- Imports [`monogastric_energy_reference.py`](monogastric_energy_reference.py)
- Imported by [`poultry_egg_scope.py`](poultry_egg_scope.py)

### `dmi_energy_calibration.py`

Estimate intake from explicit herd energy requirements independently of available feed.

[Source](dmi_energy_calibration.py) (112 lines) · [`energy_requirement`](dmi_energy_calibration.py#L16) · [`profile_intake`](dmi_energy_calibration.py#L39) · [`rescale_species_accounts`](dmi_energy_calibration.py#L77)

- Imported by [`physiological_feed_reference.py`](physiological_feed_reference.py), [`ruminant_joint_energy.py`](ruminant_joint_energy.py), [`small_ruminant_energy_reference.py`](small_ruminant_energy_reference.py)

### `dmi_herd_completion.py`

Reconcile feed demand with independently estimated resident herds.

[Source](dmi_herd_completion.py) (295 lines) · [`validate_dated_population_partition`](dmi_herd_completion.py#L18) · [`extend_inventory_activity_template`](dmi_herd_completion.py#L59) · [`extend_inventory_template`](dmi_herd_completion.py#L116)

- Imports [`dmi_inventory.py`](dmi_preparation_20261021/dmi_inventory.py)
- Imported by [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py)

### `dmi_reference.py`

Load the frozen product and dry matter accounts and verify their links to livestock production and stocks.

[Source](dmi_reference.py) (535 lines) · [`file_hash`](dmi_reference.py#L36) · [`reference_fingerprint`](dmi_reference.py#L44) · [`validate_excluded_account_scope`](dmi_reference.py#L80)

- Imports [`config_paths.py`](config_paths.py), [`feed_product_accounts.py`](feed_product_accounts.py), [`model_scaffold_scope.py`](model_scaffold_scope.py) and 5 more
- Imported by [`S0_68_resolve_feed_land_inputs.py`](S0_68_resolve_feed_land_inputs.py), [`S0_70_calibrate_feed_land_reference.py`](S0_70_calibrate_feed_land_reference.py), [`S2_0_load_data.py`](S2_0_load_data.py) and 9 more
- File names include `intake_accounts_2020.csv`, `product_feed_coefficients_2020.csv`, `stock_reference_2015_2020.csv`

### `livestock_reference.py`

Reconcile the animal stock and flow reference with the supporting observations.

[Source](livestock_reference.py) (114 lines) · [`reconcile_livestock_reference`](livestock_reference.py#L9)

- Imports [`config_paths.py`](config_paths.py), [`gle_emissions_complete.py`](gle_emissions_complete.py), [`nonresident_livestock.py`](nonresident_livestock.py) and 1 more
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `monogastric_energy_reference.py`

Calculate poultry maintenance, growth and egg energy from animal-days.

[Source](monogastric_energy_reference.py) (67 lines) · [`poultry_energy_budget`](monogastric_energy_reference.py#L14)

- Imported by [`chicken_flock_reference.py`](chicken_flock_reference.py), [`poultry_stage_nutrients.py`](poultry_stage_nutrients.py)

### `nonresident_livestock.py`

Separate imported slaughter animals from the feed requirements of resident livestock.

[Source](nonresident_livestock.py) (121 lines) · [`nonresident_scope_mask`](nonresident_livestock.py#L32) · [`apply_nonresident_slaughter_scope`](nonresident_livestock.py#L42) · [`nonresident_stock_reference`](nonresident_livestock.py#L89)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py), [`S4_0_main.py`](S4_0_main.py), [`dmi_reference.py`](dmi_reference.py) and 5 more

### `physiological_feed_reference.py`

Specify nutrient requirements from physical herd data for ration calibration.

[Source](physiological_feed_reference.py) (135 lines) · [`profile_energy_budget`](physiological_feed_reference.py#L16) · [`combine_energy_budgets`](physiological_feed_reference.py#L76) · [`nutrient_constraints`](physiological_feed_reference.py#L87)

- Imports [`dmi_energy_calibration.py`](dmi_energy_calibration.py)

### `porcine_energy_reference.py`

Calculate annual metabolizable energy for disjoint pig cohorts using the GLEAM relationships.

[Source](porcine_energy_reference.py) (116 lines) · [`pig_energy_budget`](porcine_energy_reference.py#L18) · [`sow_cycle_profile`](porcine_energy_reference.py#L86)

- Imported by [`porcine_herd_activity.py`](porcine_herd_activity.py)

### `porcine_herd_activity.py`

Derive steady-state pig cohorts directly from source activity data.

[Source](porcine_herd_activity.py) (187 lines) · [`product_bridge`](porcine_herd_activity.py#L22) · [`steady_pig_herd`](porcine_herd_activity.py#L111)

- Imports [`porcine_energy_reference.py`](porcine_energy_reference.py)

### `poultry_egg_scope.py`

Reconcile gross FAO egg output with net GLEAM egg output for whole flocks.

[Source](poultry_egg_scope.py) (327 lines) · [`egg_use_ledger`](poultry_egg_scope.py#L29) · [`layer_cull_carcass_kg`](poultry_egg_scope.py#L53) · [`layer_flock_from_reported_eggs`](poultry_egg_scope.py#L64)

- Imports [`chicken_flock_reference.py`](chicken_flock_reference.py)

### `poultry_inventory_scope.py`

Set the poultry inventory boundary and estimate annual feed budgets independently.

[Source](poultry_inventory_scope.py) (249 lines) · [`reconcile_population_components`](poultry_inventory_scope.py#L28) · [`annual_placement_budget`](poultry_inventory_scope.py#L53) · [`whole_flock_product_budget`](poultry_inventory_scope.py#L106)

### `poultry_product_activity.py`

Track physical egg activity separately from eggs counted in the food-product ledger.

[Source](poultry_product_activity.py) (88 lines) · [`audit_egg_activity`](poultry_product_activity.py#L11) · [`egg_only_absolute_bounds`](poultry_product_activity.py#L63)

### `poultry_stage_nutrients.py`

Build stage-specific crude protein budgets consistent with independent poultry energy estimates.

[Source](poultry_stage_nutrients.py) (197 lines) · [`reference_ration_catalog`](poultry_stage_nutrients.py#L34) · [`stage_protein_budget`](poultry_stage_nutrients.py#L78) · [`allocate_stage_protein_budget`](poultry_stage_nutrients.py#L134)

- Imports [`monogastric_energy_reference.py`](monogastric_energy_reference.py)
- Imported by [`feed_bundle_release.py`](feed_bundle_release.py)
- File names include `i3531e.pdf`, `provenance.json`, `cohort_energy_and_animal_days.csv`

### `resident_parent_activity.py`

Allocate secondary meat output when a resident parent flock is already in the egg account.

[Source](resident_parent_activity.py) (173 lines) · [`resident_parent_stock_reference`](resident_parent_activity.py#L38) · [`validated_resident_parent_keys`](resident_parent_activity.py#L75) · [`resident_parent_scope_mask`](resident_parent_activity.py#L93)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`dmi_reference.py`](dmi_reference.py), [`feed_bundle_release.py`](feed_bundle_release.py) and 5 more

### `ruminant_energy_ledger.py`

Validate whole-herd external feed and energy assumptions used in ruminant sensitivity tests.

[Source](ruminant_energy_ledger.py) (67 lines) · [`validate_energy_ledger`](ruminant_energy_ledger.py#L15) · [`energy_budget_for`](ruminant_energy_ledger.py#L49) · [`energy_implied_mass_upper`](ruminant_energy_ledger.py#L57)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)

### `ruminant_joint_energy.py`

Bound feed requirements with linear constraints derived from the IPCC net energy curve.

[Source](ruminant_joint_energy.py) (118 lines) · [`required_gross_energy`](ruminant_joint_energy.py#L23) · [`certify_curve_domain`](ruminant_joint_energy.py#L28) · [`joint_energy_constraints`](ruminant_joint_energy.py#L57)

- Imports [`dmi_energy_calibration.py`](dmi_energy_calibration.py)
- Imported by [`feed_bundle_release.py`](feed_bundle_release.py), [`future_feed_physical_policy.py`](future_feed_physical_policy.py)

### `small_ruminant_energy_reference.py`

Derive the annual sheep and goat energy ledger from the supplied herd parameters.

[Source](small_ruminant_energy_reference.py) (219 lines) · [`maintenance_coefficient`](small_ruminant_energy_reference.py#L32) · [`growth_energy`](small_ruminant_energy_reference.py#L48) · [`nursing_milk_from_gain`](small_ruminant_energy_reference.py#L71)

- Imports [`dmi_energy_calibration.py`](dmi_energy_calibration.py)

## Feed resources and rations

Use the reference accounts to trace a feed ingredient to its physical source and its effect on the market. The residue matching loop can request additional solves.

### `donor_supplement_scope.py`

Calibrate additive proportions available only from donor records while preserving total supply.

[Source](donor_supplement_scope.py) (114 lines) · [`calibrate_unobserved_donor_additives`](donor_supplement_scope.py#L20)

### `feed_bundle_release.py`

Publish a verified feed bundle to a new directory after checking the source evidence.

[Source](feed_bundle_release.py) (773 lines) · [`main`](feed_bundle_release.py#L756) · [`sha256`](feed_bundle_release.py#L43) · [`bundle_pins`](feed_bundle_release.py#L65)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`config_paths.py`](config_paths.py) and 13 more
- File names include `recipe.csv`, `account_groups.csv`, `nutrient_coefficients.csv`

### `feed_calibration_trade.py`

Couple variable feed recipes to available import capacity by product group.

[Source](feed_calibration_trade.py) (76 lines) · [`rebind_joint_trade_feed`](feed_calibration_trade.py#L10)

### `feed_cereal_straw_trade.py`

Bound the import and export of cereal straw remaining after domestic allocations.

[Source](feed_cereal_straw_trade.py) (145 lines) · [`apply_cereal_straw_trade`](feed_cereal_straw_trade.py#L55) · [`load_imported_roughage_reference`](feed_cereal_straw_trade.py#L120)

- Imports [`feed_extra_leaf_resources.py`](feed_extra_leaf_resources.py)

### `feed_efficiency_benchmarks.py`

Compare complete rations in kg dry matter per unit of product subject to national nutrition limits.

[Source](feed_efficiency_benchmarks.py) (228 lines) · [Script entry](feed_efficiency_benchmarks.py#L224) · [`physical_intake_floors`](feed_efficiency_benchmarks.py#L17) · [`build_benchmarks`](feed_efficiency_benchmarks.py#L79)

- File names include `accounts.csv`, `source_nutrition_requirements.csv`, `nutrient_coefficients.csv`

### `feed_extra_leaf_resources.py`

Add disjoint ingredients from supply and utilization accounts after checking quality and eligibility.

[Source](feed_extra_leaf_resources.py) (140 lines) · [`read_extra_leaf_catalog`](feed_extra_leaf_resources.py#L75) · [`add_extra_country_leaves`](feed_extra_leaf_resources.py#L126)

- Imported by [`feed_cereal_straw_trade.py`](feed_cereal_straw_trade.py)

### `feed_land_pdf_sources.py`

Extract reproducible feed tables from locally available IFEEDER and USDA documents.

[Source](feed_land_pdf_sources.py) (128 lines) · [`main`](feed_land_pdf_sources.py#L120) · [`parse_ifeeder_page`](feed_land_pdf_sources.py#L21) · [`check_ifeeder`](feed_land_pdf_sources.py#L42)

- Imports [`dmi_reference.py`](dmi_reference.py), [`feed_land_preparation.py`](feed_land_preparation.py)
- Imported by [`S0_67_extract_feed_forage_pdf_tables.py`](S0_67_extract_feed_forage_pdf_tables.py)
- File names include `Feed_Consumption_Report_2020_Data2019.pdf`, `ifeeder_2020_as_fed_estimates.csv`, `ifeeder_2020_rounding_checks.csv`

### `feed_land_preparation.py`

Build candidate feed accounts and diagnose gaps in the source and land data.

[Source](feed_land_preparation.py) (656 lines) · [`main`](feed_land_preparation.py#L644) · [`read_csv`](feed_land_preparation.py#L27) · [`write_csv`](feed_land_preparation.py#L36)

- Imports [`config_paths.py`](config_paths.py), [`dmi_reference.py`](dmi_reference.py), [`nonresident_livestock.py`](nonresident_livestock.py) and 4 more
- Imported by [`S0_57_prepare_verified_pasture_luc.py`](S0_57_prepare_verified_pasture_luc.py), [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py), [`S0_62_finalize_feed_sources.py`](S0_62_finalize_feed_sources.py) and 6 more
- File names include `feed_category_accounts_2020.csv`, `gleam3_category_crosswalk.csv`, `feed_sources.csv`

### `feed_market_balance.py`

Pass primary crop feed requirements into the commodity balance.

[Source](feed_market_balance.py) (58 lines) · [`primary_market_links`](feed_market_balance.py#L23) · [`validate_market_links`](feed_market_balance.py#L35) · [`market_demand_from_diet`](feed_market_balance.py#L48)

- Imported by [`feed_bundle_release.py`](feed_bundle_release.py), [`physical_recipe_calibration.py`](physical_recipe_calibration.py)

### `feed_material_identity.py`

Match harvested residues to nutrition data for the same material.

[Source](feed_material_identity.py) (270 lines) · [`MaterialTables`](feed_material_identity.py#L46) · [`verified_source`](feed_material_identity.py#L93) · [`read_exact_table`](feed_material_identity.py#L103)

### `feed_material_pools.py`

Split shared downstream pools into distinct capacities supported by observed material flows.

[Source](feed_material_pools.py) (113 lines) · [`rescale_basal_recipe_preserving_supplements`](feed_material_pools.py#L16) · [`rescale_recipe_to_independent_activity`](feed_material_pools.py#L44) · [`split_downstream_resources`](feed_material_pools.py#L67)

### `feed_origin_compatibility.py`

Calibrate replacements between feed origins of equivalent quality.

[Source](feed_origin_compatibility.py) (85 lines) · [`FeedOriginCompatibility`](feed_origin_compatibility.py#L11) · [`load_feed_origin_compatibility`](feed_origin_compatibility.py#L20) · [`apply_feed_origin_compatibility`](feed_origin_compatibility.py#L41)

- Imported by [`S4_0_main.py`](S4_0_main.py)

### `feed_origin_land.py`

Charge territorial land for feed sources that lie outside the market crop nodes.

[Source](feed_origin_land.py) (178 lines) · [`balance_land_reference`](feed_origin_land.py#L16) · [`prepare_origin_accounts`](feed_origin_land.py#L49) · [`validate_origin_accounts`](feed_origin_land.py#L110)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S0_70_calibrate_feed_land_reference.py`](S0_70_calibrate_feed_land_reference.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`feed_bundle_release.py`](feed_bundle_release.py) and 2 more

### `feed_pool_coverage.py`

Check that each physical feed pool is accounted for before calibrating a ration.

[Source](feed_pool_coverage.py) (86 lines) · [`audit_pool_coverage`](feed_pool_coverage.py#L13)

### `feed_product_accounts.py`

Derive product-specific feed intensities and retain the source and unit of each coefficient.

[Source](feed_product_accounts.py) (257 lines) · [`intensity_multiplier`](feed_product_accounts.py#L8) · [`parameter_value`](feed_product_accounts.py#L19) · [`stock_feed_multipliers`](feed_product_accounts.py#L29)

- Imports [`dmi_reference.py`](dmi_reference.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`dmi_reference.py`](dmi_reference.py) and 1 more

### `feed_psd_reference.py`

Align USDA production, supply and distribution feed data with the applicable marketing year.

[Source](feed_psd_reference.py) (134 lines) · [`build_psd_references`](feed_psd_reference.py#L33) · [`add_missing_references`](feed_psd_reference.py#L123)

### `feed_recipe_calibration.py`

Fit estimated rations to finite feed supplies.

[Source](feed_recipe_calibration.py) (159 lines) · [`calibrate_recipe`](feed_recipe_calibration.py#L13)

### `feed_reference_calibration.py`

Calibrate reference feed quantities and constrain changes in source composition.

[Source](feed_reference_calibration.py) (221 lines) · [`allocate_grass_origins`](feed_reference_calibration.py#L16) · [`calibrate_grass_sources`](feed_reference_calibration.py#L41) · [`bounded_proxy_yields`](feed_reference_calibration.py#L79)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S0_70_calibrate_feed_land_reference.py`](S0_70_calibrate_feed_land_reference.py)

### `feed_residue_parameters.py`

Fill residue parameters for crops with observed production.

[Source](feed_residue_parameters.py) (58 lines) · [`complete_residue_parameters`](feed_residue_parameters.py#L27)

- Imported by [`feed_resource_ledger.py`](feed_resource_ledger.py)

### `feed_residue_production_link.py`

Link domestic harvest to residue generation and remove duplicate fixed supply.

[Source](feed_residue_production_link.py) (154 lines) · [`restore_residue_production_links`](feed_residue_production_link.py#L20) · [`restore_aggregate_residue_links`](feed_residue_production_link.py#L91)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `feed_resource_ledger.py`

Track available feed, its origin and the rules used in reference calibration.

[Source](feed_resource_ledger.py) (530 lines) · [`historical_fixed_supply`](feed_resource_ledger.py#L21) · [`sua_balance`](feed_resource_ledger.py#L73) · [`pool_definitions`](feed_resource_ledger.py#L101)

- Imports [`config_paths.py`](config_paths.py), [`dmi_reference.py`](dmi_reference.py), [`feed_residue_parameters.py`](feed_residue_parameters.py) and 2 more
- Imported by [`S0_69_prepare_feed_resource_ledger.py`](S0_69_prepare_feed_resource_ledger.py), [`S0_70_calibrate_feed_land_reference.py`](S0_70_calibrate_feed_land_reference.py)
- File names include `faostat_scl_utilization_2015_2020.csv`, `historical_fixed_supply_2020.csv`, `SUA_leaf_resource_balance_2020.csv`

### `feed_source_resolution.py`

Allocate total feed dry matter to identifiable ingredients while conserving source mass.

[Source](feed_source_resolution.py) (241 lines) · [Script entry](feed_source_resolution.py#L238) · [`material_kind`](feed_source_resolution.py#L19) · [`category_materials`](feed_source_resolution.py#L34) · [`reference_diet`](feed_source_resolution.py#L53)

- File names include `Data.zip`, `intake_accounts_2020.csv`, `feed_category_accounts_2020.csv`

### `forage_origin_accounting.py`

Reconcile cultivated forage origins, fixed trade and land used in production.

[Source](forage_origin_accounting.py) (129 lines) · [`forage_pool_origins`](forage_origin_accounting.py#L28) · [`add_forage_origin_expressions`](forage_origin_accounting.py#L80)

- Imported by [`pasture_feed_contract.py`](pasture_feed_contract.py)

### `future_feed_physical_policy.py`

Check the evidence for future changes in feed quality and intake before loading them.

[Source](future_feed_physical_policy.py) (144 lines) · [`audit_physical_moments`](future_feed_physical_policy.py#L25)

- Imports [`ruminant_joint_energy.py`](ruminant_joint_energy.py)
- Imported by [`future_feed_recipe.py`](future_feed_recipe.py)
- File names include `physical_energy_budgets.csv`, `source_nutrition_requirements.csv`, `physical_policy_sources.json`

### `future_feed_recipe.py`

Validate and load fixed future biological rations from the specified sources.

[Source](future_feed_recipe.py) (285 lines) · [`load_future_recipe`](future_feed_recipe.py#L19)

- Imports [`future_feed_physical_policy.py`](future_feed_physical_policy.py), [`pasture_feed_contract.py`](pasture_feed_contract.py), [`provenance_paths.py`](provenance_paths.py)
- Imported by [`pasture_feed_contract.py`](pasture_feed_contract.py)
- File names include `accounts.csv`, `future_recipe_materials.csv`, `nutrient_coefficients.csv`

### `grazing_reference_sync.py`

Reconcile grazing capacity, effective yield and the area charged to grazing.

[Source](grazing_reference_sync.py) (108 lines) · [`synchronize_grazing_reference`](grazing_reference_sync.py#L19)

- Imports [`feed_origin_land.py`](feed_origin_land.py)

### `historical_supplement_reference.py`

Recover historical additive quantities from the frozen feed accounts.

[Source](historical_supplement_reference.py) (135 lines) · [`restore_historical_supplements`](historical_supplement_reference.py#L28)

### `joint_residue_resources.py`

Distinguish total removable residue from the portion suitable for feed.

[Source](joint_residue_resources.py) (300 lines) · [`ResidueLimit`](joint_residue_resources.py#L14) · [`prepare_joint_residue_limits`](joint_residue_resources.py#L23) · [`add_joint_residue_resources`](joint_residue_resources.py#L46)

- Imports [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`bioenergy_sci_residues.py`](bioenergy_sci_residues.py) and 1 more

### `pasture_feed_contract.py`

Validate the pasture and feed bundle shared by preprocessing and the model.

[Source](pasture_feed_contract.py) (895 lines) · [`validate_external_capacity`](pasture_feed_contract.py#L36) · [`resolve_processing_supply`](pasture_feed_contract.py#L94) · [`load_bundle`](pasture_feed_contract.py#L137)

- Imports [`S3_2_feed_demand.py`](S3_2_feed_demand.py), [`dmi_reference.py`](dmi_reference.py), [`feed_origin_land.py`](feed_origin_land.py) and 6 more
- Imported by [`S0_57_prepare_verified_pasture_luc.py`](S0_57_prepare_verified_pasture_luc.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S3_2_feed_demand.py`](S3_2_feed_demand.py) and 5 more
- File names include `intake.csv`, `feed_sources.csv`, `commodity_feed.csv`

### `physical_recipe_calibration.py`

Solve for intake and composition jointly under independent physiological constraints.

[Source](physical_recipe_calibration.py) (171 lines) · [`calibrate_physical_recipe`](physical_recipe_calibration.py#L14)

- Imports [`feed_market_balance.py`](feed_market_balance.py)

### `prepare_residue_feed_matching.py`

Prepare portable recipe inputs for substitution toward domestic harvest residues.

[Source](prepare_residue_feed_matching.py) (96 lines) · [Script entry](prepare_residue_feed_matching.py#L91) · [`prepare`](prepare_residue_feed_matching.py#L18)

- Imports [`config_paths.py`](config_paths.py)
- File names include `feed_sources.csv`, `intake.csv`, `release_receipt.json`

### `processing_feed_supply.py`

Limit feed from processing to actual by-products and check the nutrients allocated to each use.

[Source](processing_feed_supply.py) (434 lines) · [`static_reference_feed`](processing_feed_supply.py#L25) · [`allocation_recipe_inputs`](processing_feed_supply.py#L63) · [`ProcessingFeedSupply`](processing_feed_supply.py#L114)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)
- File names include `routes.csv`, `pools.csv`, `nutrient_coefficients.csv`

### `residue_feed_matching.py`

Reconcile livestock rations with domestic harvest and available market crops, then request another market pass if needed.

[Source](residue_feed_matching.py) (946 lines) · [`solve_with_feed_matching`](residue_feed_matching.py#L852)

- Imports [`config_paths.py`](config_paths.py), [`market_resource_prices.py`](market_resource_prices.py), [`response_diagnostics.py`](response_diagnostics.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)
- File names include `feed_checks.csv`, `unmatched_straw.csv`, `passes.json`

### `source_feed_quality.py`

Assign ingredient proxies when disaggregating the quality of grouped feed.

[Source](source_feed_quality.py) (57 lines) · [`category_recipe_quality`](source_feed_quality.py#L11) · [`energy_intake_window`](source_feed_quality.py#L46)

### `species_feed_quality.py`

Check feed quality by species group against source-based bounds during calibration.

[Source](species_feed_quality.py) (56 lines) · [`required_quality_nutrients`](species_feed_quality.py#L16) · [`material_is_compatible`](species_feed_quality.py#L22) · [`quality_bounds`](species_feed_quality.py#L29)

- Imported by [`feed_bundle_release.py`](feed_bundle_release.py)

## Land and carbon

Trace each source area through the allocation problem, the land transition schedule and the carbon response of the affected pools.

### `forest_retirement_cost.py`

Allocate resources between mutually exclusive national land uses conditional on forest retirement.

[Source](forest_retirement_cost.py) (309 lines) · [`RetirementOptimum`](forest_retirement_cost.py#L12) · [`minimize_retirement_allocation`](forest_retirement_cost.py#L19) · [`stationary_retirement_bound`](forest_retirement_cost.py#L54)

- Imports [`bio_market_equilibrium.py`](bio_market_equilibrium.py)
- Imported by [`bio_market_equilibrium.py`](bio_market_equilibrium.py), [`resource_land_selection.py`](resource_land_selection.py)

### `forest_target_spatial.py`

Intersect mapped pasture with the savanna and historical eligibility screens for forest targets.

[Source](forest_target_spatial.py) (262 lines) · [`allocate_pasture`](forest_target_spatial.py#L25) · [`screen_maps`](forest_target_spatial.py#L38) · [`apply_reviewed_caps`](forest_target_spatial.py#L179)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S0_66_prepare_forest_target_land.py`](S0_66_prepare_forest_target_land.py)
- File names include `pastures_coi_Geospatial.tif`, `pastures_coi_pvC_stack.tif`, `pasture_candidates_5arcmin.tif`

### `luc_carbon_response.py`

Evaluate annual carbon responses by the conversion year of each land cohort.

[Source](luc_carbon_response.py) (312 lines) · [`ResponseSpec`](luc_carbon_response.py#L88) · [`simulate_cohorts`](luc_carbon_response.py#L246)

- Imported by [`luc_hwp_response.py`](luc_hwp_response.py), [`luc_response_adapter.py`](luc_response_adapter.py), [`luc_response_config.py`](luc_response_config.py)

### `luc_conversion_schedule.py`

Share the conversion timetable between optimization and carbon reporting.

[Source](luc_conversion_schedule.py) (93 lines) · [`normalize_path_mode`](luc_conversion_schedule.py#L24) · [`integer_year`](luc_conversion_schedule.py#L43) · [`shape_power`](luc_conversion_schedule.py#L50)

- Imported by [`S4_0_main.py`](S4_0_main.py), [`energy_plantations.py`](energy_plantations.py), [`luc_cost_coefficients.py`](luc_cost_coefficients.py) and 1 more

### `luc_cost_coefficients.py`

Convert dated gross transitions into endpoint fluxes and annual-equivalent coefficients for costing.

[Source](luc_cost_coefficients.py) (238 lines) · [`annualize_gross`](luc_cost_coefficients.py#L15) · [`run_gross`](luc_cost_coefficients.py#L32) · [`price_knots`](luc_cost_coefficients.py#L49)

- Imports [`luc_conversion_schedule.py`](luc_conversion_schedule.py), [`luc_emission_module.py`](luc_emission_module.py), [`luc_response_adapter.py`](luc_response_adapter.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)
- File names include `luc_carbon_cost_checks.csv`, `land_carbon_price_schedule.csv`

### `luc_country_response.py`

Resolve the carbon response by country, transition and pool using the supplied tables.

[Source](luc_country_response.py) (46 lines) · [`load_country_response_table`](luc_country_response.py#L15) · [`verify_country_response_table`](luc_country_response.py#L39)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py), [`provenance_paths.py`](provenance_paths.py)
- Imported by [`luc_response_config.py`](luc_response_config.py)

### `luc_emission_module.py`

Run the OSCAR-style bookkeeping calculation over land-use changes.

[Source](luc_emission_module.py) (2,418 lines) · [`load_params_from_excel`](luc_emission_module.py#L102) · [`estimate_area_ha`](luc_emission_module.py#L505) · [`discover_transitions`](luc_emission_module.py#L587)

- Imports [`config_paths.py`](config_paths.py), [`luc_conversion_schedule.py`](luc_conversion_schedule.py), [`luc_hwp_response.py`](luc_hwp_response.py) and 2 more
- Imported by [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py) and 1 more
- File names include `model.log`

### `luc_historical_module.py`

Load and process the historical land-use change emissions series.

[Source](luc_historical_module.py) (193 lines) · [`read_luc_historical_emissions`](luc_historical_module.py#L19)

- Imports [`luc_process_labels.py`](luc_process_labels.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `luc_hwp_response.py`

Account for harvested wood product inflows and annual stock change.

[Source](luc_hwp_response.py) (253 lines) · [`simulate_hwp`](luc_hwp_response.py#L87)

- Imports [`luc_carbon_response.py`](luc_carbon_response.py)
- Imported by [`luc_emission_module.py`](luc_emission_module.py)

### `luc_process_labels.py`

Check that each land transition and area label points in the direction required by the dictionary.

[Source](luc_process_labels.py) (74 lines) · [`validate_luc_dictionary`](luc_process_labels.py#L39) · [`normalize_historical_labels`](luc_process_labels.py#L57)

- Imports [`runtime_data_cache.py`](runtime_data_cache.py)
- Imported by [`S0_48_history_emission_summary.py`](S0_48_history_emission_summary.py), [`S0_49_emission_result_summary.py`](S0_49_emission_result_summary.py), [`S4_0_main.py`](S4_0_main.py) and 3 more

### `luc_response_adapter.py`

Translate annual SEEDS land drivers into dated carbon cohorts.

[Source](luc_response_adapter.py) (389 lines) · [`run_transition_response`](luc_response_adapter.py#L345)

- Imports [`luc_carbon_response.py`](luc_carbon_response.py), [`luc_process_labels.py`](luc_process_labels.py), [`luc_response_config.py`](luc_response_config.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`energy_plantations.py`](energy_plantations.py), [`luc_cost_coefficients.py`](luc_cost_coefficients.py) and 1 more

### `luc_response_config.py`

Read the selected version of the land-carbon response assumptions.

[Source](luc_response_config.py) (97 lines) · [`validate_response_config`](luc_response_config.py#L13) · [`load_response_config`](luc_response_config.py#L73)

- Imports [`luc_carbon_response.py`](luc_carbon_response.py), [`luc_country_response.py`](luc_country_response.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`luc_emission_module.py`](luc_emission_module.py), [`luc_response_adapter.py`](luc_response_adapter.py)

### `luc_response_identity.py`

Identify the land-carbon inputs and settings that must match when a previous run is reused.

[Source](luc_response_identity.py) (139 lines) · [`canonical_luc_identity`](luc_response_identity.py#L62) · [`build_luc_response_identity`](luc_response_identity.py#L71) · [`validate_saved_luc_identity`](luc_response_identity.py#L121)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py) and 8 more
- File names include `LUCE_parameter.xlsx`, `dict_v3.xlsx`

### `national_retirement_faces.py`

Compute country operating optima and continuous bounds for forest retirement decisions.

[Source](national_retirement_faces.py) (216 lines) · [`RetirementFaces`](national_retirement_faces.py#L16) · [`country_retirement_faces`](national_retirement_faces.py#L90)

- Imports [`retirement_dual_bounds.py`](retirement_dual_bounds.py)
- Imported by [`resource_land_selection.py`](resource_land_selection.py)

### `organic_soil_reference.py`

Match drained-soil parameters to consistent country and year source records.

[Source](organic_soil_reference.py) (105 lines) · [`source_receipt`](organic_soil_reference.py#L24) · [`reconcile_parameters`](organic_soil_reference.py#L37) · [`reconcile_from_files`](organic_soil_reference.py#L103)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`gsoil_emission_complete.py`](gsoil_emission_complete.py)

### `pasture_luc_accounts.py`

Conserve endpoint land stocks in hectares across pasture and land-use change accounts.

[Source](pasture_luc_accounts.py) (388 lines) · [`gross_flows`](pasture_luc_accounts.py#L43) · [`number`](pasture_luc_accounts.py#L52) · [`tolerance`](pasture_luc_accounts.py#L64)

- Imports [`crop_yield_reference.py`](crop_yield_reference.py), [`dmi_reference.py`](dmi_reference.py)
- Imported by [`S0_57_prepare_verified_pasture_luc.py`](S0_57_prepare_verified_pasture_luc.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S3_6_scenarios.py`](S3_6_scenarios.py) and 33 more
- File names include `intake.csv`, `feed_sources.csv`, `commodity_feed.csv`

### `resource_cost_faces.py`

Check which activities can remain optimal in small fixed-output resource markets.

[Source](resource_cost_faces.py) (164 lines) · [`resource_cost_faces`](resource_cost_faces.py#L79)

- Imported by [`resource_land_selection.py`](resource_land_selection.py)
- File names include `cost_component_proofs.json.gz`

### `resource_land_selection.py`

Select secondary land allocations consistent with the primary resource optimum.

[Source](resource_land_selection.py) (618 lines) · [`select_resource_land`](resource_land_selection.py#L27)

- Imports [`forest_retirement_cost.py`](forest_retirement_cost.py), [`national_retirement_faces.py`](national_retirement_faces.py), [`resource_cost_faces.py`](resource_cost_faces.py) and 2 more
- Imported by [`land_selection_solver.py`](land_selection_solver.py)
- File names include `original_market.zip`, `physical_matrix.npz`, `domain.npz`

### `retirement_dual_bounds.py`

Construct finite-domain bounds for dual solutions in the land retirement calculation.

[Source](retirement_dual_bounds.py) (72 lines) · [`finite_resource_bounds`](retirement_dual_bounds.py#L8) · [`finite_box_dual`](retirement_dual_bounds.py#L47)

- Imported by [`national_retirement_faces.py`](national_retirement_faces.py)

## Emissions and mitigation costs

Check activity units, process coverage and cost assumptions before aggregating country results.

### `gce_emissions_complete.py`

Calculate crop emissions from activity, crop parameters and management inputs.

[Source](gce_emissions_complete.py) (1,357 lines) · [`print`](gce_emissions_complete.py#L49) · [`CropEmissionsCalculator`](gce_emissions_complete.py#L211) · [`run_crop_emissions`](gce_emissions_complete.py#L1313)

- Imports [`config_paths.py`](config_paths.py), [`runtime_data_cache.py`](runtime_data_cache.py)
- Imported by [`S4_0_main.py`](S4_0_main.py)

### `gfire_emission_fixed_module.py`

Check fire source coverage and load the prescribed fire emissions.

[Source](gfire_emission_fixed_module.py) (226 lines) · [`validate_fixed_gfire_coverage`](gfire_emission_fixed_module.py#L93) · [`load_fixed_gfire_emissions`](gfire_emission_fixed_module.py#L116)

- Imported by [`S4_0_main.py`](S4_0_main.py)

### `gfish_emission_module_complete.py`

Calculate methane and nitrous oxide from the aquaculture activity panel.

[Source](gfish_emission_module_complete.py) (584 lines) · [`run_fish_emissions`](gfish_emission_module_complete.py#L342)

- Imported by [`S4_0_main.py`](S4_0_main.py)

### `gle_emissions_complete.py`

Translate livestock production into the activities and factors used for livestock emissions.

[Source](gle_emissions_complete.py) (3,614 lines) · [`LivestockEmissionsCalculator`](gle_emissions_complete.py#L73) · [`calculate_stock_from_optimized_production`](gle_emissions_complete.py#L3346) · [`run_livestock_emissions`](gle_emissions_complete.py#L3545)

- Imports [`config_paths.py`](config_paths.py), [`nonresident_livestock.py`](nonresident_livestock.py), [`resident_parent_activity.py`](resident_parent_activity.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`livestock_reference.py`](livestock_reference.py)

### `gsoil_emission_complete.py`

Calculate soil emissions and check the parameter coverage of the affected areas.

[Source](gsoil_emission_complete.py) (684 lines) · [`normalize_m49`](gsoil_emission_complete.py#L21) · [`DrainedOrganicSoilsEmissions`](gsoil_emission_complete.py#L174) · [`run_drained_organic_soils_emissions`](gsoil_emission_complete.py#L626)

- Imports [`config_paths.py`](config_paths.py), [`organic_soil_reference.py`](organic_soil_reference.py)
- Imported by [`S0_48_history_emission_summary.py`](S0_48_history_emission_summary.py), [`S4_0_main.py`](S4_0_main.py)

### `lme_manure_module_fao.py`

Derive manure management emissions using the wide livestock parameter table.

[Source](lme_manure_module_fao.py) (405 lines) · [`load_parameters_wide`](lme_manure_module_fao.py#L96) · [`get_param`](lme_manure_module_fao.py#L172) · [`get_share`](lme_manure_module_fao.py#L246)

### `cost_database_v2.py`

Read and validate the versioned mitigation-cost database used in simulations.

[Source](cost_database_v2.py) (732 lines) · [`CostDatabaseValidationError`](cost_database_v2.py#L89) · [`MitigationCostDatabase`](cost_database_v2.py#L94) · [`file_sha256`](cost_database_v2.py#L140)

- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py)

## Bioenergy

Follow a pathway from regional energy demand to feedstock supply, coproduct use, land and carbon storage.

### `bio_market_equilibrium.py`

Clear country sales, world trade and resource constraints jointly for the bioenergy market.

[Source](bio_market_equilibrium.py) (537 lines) · [`solve_bio_market`](bio_market_equilibrium.py#L249)

- Imports [`forest_retirement_cost.py`](forest_retirement_cost.py)
- Imported by [`forest_retirement_cost.py`](forest_retirement_cost.py), [`market_initialization.py`](market_initialization.py)

### `bioenergy_activity_supply.py`

Bound non-crop supply using historical energy use and current physical activity.

[Source](bioenergy_activity_supply.py) (207 lines) · [`ActivitySupplyContract`](bioenergy_activity_supply.py#L23) · [`activity_supply_signature`](bioenergy_activity_supply.py#L27) · [`load_activity_supply_contract`](bioenergy_activity_supply.py#L30)

- Imports [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`bioenergy_carbon_accounting.py`](bioenergy_carbon_accounting.py), [`bioenergy_physical_contract.py`](bioenergy_physical_contract.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`model_response.py`](model_response.py)

### `bioenergy_carbon_accounting.py`

Calculate annual carbon capture and storage from the specified BECCS assumptions.

[Source](bioenergy_carbon_accounting.py) (198 lines) · [`load_storage_contract`](bioenergy_carbon_accounting.py#L56) · [`apply_annual_beccs_accounting`](bioenergy_carbon_accounting.py#L100) · [`storage_contract_signature`](bioenergy_carbon_accounting.py#L193)

- Imports [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`S4_0_main.py`](S4_0_main.py), [`bioenergy_activity_supply.py`](bioenergy_activity_supply.py) and 4 more

### `bioenergy_coproduct_accounting.py`

Link coproducts to feasible biomass throughput and credit eligible feed substitution.

[Source](bioenergy_coproduct_accounting.py) (230 lines) · [`load_coproduct_contract`](bioenergy_coproduct_accounting.py#L36) · [`coproduct_contract_signature`](bioenergy_coproduct_accounting.py#L124) · [`scale_legacy_coproducts`](bioenergy_coproduct_accounting.py#L129)

- Imports [`bioenergy_carbon_accounting.py`](bioenergy_carbon_accounting.py)
- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`S4_0_main.py`](S4_0_main.py), [`model_response.py`](model_response.py)

### `bioenergy_historical_reference.py`

Identify historical energy uses of primary crops in the food-balance nonfood account.

[Source](bioenergy_historical_reference.py) (113 lines) · [`load_historical_crop_reference`](bioenergy_historical_reference.py#L12) · [`reconcile_primary_uses`](bioenergy_historical_reference.py#L47)

- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py)

### `bioenergy_land_trade.py`

Charge land for dedicated biomass to the producing country even when the biomass is traded.

[Source](bioenergy_land_trade.py) (316 lines) · [`prepare_land_trade_contract`](bioenergy_land_trade.py#L19) · [`add_land_trade_network`](bioenergy_land_trade.py#L137) · [`extract_land_trade`](bioenergy_land_trade.py#L203)

- Imports [`bioenergy_sci.py`](bioenergy_sci.py), [`energy_plantations.py`](energy_plantations.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)

### `bioenergy_physical_contract.py`

Check the quantity and unit conventions used by energy conversion and its diagnostics.

[Source](bioenergy_physical_contract.py) (97 lines) · [`normalize_energy_basis`](bioenergy_physical_contract.py#L12) · [`energy_basis_series`](bioenergy_physical_contract.py#L22) · [`validate_physical_parameters`](bioenergy_physical_contract.py#L38)

- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`bioenergy_activity_supply.py`](bioenergy_activity_supply.py), [`bioenergy_residue_boundary.py`](bioenergy_residue_boundary.py) and 1 more

### `bioenergy_regional_processing.py`

Allocate national processing activity to traded crops that serve regional energy demand.

[Source](bioenergy_regional_processing.py) (121 lines) · [`ProcessingSite`](bioenergy_regional_processing.py#L10) · [`unit_coproduct_yields`](bioenergy_regional_processing.py#L17) · [`prepare_first_generation`](bioenergy_regional_processing.py#L23)

- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)

### `bioenergy_residue_boundary.py`

Define the residue sources available for bioenergy and maintain a separate legacy control.

[Source](bioenergy_residue_boundary.py) (121 lines) · [`ResidueBoundary`](bioenergy_residue_boundary.py#L15) · [`boundary_signature`](bioenergy_residue_boundary.py#L19) · [`load_residue_boundary`](bioenergy_residue_boundary.py#L22)

- Imports [`bioenergy_physical_contract.py`](bioenergy_physical_contract.py), [`pasture_luc_accounts.py`](pasture_luc_accounts.py)
- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`model_response.py`](model_response.py)

### `bioenergy_resource_contract.py`

Consolidate competing uses of each country, year and fuel into one physical pool.

[Source](bioenergy_resource_contract.py) (222 lines) · [`validate_unique_resource_rows`](bioenergy_resource_contract.py#L49) · [`collapse_resource_pool_rows`](bioenergy_resource_contract.py#L64) · [`allocate_shared_resource_limits`](bioenergy_resource_contract.py#L134)

- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py)

### `bioenergy_sci.py`

Resolve SCI pathways and calibrate crop conversion and country biomass accounts.

[Source](bioenergy_sci.py) (452 lines) · [`active`](bioenergy_sci.py#L27) · [`plantation_identity`](bioenergy_sci.py#L34) · [`physical_settings`](bioenergy_sci.py#L47)

- Imports [`S0_53_prepare_bioenergy_scenarios.py`](S0_53_prepare_bioenergy_scenarios.py), [`config_paths.py`](config_paths.py), [`energy_plantations.py`](energy_plantations.py)
- Imported by [`S4_0_main.py`](S4_0_main.py), [`bioenergy_land_trade.py`](bioenergy_land_trade.py), [`bioenergy_sci_residues.py`](bioenergy_sci_residues.py) and 2 more
- File names include `candidates.csv`, `first_generation.csv`, `dedicated_crops.csv`

### `bioenergy_sci_residues.py`

Split regional residue energy targets by physical origin.

[Source](bioenergy_sci_residues.py) (396 lines) · [`physical_offers`](bioenergy_sci_residues.py#L19) · [`set_tonnes`](bioenergy_sci_residues.py#L37) · [`prepare_dispatch`](bioenergy_sci_residues.py#L44)

- Imports [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`bioenergy_sci.py`](bioenergy_sci.py), [`bioenergy_wood_supply.py`](bioenergy_wood_supply.py) and 1 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py)
- File names include `supplemental_residues.csv.gz`, `bioenergy_sci_first_generation_deliveries.csv`, `bioenergy_sci_residue_deliveries.csv`

### `bioenergy_storage_dynamics.py`

Track annual geological carbon stocks using specified injection and release flows.

[Source](bioenergy_storage_dynamics.py) (252 lines) · [Script entry](bioenergy_storage_dynamics.py#L251) · [`GeologicalStorageAccounts`](bioenergy_storage_dynamics.py#L25) · [`build_geological_storage_accounts`](bioenergy_storage_dynamics.py#L55) · [`reconcile_snapshot_injections`](bioenergy_storage_dynamics.py#L170)

- Imports [`bioenergy_carbon_accounting.py`](bioenergy_carbon_accounting.py)
- Imported by [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`S4_0_main.py`](S4_0_main.py), [`model_response.py`](model_response.py)
- File names include `bioenergy_geological_stock_by_site_year.csv`, `bioenergy_geological_stock_annual_summary.csv`, `bioenergy_geological_snapshot_reconciliation.csv`

### `bioenergy_wood_supply.py`

Reconcile primary wood demand and industrial coproducts with the historical fuelwood share.

[Source](bioenergy_wood_supply.py) (272 lines) · [`WoodSupplyContract`](bioenergy_wood_supply.py#L24) · [`wood_supply_signature`](bioenergy_wood_supply.py#L32) · [`load_wood_supply_contract`](bioenergy_wood_supply.py#L35)

- Imports [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`bioenergy_carbon_accounting.py`](bioenergy_carbon_accounting.py), [`bioenergy_physical_contract.py`](bioenergy_physical_contract.py) and 2 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`S4_0_main.py`](S4_0_main.py) and 2 more
- File names include `wood_physical_iterations.csv`, `wood_physical_last_ledger.csv`

### `energy_plantations.py`

Track short-rotation forest stocks, wood harvests and rotation-average carbon in producer countries.

[Source](energy_plantations.py) (113 lines) · [`plantation_sites`](energy_plantations.py#L24) · [`rotation_adjustments`](energy_plantations.py#L50) · [`rotation_rental`](energy_plantations.py#L98)

- Imports [`config_paths.py`](config_paths.py), [`luc_conversion_schedule.py`](luc_conversion_schedule.py), [`luc_response_adapter.py`](luc_response_adapter.py)
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`bioenergy_land_trade.py`](bioenergy_land_trade.py) and 1 more

## Sensitivity and Monte Carlo

The unnumbered utilities are shared. Keep the runner, batch wrapper and merger from the same experiment together.

### `response_mc.py`

Prepare Monte Carlo settings, a compatible reference and a reusable data cache for fresh case models.

[Source](response_mc.py) (298 lines) · [`mc_reference_settings`](response_mc.py#L61) · [`prepare_mc_runtime`](response_mc.py#L125) · [`run_pipeline_mc`](response_mc.py#L144)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_6_scenarios.py`](S3_6_scenarios.py) and 13 more
- Imported by [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py), [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py) and 2 more
- File names include `mc_response_manifest.json`, `mc_sample_status.csv`, `run_status.json`

### `mc_batch_config.py`

Bind a batch to its experiment settings, assigned samples and table layout for later merging.

[Source](mc_batch_config.py) (61 lines) · [`record_batch`](mc_batch_config.py#L14) · [`check_batches`](mc_batch_config.py#L36)

- Imported by [`S5_4_1_monte_carlo_full_variables.py`](S5_4_1_monte_carlo_full_variables.py), [`S5_4_2_merge_batches.py`](S5_4_2_merge_batches.py)
- File names include `batch_configuration.json`

### `mc_bound_utils.py`

Interpret older Monte Carlo bounds including reference-year multipliers.

[Source](mc_bound_utils.py) (57 lines) · [`draw_mc_multiplier`](mc_bound_utils.py#L35)

- Imported by [`S3_0_ds_emis_mc_full.py`](S3_0_ds_emis_mc_full.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S3_6_scenarios.py`](S3_6_scenarios.py) and 1 more

### `mc_sample_utils.py`

Validate sampled changes before applying linear or logarithmic updates.

[Source](mc_sample_utils.py) (27 lines) · [`validated_multipliers`](mc_sample_utils.py#L8)

- Imported by [`S3_0_ds_emis_mc_full.py`](S3_0_ds_emis_mc_full.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py)

### `S5_cost_summary_outputs.py`

Collect mitigation cost summaries in a common format across S5 experiments.

[Source](S5_cost_summary_outputs.py) (313 lines) · [`write_sensitivity_cost_summaries`](S5_cost_summary_outputs.py#L182)

- Imports [`S4_1_results.py`](S4_1_results.py)
- Imported by [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py), [`S5_1_3_merge_variable_effect_batches.py`](S5_1_3_merge_variable_effect_batches.py) and 10 more
- File names include `sensitivity_cost_summary_by_country_measure.csv`, `sensitivity_cost_summary_by_global_measure.csv`, `sensitivity_cost_summary_audit.csv`

### `S5_csv_buffer.py`

Buffer derived CSV tables for a single worker and flush bounded checkpoints.

[Source](S5_csv_buffer.py) (85 lines) · [`CsvRowBuffer`](S5_csv_buffer.py#L17)

- Imported by [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py)

### `S5_in_memory_summary.py`

Read in-memory S4 summaries once the corresponding run has passed its on-disk checks.

[Source](S5_in_memory_summary.py) (26 lines) · [`validated_summary_frame`](S5_in_memory_summary.py#L6)

- Imported by [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py), [`S5_4_1_monte_carlo_full_variables.py`](S5_4_1_monte_carlo_full_variables.py)

### `S5_0_1_sensitivity_mc_levels.py`

Sample scenario variables and estimate their importance for emission levels. The status reader accepts historical log labels.

[Source](S5_0_1_sensitivity_mc_levels.py) (2,275 lines) · [`main`](S5_0_1_sensitivity_mc_levels.py#L1796) · [`_read_run_solver_status`](S5_0_1_sensitivity_mc_levels.py#L254)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S4_0_main.py`](S4_0_main.py) and 13 more
- Imported by [`S5_0_1_sensitivity_mc_levels_batches.py`](S5_0_1_sensitivity_mc_levels_batches.py), [`S5_0_2_merge_sensitivity_mc_levels_batches.py`](S5_0_2_merge_sensitivity_mc_levels_batches.py)
- File names include `model.log`, `gurobi.log`, `importance_targets.csv`

### `S5_0_1_sensitivity_mc_levels_batches.py`

Assign and run one batch of the emissions-level sensitivity experiment.

[Source](S5_0_1_sensitivity_mc_levels_batches.py) (103 lines) · [`main`](S5_0_1_sensitivity_mc_levels_batches.py#L75)

- Imports [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py)

### `S5_0_2_merge_sensitivity_mc_levels_batches.py`

Merge the emission-level batches and assemble their importance tables.

[Source](S5_0_2_merge_sensitivity_mc_levels_batches.py) (149 lines) · [`main`](S5_0_2_merge_sensitivity_mc_levels_batches.py#L108)

- Imports [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`config_paths.py`](config_paths.py)

### `S5_1_1_sensitivity_mc_variable_effect.py`

Estimate effects of yield and feed intensity changes separately from emission factor changes.

[Source](S5_1_1_sensitivity_mc_variable_effect.py) (3,422 lines) · [`main`](S5_1_1_sensitivity_mc_variable_effect.py#L2997) · [`resolve_mc_effect_sheet`](S5_1_1_sensitivity_mc_variable_effect.py#L82)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_0_ds_linear_regional.py`](S3_0_ds_linear_regional.py), [`S3_6_scenarios.py`](S3_6_scenarios.py) and 12 more
- Imported by [`S5_0_1_sensitivity_mc_levels.py`](S5_0_1_sensitivity_mc_levels.py), [`S5_1_1_sensitivity_mc_variable_effect_batches.py`](S5_1_1_sensitivity_mc_variable_effect_batches.py), [`S5_1_3_merge_variable_effect_batches.py`](S5_1_3_merge_variable_effect_batches.py) and 3 more
- File names include `commodity_balance_by_commodity.csv`, `samples.csv`, `emissions_fast_summary.csv`

### `S5_1_1_sensitivity_mc_variable_effect_batches.py`

Run one partition of the variable-effect experiment.

[Source](S5_1_1_sensitivity_mc_variable_effect_batches.py) (107 lines) · [`main`](S5_1_1_sensitivity_mc_variable_effect_batches.py#L78)

- Imports [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py)

### `S5_1_3_merge_variable_effect_batches.py`

Combine variable-effect results with the corresponding status and run metadata.

[Source](S5_1_3_merge_variable_effect_batches.py) (482 lines) · [`main`](S5_1_3_merge_variable_effect_batches.py#L199)

- Imports [`S5_1_1_sensitivity_mc_variable_effect.py`](S5_1_1_sensitivity_mc_variable_effect.py), [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py), [`config_paths.py`](config_paths.py) and 2 more
- File names include `samples.csv`, `run_status.csv`, `run_meta.csv`

### `S5_3_1_forest_area_fixed_sensitivity.py`

Vary the fixed forest-area target in isolation.

[Source](S5_3_1_forest_area_fixed_sensitivity.py) (105 lines) · [`main`](S5_3_1_forest_area_fixed_sensitivity.py#L77) · [`parse_args`](S5_3_1_forest_area_fixed_sensitivity.py#L34)

- Imports [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py)
- File names include `forest_area_fixed_sensitivity.csv`, `forest_area_fixed_global_emissions_detail.csv`

### `S5_3_1_sensitivity_panel_yield_ef.py`

Evaluate the original yield and emission factor grid across forest and ruminant assumptions.

[Source](S5_3_1_sensitivity_panel_yield_ef.py) (1,989 lines) · [`main`](S5_3_1_sensitivity_panel_yield_ef.py#L1269)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_6_scenarios.py`](S3_6_scenarios.py) and 11 more
- Imported by [`S5_3_1_forest_area_fixed_sensitivity.py`](S5_3_1_forest_area_fixed_sensitivity.py), [`S5_3_1_sensitivity_panel_yield_ef_batches.py`](S5_3_1_sensitivity_panel_yield_ef_batches.py), [`S5_3_1_sensitivity_panel_yield_ef_v2.py`](S5_3_1_sensitivity_panel_yield_ef_v2.py) and 1 more
- File names include `emissions_fast_global_detail.csv`, `forest_global_target_slack.csv`, `crop_pasture_land_balance.csv`

### `S5_3_1_sensitivity_panel_yield_ef_batches.py`

Dispatch a subset of the original panel grid.

[Source](S5_3_1_sensitivity_panel_yield_ef_batches.py) (159 lines) · [`main`](S5_3_1_sensitivity_panel_yield_ef_batches.py#L126)

- Imports [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py)
- Imported by [`S5_3_1_sensitivity_panel_yield_ef_batches_v2.py`](S5_3_1_sensitivity_panel_yield_ef_batches_v2.py)

### `S5_3_1_sensitivity_panel_yield_ef_batches_v2.py`

Dispatch a subset of the second panel design with its coupled parameter changes.

[Source](S5_3_1_sensitivity_panel_yield_ef_batches_v2.py) (44 lines) · [`main`](S5_3_1_sensitivity_panel_yield_ef_batches_v2.py#L9)

- Imports [`S5_3_1_sensitivity_panel_yield_ef_batches.py`](S5_3_1_sensitivity_panel_yield_ef_batches.py), [`S5_3_1_sensitivity_panel_yield_ef_v2.py`](S5_3_1_sensitivity_panel_yield_ef_v2.py)

### `S5_3_1_sensitivity_panel_yield_ef_v2.py`

Generate the second panel, coupling yield to feed intensity and emission factors to fertilizer, crop soil and manure changes.

[Source](S5_3_1_sensitivity_panel_yield_ef_v2.py) (361 lines) · [`main`](S5_3_1_sensitivity_panel_yield_ef_v2.py#L328) · [`apply_v2_axis_aliases`](S5_3_1_sensitivity_panel_yield_ef_v2.py#L217) · [`postprocess_v2_outputs`](S5_3_1_sensitivity_panel_yield_ef_v2.py#L307)

- Imports [`S3_6_scenarios.py`](S3_6_scenarios.py), [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py), [`run_settings.py`](run_settings.py)
- Imported by [`S5_3_1_sensitivity_panel_yield_ef_batches_v2.py`](S5_3_1_sensitivity_panel_yield_ef_batches_v2.py), [`S5_3_2_panel_data_summary_v2.py`](S5_3_2_panel_data_summary_v2.py), [`S5_3_3_merge_panel_yield_ef_batches_v2.py`](S5_3_3_merge_panel_yield_ef_batches_v2.py)
- File names include `run_meta.csv`, `figure_panel_dataset_long.csv`, `figure_panel_global_emissions_detail_long.csv`

### `S5_3_2_panel_data_summary.py`

Turn merged results from the original grid into panel plotting data.

[Source](S5_3_2_panel_data_summary.py) (1,402 lines) · [`main`](S5_3_2_panel_data_summary.py#L1131)

- Imports [`config_paths.py`](config_paths.py), [`run_settings.py`](run_settings.py)
- Imported by [`S5_3_2_panel_data_summary_v2.py`](S5_3_2_panel_data_summary_v2.py)
- File names include `figure_panel_dataset_long.csv`, `figure_panel_global_emissions_detail_long.csv`, `figure_panel_dataset_long_rebuilt.csv`

### `S5_3_2_panel_data_summary_v2.py`

Summarize the second panel design using its revised axes.

[Source](S5_3_2_panel_data_summary_v2.py) (203 lines) · [`main`](S5_3_2_panel_data_summary_v2.py#L169)

- Imports [`S5_3_1_sensitivity_panel_yield_ef_v2.py`](S5_3_1_sensitivity_panel_yield_ef_v2.py), [`S5_3_2_panel_data_summary.py`](S5_3_2_panel_data_summary.py), [`run_settings.py`](run_settings.py)
- File names include `figure_panel_dataset_long.csv`, `figure_panel_global_emissions_detail_long.csv`, `figure_panel_dataset_long_rebuilt.csv`

### `S5_3_3_merge_panel_yield_ef_batches.py`

Combine the original panel CSV partitions.

[Source](S5_3_3_merge_panel_yield_ef_batches.py) (706 lines) · [`main`](S5_3_3_merge_panel_yield_ef_batches.py#L423)

- Imports [`S5_3_1_sensitivity_panel_yield_ef.py`](S5_3_1_sensitivity_panel_yield_ef.py), [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py), [`response_identity.py`](response_identity.py) and 1 more
- Imported by [`S5_3_3_merge_panel_yield_ef_batches_v2.py`](S5_3_3_merge_panel_yield_ef_batches_v2.py)
- File names include `batch_completion_audit.csv`, `run_meta.csv`, `figure_panel_dataset_long.csv`

### `S5_3_3_merge_panel_yield_ef_batches_v2.py`

Merge the second panel design separately to retain its parameter definitions.

[Source](S5_3_3_merge_panel_yield_ef_batches_v2.py) (46 lines) · [`main`](S5_3_3_merge_panel_yield_ef_batches_v2.py#L23)

- Imports [`S5_3_1_sensitivity_panel_yield_ef_v2.py`](S5_3_1_sensitivity_panel_yield_ef_v2.py), [`S5_3_3_merge_panel_yield_ef_batches.py`](S5_3_3_merge_panel_yield_ef_batches.py), [`run_settings.py`](run_settings.py)

### `S5_4_1_monte_carlo_full_variables.py`

Draw the full set of uncertain parameters, run S4 for each assigned sample and record outcomes, emissions and costs.

[Source](S5_4_1_monte_carlo_full_variables.py) (2,519 lines) · [`main`](S5_4_1_monte_carlo_full_variables.py#L1635) · [`_experiment_resume_fingerprint`](S5_4_1_monte_carlo_full_variables.py#L939) · [`_sample_resume_fingerprint`](S5_4_1_monte_carlo_full_variables.py#L921) · [`_append_fast_summary`](S5_4_1_monte_carlo_full_variables.py#L1427)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S4_0_main.py`](S4_0_main.py) and 13 more
- Imported by [`S5_4_1_monte_carlo_full_variables_batches.py`](S5_4_1_monte_carlo_full_variables_batches.py), [`S5_5_1_Region-Item-Process_Importance_Gen.py`](S5_5_1_Region-Item-Process_Importance_Gen.py), [`S5_6_1_max_emission_reduction_potential.py`](S5_6_1_max_emission_reduction_potential.py) and 3 more
- File names include `emissions_summary_By_Country_Process_Item.csv`, `emissions_fast_summary.csv`, `emissions_fast_global_detail.csv`

### `S5_4_1_monte_carlo_full_variables_batches.py`

Load one S5.4 batch, report its Python environment and expose the Python and Excel preflight checks.

[Source](S5_4_1_monte_carlo_full_variables_batches.py) (227 lines) · [`main`](S5_4_1_monte_carlo_full_variables_batches.py#L150) · [`_build_arg_parser`](S5_4_1_monte_carlo_full_variables_batches.py#L42) · [`_apply_overrides`](S5_4_1_monte_carlo_full_variables_batches.py#L68)

- Imports [`S5_4_1_monte_carlo_full_variables.py`](S5_4_1_monte_carlo_full_variables.py), [`config_paths.py`](config_paths.py), [`dmi_reference.py`](dmi_reference.py)

### `S5_4_2_merge_batches.py`

Validate and combine the S5.4 batch tables. Use strict mode when assessing a production experiment.

[Source](S5_4_2_merge_batches.py) (545 lines) · [`main`](S5_4_2_merge_batches.py#L426) · [`_validate_merged_experiment_identity`](S5_4_2_merge_batches.py#L346) · [`_merge_one_csv`](S5_4_2_merge_batches.py#L192)

- Imports [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py), [`config_paths.py`](config_paths.py), [`mc_batch_config.py`](mc_batch_config.py) and 2 more
- Imported by [`S5_5_3_Region-Item-Process_Importance_merge_batches.py`](S5_5_3_Region-Item-Process_Importance_merge_batches.py)
- File names include `mc_sample_status.csv`, `mc_draws_long.csv`, `mc_success_fast_summary.csv`

### `S5_5_1_Region-Item-Process_Importance_Gen.py`

Generate Monte Carlo runs with the disaggregation needed for region, item and process importance.

[Source](S5_5_1_Region-Item-Process_Importance_Gen.py) (1,419 lines) · [`main`](S5_5_1_Region-Item-Process_Importance_Gen.py#L1397)

- Imports [`S5_4_1_monte_carlo_full_variables.py`](S5_4_1_monte_carlo_full_variables.py), [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py), [`SP_M1a_Figure_pie_structure_pre.py`](SP_M1a_Figure_pie_structure_pre.py) and 3 more
- File names include `emissions_summary_By_Country_Process_Item.csv`, `emissions_summary_By_Country_Process_Item.xlsx`, `mc_sample_status.csv`

### `S5_5_2_Region-Item-Process_Importance_Gen_batches.py`

Execute one detailed structure-importance batch.

[Source](S5_5_2_Region-Item-Process_Importance_Gen_batches.py) (157 lines) · [`main`](S5_5_2_Region-Item-Process_Importance_Gen_batches.py#L133)

### `S5_5_3_Region-Item-Process_Importance_merge_batches.py`

Aggregate the detailed Monte Carlo outputs along the three reporting dimensions.

[Source](S5_5_3_Region-Item-Process_Importance_merge_batches.py) (137 lines) · [`main`](S5_5_3_Region-Item-Process_Importance_merge_batches.py#L96)

- Imports [`S5_4_2_merge_batches.py`](S5_4_2_merge_batches.py)
- File names include `mc_sample_status.csv`

## Strategies and figures

Trace each endpoint experiment to its merge step. The SP scripts consume selected tables and can require additional plotting inputs.

### `S5_6_1_max_emission_reduction_potential.py`

Build deterministic endpoints from uncertainty bounds and test their reduction potential through S4.

[Source](S5_6_1_max_emission_reduction_potential.py) (1,100 lines) · [`main`](S5_6_1_max_emission_reduction_potential.py#L1028) · [`ScenarioPlan`](S5_6_1_max_emission_reduction_potential.py#L113) · [`parse_args`](S5_6_1_max_emission_reduction_potential.py#L961)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S4_0_main.py`](S4_0_main.py) and 9 more
- Imported by [`S5_6_1_max_emission_reduction_potential_batches.py`](S5_6_1_max_emission_reduction_potential_batches.py), [`S5_6_2_merge_batches.py`](S5_6_2_merge_batches.py), [`S5_6_4_max_reduction_impend.py`](S5_6_4_max_reduction_impend.py) and 2 more
- File names include `emissions_summary_By_Country.csv`, `emissions_fast_summary.csv`, `global_max_strategy_long.csv`

### `S5_6_1_max_emission_reduction_potential_batches.py`

Run one partition of the maximum-reduction endpoint tests.

[Source](S5_6_1_max_emission_reduction_potential_batches.py) (264 lines) · [`main`](S5_6_1_max_emission_reduction_potential_batches.py#L235)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S5_6_1_max_emission_reduction_potential.py`](S5_6_1_max_emission_reduction_potential.py) and 1 more

### `S5_6_2_merge_batches.py`

Combine batch results for the endpoint experiment.

[Source](S5_6_2_merge_batches.py) (335 lines) · [`main`](S5_6_2_merge_batches.py#L225)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S5_6_1_max_emission_reduction_potential.py`](S5_6_1_max_emission_reduction_potential.py) and 3 more
- File names include `scenario_status.csv`, `strategy_design_long.csv`, `batch_merge_manifest.csv`

### `S5_6_4_max_reduction_impend.py`

Search greedily for a feasible combination of changes near the maximum-reduction endpoint.

[Source](S5_6_4_max_reduction_impend.py) (883 lines) · [`main`](S5_6_4_max_reduction_impend.py#L740) · [`parse_args`](S5_6_4_max_reduction_impend.py#L699)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S4_0_main.py`](S4_0_main.py) and 6 more
- File names include `emissions_fast_global_detail.csv`, `cost_summary.csv`, `first_feasible_emissions_top50.csv`

### `S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`

Rerun strategy endpoints with the full model to estimate the impact of each strategy.

[Source](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py) (2,413 lines) · [`main`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py#L2295) · [`parse_args`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py#L1188)

- Imports [`S5_4_1_monte_carlo_full_variables.py`](S5_4_1_monte_carlo_full_variables.py), [`S5_6_1_max_emission_reduction_potential.py`](S5_6_1_max_emission_reduction_potential.py), [`config_paths.py`](config_paths.py) and 4 more
- Imported by [`S4_0_main.py`](S4_0_main.py), [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential_batches.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential_batches.py), [`S5_7_2_strategy_endpoint_rerun_merge_batches.py`](S5_7_2_strategy_endpoint_rerun_merge_batches.py) and 5 more
- File names include `food_mitigation_cost_database_v2.0.json`, `cost_summary.csv`, `macc_singleton_cost_detail.csv`

### `S5_7_1_strategy_endpoint_rerun_max_reduction_potential_batches.py`

Execute the assigned strategy endpoint cases.

[Source](S5_7_1_strategy_endpoint_rerun_max_reduction_potential_batches.py) (261 lines) · [`main`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential_batches.py#L230)

- Imports [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py), [`run_settings.py`](run_settings.py)

### `S5_7_2_strategy_endpoint_rerun_merge_batches.py`

Merge the full strategy reruns for comparison with the common counterfactual.

[Source](S5_7_2_strategy_endpoint_rerun_merge_batches.py) (513 lines) · [`main`](S5_7_2_strategy_endpoint_rerun_merge_batches.py#L507) · [`run_merge`](S5_7_2_strategy_endpoint_rerun_merge_batches.py#L361)

- Imports [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py), [`response_identity.py`](response_identity.py), [`run_settings.py`](run_settings.py)
- Imported by [`S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py`](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py)
- File names include `cost_summary.csv`, `scenario_status.csv`, `strategy_design_long.csv`

### `S5_7_3_strategy_macc_cdr_price.py`

Estimate the land carbon prices required along the strategy marginal abatement cost curve.

[Source](S5_7_3_strategy_macc_cdr_price.py) (589 lines) · [`main`](S5_7_3_strategy_macc_cdr_price.py#L487) · [`parse_args`](S5_7_3_strategy_macc_cdr_price.py#L446)

- Imports [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py), [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py), [`run_settings.py`](run_settings.py)
- Imported by [`S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py)
- File names include `macc_strategy_cost_profiles.csv`, `macc_strategy_curve_totals.csv`, `cdr_land_price_response.csv`

### `S5_8_1_country_strategy_map_sensitivity.py`

Apply a strategy in a selected country to estimate its effect for mapping.

[Source](S5_8_1_country_strategy_map_sensitivity.py) (1,077 lines) · [`main`](S5_8_1_country_strategy_map_sensitivity.py#L930) · [`ensure_output_child`](S5_8_1_country_strategy_map_sensitivity.py#L54)

- Imports [`S5_6_1_max_emission_reduction_potential.py`](S5_6_1_max_emission_reduction_potential.py), [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py), [`S5_8_3_prepare_country_dominant_mitigation_intervention.py`](S5_8_3_prepare_country_dominant_mitigation_intervention.py) and 3 more
- Imported by [`S5_8_1_country_strategy_map_sensitivity_batches.py`](S5_8_1_country_strategy_map_sensitivity_batches.py), [`S5_8_2_country_strategy_map_merge_batches.py`](S5_8_2_country_strategy_map_merge_batches.py)
- File names include `cost_summary.csv`, `emissions_summary_By_Country.csv`, `emissions_summary_By_Country_Process_Item.csv`

### `S5_8_1_country_strategy_map_sensitivity_batches.py`

Run one partition of the country and strategy combinations.

[Source](S5_8_1_country_strategy_map_sensitivity_batches.py) (241 lines) · [`main`](S5_8_1_country_strategy_map_sensitivity_batches.py#L215)

- Imports [`S5_8_1_country_strategy_map_sensitivity.py`](S5_8_1_country_strategy_map_sensitivity.py), [`run_settings.py`](run_settings.py)

### `S5_8_2_country_strategy_map_merge_batches.py`

Combine the country-level strategy sensitivity batches.

[Source](S5_8_2_country_strategy_map_merge_batches.py) (691 lines) · [`main`](S5_8_2_country_strategy_map_merge_batches.py#L363)

- Imports [`S5_8_1_country_strategy_map_sensitivity.py`](S5_8_1_country_strategy_map_sensitivity.py), [`S5_8_3_prepare_country_dominant_mitigation_intervention.py`](S5_8_3_prepare_country_dominant_mitigation_intervention.py), [`S5_cost_summary_outputs.py`](S5_cost_summary_outputs.py) and 2 more
- File names include `batch_merge_manifest.csv`, `scenario_status.csv`, `strategy_design_long.csv`

### `S5_8_3_prepare_country_dominant_mitigation_intervention.py`

Trace the dominant mitigation intervention selected for each country back to its source results.

[Source](S5_8_3_prepare_country_dominant_mitigation_intervention.py) (962 lines) · [`main`](S5_8_3_prepare_country_dominant_mitigation_intervention.py#L911) · [`Figure3dSettings`](S5_8_3_prepare_country_dominant_mitigation_intervention.py#L105) · [`ensure_output_child`](S5_8_3_prepare_country_dominant_mitigation_intervention.py#L143)

- Imports [`SP_M3d_Figure_country_dominant_mitigation_intervention.py`](SP_M3d_Figure_country_dominant_mitigation_intervention.py), [`config_paths.py`](config_paths.py)
- Imported by [`S5_8_1_country_strategy_map_sensitivity.py`](S5_8_1_country_strategy_map_sensitivity.py), [`S5_8_2_country_strategy_map_merge_batches.py`](S5_8_2_country_strategy_map_merge_batches.py), [`SP_M3d_Figure_country_dominant_mitigation_intervention.py`](SP_M3d_Figure_country_dominant_mitigation_intervention.py)
- File names include `figure3d_country_strategy_ranked.csv`, `figure3d_country_dominant_intervention.csv`, `figure3d_category_summary.csv`

### `S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py`

Evaluate marginal abatement cost curves under alternative bioenergy scenarios.

[Source](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py) (984 lines) · [`main`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py#L978) · [`PanelCase`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py#L82) · [`resolve_output_root`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py#L122)

- Imports [`S0_53_prepare_bioenergy_scenarios.py`](S0_53_prepare_bioenergy_scenarios.py), [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py), [`S5_7_3_strategy_macc_cdr_price.py`](S5_7_3_strategy_macc_cdr_price.py) and 2 more
- Imported by [`S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py), [`S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py`](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py)
- File names include `bioenergy_scenario_allocation_audit.csv`, `bioenergy_scenario_global_targets.csv`, `scenario_status.csv`

### `S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py`

Execute the assigned bioenergy and abatement-cost cases.

[Source](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py) (303 lines) · [`main`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py#L285) · [`BatchSettings`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py#L40) · [`build_arg_parser`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py#L94)

- Imports [`S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py`](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py), [`S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py), [`run_settings.py`](run_settings.py)
- Imported by [`S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py`](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py)
- File names include `batch_plan_manifest.csv`, `scenario_status.csv`

### `S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py`

Combine the bioenergy cost-curve partitions for downstream analysis.

[Source](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py) (346 lines) · [`main`](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py#L340) · [`build_arg_parser`](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py#L49) · [`run_merge`](S5_9_2_bioenergy_scenario_marginal_abatement_cost_curves_merge_batches.py#L208)

- Imports [`S5_7_2_strategy_endpoint_rerun_merge_batches.py`](S5_7_2_strategy_endpoint_rerun_merge_batches.py), [`S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py), [`S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves_batches.py) and 1 more
- File names include `batch_merge_manifest.json`

### `SP_M1a_Figure_pie_structure_pre.py`

Prepare the 2020 emissions composition table for the structure figure.

[Source](SP_M1a_Figure_pie_structure_pre.py) (472 lines) · [`main`](SP_M1a_Figure_pie_structure_pre.py#L466) · [`build_y2020_emis_structure_summary`](SP_M1a_Figure_pie_structure_pre.py#L444)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S0_49_emission_result_summary.py`](S0_49_emission_result_summary.py), [`S5_5_1_Region-Item-Process_Importance_Gen.py`](S5_5_1_Region-Item-Process_Importance_Gen.py)
- File names include `Y2020_Emis_structure_summary.xlsx`, `Emission_history_1961-2020_summary.xlsx`, `emissions_summary_By_Country_Process_Item.csv`

### `SP_M3a_Figure_macc_stock_v3.1.py`

Plot remaining emissions along the global cost curve for three bioenergy cases.

[Source](SP_M3a_Figure_macc_stock_v3.1.py) (325 lines) · [`main`](SP_M3a_Figure_macc_stock_v3.1.py#L264)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Figure4_v2.xlsx`

### `SP_M3d_Figure_country_dominant_mitigation_intervention.py`

Draw the country map of dominant mitigation interventions.

[Source](SP_M3d_Figure_country_dominant_mitigation_intervention.py) (482 lines) · [`main`](SP_M3d_Figure_country_dominant_mitigation_intervention.py#L421) · [`prepare_geometry_join`](SP_M3d_Figure_country_dominant_mitigation_intervention.py#L155) · [`plot_figure3d`](SP_M3d_Figure_country_dominant_mitigation_intervention.py#L308)

- Imports [`S5_8_3_prepare_country_dominant_mitigation_intervention.py`](S5_8_3_prepare_country_dominant_mitigation_intervention.py), [`config_paths.py`](config_paths.py)
- Imported by [`S5_8_3_prepare_country_dominant_mitigation_intervention.py`](S5_8_3_prepare_country_dominant_mitigation_intervention.py)
- File names include `figure3d_country_dominant_intervention.csv`, `figure3d_geometry_join_audit.csv`, `figure3d_plot_manifest.json`

## Workflow planner

The Python planner supports site-specific Slurm deployments. Its S5.4 dispatch requires an external submission wrapper. For the standalone release, follow [Running independent batches](MODEL_GUIDE_en.md#running-independent-batches) to invoke the Python worker and merger directly.

### `submit_slurm_workflow.py`

Plan Slurm workflows, write worker commands and check the result of a BASE solve.

[Source](submit_slurm_workflow.py) (395 lines) · [`main`](submit_slurm_workflow.py#L139) · [`Workflow`](submit_slurm_workflow.py#L20) · [`run_base`](submit_slurm_workflow.py#L61)

- Imports [`S4_0_main.py`](S4_0_main.py), [`config_paths.py`](config_paths.py), [`model_run_status.py`](model_run_status.py) and 1 more
- File names include `submission_plan.json`, `submitted_jobs.tsv`

## Preparing prices and production

These S0 transformations have individual source requirements. Review file paths and column names before executing a preparation script.

### `S0_01_elasticity_processor.py`

Map source elasticities to model products, retaining many-to-many links in wide tables.

[Source](S0_01_elasticity_processor.py) (677 lines) · [`main`](S0_01_elasticity_processor.py#L370) · [`norm`](S0_01_elasticity_processor.py#L59) · [`canon`](S0_01_elasticity_processor.py#L67)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S0_02_elasticity_region_fill.py`](S0_02_elasticity_region_fill.py)
- File names include `Elasticity_v3_20261017.xlsx`, `Elasticity_v3_processed_out3.1_20261017.xlsx`

### `S0_02_elasticity_region_fill.py`

Fill gaps in country and product elasticities with regional and commodity-group means.

[Source](S0_02_elasticity_region_fill.py) (692 lines) · [`main`](S0_02_elasticity_region_fill.py#L676) · [`norm`](S0_02_elasticity_region_fill.py#L75) · [`canon`](S0_02_elasticity_region_fill.py#L83)

- Imports [`S0_01_elasticity_processor.py`](S0_01_elasticity_processor.py), [`config_paths.py`](config_paths.py)
- File names include `Elasticity_v3_processed_out3.1_20261017.xlsx`, `Elasticity_v3_processed_filled_by_region_20261017.xlsx`, `Elasticity_v3_processed_filled_by_region.xlsx`

### `S0_03_feed_system_cal.py`

Convert livestock counts and system shares into regional feed rations and aggregate them by animal group.

[Source](S0_03_feed_system_cal.py) (707 lines) · [`main`](S0_03_feed_system_cal.py#L476) · [`to_head_df`](S0_03_feed_system_cal.py#L73) · [`auto_region`](S0_03_feed_system_cal.py#L82)

- Imports [`config_paths.py`](config_paths.py)
- File names include `FoodBalanceSheets_E_All_Data_NOFLAG.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv`, `GLEAM_3.0_Supplement_S1.xlsx`

### `S0_04_world_price_perUnit_cal.py`

Divide FAOSTAT world production value by physical output, keeping mass and volume prices distinct.

[Source](S0_04_world_price_perUnit_cal.py) (139 lines) · [`keep_and_numeric`](S0_04_world_price_perUnit_cal.py#L45) · [`parse_value_unit`](S0_04_world_price_perUnit_cal.py#L72) · [`build_output_unit`](S0_04_world_price_perUnit_cal.py#L100) · Top-level script

- File names include `Value_of_Production_E_All_Data_NOFLAG_test.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv`, `World_Production_Value_per_Unit2.csv`

### `S0_05_convert_price_to_usd.py`

Build country producer prices from observed and converted prices. For missing targets, match world Int$ per tonne and the literal producer price index. This script uses staged files under `/mnt/data`.

[Source](S0_05_convert_price_to_usd.py) (243 lines) · [`norm`](S0_05_convert_price_to_usd.py#L12) · [`m49_key`](S0_05_convert_price_to_usd.py#L17) · [`to_usd`](S0_05_convert_price_to_usd.py#L28) · Top-level script

- File names include `Prices_E_All_Data_NOFLAG.csv`, `Exchange_rate_E_All_Data_NOFLAG.csv`, `dict_v3.xlsx`

### `S0_06_build_world_price_for_forestry.py`

Derive USD per cubic metre for industrial roundwood and wood fuel.

[Source](S0_06_build_world_price_for_forestry.py) (108 lines) · [`main`](S0_06_build_world_price_for_forestry.py#L89) · [`load_wide_and_melt`](S0_06_build_world_price_for_forestry.py#L38) · [`build_world_uv`](S0_06_build_world_price_for_forestry.py#L63)

### `S0_07_fill_fish_prices_with_regionAvg.py`

Fill aquaculture price gaps using successively broader regional pools and world values.

[Source](S0_07_fill_fish_prices_with_regionAvg.py) (157 lines) · [`main`](S0_07_fill_fish_prices_with_regionAvg.py#L83) · [`ensure_year_cols`](S0_07_fill_fish_prices_with_regionAvg.py#L28) · [`region_mean_fill`](S0_07_fill_fish_prices_with_regionAvg.py#L36)

### `S0_08_make_LUC_mask_WGS.py`

Rasterize country IDs on the LUH2 grid so land cells can be aggregated by country.

[Source](S0_08_make_LUC_mask_WGS.py) (221 lines) · [`main`](S0_08_make_LUC_mask_WGS.py#L92) · [`get_lat_lon`](S0_08_make_LUC_mask_WGS.py#L61) · [`geotransform_from_centers`](S0_08_make_LUC_mask_WGS.py#L72)

- Imports [`config_paths.py`](config_paths.py)
- File names include `src4326.gpkg`

### `S0_09_make_pasture_yield_mask_WGS.py`

Build the spatial mask used to aggregate pasture yields, aligned with the reference raster.

[Source](S0_09_make_pasture_yield_mask_WGS.py) (216 lines) · [`main`](S0_09_make_pasture_yield_mask_WGS.py#L127)

- Imports [`config_paths.py`](config_paths.py)
- File names include `pastures_coi_Area_ha.tif`, `vec.gpkg`

### `S0_10_recal_ef_livestock_country_item.py`

Infer livestock emission factors by country and animal item and apply the documented gap-filling order.

[Source](S0_10_recal_ef_livestock_country_item.py) (319 lines) · [`main`](S0_10_recal_ef_livestock_country_item.py#L214) · [`pick_cols`](S0_10_recal_ef_livestock_country_item.py#L42) · [`detect_year_cols`](S0_10_recal_ef_livestock_country_item.py#L46)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Emissions_livestock_E_All_Data_NOFLAG.csv`, `Environment_LivestockManure_E_All_Data_NOFLAG.csv`

### `S0_11_FAO_production_livestock_dairy_producingHeadRatio_prepare.py`

Prepare dairy and other livestock series, including the fraction of heads producing milk.

[Source](S0_11_FAO_production_livestock_dairy_producingHeadRatio_prepare.py) (457 lines) · [`main`](S0_11_FAO_production_livestock_dairy_producingHeadRatio_prepare.py#L133) · [`detect_year_cols`](S0_11_FAO_production_livestock_dairy_producingHeadRatio_prepare.py#L47) · [`normalize_m49`](S0_11_FAO_production_livestock_dairy_producingHeadRatio_prepare.py#L53)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Production_Crops_Livestock_E_All_Data_NOFLAG_2.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG.csv`

### `S0_12_compute_pasture_DMyield_by_country.py`

Aggregate above-ground biomass by mask code and export pasture dry matter yields in kg per hectare.

[Source](S0_12_compute_pasture_DMyield_by_country.py) (153 lines) · [`main`](S0_12_compute_pasture_DMyield_by_country.py#L142)

- Imports [`config_paths.py`](config_paths.py)

### `S0_13_extract_crop_grass_feed_ratio.py`

Extract feed composition from the source PDF and map crop and grass shares from regions to countries.

[Source](S0_13_extract_crop_grass_feed_ratio.py) (423 lines) · [`extract_text_range`](S0_13_extract_crop_grass_feed_ratio.py#L47) · [`parse_table_s10`](S0_13_extract_crop_grass_feed_ratio.py#L56) · [`fill_regions_with_wrd`](S0_13_extract_crop_grass_feed_ratio.py#L124) · Top-level script

- File names include `sapp.pdf`, `TableS10_p60_70_combined_with_country_weighted.xlsx`

### `S0_14_SSPDB_GDP_change_refill.py`

Reconstruct missing early GDP changes in the SSP driver series.

[Source](S0_14_SSPDB_GDP_change_refill.py) (277 lines) · [`is_year_col`](S0_14_SSPDB_GDP_change_refill.py#L34) · [`year_to_int`](S0_14_SSPDB_GDP_change_refill.py#L48) · Top-level script

- Imports [`config_paths.py`](config_paths.py)
- File names include `SSPDB_future_GDP.xlsx`, `SSPDB_future_GDP_with_change_ratio.xlsx`

### `S0_15_manure_treatment_ratio_refill.py`

Calculate manure management, application and pasture shares from reported livestock manure quantities.

[Source](S0_15_manure_treatment_ratio_refill.py) (172 lines) · [`sel`](S0_15_manure_treatment_ratio_refill.py#L35) · [`safe_div`](S0_15_manure_treatment_ratio_refill.py#L49) · [`fill_all_nan_rows`](S0_15_manure_treatment_ratio_refill.py#L70) · Top-level script

- Imports [`config_paths.py`](config_paths.py)
- File names include `Environment_LivestockManure_E_All_Data_NOFLAG.csv`, `Environment_LivestockManure_with_ratios_v2.csv`, `Environment_LivestockManure_ratios_logs.xlsx`

### `S0_15_manure_treatment_ratio_refill_2.py`

Complete missing manure allocation shares in the second pass over country and animal records.

[Source](S0_15_manure_treatment_ratio_refill_2.py) (261 lines) · [`main`](S0_15_manure_treatment_ratio_refill_2.py#L115)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Environment_LivestockManure_with_ratio.csv`

### `S0_16_gce_crop_parameters.py`

Infer country and crop parameters for the FAO crop emission processes.

[Source](S0_16_gce_crop_parameters.py) (573 lines) · [`main`](S0_16_gce_crop_parameters.py#L402) · [`ensure_exists`](S0_16_gce_crop_parameters.py#L55)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Emissions_crops_E_All_Data_NOFLAG.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv`, `dict_v3.xlsx`

### `S0_17_LUH2_data_analysis.py`

Aggregate LUH2 land stocks and gross transitions into country time series.

[Source](S0_17_LUH2_data_analysis.py) (301 lines) · [`main`](S0_17_LUH2_data_analysis.py#L277) · [`estimate_area_ha`](S0_17_LUH2_data_analysis.py#L72) · [`ensure_year_dim`](S0_17_LUH2_data_analysis.py#L90)

- Imports [`config_paths.py`](config_paths.py)
- File names include `mask_LUH2_025d.nc`, `dict_v3.xlsx`, `LUH2_data_summary.xlsx`

### `S0_18_soil_drained_EF_refill.py`

Back-calculate parameters for emissions from drained organic soils.

[Source](S0_18_soil_drained_EF_refill.py) (214 lines) · [`main`](S0_18_soil_drained_EF_refill.py#L184) · [`parse_args`](S0_18_soil_drained_EF_refill.py#L38) · [`melt_years`](S0_18_soil_drained_EF_refill.py#L54)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Emissions_Drained_Organic_Soils_E_All_Data_NOFLAG.csv`, `Inputs_LandUse_E_All_Data_NOFLAG_with_Pasture.csv`, `dict_v3.xlsx`

### `S0_19_historical_max_production.py`

Extract historical production maxima by region and commodity for production bounds.

[Source](S0_19_historical_max_production.py) (244 lines) · [`main`](S0_19_historical_max_production.py#L141)

- Imports [`config_paths.py`](config_paths.py)

### `S0_20_analysis_maskID_missing_country.py`

Locate unmapped LUH2 mask IDs by their centroids and query an online geocoder for country names.

[Source](S0_20_analysis_maskID_missing_country.py) (102 lines) · [`main`](S0_20_analysis_maskID_missing_country.py#L47) · [`get_location_name`](S0_20_analysis_maskID_missing_country.py#L32)

- Imports [`config_paths.py`](config_paths.py)

### `S0_21_Landuse_historical_refill.py`

Reconcile FAOSTAT land-use histories with the land-cover and pasture series.

[Source](S0_21_Landuse_historical_refill.py) (126 lines) · Top-level script

- Imports [`config_paths.py`](config_paths.py)
- File names include `LUH2_data_summary.xlsx`, `Inputs_LandUse_E_All_Data_NOFLAG_with_Pasture.csv`, `Land_cover_base_refill.xlsx`

### `S0_22_Forest_EF_recal.py`

Recalculate the forest carbon uptake factor from reported fluxes and forest area.

[Source](S0_22_Forest_EF_recal.py) (145 lines) · [Script entry](S0_22_Forest_EF_recal.py#L144) · [`recal_forest_ef`](S0_22_Forest_EF_recal.py#L13)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Emission_LULUCF_Historical_updated.xlsx`, `Land_cover_base_refill.xlsx`

### `S0_23_MACC_build.py`

Match agricultural mitigation technologies to processes and assemble the marginal abatement cost table.

[Source](S0_23_MACC_build.py) (230 lines) · [Script entry](S0_23_MACC_build.py#L97) · [`match_ag_tech`](S0_23_MACC_build.py#L83)

- File names include `macc_results_raw_AGRICULTURE.csv`, `MACC_Final_Data.csv`

### `S0_24_Reduction_cost_2080.py`

Evaluate 2080 abatement costs with explicit technology and species matching and fallback priorities.

[Source](S0_24_Reduction_cost_2080.py) (188 lines) · [Script entry](S0_24_Reduction_cost_2080.py#L122) · [`match_ag_tech`](S0_24_Reduction_cost_2080.py#L47) · [`get_species`](S0_24_Reduction_cost_2080.py#L55) · [`fill_data_with_priority`](S0_24_Reduction_cost_2080.py#L74)

- File names include `macc_results_raw_AGRICULTURE.csv`, `MACC_2080_Optimized_Analysis.xlsx`

### `S0_24_Reduction_cost_allYear.py`

Apply the reduction-cost calculation across the available years.

[Source](S0_24_Reduction_cost_allYear.py) (159 lines) · [Script entry](S0_24_Reduction_cost_allYear.py#L64) · [`match_ag_tech`](S0_24_Reduction_cost_allYear.py#L37) · [`get_species`](S0_24_Reduction_cost_allYear.py#L45)

- File names include `macc_results_raw_AGRICULTURE.csv`, `MACC_Weighted_Cost_by_Species_AllYears.xlsx`

### `S0_24_Reduction_cost_country_process_2080.py`

Break down 2080 reduction costs by country and process.

[Source](S0_24_Reduction_cost_country_process_2080.py) (314 lines) · [Script entry](S0_24_Reduction_cost_country_process_2080.py#L310) · [`read_csv_robust`](S0_24_Reduction_cost_country_process_2080.py#L52) · [`match_ag_tech`](S0_24_Reduction_cost_country_process_2080.py#L87) · [`process_data`](S0_24_Reduction_cost_country_process_2080.py#L98)

- Imports [`config_paths.py`](config_paths.py)
- File names include `macc_results_raw_AGRICULTURE.csv`, `MACC_2080_GapFilled_Final_overZero.xlsx`

### `S0_25_Dairy_NonDairy_emis_split.py`

Separate dairy and non-dairy livestock emissions before fitting production-specific factors.

[Source](S0_25_Dairy_NonDairy_emis_split.py) (195 lines) · [Script entry](S0_25_Dairy_NonDairy_emis_split.py#L194) · [`split_emissions`](S0_25_Dairy_NonDairy_emis_split.py#L111)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Environment_LivestockManure_with_ratio.csv`, `Emissions_livestock_E_All_Data_NOFLAG.csv`, `Emissions_livestock_dairy_split.csv`

### `S0_26_feed_info_refill.py`

Complete missing feed descriptors using geographic hierarchies and specified proxies.

[Source](S0_26_feed_info_refill.py) (219 lines) · [`clean_m49_code`](S0_26_feed_info_refill.py#L16) · [`fill_hierarchy`](S0_26_feed_info_refill.py#L22) · [`apply_proxies`](S0_26_feed_info_refill.py#L51) · Top-level script

- Imports [`config_paths.py`](config_paths.py)
- File names include `Feed_need_per_head_by_country_livestcok.xlsx`, `Feed_need_per_head_by_country_livestcok_refilled.xlsx`

### `S0_27_grassfeed_ratio_refill.py`

Complete grass and crop feed shares from the available peer averages.

[Source](S0_27_grassfeed_ratio_refill.py) (157 lines) · [`main`](S0_27_grassfeed_ratio_refill.py#L60) · [`clean_m49_code`](S0_27_grassfeed_ratio_refill.py#L15) · [`fill_crop_with_means`](S0_27_grassfeed_ratio_refill.py#L22)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Grass_feed_ratio_by_country_livestock.xlsx`, `Grass_feed_ratio_by_country_livestock_refilled.xlsx`

### `S0_28_dairy_yield_refill.py`

Refill missing dairy yields by country using peer means.

[Source](S0_28_dairy_yield_refill.py) (231 lines) · [`main`](S0_28_dairy_yield_refill.py#L70) · [`clean_m49_to_string`](S0_28_dairy_yield_refill.py#L30) · [`fill_with_means`](S0_28_dairy_yield_refill.py#L38)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Production_Crops_Livestock_E_All_Data_NOFLAG.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv`

### `S0_29_production_baseYear_fill_placeholder.py`

Create missing base-year country and product combinations. Keep placeholder rows distinguishable from observations.

[Source](S0_29_production_baseYear_fill_placeholder.py) (185 lines) · [`main`](S0_29_production_baseYear_fill_placeholder.py#L165) · [`format_m49`](S0_29_production_baseYear_fill_placeholder.py#L14) · [`load_dict`](S0_29_production_baseYear_fill_placeholder.py#L28)

- File names include `Production_Crops_Livestock_E_All_Data_NOFLAG.csv`, `dict_v3.xlsx`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled.csv`

## Preparing nutrition and scenarios

Build demand, nutrition, scenario and historical reporting inputs for a new calibration.

### `S0_30_Nutrition_base_build.py`

Assemble the baseline nutrient profile for the model commodity list.

[Source](S0_30_Nutrition_base_build.py) (254 lines) · [Script entry](S0_30_Nutrition_base_build.py#L253) · [`run`](S0_30_Nutrition_base_build.py#L9)

- File names include `FoodBalanceSheets_E_All_Data_NOFLAG.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv`, `Nutrition_profile.xlsx`

### `S0_31_Nutrition_base_supp.py`

Supplement missing nutrition entries and record items still lacking a match.

[Source](S0_31_Nutrition_base_supp.py) (65 lines) · Top-level script

- File names include `Nutrition_profile_updated.csv`, `nutrition_missing_report.csv`, `Nutrition_profile_updated2.csv`

### `S0_32_Nutrition_base_rescale.py`

Rescale the baseline nutrient profiles to the calibration totals.

[Source](S0_32_Nutrition_base_rescale.py) (236 lines) · [Script entry](S0_32_Nutrition_base_rescale.py#L235) · [`run`](S0_32_Nutrition_base_rescale.py#L104)

- File names include `Intake_constraint.xlsx`, `Nutrition_profile_updated2.csv`, `Nutrition_profile_rescaled2.xlsx`

### `S0_33_build_fish_seafood_country_panel.py`

Build a country panel of fish and seafood indicators for nutrition calibration.

[Source](S0_33_build_fish_seafood_country_panel.py) (1,309 lines) · [`main`](S0_33_build_fish_seafood_country_panel.py#L1272) · [`build_panel`](S0_33_build_fish_seafood_country_panel.py#L990) · [`write_outputs`](S0_33_build_fish_seafood_country_panel.py#L1182)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py)
- File names include `Aquaculture_Quantity.csv`, `Aquaculture_Value.csv`, `FAO_global_aquatic_production_quantity.csv`

### `S0_34_build_country_minimum_nutrition_requirement.py`

Estimate minimum nutrient requirements on the country list from the region dictionary.

[Source](S0_34_build_country_minimum_nutrition_requirement.py) (505 lines) · [`main`](S0_34_build_country_minimum_nutrition_requirement.py#L489) · [`download`](S0_34_build_country_minimum_nutrition_requirement.py#L55) · [`download_first_working`](S0_34_build_country_minimum_nutrition_requirement.py#L64)

- Imports [`config_paths.py`](config_paths.py)
- File names include `MinimumDietaryEnergyRequirement_en.xls`, `RegionM49.json`, `Food_Security_Data_E_All_Data_(Normalized).zip`

### `S0_35_Elasticity_signs_revise.py`

Apply the cross-price sign matrix to the selected elasticity sheets.

[Source](S0_35_Elasticity_signs_revise.py) (295 lines) · [`main`](S0_35_Elasticity_signs_revise.py#L238) · [`read_sign_matrix`](S0_35_Elasticity_signs_revise.py#L53) · [`build_sign_dict`](S0_35_Elasticity_signs_revise.py#L90)

- File names include `Item_demand_supplu_cross_prodchain_signs.xlsx`, `Elasticity_v3_processed_filled_by_region_20261017.xlsx`, `Elasticity_v3_processed_filled_by_region.xlsx`

### `S0_36_make_armington_from_gtap10.py`

Map GTAP 10 substitution estimates to the Armington elasticity workbook.

[Source](S0_36_make_armington_from_gtap10.py) (369 lines) · [`main`](S0_36_make_armington_from_gtap10.py#L265) · [`load_gtap_esub`](S0_36_make_armington_from_gtap10.py#L160) · [`item_to_gtap_code`](S0_36_make_armington_from_gtap10.py#L179)

- File names include `dict_v3.xlsx`, `Armington_elasticity.xlsx`

### `S0_37_FBS_Demand_base_refill.py`

Construct shared demand and use accounts from FAO food balances and production records.

[Source](S0_37_FBS_Demand_base_refill.py) (214 lines) · [`main`](S0_37_FBS_Demand_base_refill.py#L148)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`commodity_reference.py`](commodity_reference.py), [`config_paths.py`](config_paths.py) and 1 more
- File names include `FoodBalanceSheets_E_All_Data_NOFLAG.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv`, `FoodBalanceSheets_shared_accounts_20261020.csv`

### `S0_38_Nutrition_profile_recalculated_fromD0.py`

Recalculate the nutrient profile using the calibrated reference demand, D0.

[Source](S0_38_Nutrition_profile_recalculated_fromD0.py) (291 lines) · [Script entry](S0_38_Nutrition_profile_recalculated_fromD0.py#L290) · [`run`](S0_38_Nutrition_profile_recalculated_fromD0.py#L101)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`item_dictionary.py`](item_dictionary.py)
- Imported by [`S0_38_Nutrition_profile_recalculated_fromD0_food.py`](S0_38_Nutrition_profile_recalculated_fromD0_food.py)
- File names include `Nutrition_profile_recalculated_fromD0.xlsx`

### `S0_38_Nutrition_profile_recalculated_fromD0_food.py`

Recalculate nutrient contributions using only the food-demand component of D0.

[Source](S0_38_Nutrition_profile_recalculated_fromD0_food.py) (189 lines) · [Script entry](S0_38_Nutrition_profile_recalculated_fromD0_food.py#L188) · [`run`](S0_38_Nutrition_profile_recalculated_fromD0_food.py#L20)

- Imports [`S0_38_Nutrition_profile_recalculated_fromD0.py`](S0_38_Nutrition_profile_recalculated_fromD0.py), [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py)
- File names include `Nutrition_profile_recalculated_fromD0_food_demand.xlsx`

### `S0_39_calibrate_gce_synthetic_fert_ef_2020.py`

Calibrate the 2020 synthetic fertilizer emission factors used by the crop emissions module.

[Source](S0_39_calibrate_gce_synthetic_fert_ef_2020.py) (328 lines) · [`main`](S0_39_calibrate_gce_synthetic_fert_ef_2020.py#L186)

- Imports [`config_paths.py`](config_paths.py)
- File names include `dict_v3.xlsx`, `GCE_parameters.xlsx`, `Fertilizer_efficiency.xlsx`

### `S0_40_LUCE_parameter_gen.py`

Map countries to climate, ecological and land attributes used in land carbon parameters.

[Source](S0_40_LUCE_parameter_gen.py) (611 lines) · [`main`](S0_40_LUCE_parameter_gen.py#L411) · [`parse_idrisi_rdc`](S0_40_LUCE_parameter_gen.py#L55) · [`load_adm0_geoms`](S0_40_LUCE_parameter_gen.py#L69)

- Imports [`run_settings.py`](run_settings.py)
- File names include `AG.LND.CROP.ZS.json`, `AG.LND.ARBL.ZS.json`

### `S0_41_Scenario_multiplier_bestHisValue_extract.py`

Derive historical parameter ranges to constrain scenario multipliers.

[Source](S0_41_Scenario_multiplier_bestHisValue_extract.py) (932 lines) · [`main`](S0_41_Scenario_multiplier_bestHisValue_extract.py#L594)

- Imports [`S0_33_build_fish_seafood_country_panel.py`](S0_33_build_fish_seafood_country_panel.py), [`S0_42_Nutrition_scenario_gen.py`](S0_42_Nutrition_scenario_gen.py), [`S1_0_schema.py`](S1_0_schema.py) and 6 more
- File names include `dict_v3.xlsx`, `Nutrition_profile_recalculated_fromD0_food_demand.xlsx`, `GCE_parameters.xlsx`

### `S0_42_Nutrition_scenario_gen.py`

Generate nutrition scenarios and refresh the low-land and historical-reference variants.

[Source](S0_42_Nutrition_scenario_gen.py) (1,066 lines) · [`main`](S0_42_Nutrition_scenario_gen.py#L973) · [`refresh_low_land_cap_from_reference`](S0_42_Nutrition_scenario_gen.py#L855) · [`refresh_eat_hisbase_from_reference`](S0_42_Nutrition_scenario_gen.py#L938)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`config_paths.py`](config_paths.py), [`item_dictionary.py`](item_dictionary.py) and 1 more
- Imported by [`S0_41_Scenario_multiplier_bestHisValue_extract.py`](S0_41_Scenario_multiplier_bestHisValue_extract.py), [`S4_0_main.py`](S4_0_main.py)
- File names include `Nutrition_profile_recalculated_fromD0_food_demand.xlsx`, `EAT_Lancet_energy_share.xlsx`

### `S0_43_EAT_LANCET_nutrition_profile_gen.py`

Align the 2,500 kcal per day EAT-Lancet diet with the commodity dictionary.

[Source](S0_43_EAT_LANCET_nutrition_profile_gen.py) (262 lines) · [`main`](S0_43_EAT_LANCET_nutrition_profile_gen.py#L30)

- Imports [`config_paths.py`](config_paths.py)
- File names include `EAT_Lancet_energy_share_vector_via_EmisItem.xlsx`, `EAT_Lancet_energy_share_vector_via_EmisItem.csv`, `EAT_Lancet_energy_share_vector_via_EmisItem.json`

### `S0_44_AR6_harmonize_baseyear.py`

Harmonize scenario time series to the common base-year observations.

[Source](S0_44_AR6_harmonize_baseyear.py) (461 lines) · [`main`](S0_44_AR6_harmonize_baseyear.py#L397) · [`harmonize_sheet`](S0_44_AR6_harmonize_baseyear.py#L236)

- Imports [`config_paths.py`](config_paths.py)
- File names include `SCI_Database.xlsx`

### `S0_45_slice_LUH2_subset.py`

Extract the 2010–2020 LUH2 subset for use by the land modules.

[Source](S0_45_slice_LUH2_subset.py) (82 lines) · [`main`](S0_45_slice_LUH2_subset.py#L55)

- Imports [`config_paths.py`](config_paths.py)

### `S0_46_AR6_SCI_scenario_combine.py`

Assemble harmonized AR6 trajectories missing from the SCI scenario collection.

[Source](S0_46_AR6_SCI_scenario_combine.py) (117 lines) · [`main`](S0_46_AR6_SCI_scenario_combine.py#L79)

- Imports [`config_paths.py`](config_paths.py)
- File names include `AR6_scenario_prepared_harmonization.xlsx`, `SCI_Database_harmonization.xlsx`, `SCI_added_harmonization_from_AR6.xlsx`

### `S0_47_SCI_harmonization_pooled_fallback_fix.py`

Correct pooled fallback targets in an existing harmonized SCI workbook.

[Source](S0_47_SCI_harmonization_pooled_fallback_fix.py) (262 lines) · [`main`](S0_47_SCI_harmonization_pooled_fallback_fix.py#L223)

- Imports [`config_paths.py`](config_paths.py)
- File names include `SCI_Database_harmonization.xlsx`, `SCI_Database_harmonization_pooled_fallback_fix.xlsx`

### `S0_48_history_emission_summary.py`

Aggregate historical emissions for comparison with the modeled series.

[Source](S0_48_history_emission_summary.py) (2,263 lines) · [`main`](S0_48_history_emission_summary.py#L2257) · [`build_history_emission_summary`](S0_48_history_emission_summary.py#L2112)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_2_feed_demand.py`](S3_2_feed_demand.py) and 4 more
- File names include `Emission_history_1961-2020_summary.xlsx`, `dict_v3.xlsx`, `emissions_summary_By_Country_Process_Item.csv`

### `S0_49_emission_result_summary.py`

Summarize emissions from completed model runs.

[Source](S0_49_emission_result_summary.py) (432 lines) · [`main`](S0_49_emission_result_summary.py#L415) · [`build_emission_result_summary`](S0_49_emission_result_summary.py#L386)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`SP_M1a_Figure_pie_structure_pre.py`](SP_M1a_Figure_pie_structure_pre.py), [`config_paths.py`](config_paths.py) and 1 more
- File names include `Y2080_Emission_result_summary.xlsx`, `emissions_summary_By_Country_Process_Item.csv`, `emissions_summary_By_Country_Process_Item.xlsx`

## Preparing energy and land inputs

Identify the upstream transformations for energy scenarios, land eligibility, intake and residue accounts.

### `S0_50_prepare_bioenergy_history.py`

Build historical bioenergy series and country profiles by energy carrier.

[Source](S0_50_prepare_bioenergy_history.py) (187 lines) · [`main`](S0_50_prepare_bioenergy_history.py#L152) · [`prepare_history`](S0_50_prepare_bioenergy_history.py#L44) · [`build_country_profiles`](S0_50_prepare_bioenergy_history.py#L122)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_3_bioenergy.py`](S3_3_bioenergy.py), [`config_paths.py`](config_paths.py) and 1 more
- File names include `bioenergy_history_country_carrier.csv`, `bioenergy_country_profiles.csv`, `bioenergy_history_coverage.csv`

### `S0_51_prepare_bioenergy_feedstock_bridge.py`

Translate carrier quantities into demand for physical feedstocks.

[Source](S0_51_prepare_bioenergy_feedstock_bridge.py) (365 lines) · [`main`](S0_51_prepare_bioenergy_feedstock_bridge.py#L307) · [`prepare_historical_feedstocks`](S0_51_prepare_bioenergy_feedstock_bridge.py#L178)

- Imports [`S0_53_prepare_bioenergy_scenarios.py`](S0_53_prepare_bioenergy_scenarios.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`S3_3_bioenergy.py`](S3_3_bioenergy.py) and 2 more
- File names include `bioenergy_historical_feedstock.csv`, `bioenergy_feedstock_bridge_coverage.csv`, `bioenergy_history_country_carrier.csv`

### `S0_52_prepare_bioenergy_resource_constraints.py`

Derive resource bounds for the bioenergy pathways from the source data.

[Source](S0_52_prepare_bioenergy_resource_constraints.py) (1,170 lines) · [`main`](S0_52_prepare_bioenergy_resource_constraints.py#L1008) · [`build_residue_quality_lookup`](S0_52_prepare_bioenergy_resource_constraints.py#L327) · [`build_crop_residue_constraints`](S0_52_prepare_bioenergy_resource_constraints.py#L379)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`config_paths.py`](config_paths.py)
- Imported by [`S0_53_prepare_sci_bioenergy.py`](S0_53_prepare_sci_bioenergy.py), [`S0_54_prepare_bioenergy_eligible_land_mask.py`](S0_54_prepare_bioenergy_eligible_land_mask.py)
- File names include `Bioenergy_crop_yields.zip`, `Crop residues.csv`, `Residue quality_12_05_24.csv`

### `S0_53_prepare_bioenergy_scenarios.py`

Generate the low, medium and high bioenergy scenario tables.

[Source](S0_53_prepare_bioenergy_scenarios.py) (1,607 lines) · [`main`](S0_53_prepare_bioenergy_scenarios.py#L1580) · [`FeedstockSpec`](S0_53_prepare_bioenergy_scenarios.py#L364) · [`normalize_m49`](S0_53_prepare_bioenergy_scenarios.py#L549)

- Imports [`S0_53_prepare_sci_bioenergy.py`](S0_53_prepare_sci_bioenergy.py), [`config_paths.py`](config_paths.py)
- Imported by [`S0_51_prepare_bioenergy_feedstock_bridge.py`](S0_51_prepare_bioenergy_feedstock_bridge.py), [`S0_53_prepare_sci_bioenergy.py`](S0_53_prepare_sci_bioenergy.py), [`S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py`](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py) and 1 more
- File names include `bioenergy_country_profiles.csv`, `bioenergy_resource_constraints.csv`, `bioenergy_energy_crop_country_yields.csv`

### `S0_53_prepare_sci_bioenergy.py`

Build compact country and pathway inputs for the SCI bioenergy implementation.

[Source](S0_53_prepare_sci_bioenergy.py) (370 lines) · [`main`](S0_53_prepare_sci_bioenergy.py#L348) · [`digest`](S0_53_prepare_sci_bioenergy.py#L41) · [`read_sci`](S0_53_prepare_sci_bioenergy.py#L46)

- Imports [`S0_52_prepare_bioenergy_resource_constraints.py`](S0_52_prepare_bioenergy_resource_constraints.py), [`S0_53_prepare_bioenergy_scenarios.py`](S0_53_prepare_bioenergy_scenarios.py), [`S0_57_prepare_sci_residue_supply.py`](S0_57_prepare_sci_residue_supply.py) and 1 more
- Imported by [`S0_53_prepare_bioenergy_scenarios.py`](S0_53_prepare_bioenergy_scenarios.py)
- File names include `SC0_4_Demand_Supply_Trade_2010_2020.xlsx`, `Bioenergy_crop_yields.nc`, `mask_LUH2_025d.nc`

### `S0_54_prepare_bioenergy_eligible_land_mask.py`

Map land eligible for dedicated energy crops using the source rasters.

[Source](S0_54_prepare_bioenergy_eligible_land_mask.py) (509 lines) · [`main`](S0_54_prepare_bioenergy_eligible_land_mask.py#L500) · [`build_mask`](S0_54_prepare_bioenergy_eligible_land_mask.py#L357) · [`parse_args`](S0_54_prepare_bioenergy_eligible_land_mask.py#L475)

- Imports [`S0_52_prepare_bioenergy_resource_constraints.py`](S0_52_prepare_bioenergy_resource_constraints.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`config_paths.py`](config_paths.py)
- File names include `bioenergy_energy_crop_eligible_land_mask.csv`, `bioenergy_energy_crop_eligible_land_mask.tif`, `bioenergy_energy_crop_eligible_land_mask_diagnostics.csv`

### `S0_55_prepare_bioenergy_noncrop_availability.py`

Derive non-crop bioenergy supply by country from the OMD source tables.

[Source](S0_55_prepare_bioenergy_noncrop_availability.py) (540 lines) · [`main`](S0_55_prepare_bioenergy_noncrop_availability.py#L526) · [`build_availability`](S0_55_prepare_bioenergy_noncrop_availability.py#L413) · [`parse_args`](S0_55_prepare_bioenergy_noncrop_availability.py#L514)

- Imports [`config_paths.py`](config_paths.py)
- File names include `Wood residues.csv`, `Manure.csv`, `Agroprocessing residues.csv`

### `S0_56_prepare_pasture_feed_inputs.py`

Prepare a standalone pasture and feed input bundle without invoking the market solver.

[Source](S0_56_prepare_pasture_feed_inputs.py) (26 lines) · [`main`](S0_56_prepare_pasture_feed_inputs.py#L11)

- Imports [`config_paths.py`](config_paths.py)

### `S0_57_prepare_sci_residue_supply.py`

Extract separate residue feedstock offers from the LUT supply data.

[Source](S0_57_prepare_sci_residue_supply.py) (121 lines) · [Script entry](S0_57_prepare_sci_residue_supply.py#L116) · [`extract`](S0_57_prepare_sci_residue_supply.py#L46)

- Imports [`config_paths.py`](config_paths.py)
- Imported by [`S0_53_prepare_sci_bioenergy.py`](S0_53_prepare_sci_bioenergy.py)
- File names include `GlobalForestResidueBioenergyPotential_TowardsSustainabilityScenario.xlsx`, `GlobalBiogasPotential_TowardsSustainabilityScenario.xlsx`, `GlobalCropResidueBioenergyPotential_TowardsSustainabilityScenario.xlsx`

### `S0_57_prepare_verified_pasture_luc.py`

Assemble a traceable pasture land-use change input set from downloaded source files.

[Source](S0_57_prepare_verified_pasture_luc.py) (270 lines) · [Script entry](S0_57_prepare_verified_pasture_luc.py#L255) · [`save_new`](S0_57_prepare_verified_pasture_luc.py#L20) · [`prepare`](S0_57_prepare_verified_pasture_luc.py#L24) · [`readiness`](S0_57_prepare_verified_pasture_luc.py#L137)

- Imports [`S2_0_load_data.py`](S2_0_load_data.py), [`feed_land_preparation.py`](feed_land_preparation.py), [`pasture_feed_contract.py`](pasture_feed_contract.py) and 2 more
- Imported by [`S0_59_prepare_feed_reference_tables.py`](S0_59_prepare_feed_reference_tables.py)
- File names include `manifest.json`, `intake.csv`, `country_crosswalk.csv`

### `S0_58_organize_feed_pasture_raw.py`

Organize the feed and pasture raw-data delivery and preserve the original source files.

[Source](S0_58_organize_feed_pasture_raw.py) (141 lines) · [`main`](S0_58_organize_feed_pasture_raw.py#L46) · [`sha`](S0_58_organize_feed_pasture_raw.py#L40)

- File names include `heinke.json`, `impact.json`, `nanp.json`

### `S0_59_prepare_feed_reference_tables.py`

Resolve source identities while building the feed reference tables.

[Source](S0_59_prepare_feed_reference_tables.py) (355 lines) · [`main`](S0_59_prepare_feed_reference_tables.py#L341) · [`sha`](S0_59_prepare_feed_reference_tables.py#L14) · [`m49`](S0_59_prepare_feed_reference_tables.py#L20)

- Imports [`S0_57_prepare_verified_pasture_luc.py`](S0_57_prepare_verified_pasture_luc.py), [`item_dictionary.py`](item_dictionary.py), [`prepare_residue.py`](pasture_feed_preprocessing/prepare_residue.py)
- File names include `country_crosswalk.csv`, `effective_commodity_dictionary.csv`, `livestock_inventory_2015_2020.csv`

### `S0_60_prepare_feed_land_rasters.py`

Stream feed and land rasters into country-level diagnostics.

[Source](S0_60_prepare_feed_land_rasters.py) (306 lines) · [`main`](S0_60_prepare_feed_land_rasters.py#L293) · [`sha`](S0_60_prepare_feed_land_rasters.py#L19) · [`nearest`](S0_60_prepare_feed_land_rasters.py#L25)

- File names include `country_masks_and_dictionary.json`, `mask_pastureYield_0083d.nc`, `country_mask_crosswalk.csv`

### `S0_61_prepare_dmi_2020.py`

Construct the 2020 dry matter intake accounts and record the evidence for each allocation.

[Source](S0_61_prepare_dmi_2020.py) (686 lines) · [`main`](S0_61_prepare_dmi_2020.py#L451) · [`sha`](S0_61_prepare_dmi_2020.py#L27) · [`norm`](S0_61_prepare_dmi_2020.py#L33)

- Imports [`S1_0_schema.py`](S1_0_schema.py), [`S2_0_load_data.py`](S2_0_load_data.py), [`dmi_herd_completion.py`](dmi_herd_completion.py) and 6 more
- File names include `species_reference_parameters.json`, `intake_template_before.csv`, `intakes.csv`

### `S0_62_finalize_feed_sources.py`

Reconstruct feed source quantities from the frozen dry matter intake accounts.

[Source](S0_62_finalize_feed_sources.py) (4 lines) · [Script entry](S0_62_finalize_feed_sources.py#L3)

- Imports [`feed_land_preparation.py`](feed_land_preparation.py)

### `S0_63_prepare_nonmarket_feed_supply.py`

Derive bounds for nonmarket residues and coefficients for processing by-products.

[Source](S0_63_prepare_nonmarket_feed_supply.py) (4 lines) · [Script entry](S0_63_prepare_nonmarket_feed_supply.py#L3)

- Imports [`feed_land_preparation.py`](feed_land_preparation.py)

### `S0_64_prepare_effective_forage_yields.py`

Reconcile forage dry matter yields with the pasture area covered by the source data.

[Source](S0_64_prepare_effective_forage_yields.py) (4 lines) · [Script entry](S0_64_prepare_effective_forage_yields.py#L3)

- Imports [`feed_land_preparation.py`](feed_land_preparation.py)

### `S0_65_prepare_afforestation_areas.py`

Check land eligibility and overlap between mapped units used by afforestation scenarios.

[Source](S0_65_prepare_afforestation_areas.py) (4 lines) · [Script entry](S0_65_prepare_afforestation_areas.py#L3)

- Imports [`feed_land_preparation.py`](feed_land_preparation.py)

### `S0_65_prepare_other_natural_afforestation.py`

Derive national limits on converting open, ungrazed natural land to forest.

[Source](S0_65_prepare_other_natural_afforestation.py) (122 lines) · [Script entry](S0_65_prepare_other_natural_afforestation.py#L114) · [`country_grid`](S0_65_prepare_other_natural_afforestation.py#L14) · [`prepare`](S0_65_prepare_other_natural_afforestation.py#L36)

- Imported by [`S0_66_prepare_forest_target_land.py`](S0_66_prepare_forest_target_land.py), [`S0_67_prepare_energy_plantations.py`](S0_67_prepare_energy_plantations.py)
- File names include `country_mask_crosswalk.csv`, `afforestation.csv`, `afforestation_other.csv`

### `S0_66_prepare_forest_target_land.py`

Screen the additional land available for a specified net gain in forest area.

[Source](S0_66_prepare_forest_target_land.py) (124 lines) · [Script entry](S0_66_prepare_forest_target_land.py#L114) · [`prepare`](S0_66_prepare_forest_target_land.py#L15)

- Imports [`S0_65_prepare_other_natural_afforestation.py`](S0_65_prepare_other_natural_afforestation.py), [`forest_target_spatial.py`](forest_target_spatial.py)
- File names include `pastures_coi_Geospatial.tif`, `pastures_coi_pvC_stack.tif`, `2020area_km2_GL-notrees.tif`

### `S0_66_validate_feed_land_bundle.py`

Run the preparation stages and diagnose a candidate feed and land bundle before release.

[Source](S0_66_validate_feed_land_bundle.py) (4 lines) · [Script entry](S0_66_validate_feed_land_bundle.py#L3)

- Imports [`feed_land_preparation.py`](feed_land_preparation.py)

### `S0_67_extract_feed_forage_pdf_tables.py`

Extract selected IFEEDER and USDA tables, checking the page and source units.

[Source](S0_67_extract_feed_forage_pdf_tables.py) (4 lines) · [Script entry](S0_67_extract_feed_forage_pdf_tables.py#L3)

- Imports [`feed_land_pdf_sources.py`](feed_land_pdf_sources.py)

### `S0_67_prepare_energy_plantations.py`

Intersect mapped eucalyptus productivity with areas available to energy plantations.

[Source](S0_67_prepare_energy_plantations.py) (102 lines) · [Script entry](S0_67_prepare_energy_plantations.py#L94) · [`prepare`](S0_67_prepare_energy_plantations.py#L16)

- Imports [`S0_65_prepare_other_natural_afforestation.py`](S0_65_prepare_other_natural_afforestation.py), [`config_paths.py`](config_paths.py)
- File names include `Bioenergy_crop_yields.nc`, `pastures_coi_Geospatial.tif`, `pastures_coi_pvC_stack.tif`

### `S0_68_resolve_feed_land_inputs.py`

Freeze a consistent set of intake, ingredient and spatial inputs for review.

[Source](S0_68_resolve_feed_land_inputs.py) (73 lines) · [Script entry](S0_68_resolve_feed_land_inputs.py#L70) · [`prepare`](S0_68_resolve_feed_land_inputs.py#L12)

- Imports [`dmi_reference.py`](dmi_reference.py), [`feed_land_preparation.py`](feed_land_preparation.py)
- File names include `land.csv`, `feed_origin_land.csv`, `manifest.json`

### `S0_69_prepare_feed_resource_ledger.py`

Build a resource ledger that distinguishes documented supply from quantities fixed at historical levels.

[Source](S0_69_prepare_feed_resource_ledger.py) (14 lines) · [Script entry](S0_69_prepare_feed_resource_ledger.py#L6)

- Imports [`feed_resource_ledger.py`](feed_resource_ledger.py)

### `S0_70_calibrate_feed_land_reference.py`

Calibrate feed and land accounts in isolation and record the checks on the resulting reference.

[Source](S0_70_calibrate_feed_land_reference.py) (224 lines) · [Script entry](S0_70_calibrate_feed_land_reference.py#L221) · [`prepare`](S0_70_calibrate_feed_land_reference.py#L15)

- Imports [`dmi_reference.py`](dmi_reference.py), [`feed_origin_land.py`](feed_origin_land.py), [`feed_reference_calibration.py`](feed_reference_calibration.py) and 1 more
- File names include `land.csv`, `feed_sources.csv`, `feed_origin_land.csv`

## Specialist input preparation

These subdirectories contain source-specific preparation helpers. Export candidate data to a separate staging area.

### `dmi_preparation_20261021/dmi_completion.py`

Recover source observations and bound the species estimates used to fill remaining intake gaps.

[Source](dmi_preparation_20261021/dmi_completion.py) (102 lines) · [`recover_product_mass`](dmi_preparation_20261021/dmi_completion.py#L12) · [`extend_species_parameters`](dmi_preparation_20261021/dmi_completion.py#L75)

- Imports [`dmi_inventory.py`](dmi_preparation_20261021/dmi_inventory.py)
- Imported by [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py)
- File names include `e1260.pdf`, `feed_animal_management_for_poultry.pdf`, `poultry_ind_manual.pdf`

### `dmi_preparation_20261021/dmi_fcr.py`

Prepare documented feed conversion ratios for the 2020 intake calculation.

[Source](dmi_preparation_20261021/dmi_fcr.py) (231 lines) · [`normalize_m49`](dmi_preparation_20261021/dmi_fcr.py#L71) · [`FCRLookup`](dmi_preparation_20261021/dmi_fcr.py#L85)

- File names include `Data.zip`, `Livestock_FCR_2.csv`, `countries.csv`

### `dmi_preparation_20261021/dmi_inventory.py`

Reconcile physical animal inventories for the preparation of intake accounts.

[Source](dmi_preparation_20261021/dmi_inventory.py) (457 lines) · [Script entry](dmi_preparation_20261021/dmi_inventory.py#L456) · [`build_inventory`](dmi_preparation_20261021/dmi_inventory.py#L369) · [`self_test`](dmi_preparation_20261021/dmi_inventory.py#L403)

- Imports [`dmi_scope.py`](dmi_preparation_20261021/dmi_scope.py)
- Imported by [`dmi_herd_completion.py`](dmi_herd_completion.py), [`dmi_completion.py`](dmi_preparation_20261021/dmi_completion.py), [`dmi_scope.py`](dmi_preparation_20261021/dmi_scope.py) and 1 more
- File names include `Environment_LivestockManure_E_All_Data_NOFLAG.csv`, `Production_Crops_Livestock_E_All_Data_NOFLAG_2.csv`, `Environment_LivestockManure_with_ratio.csv`

### `dmi_preparation_20261021/dmi_production.py`

Resolve hen-egg unit discrepancies in the intake preparation ledger.

[Source](dmi_preparation_20261021/dmi_production.py) (300 lines) · [`reconcile_scl_gaps`](dmi_preparation_20261021/dmi_production.py#L245) · [`reconcile_production`](dmi_preparation_20261021/dmi_production.py#L293)

- File names include `Production_Crops_Livestock_E_All_Data_NOFLAG_2.csv`, `faostat_scl_utilization_2015_2020.csv`

### `dmi_preparation_20261021/dmi_scope.py`

Reconcile the livestock mass and inventory records across source vintages.

[Source](dmi_preparation_20261021/dmi_scope.py) (253 lines) · [`read_source`](dmi_preparation_20261021/dmi_scope.py#L15) · [`reconcile_mass`](dmi_preparation_20261021/dmi_scope.py#L28) · [`overlay_inventory`](dmi_preparation_20261021/dmi_scope.py#L98)

- Imports [`dmi_inventory.py`](dmi_preparation_20261021/dmi_inventory.py)
- Imported by [`S0_61_prepare_dmi_2020.py`](S0_61_prepare_dmi_2020.py), [`dmi_inventory.py`](dmi_preparation_20261021/dmi_inventory.py)

### `pasture_feed_preprocessing/capture_project_reference.py`

Capture the country, mask and feed references and their source hashes.

[Source](pasture_feed_preprocessing/capture_project_reference.py) (21 lines) · [`main`](pasture_feed_preprocessing/capture_project_reference.py#L6)

- File names include `mask_pastureYield_0083d.nc`, `mask_LUH2_025d.nc`, `dict_v3.xlsx`

### `pasture_feed_preprocessing/download_sources.py`

Download the sources listed in a pinned manifest and preserve verified local files.

[Source](pasture_feed_preprocessing/download_sources.py) (58 lines) · [`main`](pasture_feed_preprocessing/download_sources.py#L46) · [`digest`](pasture_feed_preprocessing/download_sources.py#L10) · [`download`](pasture_feed_preprocessing/download_sources.py#L16)

- File names include `download_requests.json`, `download_receipt.json`

### `pasture_feed_preprocessing/export_model_inputs.mjs`

Use Node.js and the workbook specification to produce model spreadsheets and previews.

[Source](pasture_feed_preprocessing/export_model_inputs.mjs) (47 lines)

### `pasture_feed_preprocessing/extract_archives.py`

Extract selected archive members while retaining the published data bytes.

[Source](pasture_feed_preprocessing/extract_archives.py) (58 lines) · [`main`](pasture_feed_preprocessing/extract_archives.py#L15) · [`safe_join`](pasture_feed_preprocessing/extract_archives.py#L10)

- File names include `input_data.zip`, `crop_residue_usage_mean.nc`, `KIT_archive_members.json`

### `pasture_feed_preprocessing/prepare_gpw.py`

Prepare the 2020 dominant grazing class raster using streamed GPW input.

[Source](pasture_feed_preprocessing/prepare_gpw.py) (41 lines) · [`main`](pasture_feed_preprocessing/prepare_gpw.py#L19) · [`cell_area_ha`](pasture_feed_preprocessing/prepare_gpw.py#L15)

- Imports [`prepare_pasture_feed.py`](pasture_feed_preprocessing/prepare_pasture_feed.py)
- File names include `mask_pastureYield_0083d.nc`, `GPW_2020_country_land_cover.csv`, `country_masks_and_dictionary.json`

### `pasture_feed_preprocessing/prepare_pasture_feed.py`

Build a candidate pasture and feed package separately from the active inputs.

[Source](pasture_feed_preprocessing/prepare_pasture_feed.py) (230 lines) · [`main`](pasture_feed_preprocessing/prepare_pasture_feed.py#L209) · [`m49`](pasture_feed_preprocessing/prepare_pasture_feed.py#L13) · [`sha`](pasture_feed_preprocessing/prepare_pasture_feed.py#L19)

- Imported by [`prepare_gpw.py`](pasture_feed_preprocessing/prepare_gpw.py), [`prepare_verified_intake.py`](pasture_feed_preprocessing/prepare_verified_intake.py)
- File names include `mask_pastureYield_0083d.nc`, `pasture_AGB_country.csv`, `pasture_model_coverage.csv`

### `pasture_feed_preprocessing/prepare_piipponen.py`

Normalize national Piipponen tables while preserving their original reference period.

[Source](pasture_feed_preprocessing/prepare_piipponen.py) (43 lines) · [`main`](pasture_feed_preprocessing/prepare_piipponen.py#L9) · [`normalized`](pasture_feed_preprocessing/prepare_piipponen.py#L7)

- File names include `Piipponen_country_reference.csv`, `Piipponen_unmatched_geographies.csv`, `Piipponen_carrying_capacity_2001_2015.csv`

### `pasture_feed_preprocessing/prepare_residue.py`

Aggregate the 2020 Smerald residue fields using the source country mapping.

[Source](pasture_feed_preprocessing/prepare_residue.py) (71 lines) · [`main`](pasture_feed_preprocessing/prepare_residue.py#L61) · [`checksum`](pasture_feed_preprocessing/prepare_residue.py#L13) · [`read_year`](pasture_feed_preprocessing/prepare_residue.py#L15)

- Imported by [`S0_59_prepare_feed_reference_tables.py`](S0_59_prepare_feed_reference_tables.py)
- File names include `crop_residue_usage_mean.nc`, `residue_2020_slice.json`, `country_crosswalk.csv`

### `pasture_feed_preprocessing/prepare_verified_intake.py`

Convert intake observations expressed per day, per year or in energy units on the specified inventory basis.

[Source](pasture_feed_preprocessing/prepare_verified_intake.py) (50 lines) · [`main`](pasture_feed_preprocessing/prepare_verified_intake.py#L46) · [`convert`](pasture_feed_preprocessing/prepare_verified_intake.py#L9)

- Imports [`prepare_pasture_feed.py`](pasture_feed_preprocessing/prepare_pasture_feed.py)
- Imported by [`S0_57_prepare_verified_pasture_luc.py`](S0_57_prepare_verified_pasture_luc.py)

[Back to sections](#sections) · [Model guide](MODEL_GUIDE_en.md)

## Additional analysis and test scripts

These files remain available for earlier analyses. Check their input paths and expected result formats before running them against v1.2. Some refer to older directory layouts.

### `S4_3_results_summary_only.py`

Regenerate summaries from saved scenario outputs.

[Source](S4_3_results_summary_only.py) (176 lines) · [`main`](S4_3_results_summary_only.py#L77) · [`_discover_detail_long_files`](S4_3_results_summary_only.py#L29) · [`_discover_emis_files`](S4_3_results_summary_only.py#L50)

### `S5_0_1_diagnose_small_variable_importance.py`

Check whether small strategy variables vary in the S5.0 design and contribute to the response.

[Source](S5_0_1_diagnose_small_variable_importance.py) (500 lines) · [`main`](S5_0_1_diagnose_small_variable_importance.py#L451) · [`_build_arg_parser`](S5_0_1_diagnose_small_variable_importance.py#L71) · [`_summary_dir`](S5_0_1_diagnose_small_variable_importance.py#L82)

### `S5_1_2_rebuild_fig_effect_sensivity_data.py`

Rebuild S5.1 figure data and histograms from saved global emissions.

[Source](S5_1_2_rebuild_fig_effect_sensivity_data.py) (483 lines) · [`main`](S5_1_2_rebuild_fig_effect_sensivity_data.py#L274) · [`_ensure_dir`](S5_1_2_rebuild_fig_effect_sensivity_data.py#L43) · [`_input_root`](S5_1_2_rebuild_fig_effect_sensivity_data.py#L47)

### `S5_4_3_extreme_robustness_test.py`

Run five endpoint scenarios as a diagnostic for the S5.4 sampling pipeline.

[Source](S5_4_3_extreme_robustness_test.py) (343 lines) · [`main`](S5_4_3_extreme_robustness_test.py#L317) · [`build_extreme_unit_matrix`](S5_4_3_extreme_robustness_test.py#L117) · [`parse_args`](S5_4_3_extreme_robustness_test.py#L299)

### `S5_5_0_Region-Item-Process_Importance_extract_previous.py`

Estimate the contribution of regions, items and processes from previous runs.

[Source](S5_5_0_Region-Item-Process_Importance_extract_previous.py) (1,378 lines) · [`main`](S5_5_0_Region-Item-Process_Importance_extract_previous.py#L1371) · [`build_region_item_process_importance`](S5_5_0_Region-Item-Process_Importance_extract_previous.py#L1263) · [`_input_root`](S5_5_0_Region-Item-Process_Importance_extract_previous.py#L107)

### `SA0_1_Population_analysis.py`

Build population growth tables for country comparisons.

[Source](SA0_1_Population_analysis.py) (143 lines) · [`main`](SA0_1_Population_analysis.py#L123) · [`build_population_growth_table`](SA0_1_Population_analysis.py#L38) · [`parse_args`](SA0_1_Population_analysis.py#L91)

### `SA1_1_GHG_emis_map.py`

Draw geographic maps of emissions from existing data.

[Source](SA1_1_GHG_emis_map.py) (194 lines) · [`get_optimized_norm_cmap`](SA1_1_GHG_emis_map.py#L97) · [`plot_map`](SA1_1_GHG_emis_map.py#L146)

### `SC0_1_Nutrition_check.py`

Check dietary totals and per-capita nutrient availability.

[Source](SC0_1_Nutrition_check.py) (210 lines) · [`main`](SC0_1_Nutrition_check.py#L154) · [`parse_args`](SC0_1_Nutrition_check.py#L128) · [`_safe_float`](SC0_1_Nutrition_check.py#L24)

### `SC0_2_Nutrition_production_check.py`

Compare production quantities with nutrient supply.

[Source](SC0_2_Nutrition_production_check.py) (122 lines) · [`main`](SC0_2_Nutrition_production_check.py#L74) · [`_format_m49`](SC0_2_Nutrition_production_check.py#L10) · [`_load_mapping`](SC0_2_Nutrition_production_check.py#L22)

### `SC0_3_Item_Demand_Category.py`

Calculate demand amounts and shares by category from food balance sheets.

[Source](SC0_3_Item_Demand_Category.py) (254 lines) · [`main`](SC0_3_Item_Demand_Category.py#L118) · [`_norm_m49`](SC0_3_Item_Demand_Category.py#L27) · [`_find_col`](SC0_3_Item_Demand_Category.py#L48)

### `SC0_4_Item_Demand_Supply_Trade.py`

Compare item-level demand, supply and trade accounts.

[Source](SC0_4_Item_Demand_Supply_Trade.py) (253 lines) · [`main`](SC0_4_Item_Demand_Supply_Trade.py#L179) · [`_norm_m49`](SC0_4_Item_Demand_Supply_Trade.py#L30) · [`_find_col`](SC0_4_Item_Demand_Supply_Trade.py#L51)

### `SC1_1_regression_output_compare.py`

Compare files and tables in two scenario output directories.

[Source](SC1_1_regression_output_compare.py) (348 lines) · [`main`](SC1_1_regression_output_compare.py#L261) · [`TableCompareResult`](SC1_1_regression_output_compare.py#L31) · [`_parse_args`](SC1_1_regression_output_compare.py#L48)

### `ST_bioenergy_full_run_smoke.py`

Exercise the bioenergy integration with layered checks and a smoke run.

[Source](ST_bioenergy_full_run_smoke.py) (692 lines) · [`main`](ST_bioenergy_full_run_smoke.py#L685) · [`run_smoke`](ST_bioenergy_full_run_smoke.py#L627) · [`parse_args`](ST_bioenergy_full_run_smoke.py#L659)

### `ST_bioenergy_mvp_test.py`

Run focused regression tests for the biomass energy module.

[Source](ST_bioenergy_mvp_test.py) (622 lines) · [`main`](ST_bioenergy_mvp_test.py#L607) · [`test_bundle_and_residual_reconciliation`](ST_bioenergy_mvp_test.py#L43) · [`test_scenario_profile_effect`](ST_bioenergy_mvp_test.py#L146)
