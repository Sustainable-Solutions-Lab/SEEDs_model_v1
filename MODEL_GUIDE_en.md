# SEEDs v1.2 model guide

**Net-zero food system model · 19 December 2026**

SEEDs links commodity markets to animal diets, land use, greenhouse gas emissions and mitigation costs. A scenario changes assumptions about production, consumption or technology. The model solves for quantities and prices, then calculates emissions from the associated physical activities. This guide follows one run from the input package through a comparison with BASE. The [code catalog](CODE_CATALOG_en.md) provides file-level navigation for all 323 source files, including the 14 earlier analysis and test scripts.

**First run.** Start with the [local checks](#first-run), then read [how to accept BASE](#accepting-a-result). For independent cluster batches, go to [Running independent batches](#running-independent-batches). Each command occupies one line. Keep the same Bash session for related steps.

## Contents

1. [First run](#first-run)
2. [What BASE represents](#what-base-represents)
3. [Configuration and file locations](#configuration-and-file-locations)
4. [From inputs to results](#from-inputs-to-results)
5. [Data contracts and units](#data-contracts-and-units)
6. [Market equations and optimization](#market-equations-and-optimization)
7. [Demand and trade](#demand-and-trade)
8. [Livestock and feed](#livestock-and-feed)
9. [Land and carbon](#land-and-carbon)
10. [Physical emissions](#physical-emissions)
11. [Scenario definitions and propagation](#scenario-definitions-and-propagation)
12. [Costs and attribution](#costs-and-attribution)
13. [Bioenergy](#bioenergy)
14. [Initialization and solution](#initialization-and-solution)
15. [Accepting a result](#accepting-a-result)
16. [Monte Carlo and sensitivity experiments](#monte-carlo-and-sensitivity-experiments)
17. [Running independent batches](#running-independent-batches)
18. [From samples to figures](#from-samples-to-figures)
19. [Environment and boundaries](#environment-and-boundaries)
20. [Reproducibility and terminology](#reproducibility-and-terminology)

## First run

Start in the repository root, where `S4_0_main.py` lives. Put the matching `input` folder there or link it to a complete copy on your machine. Obtain the complete input package separately, including the prepared reference tables, configuration files, calibration evidence and market starting points. Use an environment with a Gurobi license valid for a model of this size. The [dependency notes](#environment-and-boundaries) explain which packages are needed for other branches.

```text
SEEDs_model_v1/
  S4_0_main.py                      scenario entry point
  S5_4_1_monte_carlo_full_variables_batches.py
  tools/                            configuration checks
  dmi_preparation_20261021/         feed preparation modules
  pasture_feed_preprocessing/       pasture preparation modules
  input/
    Model_config/                   dictionary, scenario workbook and fixed parameters
      run_config/                   run_config.json
    Market_starts/                  numerical starting coordinates
    ...                             topic directories listed below
```

In an environment with the [dependencies](#environment-and-boundaries) installed, use the following commands to select a fresh output directory. Keep that directory for related scenarios, and choose a new one for a different experiment. The supplied configuration can clear a scenario directory when repeating a run.

```bash
export NZF_CODE_ROOT="$PWD"
export PY="$(python -c 'import sys; print(sys.executable)')"
"$PY" -c 'import sys,numpy,pandas,scipy,gurobipy,casadi,threadpoolctl,openpyxl,xlrd,xlsxwriter; print(sys.executable,sys.version.split()[0],gurobipy.gurobi.version(),casadi.__version__)'
export NZF_OUTPUT_DIR="$(mktemp -d "$HOME/seeds-run.XXXXXXXX")"
export BASE="$NZF_OUTPUT_DIR/constant_elasticity/BASE"
"$PY" -B S5_4_1_monte_carlo_full_variables_batches.py --check-excel
"$PY" -B tools/check_run_config.py --draws
```

Confirm that the executable, dictionary, workbook, output root and model response are the intended ones. The Excel check reads the dictionary and livestock reference. The draw check constructs the sampling matrix, hashes it and checks the sample partition. Both checks precede optimization. A successful import alone says nothing about the size allowed by the license.

Run BASE explicitly. With the accompanying settings, an unqualified call to S4 selects `scenario-S30`.

```bash
"$PY" -B -u S4_0_main.py BASE
"$PY" -B -c 'import os,sys; from pathlib import Path; from model_run_status import scientific_solver_rejection,validate_run_for_resume; p=Path(os.environ["BASE"]); r=validate_run_for_resume(p,expected_scenario_id="BASE"); issue=scientific_solver_rejection(r.payload,expected_form="constant_elasticity",require_current_audit=True) if r.allowed else r.reason; print(p,r.run_id,issue or "BASE checks passed"); sys.exit(int(not r.allowed or issue is not None))'
```

The second command checks the saved run and its current solver audit for the constant-elasticity example. It exits unsuccessfully and prints the rejection reason when the checks fail. A subsequent experiment also checks that this BASE matches its own settings. Keep the printed run ID.

Run a fresh BASE when moving to this repository layout. The code that resolves historical source paths participates in reference checks. Keep the original input manifests and their recorded hashes intact.

A new user can start from the input package without a previous run or a hand-picked starting file. The initializer selects candidates automatically. Convergence still depends on the inputs, numerical conditions and time budgets.

For preprocessing, run S0 entry points from the repository root with a separate working copy of the raw data. Some scripts use literal `input/` paths and write rebuilt tables in place. A prepared input release already contains the tables required by BASE.

## What BASE represents

Three types of reference enter the workflow. Confusing them leads to inconsistent comparisons.

| Reference | Typical location | What it supplies |
| --- | --- | --- |
| Historical calibration | `input/Emission/BASE_nutrition5` and the subject tables | Historical quantities and emission intensities. The calibration ends in 2020 in the example. |
| Numerical start | `input/Market_starts/land_carbon_market_starts` or `bioenergy_market_starts` | Coordinates to try in the current equations. These carry no approval of a result. |
| Future counterfactual | `$NZF_OUTPUT_DIR/constant_elasticity/BASE` | A completed simulation with the future drivers and the selected market, diet and carbon assumptions. |

In the examined configuration, historical records cover 2010–2020 and the future endpoint is 2080. A reduction at the endpoint is the difference between the compatible future BASE and the intervention in the **same year, unit and reporting scope**. A change between 2020 and 2080 also contains the influence of the drivers over time.

For example, if BASE and a policy emit 12 and 9 Gt CO₂e per year respectively under the same boundary, avoided emissions are 3 Gt CO₂e per year, or 25% of BASE. These numbers illustrate the arithmetic. Use the exports from the runs being compared for an estimate.

## Configuration and file locations

[Run settings](run_settings.py) resolves the JSON document, [configuration paths](config_paths.py) supplies named paths, and [the configuration checker](tools/check_run_config.py) shows the effective selection. The values below refer to the accompanying input release. Another package may select a different workbook or calibration.

| Setting | Where to look | Effect |
| --- | --- | --- |
| Daily edits | `input/Model_config/run_config/run_config.json` | Select the market calibration, run mode, years, numerical settings, workflow design and roots. |
| Fixed assumptions | `input/Model_config` | Keep `dict_v3.xlsx`, `Scenario_config_new.xlsx`, `luc_response_profiles.json`, `net_zero_case.json`, response-pair profiles and `S5_7_strategy_process_config.json` with the input release. |
| Selected calibration | `model.market_calibration` | `sensitivity50` uses the active model settings. `configured` applies a different set of overrides. Record the resolved values. |
| S5.4 design | `workflows.S5_4_1_monte_carlo_full_variables` | Select the sample count, seed, sampling method, batch layout, reporting fields and retry policy. |
| Output names | `outputs` and workflow-specific output options | A command-line output directory can select a separate experiment folder. |
| Runtime storage | `roots.CACHE_ROOT` | Keep read caches apart from inputs and accepted outputs. |

`NZF_CODE_ROOT` points to the directory containing `input`. The first-run example uses the repository root. The default configuration is discovered relative to that root. `NZF_CONFIG_FILE` selects a complete document or a partial overlay with `schema_version` set to 1. An overlay needs the default document too. `NZF_CONFIG_SHA256` requests a specific selected file hash. Start a fresh Python process after changing settings.

For separate storage, the main environment overrides are `NZF_INPUT_DIR`, `NZF_SRC_DIR`, `NZF_FEED_REFERENCE_DIR`, `NZF_MARKET_START_DIR`, `NZF_OUTPUT_DIR` and `NZF_RUNTIME_CACHE_DIR`. Verify the resolved paths after moving the inputs. The examples set `NZF_OUTPUT_DIR` explicitly. Fixed EAT-Lancet mode also adds an `eat_lancet_fixed` path component below the response form.

## From inputs to results

| Stage | Principal source | Object or decision passed forward |
| --- | --- | --- |
| S0 | [Preparation scripts](CODE_CATALOG_en.md#preparing-prices-and-production) | Prepared, mapped tables and their evidence. Rebuild only the input families that need updating. |
| S1 | [Schema](S1_0_schema.py) | `Universe`, `Node`, `ScenarioConfig` and `ScenarioData` describe entities, years, state and assumptions. |
| S2 | [Input loader](S2_0_load_data.py) | Country and product records aligned with reference prices, volumes, quantities, yields and drivers. |
| S3 | [Scenario effects](S3_6_scenarios.py), [market solver](S3_0_ds_linear_regional.py), [emission routing](S3_1_emissions_orchestrator_fao.py) | Modified parameters, equilibrium activities, land flows, process emissions and diagnostics. |
| S4 | [Main pipeline](S4_0_main.py#L23296), [results](S4_1_results.py) | One case with run identity, economic and emissions tables, solver evidence and terminal status. |
| S5 | [Experiment runners](CODE_CATALOG_en.md#sensitivity-and-monte-carlo) | Repeated case evaluations and summaries linked to the experiment and sample design. |

For a single case, [`main`](S4_0_main.py#L23438) selects the requested mode. [The pipeline implementation](S4_0_main.py#L9918) prepares the common reference, applies the case, constructs the market and reconciles feed. It then uses the solved activities to account for land, emissions and applicable costs. A worker may reuse [baseline data](S4_0_main.py#L9702) across cases. Each sampled case still has its own effects, solver evidence and run identity.

A useful debugging path starts at the first incorrect quantity. If `production_t` is wrong, trace the reference production, scenario effect, effective price and market equation. If production agrees and a gas total differs, trace the activity denominator, process mapping and gas conversion in the emissions branch.

## Data contracts and units

Use the dictionary key, commodity, reference year and physical unit together. An M49 code can appear as `'004` in a source table. Converting it to a number for a join is safe only if both sides use the same representation and the original identity survives export.

| Directory under `input` | Main use | Check before changing it |
| --- | --- | --- |
| `Model_config`, `Auxiliary` | Country and product crosswalks, process names, parameters and scenario definitions | Review `region`, `Emis_item` and `FAO_Item` together. Confirm that each directional land process has its corresponding area item. |
| `Production_Trade`, `Price_Cost` | Production, balances, source trade, prices, elasticities and costs | Keep primary mass distinct from processed equivalents. Confirm the price denominator and currency basis. |
| `Driver`, `Constraint` | Population, income, demand assumptions and bounds | Verify the base year, income basis, unit and scenario trajectory. |
| `Land`, `Market_starts` | Land stocks, yields, feed reference, LUH2 and market coordinates | Keep manifests and original source evidence with their tables. The verified feed bundle includes more than spreadsheet values. |
| `Manure_Stock`, `Aquaculture`, `Fertilizer`, `Emission` | Livestock, manure allocation, aquaculture activity, nitrogen and historical emission factors | Verify stock versus annual flow, active nitrogen versus product mass, gas and factor denominator. |
| `Bioenergy` | Carriers, conversion factors, feedstocks and competing uses | Check energy units, country of production, coproduct yields and the residue boundary. |

Quantities in the market and production reports usually refer to tonnes per year. Read the unit fields for exceptions. Crop area is in hectares and a yield in tonnes per hectare converts output to area. Feed coefficients can be in kg dry matter per tonne of product. Multiply by output in tonnes and divide by 1,000 for tonnes of dry matter. Preserve separate units for heads, animal-days and annual product flows.

### Rebuilding prices

The prepared package already contains model inputs. Most users can skip S0. Several early scripts run code on import and have their own paths. Inspect their inputs, output destinations and required columns before executing them.

[World unit values](S0_04_world_price_perUnit_cal.py) writes a CSV. [Producer price conversion](S0_05_convert_price_to_usd.py) currently reads a staged `World_Production_Value_per_Unit.xlsx`, `Prices_E_All_Data_NOFLAG.csv`, `Exchange_rate_E_All_Data_NOFLAG.csv` and `dict_v3.xlsx` under `/mnt/data`. Stage the expected columns, including `M49_Country_Code`, and reconcile annual exchange rates before use. A raw monthly extract can contain multiple observations for a country and year. Renaming a CSV to an Excel extension does not convert it.

The price routine preserves available direct USD prices and uses eligible converted prices and regional information before filling remaining target gaps. It matches **World** rows in constant 2014–2016 international dollars per tonne. It averages the 2014–2016 observations for each item, applies the producer price index divided by 100 when present, then uses the world benchmark alone where the index is missing. Remaining gaps can take the item-year global mean. This is an imputation assumption. Distinguish the resulting estimates from observed USD quotes. The updated matching accounts for dash encodings and literal parentheses in the index name. Rebuilding this input can therefore change previously missing prices. Preserve the earlier input release when reproducing earlier results.

## Market equations and optimization

The example uses `main_model_response_form = constant_elasticity`, `use_linear_model = true` and `market_clearing_mode = regional_armington`. The linear-model flag selects the regional implementation. Inside it the [native response module](response_nonlinear.py) constructs nonlinear equations for this form. Read the response manifest to identify the equations that actually ran.

For an ordinary positive reference row, let $Q_0$ be the reference quantity, $r$ the effective own-price ratio, $r_j$ the cross-price ratios, $\epsilon$ and $\epsilon_j$ their elasticities, and $C$ the nonprice shift. [The reference evaluator](model_response.py#L447) implements the constant-elasticity form

$$
Q = Q_0 C r^{\epsilon} \prod_j r_j^{\epsilon_j}.
$$

The first-order form at the same reference is

$$
Q = Q_0 \left[C + \epsilon(r-1) + \sum_j \epsilon_j(r_j-1)\right].
$$

When all ratios and $C$ equal one, both expressions recover $Q_0$. At twice the price and an own elasticity of 0.5, holding the other terms fixed, the constant-elasticity quantity is about 1.414 times the reference and the first-order quantity is 1.5 times the reference. This difference matters for large changes.

For supply, [the nonprice shift](model_response.py#L438) uses $1 + e_y(m_y-1) + e_T(m_T-1)$ for yield and temperature multipliers. The food equation uses an income-adjusted reference and a shift of one. Report effective prices, the selected response, and any structural zero or bounded activity alongside an elasticity. The simple expressions above omit separate rules for fixed output, low-price extensions, constrained uses and special product groups.

[The regional solver](S3_0_ds_linear_regional.py#L13100) assembles market balances, behavioral equations, domestic and import sourcing, feed requirements, land limits and scenario constraints. The staged path first controls feasibility slack. Depending on the active settings, subsequent stages can prioritize other land buffers and primary feed before a cost objective. Land selection can break ties conditional on the market outcome. A zero slack objective is evidence about that stage. It gives no estimate of mitigation costs or total emissions.

## Demand and trade

Begin with the [food-balance ledger](commodity_reference.py). Separate food from feed, seed, processing and remaining uses. Keep the disposition of joint products explicit. A change in `Qd` can be a feed substitution. Use `food_t` and [human food reporting](human_food_reporting.py) for conclusions about human intake.

The supplied case uses `nutrition_anchor` with the `low_land_new` profile and an energy minimum. For a verified income elasticity $\eta$ and a real per-capita income ratio $g$, [the multiplier](model_response.py#L404) is $g^\eta$. Under the total real GDP ratio setting, divide that ratio by the population ratio to get $g$. The fixed-income branch uses a multiplier of one. Check country and item evidence for the income definition before switching modes.

With `proportional_topup`, a common nonnegative fraction scales the market food basket for a country and year to address a nutrient shortfall. [The top-up constraints](nutrition_shortfall.py#L67) preserve the distinction between the original price response and the additional food. Read `Log/nutrition_topup_audit.csv` alongside `DS/nutrition_per_capita.csv`.

Trade has two substitution decisions. [Armington accounts](armington_ces.py) allocate use between domestic and imported products. [The source pool](trade_source_ces.py) allocates imports across supplying origins under `source_ces_pool`. Domestic/import substitution and substitution among origins have separate parameters. Baseline sourcing comes from reconciled exports. A pooled origin share describes the supply mix of the aggregate pool. Bilateral flows require additional observations.

The selected `resource_trade_network` setting transmits scarcity through the network. Review the [trade reference](trade_reference.py), [new exporter assumptions](trade_export_entry.py) and [additional capacity](trade_export_capacity.py) when a scenario appears to acquire a large new export flow.

## Livestock and feed

[The intake reference](dmi_reference.py) ties production and stocks to the verified 2020 dry matter accounts. Resident herd requirements, slaughter flows, poultry stages and joint products have different physical boundaries. In particular, imported slaughter animals and resident breeding herds need different feed treatment.

1. Convert production and herd activity to dry matter and nutrient requirements. Include feed that is outside the responsive market nodes.
2. Resolve feed by ingredient and origin. Check supply from harvest residues, grazing, processing and purchased crops against the [resource ledger](feed_resource_ledger.py).
3. Under `domestic_first`, [the matching loop](residue_feed_matching.py#L852) reconciles feasible domestic harvest residues with ration requirements and market purchases. A changed ration can alter crop demand and trigger another solve.
4. Reconcile the final feed, production and land accounts. Trace any gap through `feed_dm_by_livestock_result.csv`, `feed_crop_by_livestock_result.csv` and `Log/feed_checks.csv`.

The directories `residue_feed_matching/run_*/pass_*/` preserve pass-level evidence. `pass_2` records another pass through the matching logic. Use the final case status for the overall outcome. Keep the earlier passes when investigating a failed solve.

## Land and carbon

[Land accounts](pasture_luc_accounts.py) conserve the stock of land within each country. For a class $k$ and a period, the accounting identity is

$$
A_{k,\mathrm{end}} = A_{k,\mathrm{start}} + \sum_{j\ne k} F_{j\to k} - \sum_{j\ne k} F_{k\to j}.
$$

Gross flows $F$ matter. Ten hectares moving in each direction leave the net area unchanged but can affect different carbon pools. Agricultural land released by a productivity change is one possible source for forest. The model also checks mapped eligibility, competing uses and applicable physical caps.

[The conversion schedule](luc_conversion_schedule.py) dates the flows. [The response adapter](luc_response_adapter.py) translates them into cohorts. [The response engine](luc_carbon_response.py) evaluates annual changes in carbon pools and [the wood module](luc_hwp_response.py) reports harvested wood products. The example uses `luc_response_engine = cohort` and `luc_response_profile = legacy_reference`. Changing either the profile or its inputs changes the meaning of a BASE comparison.

Use `DS/luc_period_transitions.csv` to separate solver flows from projected background flows. Under `accounting_only`, projected background activity can contribute to the emissions account without changing the solver's terminal land stock. Avoid adding a reported total to its solver and background components. Check `DS/luc_solver_consistency_checks.csv` and the annual cohort diagnostics before interpreting a discrepancy.

The model can report carbon in tonnes of C, fluxes in kt CO₂ and cost coefficients on an annual-equivalent basis. For a change expressed as emitted carbon, multiply tonnes of C by $44/12$ and divide by 1,000 to obtain kt CO₂. For a carbon stock increase use the sign convention of the account. A single endpoint flux and a discounted stream answer different questions.

## Physical emissions

The [FAO orchestrator](S3_1_emissions_orchestrator_fao.py) uses the activities implied by the market and land accounts. For a process with a single factor, emissions equal activity times the emission factor after the denominators are aligned. For livestock, land carbon and soil processes, the underlying stock or time dynamics require additional steps.

| Module | Main driver | First check if the result looks wrong |
| --- | --- | --- |
| [GCE](gce_emissions_complete.py) | Crop production, area, nitrogen and management | Product mapping and fertilizer units |
| [GLE](gle_emissions_complete.py) | Livestock products, stocks and manure systems | Head counts, annual production, dairy split and [manure allocation](lme_manure_module_fao.py) |
| [GSOIL](gsoil_emission_complete.py) | Soil area and country-specific parameters | Drained area, parameter source and year |
| [GFIRE](gfire_emission_fixed_module.py) | Supplied fire emissions | Coverage of the required country, activity and year |
| [GFISH](gfish_emission_module_complete.py) | Aquaculture production and gas factors | Species mapping and production basis |
| [LUC](luc_emission_module.py) | Gross transitions and carbon cohort responses | Land direction, projection assumptions and pool timing |

The [execution manifest](emission_module_manifest.py) links each required module to a case and run ID. In `Emis/emissions_summary_By_Country_Process_Item.csv`, inspect `GHG` before summing. A physical gas, the same gas converted to CO₂e and an aggregate `CO2eq` row can coexist. Choose one basis. Likewise, use either the global aggregate or disjoint countries. Summing both counts the same emissions twice.

For a scalar endpoint comparison, read `Emis/emissions_fast_summary.csv` for the selected year. The values `total_co2eq_kt` and `total_co2eq_gt` express the same total in different units. One Gt equals one million kt. Use the detailed country, process and item export to explain changes in that total.

## Scenario definitions and propagation

The [scenario loader](S3_6_scenarios.py#L446) and [effect application](S3_6_scenarios.py#L486) connect the workbook to model state. A scenario ID can select several rows. Read the target commodity, process, countries, year, unit and kind together. A multiplier, a fractional change and an absolute level can produce very different effects from the same number.

For example, changing crop yield can change physical area per tonne, supply response, feed sourcing, trade and the land available for forest. A decrease in one emission factor can still coincide with an increase in that process's emissions if activity expands. Inspect both the applied change and the solved activity.

From the same local directory and environment, run one of the following commands for the intended design. List syntax is quoted to protect the square brackets from shell expansion.

```bash
"$PY" -B -u S4_0_main.py scenario-S30
"$PY" -B -u S4_0_main.py 'scenario-[S1,S2,S30]'
"$PY" -B -u S4_0_main.py NET-ZERO
"$PY" -B -u S4_0_main.py RESPONSE-PAIR
```

Check the available IDs with `tools/check_run_config.py`. `NET-ZERO` checks the pinned design, resolved effects and required model switches. Its name describes a scenario design. Check the resulting net emissions to see whether they reach zero. [Response pairs](response_pair.py) apply a shared specification to the reference and intervention while preserving their separate outputs. Use a fresh output root when switching designs that share scenario names.

## Costs and attribution

Read `cost_calculation_method` and `base_cost_calculation_method` before interpreting a cost table. In the examined `sensitivity50` settings both are `off`. An empty cost file or an unpriced measure does not establish that a change is free. Other workflows can override the method.

The [cost database loader](cost_database_v2.py) checks the schema, unit and mapping from strategy to model process. A priced reduction of 20 kt CO₂e per year at 30 USD per tonne represents 600,000 USD per year on that price basis. Retain `cost_basis`, `is_priced`, `unpriced_reason`, currency year, strategy and attribution method when combining rows. Avoid treating an annual total as a unit cost.

[S5.7](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py) separates costs attributed to a single measure from the change in emissions produced by a combination. A package can alter trade, land and feed jointly. Adding all individual reductions can therefore overstate or understate the package effect.

For an exact Shapley decomposition define $v(S)=E(\varnothing)-E(S)$ using the compatible reference and a set of measures $S$. A measure's contribution is its average marginal change in $v$ over all orders of entry. With nine measures the complete design has $2^9=512$ coalitions, including the empty set. Check coalition completeness, the package total and the sum of contributions. Label an allocation scaled from individual runs as an approximation. [The CDR price analysis](S5_7_3_strategy_macc_cdr_price.py) then applies implementation fractions at a cost threshold and searches land carbon prices for the remaining target.

## Bioenergy

The examined BASE has `bioenergy_enabled = false`. To analyze an enabled case, start with [the SCI pathways](bioenergy_sci.py) and [feedstock preparation](S3_3_bioenergy.py). Map demand for energy carriers to physical biomass using the selected conversion efficiencies. Assign production and land to the supplier and track trade into processing and use.

Each feedstock can have competing claims. Reconcile crop and wood demand with uses already in the historical reference. Check [common resource limits](bioenergy_resource_contract.py), [residue availability](bioenergy_residue_boundary.py), [wood supply](bioenergy_wood_supply.py) and [coproduct feed credits](bioenergy_coproduct_accounting.py). Verify whether a particular competition check is diagnostic or imposed during optimization. In the supplied configuration `bioenergy_residue_feed_competition_solver_mode` is `diagnostic_only`.

Keep gross capture, changes in geological stocks, land emissions and displaced activities distinct. [BECCS accounting](bioenergy_carbon_accounting.py) and [storage dynamics](bioenergy_storage_dynamics.py) describe different components. Compare matched bioenergy and control cases with consistent assumptions and check the post-solve assessment before using an apparent removal.

## Initialization and solution

For an eligible native land market, [the candidate selector](land_market_start.py#L31) supplies attempts to [the initializer](market_initialization.py#L343). The ordinary zero-carbon-price case follows the sequence below. Inapplicable levels are skipped.

| Level | Candidate | What the model checks or does |
| --- | --- | --- |
| 1 · Exact | An input archive named with the current model fingerprint | Check the stored fingerprint, variable order, vector length and finite coordinates. Replay the current equations. |
| 2 · Compatible | Other distinct points with the same variable order | Rank by scaled linear and bound violations. The direct candidate screen requires a distance at most `1e-9`. A full equation check still follows. |
| 3 · Continuation | The nearest eligible point if a direct start is unsuccessful | Approach the target equations in stages. The unpriced route uses fractions 0.5, 0.75 and 1.0 when this continuation runs. |
| 4 · Cold | The current reference data | Construct a point from the current case under the initialization budget. This route can take substantially longer. |

The [priced start catalog](priced_market_starts.py) separates priced policies from ordinary BASE candidates. When applicable, the PATH route performs its own continuation in the carbon price. Eligibility depends on the active market and resource settings. Other formulations can initialize differently.

Check `Log/market_initialization.json` or the corresponding pass file. Look for `initial_model_fingerprint`, `start_attempts`, `start_selection`, `starting_point_verified`, `status` and `budget_stop_reason`. A verified starting point still has to pass the solver and the original-equation audit.

The example grants 900 seconds to initialization and 1,800 seconds per native optimization slice. A solver stage can continue under [the continuation policy](native_solver_continuation.py) when progress warrants it. Data loading, model construction, additional phases, feed passes and reporting also take time. The scheduler's wall limit covers the whole job.

A message containing `no verified starting point` can precede a solver attempt. If the log then shows `Solution count 0` and `Time limit reached`, that slice ended without a feasible incumbent. Check later passes and the final status. Extending Slurm wall time alone leaves the model's internal limits unchanged.

## Accepting a result

Open the case directory after the run finishes. The files below describe the constant-elasticity BASE under `$NZF_OUTPUT_DIR/constant_elasticity/BASE`.

| File relative to the case | Question it answers |
| --- | --- |
| `run_status.json` | Did the pipeline finish, which solver result was accepted and which run produced the artifacts? |
| `Log/model.log` and `Log/gurobi.log` | Which stage ran, was there an incumbent, and did a time or numerical limit intervene? |
| `Log/market_initialization.json` | Which starting route was attempted and did it pass verification? |
| `Log/solver_quality.json`, `Log/primary_market_status.json` | Did the original equations and staged market solution pass the configured checks? |
| `Log/response_equation_residuals.csv`, `Log/ces_nonlinear_residuals.csv`, `Log/physical_equation_residuals.csv` | Which accounts exceed a tolerance and in what units? |
| `DS/market_summary.csv`, `DS/production_summary.csv` | How did output, uses, trade, prices, yields and crop area change? |
| `emission_module_manifest.csv` and `Emis/` | Are all required modules complete and do the expected summaries exist for this run? |
| `cost_summary.csv` and `cost_summary_by_global_measure.csv` | Which components were priced, and under which cost and attribution settings? |

For a formal BASE, check `pipeline_status = completed`, an accepted optimal solution with at least one incumbent, successful equation checks, and complete required emissions. The [status validator](model_run_status.py#L406) checks the manifest and run provenance. The [scientific checks](model_run_status.py#L360) also examine the original response equations, the active CES accounts and any required bioenergy assessment.

The [BASE selector](response_identity.py#L75) checks the reference against the requested response form, income treatment, input signature, years and land-carbon policy. Keep `model_response_manifest.json` and `response_input_provenance.json` in the parent directory. Preserve the complete BASE directory with its `DS`, `Emis` and status files. A symlink can expose an existing directory at a convenient path. It cannot make mismatched contents compatible.

Inspect a running case from the local example with these read-only commands.

```bash
tail -n 30 "$BASE/Log/model.log"
find "$BASE/residue_feed_matching" -name gurobi.log -exec tail -n 8 {} +
find "$BASE/residue_feed_matching" -name market_initialization.json -exec grep -EH '"(start_selection|level|method|status|starting_point_verified|budget_stop_reason)"' {} +
```

## Monte Carlo and sensitivity experiments

[S4's MC mode](S4_0_main.py#L23438) and the [S5.4 full-variable experiment](S5_4_1_monte_carlo_full_variables.py#L1635) have separate settings. In the examined configuration, S4 requests 10,000 samples. S5.4 specifies 20,000 samples, seed 42, the `MC_effect_low_land_new` sheet and 283 normalized rows. Treat these as properties of this workbook and JSON pair. A different sheet or a different normalization setting can change the design.

S5.4 uses Latin hypercube sampling with antithetic pairing and configured discrete levels for selected kinds. The workbook's bounds and element units determine the effect. Generate one common design across workers. The configured round-robin assignment sends sample $i$ to batch $1+((i-1)\bmod B)$ for $B$ batches. With 200 batches, batch 1 receives IDs 1, 201, 401 through 19,801. Each worker has 100 assigned samples, with its own output directory. Increasing the batch count changes the partition. It does not increase the sample count.

### Local pilot

Use the accepted BASE from the first run. This example keeps the full draw design and limits execution to one assigned sample in a separate pilot directory. It performs a real solve and can take time.

```bash
"$PY" -B -u S5_4_1_monte_carlo_full_variables_batches.py --batch-index 1 --total-batches 200 --max-runs 1 --resume --keep-existing-runs --base-reference-dir "$BASE" --ef-intensity-baseline-emissions-csv "$BASE/Emis/emissions_summary_By_Country_Process_Item.csv" --output-dir "$NZF_OUTPUT_DIR/pilot/MC_Full_Variables"
```

Read `pilot/MC_Full_Variables/batches/batch_01_of_200/mc_sample_status.csv` under the selected output root. A pilot checks one case. Use a separate production root and remove the pilot limit for a complete experiment. The full draw check can pass even when a particular sampled case is infeasible.

### Choosing an experiment

| Workflow | Question | Interpretation |
| --- | --- | --- |
| [S5.0](S5_0_1_sensitivity_mc_levels.py) | Which inputs matter at different global emission levels? | Compare importance within the defined levels and account for sample selection. |
| [S5.1](S5_1_1_sensitivity_mc_variable_effect.py) | What are the individual effects of yield, feed intensity and emission factors? | Preserve the element units and the normalization used for the effect table. |
| [S5.3](S5_3_1_sensitivity_panel_yield_ef.py) and [v2](S5_3_1_sensitivity_panel_yield_ef_v2.py) | How do the yield and emissions axes interact with forest and ruminant constraints? | In v2, yield moves opposite to feed intensity. Emission factors, fertilizer and crop soil management move together, opposite to manure management. Keep versions separate. |
| [S5.4](S5_4_1_monte_carlo_full_variables.py) | How do all sampled variables jointly affect the outcome? | Use eligible cases and match draws by sample and experiment identity. |
| [S5.5](S5_5_1_Region-Item-Process_Importance_Gen.py) | Which regions, items and processes explain the structure of emissions? | The detailed reruns provide the disaggregation required for this analysis. |
| [S5.6](S5_6_1_max_emission_reduction_potential.py) | How much could prescribed endpoints change emissions? | Endpoint tests and the [greedy search](S5_6_4_max_reduction_impend.py) provide evaluated cases. Neither establishes a global maximum. |
| [S5.7](S5_7_1_strategy_endpoint_rerun_max_reduction_potential.py) | What is the contribution of each strategy to the package? | Use the process mapping and check how interactions were allocated. |
| [S5.8](S5_8_1_country_strategy_map_sensitivity.py) | What happens when one country applies one strategy? | Separate the change within the country from the change across all countries. |
| [S5.9](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py) | How do cost curves change across bioenergy pathways? | Preflight checks inputs. Quick mode runs 11 evaluations per panel. Exact mode evaluates all 512 coalitions per panel. Check the optional dependencies first. |

## Running independent batches

Use the same accepted BASE and the same sampling design for every batch. Keep the case directory and its parent manifest available on storage shared by all workers. Use a new production directory after the pilot. The [worker](S5_4_1_monte_carlo_full_variables_batches.py) takes a one-based batch index. This example runs batch 1 of 200.

```bash
export MC_ROOT="$NZF_OUTPUT_DIR/MC_Full_Variables"
export BATCH_INDEX=1
"$PY" -B -u S5_4_1_monte_carlo_full_variables_batches.py --batch-index "$BATCH_INDEX" --total-batches 200 --resume --keep-existing-runs --base-reference-dir "$BASE" --ef-intensity-baseline-emissions-csv "$BASE/Emis/emissions_summary_By_Country_Process_Item.csv" --output-dir "$MC_ROOT"
```

For a cluster, use your site's scheduler to start independent workers with distinct indices from 1 through 200. In each worker, start at the repository root and set `PY`, `NZF_CODE_ROOT`, `NZF_OUTPUT_DIR`, `BASE` and `MC_ROOT` to the same absolute paths. Use the index supplied by the scheduler in place of the example assignment. Check that the compute node can import the dependencies and use the license. The Python worker runs one batch per invocation. Available resources and license capacity determine concurrency.

Retry an interrupted batch with its original index, total batch count, workbook, seed, reference and output directory. Keep the resume flags in the example. Avoid running two workers against the same index at the same time.

After all workers finish, run the [merger](S5_4_2_merge_batches.py) once against the shared output directory.

```bash
"$PY" -B S5_4_2_merge_batches.py --strict --total-batches 200 --output-dir "$MC_ROOT"
```

If a batch is missing or inconsistent, inspect its configuration and status before retrying. Keep the status table alongside the merged results to distinguish missing samples from failed solves.

## From samples to figures

First inspect `batches/batch_01_of_200/batch_configuration.json` and its peers. [The batch configuration check](mc_batch_config.py) records each worker's assigned IDs, seed, workbook, sheet, variable count and CSV names. [The merger](S5_4_2_merge_batches.py) checks experiment identity and uses eligible success keys to select detailed rows. For the example design, review the status distribution and ID coverage after the merge.

```bash
"$PY" -c 'import os,pandas as pd; from pathlib import Path; s=pd.read_csv(Path(os.environ["MC_ROOT"])/"merged/mc_sample_status.csv"); print(s.groupby(["run_status","model_status_code"],dropna=False).size()); ids=set(s.sample_id); print("unique",len(ids),"missing",len(set(range(1,20001))-ids),"unexpected",len(ids-set(range(1,20001))),"duplicates",s.sample_id.duplicated().sum(),"experiments",s.experiment_fingerprint.nunique())'
```

Adjust the expected range for a different sample count. Expect one experiment, each requested sample ID once and no unexpected IDs. A complete set of status rows can include unsuccessful cases. Report the attempted count, eligible count and failure classes before calculating quantiles. Success selection requires `ok` or `resumed`, optimal model evidence and exclusion of invalid emission sentinels. If failures cluster at a particular bound, describe how this affects the distribution.

| Output or script | Intended use |
| --- | --- |
| `mc_sample_status.csv` | Identify the sample, solver outcome, case ID and experiment. Use this file to define the denominator. |
| `mc_draws_long.csv` | Recover parameter settings by sample and specification row. Retain units and bounds. |
| `mc_success_fast_summary.csv` and `mc_success_global_process_co2eq.csv` | Compare eligible annual totals and explain them by process. |
| `mc_success_weighted_elements.csv` | Inspect element means using the base-year production and calorie weighting. A simple average over countries can differ. |
| `mc_success_realized_ruminant_share.csv` and `mc_success_crop_pasture_land_balance.csv` | Compare realized shares and land outcomes with the interventions requested. |
| [S5.3 v2 panel summary](S5_3_2_panel_data_summary_v2.py) and [S5.5 structure merger](S5_5_3_Region-Item-Process_Importance_merge_batches.py) | Assemble panel and structure data from the corresponding batch families. |
| [2020 structure](SP_M1a_Figure_pie_structure_pre.py), [MACC plot](SP_M3a_Figure_macc_stock_v3.1.py), [country preparation](S5_8_3_prepare_country_dominant_mitigation_intervention.py) and [country map](SP_M3d_Figure_country_dominant_mitigation_intervention.py) | Turn selected source tables into figure data and plots. Check the plot-specific data paths, geographic files and units. |

Match within a single experiment using the available sample, scenario, run and specification identifiers. A row in a long table is often one parameter, gas or process. A count of those rows alone is not the number of independent cases.

## Environment and boundaries

Use an isolated Python environment. After activating a new environment and setting `PY` to its Python executable, the example below installs the common packages. If your site manages Gurobi, keep its approved version and license configuration. The numerical package versions here reflect the project environment guidance. They do not pin every transitive dependency.

```bash
"$PY" -m pip install numpy pandas openpyxl gurobipy "scipy>=1.16" casadi==3.7.2 "threadpoolctl>=3,<4" xlrd==2.0.2 XlsxWriter==3.2.9
```

The local BASE check used Python 3.13 and Gurobi 13.0.2. Verify other combinations on the actual worker. The optional [PATH installation helper](install_land_market_runtime.py) is specific to the land-market route that uses it. Preparing raster, geospatial, PDF and NetCDF sources can additionally require Rasterio, GDAL, GeoPandas, Shapely, xarray, netCDF4, h5py, pdfplumber or PyMuPDF. [Workbook export](pasture_feed_preprocessing/export_model_inputs.mjs) requires Node.js and `@oai/artifact-tool`. Those preparation steps are independent of the standard prepared-input BASE command.

The production-value branch in [S4](S4_0_main.py) imports an external `unit_cost_calculation` module. Obtain the matching module before using that branch. The [bioenergy smoke runner](ST_bioenergy_full_run_smoke.py) comes from the earlier organization release. Verify its compatibility, workbooks, raw archives and optional libraries before using it with [S5.9](S5_9_1_bioenergy_scenario_marginal_abatement_cost_curves.py#L270).

### Diagnosing failures

| Symptom | Next check |
| --- | --- |
| Import succeeds interactively and fails in the job | Check the exact job's `[SEEDS-PYTHON]` record and install into that interpreter. The Conda environment label alone can be misleading. |
| `No module named xlrd` | The historical inputs include an older Excel format. Check `xlrd` in the worker environment as well as `openpyxl`. |
| `Native market initialization requires CasADi` | Test `import casadi` with that same executable. The native initializer needs it in automatic mode. |
| Missing or inconsistent LUC direction | Compare `dict_v3.xlsx` with [the required labels](luc_process_labels.py). For example, check both `Othernat_to_forest` and `Othernat_to_forest area` when this transition is enabled. |
| `No valid BASE reference` | Compare the active workbook, code, calibration, income treatment, future years and carbon identity to the complete saved reference. Regenerate BASE with matching inputs if they differ. |
| `Resume settings differ` | Compare the batch configuration and experiment fingerprint. Assign a new output directory to a changed design. |
| A path contains non-English characters | Provenance tables and status JSON record real paths from the host. Keep them intact. A path copied from an external source can contain characters outside the language of the diagnostic message. |

## Reproducibility and terminology

For a reproducible result retain the code revision, input package version, original and effective configuration, workbook hash, response manifest, reference run ID, solver and interpreter versions, draw hash, batch configurations, status records and merge evidence. Keep caches separate. When changing a solver or input, compare accepted BASE activities and emissions before interpreting any difference in a policy outcome.

A reproducibility check should include the BASE solver audit, acceptance of the saved reference by S5.4 and coverage of all 20,000 sample IDs across 200 batches. Sampling checks alone cannot establish convergence of the individual scenarios. Validate the workers on the intended compute environment before launching the full experiment.

| Term | Meaning in this guide |
| --- | --- |
| AFOLU | Agriculture, forestry and other land use |
| BASE | Future reference case for a specific set of model assumptions |
| BECCS | Bioenergy with carbon capture and storage |
| CE and CES | Constant elasticity of the specified response and constant elasticity of substitution between sources |
| CDR | Carbon dioxide removal |
| DMI | Dry matter intake |
| EF | Emission factor per unit of the stated activity |
| FBS | Food balance sheets |
| LUC | Land-use change |
| MACC | Marginal abatement cost curve |
| MC | Monte Carlo simulation |
| M49 | A numeric country or area code used to align the source tables |
| PPI | Producer price index |

[Back to contents](#contents) · [Browse the code catalog](CODE_CATALOG_en.md)
