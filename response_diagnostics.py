"""Common equation/reference exports; never label a legacy linear check as CE."""
from __future__ import annotations
import math
import json
from pathlib import Path
from typing import Any
import pandas as pd
from model_response import nonprice_supply_shift,residual_record

# Match S4_0_main._write_realized_ruminant_intake_share, including dairy and
# camelids. The optional meat-cap argument alone is not a diet classification.
_RUMINANT_REPORT_ITEMS = {
    'Cattle, dairy','Buffalo, dairy','Sheep, dairy','Goats, dairy','Camel, dairy',
    'Cattle, non-dairy','Buffalo, non-dairy','Sheep, non-dairy','Goats, non-dairy','Camel, non-dairy','Llamas',
    'Bovine Meat-cattle','Bovine Meat-buffalo','Mutton & Goat Meat-sheep','Mutton & Goat Meat-goat',
    'Meat, Other-camels','Meat, Other-other domestic camelids',
    'Milk-cattle','Milk-buffalo','Milk-sheep','Milk-goats','Milk-camel',
    'Meat of cattle with the bone, fresh or chilled','Meat of buffalo, fresh or chilled',
    'Meat of sheep, fresh or chilled','Meat of goat, fresh or chilled',
}


def _value(expression: Any) -> float:
    if expression is None:return 0.
    if isinstance(expression,(int,float)):return float(expression)
    if hasattr(expression,'getValue'):return float(expression.getValue())
    return float(expression.X)


def _profile_reference_audit(cache: dict) -> dict:
    """Country totals apply to the reference diet, before h or price response."""
    totals={};ruminants=_RUMINANT_REPORT_ITEMS | set(cache.get('response_ruminant_commodities',()))
    nutrients=cache.get('nutrient_per_unit_by_comm') or {}
    for (country,item,year),quantity in cache.get('response_food_reference',{}).items():
        energy=float(quantity)*float(nutrients.get(item,0.))
        row=totals.setdefault((country,year),{'reference_energy':0.,'ruminant_reference_energy':0.})
        row['reference_energy']+=energy
        if item in ruminants:row['ruminant_reference_energy']+=energy
    for row in totals.values():
        row['reference_ruminant_energy_share']=row['ruminant_reference_energy']/row['reference_energy'] if row['reference_energy']>0 else None
    return totals


def export_response_inputs(model: Any) -> None:
    """Preserve equation inputs even when the complete problem is infeasible."""
    cache=getattr(model,'_nzf_cache',{}) or {};output=cache.get('output_dir')
    if not output or cache.get('response_inputs_exported'):
        return
    dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
    options=cache['response_options'];builder=cache['response_equations']
    (dest/'response_formula_policy.json').write_text(json.dumps(dict(
        response_form=options.main_model_response_form,
        economic_price_feedback=options.economic_price_feedback,
        primary_product_surplus=options.primary_product_surplus,
        nutrition_shortfall_mode=options.nutrition_shortfall_mode,
        first_order_food_response=options.first_order_food_response,
        first_order_supply_low_price_response=options.first_order_supply_low_price_response,
        first_order_supply_intercept=('not_applicable' if options.nonlinear else
            'signed_reference_anchored' if options.first_order_supply_low_price_response=='strict'
            else 'reference_anchored_with_positive_intercept_low_price_taper'),
        scope='Supply intercept policy only; elasticity inputs, nonprice shifts and physical bounds are unchanged.'),indent=2))
    profile_audit=_profile_reference_audit(cache);rows=[]
    for reference in builder.reference_accounts.values():
        row=dict(reference);key=(row['country'],row['commodity'],int(row['year']))
        data=cache.get('idx',{}).get(key,{})
        row.update(profile_audit.get((key[0],key[2]),{}))
        row.update(population=data.get('pop_t'),base_population=data.get('pop_base'),
                   income_input_basis=options.income_input_basis,
                   income_elasticity_missing=data.get('income_elasticity_missing',False),
                   food_demand_reference_version=options.food_demand_reference_version,
                   solution_status='reference_only_no_solution_yet')
        rows.append(row)
    inputs = pd.DataFrame(rows)
    # Post-solve diagnostics replace the working report with realized quantities.
    # Keep the input-side supply shifts and diet references for every market pass.
    inputs.to_csv(dest/'response_input_accounts.csv.gz', index=False)
    inputs.to_csv(dest/'response_reference_accounts.csv',index=False)
    if options.nonlinear:
        pd.DataFrame(builder.elasticities).to_csv(dest/'effective_elasticities.csv',index=False)
    else:
        raw=[]
        for key,value in cache.get('idx',{}).items():
            if key[-1]<=cache.get('hist_end_year',2020):continue
            for side,own,cross in [('supply','eps_supply','epsS_row'),('demand','eps_demand','epsD_row')]:
                raw.append(dict(account=str(key),side=side,raw_own=value.get(own),raw_cross=json.dumps(value.get(cross,{})),
                                status='input_only_no_solution_yet'))
        pd.DataFrame(raw).to_csv(dest/'effective_elasticities.csv',index=False)
    for name in ('response_equation_residuals.csv','ces_nonlinear_residuals.csv','physical_equation_residuals.csv'):
        pd.DataFrame(columns=['account','equation','unit','lhs','rhs','absolute_residual','tolerance','passed']).to_csv(dest/name,index=False)
    pd.DataFrame(columns=['kind','account','unit','value','allowed_lower','allowed_upper']).to_csv(dest/'economic_slacks.csv',index=False)
    pd.DataFrame([{'stage':'not_run','reason':'no_accepted_primary_solution_yet'}]).to_csv(dest/'land_selection_audit.csv',index=False)
    cache['response_inputs_exported']=True


def first_order_equation_residuals(model: Any) -> list[dict]:
    """Re-evaluate applied FO supply/demand rows in tonnes, including net prices."""
    cache = model._nzf_cache
    options = cache['response_options']; qty = float(cache.get('qty_scale', 1.))
    rows = []
    for key, data in cache['idx'].items():
        if key[-1] <= cache.get('hist_end_year', 2020):
            continue
        for side, group, constraints in [('supply', 'Qs', 'constr_supply'), ('demand', 'Qd', 'constr_demand')]:
            target = cache[group][key]
            if side == 'supply' and data.get('processing_output_bounded'):
                from response_nonlinear import processing_capacity_residual
                rows.append(processing_capacity_residual(float(target.X)*qty,
                    float(data['processing_output_cap_t']), options=options, account=key))
                continue
            extension = cache['response_equations'].first_order_supply.get(key) if side=='supply' else None
            if extension is not None:
                from model_response import first_order_extended_supply_ratio
                raw = math.fsum([extension['constant'], *[co*float(var.X) for var,co in extension['terms']]])
                p = extension['ratio_factor']*float(extension['price'].X) + extension['ratio_offset']
                expected = extension['reference_scaled']*first_order_extended_supply_ratio(
                    raw/extension['reference_scaled'], p, extension['own_elasticity'])
                fixed = data.get('fixed_supply_t',0.)
                curtail = cache.get('supply_curtailment',{}).get(key)
                actual = float(target.X) + (float(curtail.X) if curtail is not None else 0.)
                row = residual_record(actual*qty,fixed+expected*qty,unit='t',options=options,account=key,
                    equation='supply_applied_monotone_zero_extension')
                row.update(relative_net_price=p,strict_affine_supply_t=fixed+raw*qty,
                    low_price_supply_adjustment_t=(raw-expected)*qty,
                    first_order_supply_low_price_response=options.first_order_supply_low_price_response)
                rows.append(row)
                rows.append(residual_record(float(extension['adjustment'].X)*extension['reference_scaled']*qty,
                    (raw-expected)*qty,unit='t',options=options,account=key,
                    equation='supply_low_price_adjustment_definition'))
                continue
            con = cache.get(constraints, {}).get(key)
            if con is None:
                continue
            linear = model.getRow(con); coefficient = model.getCoeff(con, target)
            rhs = float(con.RHS) - math.fsum(float(linear.getCoeff(i))*float(linear.getVar(i).X)
                for i in range(linear.size()) if linear.getVar(i).index != target.index)
            rows.append(residual_record(coefficient*float(target.X)*qty, rhs*qty,
                unit='t', options=options, account=key,
                equation=side+('_applied_reference_anchored_linear_equation'
                    if side=='supply' else '_applied_legacy_linear_equation')))
    return rows


def export_response_diagnostics(model: Any) -> dict | None:
    cache=getattr(model,'_nzf_cache',{}) or {};options=cache.get('response_options')
    if options is None or not cache.get('output_dir') or model.SolCount<1:return
    output=Path(cache['output_dir']);output.mkdir(parents=True,exist_ok=True)
    qty=float(cache.get('qty_scale',1.));year0=int(cache.get('hist_end_year',2020))
    builder=cache['response_equations'];references=[];equations=[] if options.nonlinear else first_order_equation_residuals(model);elasticities=[]
    if not options.nonlinear:
        from nutrition_shortfall import audit_first_order_food_floor, audit_nutrition_topup
        food_floor_rows = audit_first_order_food_floor(cache.get('first_order_food_floor', {}), options)
        equations += food_floor_rows + audit_nutrition_topup(cache.get('nutrition_topup', {}), options)
        if food_floor_rows:
            pd.DataFrame(food_floor_rows).to_csv(output/'first_order_food_floor_audit.csv',index=False)
    idx=cache['idx'];ces=cache.get('armington_ces',{}).get('records',{})
    profile_audit=_profile_reference_audit(cache)
    for key,row in idx.items():
        r,j,t=key
        if t<=year0:continue
        source=ces.get(key);price=source['price'] if source else cache['Pc'].get((r,j,t),cache['Pc'].get((j,t)))
        feed=_value((cache.get('feed_demand_expr_by_key') or {}).get(key))*qty
        seed=_value((cache.get('seed_demand_expr_by_key') or {}).get(key))*qty
        other=float(cache.get('nutrition_residual_demand_map',{}).get(key,0.))
        credit=_value(cache.get('feed_credit_scaled_by_key',{}).get(key,0.))*qty
        processing = cache.get('bioenergy_first_processing', {}).get('market_use', {}).get(key)
        bioenergy = (_value(processing)*qty if processing is not None
                     else float(cache.get('bioenergy_crop_demand_map',{}).get(key,0.)))
        demand=float(cache['Qd'][key].X)*qty;supply=float(cache['Qs'][key].X)*qty
        surplus_item = cache.get('primary_product_surplus', {}).get('items', {}).get(key)
        surplus = _value(surplus_item['quantity'])*qty if surplus_item else 0.
        reference=dict(builder.reference_accounts.get(('demand',*key),{}))
        fixed_supply=row.get('fixed_supply_t',0.)
        if fixed_supply:
            reference.update(fixed_supply_t=fixed_supply,price_responsive_production_t=supply-fixed_supply)
        reference.update(profile_audit.get((r,t),{}))
        floor_item = cache.get('first_order_food_floor', {}).get('items', {}).get(key)
        reference.update(first_order_food_response=options.first_order_food_response,
            first_order_supply_low_price_response=options.first_order_supply_low_price_response,
            raw_linear_food_t=_value(floor_item['affine'])*qty if floor_item else None,
            nonnegative_food_correction_t=(_value(floor_item['market'])-_value(floor_item['affine']))*qty if floor_item else 0.)
        topup_item = cache.get('nutrition_topup', {}).get('items', {}).get(key)
        reference.update(nutrition_shortfall_mode=options.nutrition_shortfall_mode,
            market_food_before_topup_t=_value(topup_item['market'])*qty if topup_item else None,
            nutrition_topup_food_t=_value(topup_item['extra'])*qty if topup_item else 0.)
        F=cache.get('response_food_reference',{}).get(key)
        h=cache.get('response_food_income',{}).get(key,1.)
        ref_base=cache.get('response_food_reference',{}).get((r,j,year0))
        kcal=float((cache.get('nutrient_per_unit_by_comm') or {}).get(j,0.))
        population=float(row.get('pop_t',0.));pop0=float(row.get('pop_base',0.))
        reference.update(country=r,commodity=j,year=t,response_form=options.main_model_response_form,
            income_mode=options.nutrition_anchor_income_mode,food_reference=F,food_income_multiplier=h,
            food_reference_at_base_prices=cache.get('response_food_base_prices',{}).get(key),
            food_demand=demand-feed-seed-other+credit,
            human_food_quantity_solver=_value(cache.get('human_food_quantity',{}).get(key))*qty
                if key in cache.get('human_food_quantity',{}) else None,
            feed=feed,seed=seed,other_nonseed=other,
            bioenergy=bioenergy,coproduct_credit=credit,
            total_Qd=demand,supply=supply,population=population,base_population=pop0,
            primary_product_surplus_t=surplus,marketed_production_t=supply-surplus,
            total_accounted_use_t=demand+bioenergy+surplus,
            physical_total_use_Qd_plus_B=demand+bioenergy,
            baseline_supply_quantity=idx.get((r,j,year0),row).get('Q0'),
            base_profile_food_quantity=ref_base,
            base_profile_energy_total=profile_audit.get((r,year0),{}).get('reference_energy'),
            base_profile_ruminant_energy_share=profile_audit.get((r,year0),{}).get('reference_ruminant_energy_share'),
            nutrition_indicator=cache.get('response_nutrition_indicator','energy'),
            raw_GDP_ratio=(float(row.get('inc_t',1.))/float(row.get('inc_base',1.))),
            income_input_basis=options.income_input_basis,
            real_per_capita_income_ratio=(float(row.get('inc_t',1.))/float(row.get('inc_base',1.)))/(population/pop0) if population>0 and pop0>0 and options.income_input_basis=='real_gdp_total_ratio' else None,
            reference_profile_kcal_per_capita_day=float(F)*kcal/population/365 if F is not None and population>0 else None,
            base_profile_kcal_per_capita_day=float(ref_base)*kcal/pop0/365 if ref_base is not None and pop0>0 else None,
            nonprice_supply_shift=1. if row.get('processing_output_bounded') else nonprice_supply_shift(row.get('eps_supply_yield',0.),row.get('eps_supply_temp',0.),row.get('Ymult',1.),row.get('Tmult',1.)),
            food_demand_reference_version=options.food_demand_reference_version,
            income_elasticity=row.get('eps_income_demand'),income_elasticity_missing=row.get('income_elasticity_missing',False),
            own_price_reference_source='calibrated_CES_account' if source else 'historical_node_P0',
            consumer_price_model_units=_value(price) if price is not None else None,
            consumer_price=(_value(price)*float(cache.get('price_ref_by_comm',{}).get(j,1.))
                if cache.get('use_relative_price',False) else _value(price)) if price is not None else None)
        reference.update(processing_activity_bounded=bool(row.get('processing_output_bounded')),
            processing_capacity_t=row.get('processing_output_cap_t') if row.get('processing_output_bounded') else None)
        references.append(reference)
        if options.nonlinear:continue
        for side,var_group,constraint_group,own_name,cross_name in [
            ('supply','Qs','constr_supply','eps_supply','epsS_row'),
            ('demand','Qd','constr_demand','eps_demand','epsD_row')]:
            target=cache[var_group][key];con=cache.get(constraint_group,{}).get(key)
            if side=='supply' and row.get('processing_output_bounded'):
                continue
            if con is None:continue
            target_coefficient=model.getCoeff(con,target)
            raw={j:float(row.get(own_name,0.)),**{k:v for k,v in (row.get(cross_name,{}) or {}).items() if k!=j}}
            for item,coefficient in raw.items():
                other_source=ces.get((r,item,t))
                prices = cache.get('price_feedback', {}).get('producer', cache['Pc']) if side=='supply' else cache['Pc']
                pv=other_source['price'] if side=='demand' and other_source else prices.get((r,item,t),prices.get((item,t)))
                applied=-float(model.getCoeff(con,pv))/target_coefficient if pv is not None and target_coefficient else 0.
                elasticities.append(dict(country=r,commodity=j,year=t,side=side,price_commodity=item,
                    raw_value=coefficient,is_own=item==j,linear_slope_model_units=applied,
                    coefficient_nonzero=applied!=0.,cross_terms_scale=cache.get('cross_terms_scale'),
                    cross_terms_top_n=cache.get('cross_terms_top_n'),
                    interpretation=('strict_affine_component_slope_low_price_total_derivative_differs'
                        if side=='supply' and key in cache['response_equations'].first_order_supply
                        else 'applied_linear_derivative_after_legacy_repairs_not_CE_exponent')))
    pd.DataFrame(references).to_csv(output/'response_reference_accounts.csv',index=False)
    if not options.nonlinear:
        pd.DataFrame(equations).to_csv(output/'response_equation_residuals.csv',index=False)
        pd.DataFrame(elasticities).to_csv(output/'effective_elasticities.csv',index=False)
        from response_nonlinear import ces_original_residuals
        pd.DataFrame(ces_original_residuals(model,options)).to_csv(output/'ces_nonlinear_residuals.csv',index=False)
    if cache.get('armington_ces',{}).get('source_pools'):
        from trade_source_model import source_pool_residuals
        _, pool_rows=source_pool_residuals(cache['armington_ces'],lambda var:float(var.X))
        pd.DataFrame(pool_rows).to_csv(output/'trade_source_pool_residuals.csv',index=False)
    export_economic_slacks(model,output)
    physical=physical_linear_residuals(model)
    pd.DataFrame(physical).to_csv(output/'physical_equation_residuals.csv',index=False)
    quality=solver_quality_record(model)
    if not options.nonlinear:
        quality['response_original_equations_passed'] = all(row['passed'] for row in equations)
        quality['response_max_normalized_residual'] = max((row['normalized_residual'] for row in equations), default=0.)
        quality['accepted'] = quality['accepted'] and quality['response_original_equations_passed']
    quality['physical_equations_passed']=all(row['passed'] for row in physical)
    quality['accepted'] = quality['accepted'] and quality['physical_equations_passed']
    quality['bound_hits']=price_bound_hits(model)
    cache['response_solver_quality']=quality
    (output/'solver_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    audit=cache.get('land_source_selection_audit',{})
    if not options.uses_native_solver or not audit:
        pd.DataFrame([{'policy':audit.get('policy','legacy_first_order_optimal_face' if not options.uses_native_solver else 'not_applicable'),
                       'details':json.dumps(audit,default=str)}]).to_csv(output/'land_selection_audit.csv',index=False)
    return quality


def original_constraint_scales(model: Any) -> dict[int, float]:
    """Recover original nutrient/feed units and preserve postsolve tolerances."""
    cache = getattr(model, '_nzf_cache', {}) or {}
    scales = cache.get('nutrition_row_scale', {})
    result = {con.index: float(scales.get(key, 1.))
              for key, con in cache.get('nutri_constr', {}).items()}
    result.update({model.getConstrByName(name).index: float(scale)
                   for name, scale in cache.get('feed_resource_row_units_tdm', {}).items()})
    return result


def original_nutrition_values(model: Any) -> dict[int, tuple[float, float, float]]:
    """Sum original nutrient inputs instead of unscaling a rounded solver Slack.

    At annual country totals, multiplying a normalized Slack can introduce an
    extra fraction of a kcal. Preserve the actual original RHS and coefficients
    and form the signed difference before rounding it to the publication units.
    """
    from fractions import Fraction
    cache=model._nzf_cache;quantity_scale=float(cache.get('qty_scale',1.))
    nutrition_rhs=cache.get('nutrition_rhs',{})
    nutrient_per_unit=cache.get('nutrient_per_unit_by_comm',{})
    quantities={var.index:(key,var) for group in ('Qd','human_food_quantity')
                for key,var in cache.get(group,{}).items()}
    values={}
    for key,con in cache.get('nutri_constr',{}).items():
        expression=model.getRow(con)
        lhs=Fraction(0)
        for i in range(expression.size()):
            account,var=quantities[expression.getVar(i).index]
            coefficient=float(nutrient_per_unit[account[1]])*quantity_scale
            lhs += Fraction(coefficient)*Fraction(float(var.X))
        rhs=float(nutrition_rhs[key])
        values[con.index]=(float(lhs),rhs,float(Fraction(rhs)-lhs))
    return values


def original_variable_bounds(model: Any) -> dict[int, tuple[float, float]]:
    """Exclude temporary result-selection bounds from physical-cap reporting."""
    cache = getattr(model, '_nzf_cache', {}) or {}
    bounds = dict(cache.get('land_source_selection_original_bounds', {}))
    state = cache.get('armington_ces', {})
    for var, lower, upper in state.get('solution_selection_bounds', []):
        bounds[var.index] = (float(lower), float(upper))
    for var, lower, upper in state.get('price_bounds', {}).values():
        bounds[var.index] = (float(lower), float(upper))
    return bounds


def physical_linear_residuals(model: Any) -> list[dict]:
    """Independent original-unit checks for linear physical accounts and bounds."""
    cache=model._nzf_cache;options=cache['response_options'];records=[]
    original_bounds = original_variable_bounds(model)
    for name,scale in cache.get('feed_resource_row_units_tdm',{}).items():
        con=model.getConstrByName(name);row=model.getRow(con)
        lhs=math.fsum(float(row.getCoeff(i))*float(row.getVar(i).X) for i in range(row.size()))*scale
        rhs=float(con.RHS)*scale
        compared=max(lhs,rhs) if con.Sense=='<' else min(lhs,rhs) if con.Sense=='>' else lhs
        rec=residual_record(compared,rhs,unit='t',options=options,
                            account=name,equation='nonmarket_feed_capacity')
        rec.update(lhs=lhs,sense=con.Sense);records.append(rec)
    for name,unit,scale in [('regional_balance_constr','t',cache.get('qty_scale',1.)),
                            ('human_food_balance_constr','t',cache.get('qty_scale',1.)),
                            ('land_constr','ha',cache.get('land_scale',1.)),
                            ('forest_global_target_constr','ha',cache.get('land_scale',1.))]:
        for key,con in (cache.get(name) or {}).items():
            row=model.getRow(con)
            lhs=math.fsum(float(row.getCoeff(i))*float(row.getVar(i).X) for i in range(row.size()))*scale
            rhs=float(con.RHS)*scale
            compared=max(lhs,rhs) if con.Sense=='<' else min(lhs,rhs) if con.Sense=='>' else lhs
            rec=residual_record(compared,rhs,unit=unit,options=options,account=key,equation=name)
            rec.update(lhs=lhs,sense=con.Sense);records.append(rec)
    for group in ('Qs','Qd','human_food_quantity','land_slack','forest_to_cropland','forest_to_grassland','grassland_to_cropland'):
        land=group not in ('Qs','Qd','human_food_quantity');scale=float(cache.get('land_scale' if land else 'qty_scale',1.))
        for key,var in (cache.get(group) or {}).items():
            value=float(var.X)*scale
            lower, upper = original_bounds.get(var.index, (var.LB, var.UB))
            lo=float(lower)*scale;hi=float(upper)*scale
            expected=min(max(value,lo),hi)
            rec=residual_record(value,expected,unit='ha' if land else 't',options=options,account=key,equation=group+'_bound')
            rec.update(lower=lo,upper=hi);records.append(rec)
    return records


def export_economic_slacks(model: Any, output: Path) -> None:
    cache=model._nzf_cache;rows=[]
    original_bounds = original_variable_bounds(model)
    for group in ('shortage','excess','armington_slack_pos','armington_slack_neg',
                  'land_slack','forest_global_target_shortfall','forest_global_target_surplus','supply_curtailment'):
        land=group.startswith(('land_','forest_'))
        scale=float(cache.get('land_scale' if land else 'qty_scale',1.))
        for key,var in (cache.get(group) or {}).items():
            lower, upper = original_bounds.get(var.index, (var.LB, var.UB))
            rows.append(dict(kind=group,account=str(key),unit='ha' if land else 't',
                value=float(var.X)*scale,allowed_lower=float(lower)*scale,allowed_upper=float(upper)*scale))
    pd.DataFrame(rows,columns=['kind','account','unit','value','allowed_lower','allowed_upper']).to_csv(output/'economic_slacks.csv',index=False)


def price_bound_hits(model: Any) -> dict:
    cache=model._nzf_cache;hits=[];count=0
    original_bounds = original_variable_bounds(model)
    for group in ('Pc','Pw'):
        for key,var in (cache.get(group) or {}).items():
            if key[-1]<=cache.get('hist_end_year',2020):continue
            count+=1;value=float(var.X)
            lower, upper = original_bounds.get(var.index, (var.LB, var.UB))
            lo=float(lower);hi=float(upper)
            if min(abs(value-lo),abs(value-hi))<=1e-7*max(abs(value),1.):
                hits.append(dict(group=group,account=str(key),value=value,lower=lo,upper=hi))
    return {'future_prices':count,'hits':len(hits),'fraction':len(hits)/count if count else 0.,'accounts':hits}


def solver_quality_record(model: Any) -> dict:
    import gurobipy as gp
    cache=getattr(model,'_nzf_cache',{}) or {};options=cache.get('response_options')
    quality=dict(cache.get('nonlinear_solver_quality',{}))
    measured_runtime=quality.get('runtime_seconds',cache.get('primary_solver_runtime',float(model.Runtime)))
    primary_status=int(cache.get('primary_solver_status',model.Status))
    quality.update(status=primary_status,solution_count=int(cache.get('primary_solver_solution_count',model.SolCount)),
        runtime_seconds=measured_runtime,response_form=options.main_model_response_form if options else 'first_order',
        solver_version=list(gp.gurobi.version()),variable_count=model.NumVars,linear_constraint_count=model.NumConstrs,
        general_constraint_count=model.NumGenConstrs,
        native_nonlinear_constraint_count=sum(c.GenConstrType==gp.GRB.GENCONSTR_NL for c in model.getGenConstrs()))
    if model.SolCount:
        for attr,name in [('ObjVal','objective'),('ObjBound','objective_bound'),('MIPGap','gap'),
                          ('ConstrVio','solver_constraint_violation'),('BoundVio','solver_bound_violation')]:
            try:
                value=float(getattr(model,attr));quality[name]=value if math.isfinite(value) else None
            except (AttributeError,gp.GurobiError):quality[name]=None
    if cache.get('solve_budget_audit') is not None:
        quality['solve_budget'] = cache['solve_budget_audit']
    if cache.get('land_source_selection_audit', {}).get('materialization'):
        land = cache['land_source_selection_audit']
        quality['result_materialization'] = land['materialization']
        quality['land_selection_original_equations_passed'] = bool(land['accepted'])
    quality['accepted']=(primary_status==gp.GRB.OPTIMAL and not quality.get('numerical_certificate_rejected',False)
        and (not options or not options.uses_native_solver or cache.get('response_validation',{}).get('passed',False)))
    if quality.get('solve_budget', {}).get('exhausted'):
        quality['accepted'] = False
    ces_state=cache.get('armington_ces',{})
    quality['ces_account_count']=len(ces_state.get('records',{}))
    quality['world_price_closure']=ces_state.get('price_closure','not_applicable')
    quality['import_source_pool_count']=len(ces_state.get('source_pools',{}))
    if quality['ces_account_count'] and model.SolCount and options is not None:
        from response_nonlinear import ces_original_residuals
        residuals=ces_original_residuals(model,options)
        quality['ces_original_equations_passed']=bool(residuals) and all(row['passed'] for row in residuals)
        quality['ces_max_normalized_residual']=max(row['normalized_residual'] for row in residuals)
        quality['ces_converged']=bool(ces_state.get('converged'))
        quality['accepted']=quality['accepted'] and quality['ces_original_equations_passed'] and quality['ces_converged']
    ces_audit = ces_state.get('proximal_audit')
    if ces_audit:
        quality['ces_local_solver'] = {key: ces_audit.get(key) for key in
            ('method', 'certificate', 'global_nonconvex_optimality', 'accepted', 'extraction')}
        quality['ces_local_solver']['stationarity'] = cache.get('armington_ces', {}).get('stationarity')
    if cache.get('nonlinear_primary_solver_quality'):
        quality['primary_solve']=cache['nonlinear_primary_solver_quality']
    if 'iis_minimal' in cache:
        quality['iis_minimal']=cache['iis_minimal']
    if cache.get('iis_diagnostic'):
        quality['iis_diagnostic']=cache['iis_diagnostic']
    return quality
