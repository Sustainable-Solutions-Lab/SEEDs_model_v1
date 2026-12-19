"""Native response equations, independent residuals and nonlinear solve stages."""
from __future__ import annotations
import json
import math
import numpy as np
from pathlib import Path
from typing import Any, Callable

from model_response import (ModelResponseOptions, ResponseDataError, price_response,
                            require_finite, require_positive, residual_record)


def processing_capacity_residual(actual, capacity, *, options, account):
    actual=require_finite(actual,'processing activity')
    capacity=require_finite(capacity,'processing capacity')
    if capacity<0:raise ResponseDataError('Negative processing capacity')
    # Project only for measuring distance to the admissible interval. Do not
    # modify the solution or treat an interior activity as a supply equality.
    nearest=min(capacity,max(0.,actual))
    row=residual_record(actual,nearest,unit='t',options=options,account=account,
        equation='processing_activity_capacity_bounds')
    row.update(allowed_lower=0.,allowed_upper=capacity,rule='0 <= processing activity <= sourced 2020 capacity')
    return row


class NativeResponseEquations:
    """Shared effective-price logs and supply/food equations, without land logic."""
    def __init__(self, model: Any, *, options: ModelResponseOptions, idx: dict,
                 ces: dict, price_lookup: Callable, wedge_lookup: Callable,
                 price_reference: dict, relative_price: bool, quantity_scale: float,
                 base_year: int, output_dir: str | None):
        self.model=model;self.options=options;self.idx=idx;self.ces=ces
        self.price_lookup=price_lookup;self.wedge_lookup=wedge_lookup
        self.price_reference=price_reference;self.relative_price=relative_price
        self.quantity_scale=quantity_scale;self.base_year=base_year;self.output_dir=output_dir
        self.logs: dict[tuple,dict] = {}; self.records: list[dict] = []
        self.elasticities: list[dict] = [];self.reference_accounts: dict[tuple,dict] = {}
        self.first_order_supply: dict[tuple,dict] = {}

    def price_term(self, key: tuple, *, consumer: bool, tax: float = 0.0, zero_positive_cross: bool = False) -> dict | None:
        """Absolute effective price / effective own baseline; cross supply has no tax."""
        from gurobipy import nlfunc
        region,item,year=key
        source=self.ces.get('records',{}).get(key)
        variable=source['price'] if consumer and source else self.price_lookup(region,item,year)
        if variable is None:return None
        factor=float(self.price_reference.get(item,1.0)) if self.relative_price else 1.0
        require_positive(factor,f'price normalization {item}')
        wedge=require_finite(self.wedge_lookup(region,item,year),f'wedge {key}')
        wedge0=require_finite(self.wedge_lookup(region,item,self.base_year),f'base wedge {key}')
        if source:
            price0=(source['account'].price if consumer else source['account'].domestic_price)*factor
        else:
            base=self.idx.get((region,item,self.base_year),self.idx.get(key,{}))
            price0=require_positive(base.get('P0'),f'base price {key}')
        denominator=require_positive(price0+wedge0,f'effective reference price {key}')
        tax=require_finite(tax,f'own supply tax {key}')
        if zero_positive_cross and wedge == tax == 0.:
            # A positive cross-power has a finite continuous value at zero.
            # Keep negative powers on their original strictly positive domain.
            return dict(variable=variable,factor=factor,wedge=wedge,tax=tax,
                reference=denominator,lower=0.,upper=float(variable.UB)*factor,
                basis='CES_consumer_plus_wedge',zero_positive_cross=True)
        lower=float(variable.LB)*factor+wedge-tax
        upper=float(variable.UB)*factor+wedge-tax
        if not (0 < lower <= upper < 1e30):
            raise ResponseDataError(f'Effective price domain invalid for {key}: [{lower}, {upper}], wedge={wedge}, tax={tax}, reference={denominator}; configure economic bounds explicitly')
        cache_key=(variable.VarName,factor,wedge,tax,denominator)
        if cache_key not in self.logs:
            expression=variable*factor+wedge-tax
            scaled_log = lower/denominator < 1e-10
            # Keep the smallest explicit ratio visible above the LP feasibility
            # scale. A raw 1e-12 auxiliary can otherwise be presolved to zero.
            ratio_scale = (lower/denominator)/1e-4 if scaled_log else 1.
            coefficient=factor/(denominator*ratio_scale)
            inverse = scaled_log and wedge == tax and variable.VarName.startswith('Ps[') and coefficient > 1e12
            if not inverse:
                ratio=self.model.addVar(lb=lower/denominator/ratio_scale,
                                         ub=upper/denominator/ratio_scale,
                                         name=f'response_price_ratio_{len(self.logs)}')
                self.model.addConstr(ratio==expression/(denominator*ratio_scale),
                                     name=f'response_price_ratio_definition_{len(self.logs)}')
            log_ratio=self.model.addVar(lb=math.log(lower/denominator),ub=math.log(upper/denominator),
                                         name=f'response_log_ratio_{len(self.logs)}')
            # Keep affine normalization out of the nonlinear expression tree.
            # A verified feasible 22-variable global-response subset was falsely
            # rejected by Gurobi with combined affine LOG/EXP trees.
            # LOG receives a positive scaled ratio above its implicit 1e-10
            # domain floor. Keep the affine shift outside the nonlinear tree.
            # Inverse EXP produced 1e10 outputs and amplified ordinary floating
            # error into 1e-5 absolute residuals in the complete global model.
            if scaled_log:
                normalized_log=self.model.addVar(lb=math.log(lower/denominator/ratio_scale),
                    ub=math.log(upper/denominator/ratio_scale),
                    name=f'response_scaled_log_{len(self.logs)}')
                if inverse:
                    # exp returns the bounded domestic price in its original units.
                    self.model.addGenConstrNL(variable,nlfunc.exp(normalized_log-math.log(coefficient)),
                                              name=f'response_inverse_price_{len(self.logs)}')
                else:
                    self.model.addGenConstrNL(normalized_log,nlfunc.log(ratio),
                                              name=f'response_log_definition_{len(self.logs)}')
                self.model.addConstr(log_ratio==normalized_log+math.log(ratio_scale),
                    name=f'response_log_affine_shift_{len(self.logs)}')
            else:
                self.model.addGenConstrNL(log_ratio,nlfunc.log(ratio),
                                          name=f'response_log_definition_{len(self.logs)}')
            self.logs[cache_key]=dict(log=log_ratio,variable=variable,factor=factor,wedge=wedge,
                tax=tax,reference=denominator,lower=lower,upper=upper,
                logarithm_encoding='inverse_producer_price' if inverse else ('scaled_log' if scaled_log else 'log'),
                ratio_scale=ratio_scale,
                basis='CES_consumer_plus_wedge' if consumer else 'domestic_plus_wedge_minus_own_tax')
        return self.logs[cache_key]

    @staticmethod
    def evaluate_ratio(term: dict) -> float:
        return (float(term['variable'].X)*term['factor']+term['wedge']-term['tax'])/term['reference']

    def add(self, *, key: tuple, output: Any, reference: float, own: float,
            cross: dict, supply: bool, shift: float=1.0, tax: float=0.0,
            reference_details: dict | None=None, fixed_supply_t: float=0.0) -> Any:
        from gurobipy import nlfunc
        base=require_finite(reference,f'reference quantity {key}')
        if base<0:raise ResponseDataError(f'Negative reference quantity: {key}')
        fixed=require_finite(fixed_supply_t,f'fixed supply {key}')
        if fixed<0 or (fixed and not supply):
            raise ResponseDataError(f'Fixed production must be nonnegative and belong to supply: {key}')
        kind='supply' if supply else 'demand'
        details=dict(reference_details or {})
        details.update(country=key[0],commodity=key[1],year=key[2],response_kind=kind,
                       reference_quantity=base,nonprice_shift=shift,response_form='constant_elasticity')
        if supply:
            details.update(fixed_supply_t=fixed,price_responsive_reference_t=base,total_supply_reference_t=base+fixed)
        self.reference_accounts[(kind,*key)]=details
        if base==0:
            name=f'response_supply_fixed{key}' if fixed else f'response_{kind}_structural_zero{key}'
            con=self.model.addConstr(output==fixed/self.quantity_scale,name=name)
            self.records.append(dict(key=key,kind=kind,output=output,reference=0.,shift=shift,
                                     own=own,cross={},own_term=None,cross_terms={},structural_zero=not fixed,fixed_supply_t=fixed))
            return con
        require_positive(shift,f'nonprice shift C {key}')
        own=require_finite(own,f'own {kind} elasticity {key}')
        term=self.price_term(key,consumer=not supply,tax=tax if supply else 0.)
        if term is None:raise ResponseDataError(f'Own price variable missing: {key}')
        exponent=own*term['log'];terms={};used={}
        for other,coefficient in cross.items():
            if other==key[1] or coefficient==0:continue
            other_key=(key[0],other,key[2])
            source=self.ces.get('records',{}).get(other_key,{})
            # A qualified domestic zero-price boundary has finite CES cost,
            # including a positive import reference when sigma is above one.
            zero_positive=(not supply and coefficient>0.
                and self.options.primary_product_surplus=='feed_joint_output'
                and source.get('zero_domestic_boundary'))
            other_term=self.price_term(other_key,consumer=not supply,
                                       zero_positive_cross=zero_positive)
            if other_term is None:
                self.elasticities.append(dict(country=key[0],commodity=key[1],year=key[2],side=kind,
                    price_commodity=other,raw_value=coefficient,effective_value=0.,reason='price_not_in_model'))
                continue
            coefficient=require_finite(coefficient,f'cross {kind} elasticity {key}/{other}')
            if not other_term.get('zero_positive_cross'):
                exponent+=coefficient*other_term['log']
            terms[other]=other_term;used[other]=coefficient
        intercept=math.log(base*shift/self.quantity_scale)
        lower_terms=[intercept];upper_terms=[intercept]
        for coefficient,price in [(own,term)]+[(used[item],terms[item]) for item in used]:
            if price.get('zero_positive_cross'):continue
            lo=math.log(price['lower']/price['reference'])
            hi=math.log(price['upper']/price['reference'])
            lower_terms.append(coefficient*(lo if coefficient>=0 else hi))
            upper_terms.append(coefficient*(hi if coefficient>=0 else lo))
        log_quantity=self.model.addVar(
            lb=math.nextafter(math.fsum(lower_terms),-math.inf),
            ub=math.nextafter(math.fsum(upper_terms),math.inf),
            name=f'response_log_quantity_{kind}{key}')
        self.model.addConstr(log_quantity==intercept+exponent,
                             name=f'response_log_quantity_definition_{kind}{key}')
        zero_terms=[(used[item],terms[item]) for item in used
                    if terms[item].get('zero_positive_cross')]
        if zero_terms:
            amplitude=self.model.addVar(lb=math.exp(math.fsum(lower_terms)),
                ub=math.exp(math.fsum(upper_terms)),name=f'response_positive_amplitude{key}')
            self.model.addGenConstrNL(amplitude,nlfunc.exp(log_quantity),
                name=f'response_positive_amplitude_definition{key}')
            product=amplitude
            for coefficient,price in zero_terms:
                product*=((price['variable']*price['factor'])/price['reference'])**coefficient
            con=self.model.addGenConstrNL(output,product,
                name=f'response_{kind}_constant_elasticity{key}')
        else:
            response=nlfunc.exp(log_quantity)
            if fixed:
                response=fixed/self.quantity_scale+response
            con=self.model.addGenConstrNL(output,response,
                name=f'response_{kind}_constant_elasticity{key}')
        self.records.append(dict(key=key,kind=kind,output=output,reference=base,shift=shift,
            own=own,cross=used,own_term=term,cross_terms=terms,structural_zero=False,fixed_supply_t=fixed))
        details.update(effective_price_reference=term['reference'],price_basis=term['basis'],own_elasticity=own)
        self.elasticities.append(dict(country=key[0],commodity=key[1],year=key[2],side=kind,
            price_commodity=key[1],raw_value=own,effective_value=own,reason='own',price_basis=term['basis']))
        return con

    def add_first_order_low_price(self, *, key, raw, price, reference_scaled,
                                  ratio_factor, ratio_offset, own_elasticity):
        """Keep the applied affine row; explicitly subtract its low-price taper.

        The extra variable is a dimensionless response adjustment, not a physical
        surplus, curtailment or uncounted product. All output remains Qs.
        """
        from gurobipy import GRB, nlfunc
        import gurobipy as gp
        if own_elasticity < 0.:
            raise ResponseDataError(f'Low-price supply requires nonnegative own elasticity: {key}')
        if price.LB * ratio_factor + ratio_offset < 0.:
            raise ResponseDataError(f'Low-price supply requires a nonnegative net-price domain: {key}')
        raw = gp.LinExpr(raw)
        p = ratio_factor * price + ratio_offset
        # Normalize before SQRT/SQUARE: Gurobi 13 can falsely reject the
        # p=1 corner if it expands a squared affine absolute-price expression.
        label = ','.join(map(str,key))
        b = self.model.addVar(lb=-GRB.INFINITY, name='FirstOrderSupplyIntercept['+label+']')
        distance = self.model.addVar(lb=-GRB.INFINITY, name='FirstOrderSupplyDistance['+label+']')
        self.model.addConstr(b == raw/reference_scaled-own_elasticity*p,
            name='first_order_supply_intercept['+label+']')
        self.model.addConstr(distance == 1.-p, name='first_order_supply_distance['+label+']')
        positive = (b + nlfunc.sqrt(b ** 2)) / 2.
        below = (distance + nlfunc.sqrt(distance ** 2)) / 2.
        adjustment = self.model.addVar(lb=0., ub=GRB.INFINITY,
            name='FirstOrderSupplyAdjustment[' + ','.join(map(str,key)) + ']')
        self.model.addGenConstrNL(adjustment, positive * below ** 2,
            name='first_order_supply_low_price[' + ','.join(map(str,key)) + ']')
        self.first_order_supply[key] = dict(adjustment=adjustment, price=price,
            intercept=b, distance=distance,
            reference_scaled=reference_scaled, ratio_factor=ratio_factor,
            ratio_offset=ratio_offset, own_elasticity=own_elasticity,
            constant=float(raw.getConstant()),
            terms=[(raw.getVar(i),float(raw.getCoeff(i))) for i in range(raw.size())])
        return reference_scaled * adjustment

    def add_bounded_activity(self, *, key, output, reference: float, supply: bool, reference_details=None):
        base=require_finite(reference,f'processing capacity {key}')
        if base < 0:raise ResponseDataError(f'Negative processing capacity: {key}')
        kind='supply' if supply else 'demand'
        details=dict(reference_details or {})
        details.update(country=key[0],commodity=key[1],year=key[2],response_kind=kind,
            reference_quantity=base,nonprice_shift=1.,response_form=self.options.main_model_response_form,
            bounded_processing_throughput=True)
        self.reference_accounts[(kind,*key)]=details
        con=self.model.addConstr(output<=base/self.quantity_scale,name=f'response_{kind}_processing_capacity{key}')
        self.records.append(dict(key=key,kind=kind,output=output,reference=base,shift=1.,own=0.,cross={},
            own_term=None,cross_terms={},structural_zero=base==0.,bounded_activity=True,fixed_supply_t=0.))
        return con

    def audit(self) -> list[dict]:
        rows=[]
        for rec in self.records:
            if rec.get('bounded_activity'):
                actual=float(rec['output'].X)*self.quantity_scale
                rows.append(processing_capacity_residual(actual,rec['reference'],options=self.options,account=rec['key']))
                self.reference_accounts[(rec['kind'],*rec['key'])]['final_response_quantity']=actual
                continue
            own_ratio=1.0 if rec['reference']==0 else self.evaluate_ratio(rec['own_term'])
            cross={key:self.evaluate_ratio(term) for key,term in rec['cross_terms'].items()}
            expected=price_response(rec['reference'],own_ratio,rec['own'],cross,rec['cross'],
                                    form='constant_elasticity',nonprice_shift=rec['shift'])
            expected+=rec['fixed_supply_t']
            actual=float(rec['output'].X)*self.quantity_scale
            row=residual_record(actual,expected,unit='t',options=self.options,account=rec['key'],equation=rec['kind'])
            row.update(own_price_ratio=own_ratio,log_own_price_ratio=math.log(own_ratio),
                       structural_zero=rec['structural_zero'])
            if rec['fixed_supply_t']:
                row.update(fixed_supply_t=rec['fixed_supply_t'],price_responsive_expected_t=expected-rec['fixed_supply_t'])
            rows.append(row)
            self.reference_accounts[(rec['kind'],*rec['key'])]['final_response_quantity']=actual
        return rows


def ces_original_residuals(model: Any, options: ModelResponseOptions, *, value=None) -> list[dict]:
    cache=model._nzf_cache;state=cache.get('armington_ces',{});scale=float(cache.get('qty_scale',1.))
    read = value if value is not None else lambda variable: float(variable.X)
    rows=[]
    for key,rec in state.get('records',{}).items():
        cost,hd,hi=rec['account'].hicks(read(rec['pd']),read(rec['pm']))
        composite=read(rec['composite']);domestic=read(rec['domestic']);imports=read(rec['imports'])
        physical=read(rec['qd'])+rec['bio']
        mass=read(rec['source_pool']['mass']) if rec.get('source_pool') else 1.
        for name,a,b,unit in [
            ('CES_price',read(rec['price']),cost,'price'),
            ('CES_domestic',domestic*scale,composite*hd*scale,'t'),
            ('CES_imports',imports*scale,composite*hi*mass*scale,'t'),
            ('CES_physical_use',(domestic+imports)*scale,physical*scale,'t'),
            ('CES_production_split',(domestic+read(rec['exports'])+(read(rec['primary_surplus']) if 'primary_surplus' in rec else 0.))*scale,read(cache['Qs'][key])*scale,'t')]:
            row=residual_record(a,b,unit=unit,options=options,account=key,equation=name)
            row['reference_status']=rec['reference_status'];rows.append(row)
    for (j,t),pool in state.get('source_pools',{}).items():
        prices=np.array([read(v) for v in pool['prices']])
        cost,h=pool['account'].hicks(prices)
        index=read(pool['quantity']);pw=read(pool['world'])
        origins=dict(zip(pool['account'].regions,h))
        for name,actual,expected,unit in [
            ('source_pool_price',pw,cost,'price'),
            ('source_pool_mass',read(pool['mass']),float(h.sum()),'t_per_index'),
            ('source_pool_value',float(sum(prices[i]*read(pool['exports'][r]) for i,r in enumerate(pool['account'].regions)))*scale,pw*index*scale,'normalized_value')]:
            rows.append(residual_record(actual,expected,unit=unit,options=options,account=('World',j,t),equation=name))
        for r,var in pool['exports'].items():
            rows.append(residual_record(read(var)*scale,origins.get(r,0.)*index*scale,
                unit='t',options=options,account=(r,j,t),equation='source_pool_exports'))
    for key, rec in state.get('import_only_supply_prices', {}).items():
        rows.append(residual_record(read(rec['price']),
            read(rec['imported'])/read(rec['mass']),unit='price',options=options,
            account=key,equation='import_only_supply_price_reference'))
    return rows


def eat_intake_accounts(model, *, solved):
    """Separate diet preferences, economic food demand and actual intake in physical tonnes."""
    cache=model._nzf_cache
    opts=cache['response_options']
    rows=[]
    scale=cache['qty_scale']
    for key, status in sorted(cache['eat_target_status'].items()):
        actual=cache['human_food_quantity'].get(key)
        if actual is None:
            continue
        reference=cache['response_food_reference'].get(key)
        details=cache['response_equations'].reference_accounts.get(('demand',*key),{})
        item=cache.get('nutrition_topup',{}).get('items',{}).get(key)
        amount=float(actual.X)*scale if solved else None
        market=(float(item['market'].X)*scale if item else amount) if solved else None
        check=(residual_record(amount,reference,unit='t',options=opts,account=key,
               equation='eat_final_human_intake') if solved and key in cache['fixed_eat'] else None)
        rows.append(dict(country=key[0],commodity=key[1],year=key[2],eat_lancet_mode=opts.eat_lancet_mode,
            profile_status=status,food_reference_t=reference,income_multiplier=details.get('food_income_multiplier'),
            income_adjusted_reference_t=details.get('food_reference_at_base_prices'),market_food_t=market,
            actual_human_food_t=amount,topup_food_t=(amount-market) if solved else None,
            fixed_final_target=key in cache['fixed_eat'],target_passed=check['passed'] if check else None,
            normalized_target_residual=check['normalized_residual'] if check else None))
    return rows


def audit_nonlinear_solution(model: Any, *, write: bool=True) -> dict:
    """Recompute original behavioral/CES functions, linear physical rows and bounds."""
    import numpy as np
    import pandas as pd
    cache=model._nzf_cache;options=cache['response_options'];builder=cache['response_equations']
    if options.nonlinear:
        response = builder.audit()
    else:
        from response_diagnostics import first_order_equation_residuals
        response = first_order_equation_residuals(model)
    from nutrition_shortfall import audit_nutrition_topup, audit_first_order_food_floor
    floor_rows = audit_first_order_food_floor(cache.get('first_order_food_floor', {}), options)
    response += floor_rows
    topup = audit_nutrition_topup(cache.get('nutrition_topup', {}), options)
    response += topup
    ces=ces_original_residuals(model,options)
    resource_prices=[]
    if cache.get('price_feedback'):
        from market_resource_prices import audit_market_resource_prices
        resource_prices=audit_market_resource_prices(cache['price_feedback'],options)
    from joint_product_surplus import audit_primary_surplus, marketed_sales_residuals
    surplus_rows = audit_primary_surplus(cache.get('primary_product_surplus', {}), options)
    surplus_rows.extend(marketed_sales_residuals(cache))
    resource_prices += surplus_rows
    matrix=model.getA().tocsr();x=np.asarray(model.X);rhs=np.asarray(model.RHS)
    lhs=np.asarray(matrix@x);senses=np.asarray(model.Sense)
    from response_diagnostics import original_constraint_scales
    row_scales=np.ones(len(rhs))
    for index,scale in original_constraint_scales(model).items():row_scales[index]=scale
    lhs*=row_scales;rhs*=row_scales
    violation=np.where(senses=='=',abs(lhs-rhs),np.where(senses=='<',np.maximum(lhs-rhs,0),np.maximum(rhs-lhs,0)))
    tolerance=1e-4+1e-9*(np.asarray(abs(matrix)@abs(x))*row_scales+abs(rhs))
    bound=max((max(float(v.LB)-float(v.X),float(v.X)-float(v.UB),0.) for v in model.getVars()),default=0.)
    excess=float(np.maximum(violation-tolerance,0).max(initial=0))
    from response_diagnostics import physical_linear_residuals
    physical=physical_linear_residuals(model)
    passes=all(row['passed'] for row in response+ces+physical+resource_prices) and excess<=1e-7 and bound<=1e-5
    eat = eat_intake_accounts(model,solved=True) if cache.get('eat_target_status') else []
    passes = passes and all(row['target_passed'] for row in eat if row['fixed_final_target'])
    state=cache.get('armington_ces',{});state['converged']=all(row['passed'] for row in ces)
    state.setdefault('history',[]).append(dict(method='native_nonlinear',max_normalized_residual=max((r['normalized_residual'] for r in ces),default=0.)))
    result=dict(passed=bool(passes),response_equations=len(response),ces_equations=len(ces),
                resource_price_equations=len(resource_prices),primary_surplus_equations=len(surplus_rows),
                resource_price_max_normalized_residual=max((r['normalized_residual'] for r in resource_prices),default=0.),
                response_max_normalized_residual=max((r['normalized_residual'] for r in response),default=0.),
                ces_max_normalized_residual=max((r['normalized_residual'] for r in ces),default=0.),
                physical_max_normalized_residual=max((r['normalized_residual'] for r in physical),default=0.),
                linear_row_acceptance_excess=excess,bound_violation=bound)
    output=cache.get('output_dir')
    if output and write:
        dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
        if eat:
            pd.DataFrame(eat).to_csv(dest/'eat_lancet_consumption.csv',index=False)
        pd.DataFrame(response).to_csv(dest/'response_equation_residuals.csv',index=False)
        if floor_rows:
            pd.DataFrame(floor_rows).to_csv(dest/'first_order_food_floor_audit.csv',index=False)
        if topup:
            pd.DataFrame(topup).to_csv(dest/'nutrition_topup_audit.csv',index=False)
        pd.DataFrame(ces).to_csv(dest/'ces_nonlinear_residuals.csv',index=False)
        if resource_prices:
            pd.DataFrame(resource_prices).to_csv(dest/'resource_trade_price_residuals.csv',index=False)
        pd.DataFrame(physical).to_csv(dest/'physical_equation_residuals.csv',index=False)
        pd.DataFrame(builder.elasticities).to_csv(dest/'effective_elasticities.csv',index=False)
        pd.DataFrame(builder.reference_accounts.values()).to_csv(dest/'response_reference_accounts.csv',index=False)
        from response_diagnostics import export_economic_slacks
        export_economic_slacks(model,dest)
    cache['response_validation']=result
    return result


def optimize_native(model: Any, logger: Any, *, phase_label: str | None=None) -> int:
    """Native spatial branch-and-bound; never run LP retries or change form."""
    import gurobipy as gp
    cache=model._nzf_cache;options=cache['response_options']
    from response_diagnostics import export_response_inputs
    export_response_inputs(model)
    from market_initialization import initialize_native_market
    initialize_native_market(model, logger)
    model.Params.NonConvex=2;model.Params.TimeLimit=options.nonlinear_time_limit
    model.Params.MIPGap=options.nonlinear_optimality_gap
    # Branch directly on exact resource complementarity; do not invent Big-M caps.
    model.Params.PreSOS1BigM=0
    model.Params.IntFeasTol=1e-9
    model.Params.FeasibilityTol=1e-9 if str(phase_label or '').startswith(('land_','restore_primary')) else 1e-8
    logger.info('[NATIVE] phase=%s constraints=%s time_limit=%s',phase_label,model.NumGenConstrs,options.nonlinear_time_limit)
    from native_solver_continuation import solve_with_progress
    quality=solve_with_progress(model,options,logger,phase_label or 'primary',audit_nonlinear_solution)
    status=quality['status']
    numerical_events=quality['numerical_events']
    certificate_rejected=quality['numerical_certificate_rejected']
    output=cache.get('output_dir')
    if output:
        (Path(output)/'solver_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    cache['nonlinear_solver_quality']=quality
    if not str(phase_label or '').startswith(('land_','restore_primary')):
        cache['nonlinear_primary_solver_quality']=dict(quality)
    if status==gp.GRB.OPTIMAL and not quality['accepted']:
        if certificate_rejected:
            raise RuntimeError('Native optimality certificate rejected after ill-conditioned crossover: '+
                               '; '.join(numerical_events))
        raise RuntimeError(f'Native original-equation verification failed: {quality["validation"]}')
    return status


def select_native_land_sources(model: Any, logger: Any) -> dict:
    """Fix the primary market solution; reuse the SAME full nonlinear model."""
    import gurobipy as gp
    import pandas as pd
    cache=model._nzf_cache;options=cache['response_options']
    if not cache.get('land_source_selection_enabled') or model.Status!=gp.GRB.OPTIMAL:return {}
    if cache.get('land_source_selection_constraints'):raise RuntimeError('Previous land selection has not been cleared')
    if (cache.get('armington_ces', {}).get('records')
            and (cache.get('price_feedback', {}).get('mode','none') in {'none','crop_residue','feed_resources','resource_trade_network'}
                 or cache.get('land_accounting_options',{}).get('land_cost_coupling')=='sequential')):
        from land_selection_solver import select_verified_market_land
        return select_verified_market_land(model, logger)
    from pasture_luc_accounts import land_source_selection_stages
    selection_stages=land_source_selection_stages(cache)
    if not any(variables for _,variables in selection_stages):return {}
    objective=model.getObjective();sense=model.ModelSense;before=float(model.ObjVal)
    activity={v.index:(v,float(v.X)) for group in ('Qs','Qd','Pc','Pw','net_import') for v in (cache.get(group,{}) or {}).values()}
    for rec in cache.get('armington_ces',{}).get('records',{}).values():
        for field in ('domestic','imports','exports','composite','price'):
            v=rec[field];activity[v.index]=(v,float(v.X))
    pins=[];bounds=[]
    cache['land_source_selection_constraints']=pins;cache['land_source_selection_bounds']=bounds
    # Exact primary values are bounds, not a copy of nonlinear rows. Preserve
    # the full equations and independently verify after every stage.
    for var,value in activity.values():
        bounds.append((var,float(var.LB),float(var.UB)))
        var.LB=value;var.UB=value
    magnitude=max(abs(before),1.0)
    # Preserve the attained primary level, not merely its one-sided bound.
    # A native solve can otherwise improve within its configured optimality gap,
    # contradicting the independent fixed-primary acceptance check below.
    pins.append(model.addConstr(objective/magnitude==before/magnitude,name='ce_land_primary_objective_lock'))
    stages=[];scale=float(cache.get('land_scale',1.))
    try:
        for label,variables in selection_stages:
            if not variables:continue
            expr=gp.quicksum(variables);model.setObjective(expr,gp.GRB.MINIMIZE)
            if optimize_native(model,logger,phase_label='land_'+label)!=gp.GRB.OPTIMAL:
                raise RuntimeError(f'Nonlinear land-selection {label} did not reach optimality')
            value=float(expr.getValue())
            row_tol=options.response_land_absolute_tolerance/scale+options.response_relative_tolerance*max(abs(value),1.)
            if label=='other_land_buffer':
                land_options=cache['land_accounting_options']
                row_tol=land_options['atol_ha']/scale+land_options['rtol']*abs(value)
            elif label=='land_cost':
                row_tol=1e-5/scale+1e-9*abs(value)
            pins.append(model.addConstr(expr<=value+row_tol,name='ce_land_lock_'+label))
            stages.append(dict(stage=label,status=int(model.Status),
                **{('cost' if label=='land_cost' else 'area_ha'): value*scale},
                response_max_normalized_residual=cache['response_validation']['response_max_normalized_residual']))
        model.setObjective(objective,sense)
        if optimize_native(model,logger,phase_label='restore_primary')!=gp.GRB.OPTIMAL:raise RuntimeError('Native land final solve failed')
        activity_delta=max((abs(float(v.X)-value) for v,value in activity.values()),default=0.)
        delta=float(objective.getValue())-before
        if abs(delta)>magnitude*1e-9+1e-5 or activity_delta>1e-5:raise RuntimeError(f'Native land selection changed primary market solution/objective: delta={delta}, activity_delta={activity_delta}, before={before}')
        audit=dict(policy='fixed_primary_market_solution_native_nonlinear',primary_optimum=before,
            primary_after=float(objective.getValue()),primary_delta=delta,max_activity_delta_scaled=activity_delta,
            fixed_activity_count=len(activity),stages=stages,status=int(model.Status),
            other_natural_land_buffer_priority=cache.get('land_accounting_options',{}).get('other_natural_land_buffer_priority','fixed_market'))
        cache['land_source_selection_audit']=audit
        if cache.get('output_dir'):pd.DataFrame(stages).to_csv(Path(cache['output_dir'])/'land_selection_audit.csv',index=False)
        return audit
    except Exception:
        model.setObjective(objective,sense)
        if pins:model.remove(pins)
        for var,lo,hi in bounds:var.LB=lo;var.UB=hi
        cache.pop('land_source_selection_constraints',None);cache.pop('land_source_selection_bounds',None)
        raise
