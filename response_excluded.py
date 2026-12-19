"""Independent own-price CE clearing for explicitly excluded commodities.

This preserves their separate accounting boundary. No Armington constraint,
cross-price system or joint land constraint is silently added.
"""
from __future__ import annotations
import math
from typing import Any
from dataclasses import dataclass
from scipy.optimize import brentq
from model_response import (ModelResponseOptions, ResponseDataError, require_positive,
    require_finite, nonprice_supply_shift,
    food_income_multiplier, load_income_parameter_evidence)



@dataclass(frozen=True)
class IndependentDemandPartition:
    ordinary_fraction: float
    fixed_quantity_t: float
    source: str

    def __post_init__(self):
        if (not math.isfinite(self.ordinary_fraction) or not 0<=self.ordinary_fraction<=1
            or not math.isfinite(self.fixed_quantity_t) or self.fixed_quantity_t<0 or not self.source):
            raise ResponseDataError('Invalid independent-market physical demand partition')

def clear_bounded_processing_market(*, keys, capacities, normal_supply, demand,
        lower, upper, reference, options):
    """Clear an underdetermined capacity market with an explicit price rule.

    Use the calibrated reference price when its residual demand fits the sourced
    capacity interval. Otherwise solve its zero/full-capacity endpoint. Capacity
    is allocated proportionally; this is an independent-market selection rule,
    not an invented resident supply elasticity or a joint economic optimum.
    """
    total=math.fsum(capacities.values())
    lower=require_positive(lower,'capacity-market lower price')
    upper=require_positive(upper,'capacity-market upper price')
    reference=require_positive(reference,'capacity-market reference price')
    if not lower<=reference<=upper or lower>=upper:
        raise ResponseDataError('Capacity-market reference must lie inside configured price bounds')
    if not capacities or any(not math.isfinite(v) or v<=0 for v in capacities.values()):
        raise ResponseDataError('Processing market lacks finite positive capacities')
    def quantities(function,price,label):
        result=function(price)
        if any(key not in keys or not math.isfinite(v) or v<0 for key,v in result.items()):
            raise ResponseDataError('Invalid physical quantity in bounded processing '+label)
        return result
    def gap(price):
        return require_finite(math.fsum(quantities(demand,price,'demand').values())-
            math.fsum(quantities(normal_supply,price,'resident supply').values()),'processing residual demand')
    needed=gap(reference);price=reference;selection='reference_price_with_interior_processing_activity'
    if needed<0.:
        if gap(lower)<0.:raise ResponseDataError('Bounded processing market cannot clear: excess resident supply at lower price')
        price=brentq(gap,lower,reference,xtol=1e-12,rtol=1e-12)
        selection='zero_processing_capacity_endpoint'
    elif needed>total:
        if gap(upper)>total:raise ResponseDataError('Bounded processing market cannot clear: demand exceeds all capacity at upper price')
        price=brentq(lambda p:gap(p)-total,reference,upper,xtol=1e-12,rtol=1e-12)
        selection='full_processing_capacity_endpoint'
    supply=quantities(normal_supply,price,'resident supply');uses=quantities(demand,price,'demand')
    needed=math.fsum(uses.values())-math.fsum(supply.values())
    tolerance=options.response_quantity_absolute_tolerance+options.response_relative_tolerance*max(total,math.fsum(uses.values()),1.)
    if needed < -tolerance or needed > total+tolerance:
        raise ResponseDataError('Bounded processing market numerical result violates capacity')
    # Endpoint roundoff may be sub-tolerance; bound projection is followed by
    # an independent market balance check, never used to hide a missing source.
    activity=min(total,max(0.,needed))
    for key,capacity in capacities.items():supply[key]=activity*capacity/total
    residual=math.fsum(supply.values())-math.fsum(uses.values())
    if abs(residual)>tolerance:raise ResponseDataError('Bounded processing market fails physical clearing')
    return dict(price=price,Qs={key:supply.get(key,0.) for key in keys},Qd=uses,
        diagnostics=dict(root_selection=selection,clearing_residual_t=residual,tolerance_t=tolerance,
            processing_capacity_t=total,processing_activity_t=activity,
            joint_land_trade_constraints=False,processing_rule='bounded_activity_without_resident_supply_elasticity'))


def clear_excluded_ce(*, idx: dict, region_keys: list[tuple], base_year: int,
                       price_lower: float, price_upper: float, price_scale: float,
                       reference_price: float, options: ModelResponseOptions,
                       nutrition_map: dict, nonfood: set, tax: dict | None,
                       feed_reduction: dict | None, demand_partitions: dict | None = None) -> dict[str,Any]:
    lower=require_positive(price_lower*price_scale,'excluded lower price')
    upper=require_positive(price_upper*price_scale,'excluded upper price')
    if lower>=upper:raise ResponseDataError('Excluded price interval must have positive width')
    evidence=load_income_parameter_evidence(options.income_parameter_evidence_path)
    records=[]
    for key in region_keys:
        r,j,t=key;row=idx[key];base=idx.get((r,j,base_year),row)
        q0=require_finite(base.get('Q0'),f'excluded Q0 {key}')
        if row.get('livestock_background_only') or row.get('resident_production_scope_excluded'):q0=0.
        d0=require_finite(base.get('D0'),f'excluded D0 {key}')
        if min(q0,d0)<0:raise ResponseDataError(f'Negative excluded reference quantity: {key}')
        p0=require_positive(base.get('P0'),f'excluded P0 {key}')
        shift=nonprice_supply_shift(row.get('eps_supply_yield',0.),row.get('eps_supply_temp',0.),row.get('Ymult',1.),row.get('Tmult',1.))
        bounded_processing=bool(row.get('processing_output_bounded'))
        if bounded_processing:q0=float(row['processing_output_cap_t']);shift=1.
        if q0>0:require_positive(shift,f'excluded C {key}')
        es=require_finite(row.get('eps_supply'),f'excluded supply elasticity {key}')
        ed=require_finite(row.get('eps_demand'),f'excluded demand elasticity {key}')
        if bounded_processing:es=0.
        if q0>0 and not bounded_processing and row.get('supply_price_missing', False):
            raise ResponseDataError(f'Missing excluded own-price supply elasticity: {key}')
        if es<0 or ed>0:raise ResponseDataError(f'Excluded market not monotone under own responses: {key}, epsS={es}, epsD={ed}; no implicit root choice')
        tax_value=require_finite((tax or {}).get(key,0.),f'excluded tax {key}')
        if not bounded_processing and lower-tax_value<=0:raise ResponseDataError(f'Excluded net-price domain invalid: {key}, lower={lower}, tax={tax_value}')
        pop=require_positive(row.get('pop_t'),f'excluded population {key}')/require_positive(row.get('pop_base'),f'excluded base population {key}')
        income=require_positive(row.get('inc_t'),f'excluded income {key}')/require_positive(row.get('inc_base'),f'excluded base income {key}')
        eps_income=require_finite(row.get('eps_income_demand'),f'excluded income elasticity {key}')
        is_food=j not in nonfood and options.demand_method in {'nutrition_anchor','nutrition_band'}
        if is_food:
            F=require_finite(nutrition_map.get(key),f'excluded nutrition food reference {key}')
            if F>0 and options.income_responsive and row.get('income_elasticity_missing',False):
                raise ResponseDataError(f'Missing independent country-commodity income coefficient: {key}')
            h=food_income_multiplier(options,income_ratio=income,population_ratio=pop,elasticity=eps_income,
                verified=bool(row.get('income_elasticity_verified') or evidence.get((r,j),{}).get('verified')),account=key) if F>0 else 1.
            Dbar=F*h;basis=options.income_input_basis if options.income_responsive else 'fixed_profile'
        else:
            # Compatibility treatment belongs to this independent nonfood
            # predictor, not to the nutrition-anchor household food equation.
            basis=row.get('nonfood_income_definition') or 'legacy_total_GDP_ratio_independent_nonfood'
            # The household-food income switch does not redefine the separate
            # nonfood predictor. Match its existing first-order GDP/population
            # reference, so changing only price form changes only curvature.
            Dbar=d0*math.exp(float(row.get('eps_pop_demand',0.))*math.log(pop)+eps_income*math.log(income))
        if Dbar>0 and row.get('demand_price_missing', False):
            raise ResponseDataError(f'Missing excluded own-price demand elasticity: {key}')
        if Dbar>0 and not is_food and row.get('income_elasticity_missing', False):
            raise ResponseDataError(f'Missing excluded nonfood income elasticity: {key}')
        if feed_reduction:
            Dbar*=1.0+max(-1.,min(1.,float(feed_reduction.get(key,0.))))
        partition=(demand_partitions or {}).get(key)
        fixed=0.
        if partition is not None:
            Dbar*=partition.ordinary_fraction;fixed=partition.fixed_quantity_t
        records.append(dict(key=key,q0=q0,demand_reference=Dbar,fixed_quantity=fixed,p0=p0,shift=shift,
                            eps_supply=es,eps_demand=ed,tax=tax_value,income_basis=basis,bounded_processing=bounded_processing))
    def values(price):
        supply=[rec['q0'] if rec['bounded_processing'] else rec['q0']*rec['shift']*((price-rec['tax'])/rec['p0'])**rec['eps_supply'] if rec['q0']>0 else 0. for rec in records]
        demand=[rec['demand_reference']*(price/rec['p0'])**rec['eps_demand']+rec['fixed_quantity'] for rec in records]
        return supply,demand
    capacities={rec['key']:rec['q0'] for rec in records if rec['bounded_processing']}
    if capacities:
        result=clear_bounded_processing_market(keys=region_keys,capacities=capacities,
            normal_supply=lambda p:{rec['key']:q for rec,q in zip(records,values(p)[0]) if not rec['bounded_processing']},
            demand=lambda p:{rec['key']:q for rec,q in zip(records,values(p)[1])},
            lower=lower,upper=upper,reference=reference_price,options=options)
        result.update(price_variable=result['price']/price_scale,records=records)
        result['diagnostics'].update(commodity=region_keys[0][1],year=region_keys[0][2],form='constant_elasticity',
            lower_price=lower,upper_price=upper,cross_price_response=False)
        return result
    def balance(price):
        qs,qd=values(price);return math.fsum(qs)-math.fsum(qd)
    lo,hi=balance(lower),balance(upper)
    monotone=any(rec['q0']>0 and rec['eps_supply']>0 or rec['demand_reference']>0 and rec['eps_demand']<0 for rec in records)
    choice='unique_monotone_bracketed_root'
    if not monotone:
        if abs(lo)>options.response_quantity_absolute_tolerance:raise ResponseDataError(f'Price-independent excluded market cannot clear: residual={lo}')
        root=require_positive(reference_price,'excluded calibrated reference price')
        if not lower<=root<=upper:raise ResponseDataError('Balanced price-independent excluded market reference lies outside configured interval')
        choice='reference_price_for_price_independent_balanced_market'
    elif lo==0:root=lower
    elif hi==0:root=upper
    elif lo*hi>0:
        raise ResponseDataError(f'Excluded CE root not bracketed for {region_keys[0][1:]} on [{lower},{upper}]: excess_supply=({lo},{hi}); no price clipping')
    else:root=brentq(balance,lower,upper,xtol=1e-12,rtol=1e-12,maxiter=200)
    supply,demand=values(root);residual=math.fsum(supply)-math.fsum(demand)
    tolerance=options.response_quantity_absolute_tolerance+options.response_relative_tolerance*max(math.fsum(supply),math.fsum(demand),1.)
    if abs(residual)>tolerance:raise ResponseDataError(f'Excluded original CE clearing residual={residual} exceeds {tolerance}')
    return dict(price=root,price_variable=root/price_scale,Qs={rec['key']:q for rec,q in zip(records,supply)},
                Qd={rec['key']:d for rec,d in zip(records,demand)},records=records,
                diagnostics=dict(commodity=region_keys[0][1],year=region_keys[0][2],form='constant_elasticity',
                    root_selection=choice,price=root,lower_price=lower,upper_price=upper,
                    lower_excess_supply=lo,upper_excess_supply=hi,clearing_residual_t=residual,tolerance_t=tolerance,
                    joint_land_trade_constraints=False,cross_price_response=False))
