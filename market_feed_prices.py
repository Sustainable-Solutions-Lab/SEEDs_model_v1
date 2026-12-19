"""Baseline-neutral purchased-feed price feedback for calibrated livestock supply.

At the reviewed future recipe, only changes from reference feed prices are
charged. Existing feed cross-price proxies are explicitly replaced upstream;
the entry check rejects any remaining overlap. Recipe calibration itself is not an unrequested productivity shock.
A tonne of physical feed costs CES unit cost divided by physical mass per CES
unit. This differs from the CES index price when the world source mix changes.

This is an explicit static net-return specification, not an estimated new feed
elasticity or a reproduction of Aglink-Cosimo. Feed-price/production coupling is
supported by OECD Aglink-Cosimo documentation, AGR/CA/APM(2006)16/FINAL, para 31.
"""
from pathlib import Path
import math
import gurobipy as gp
import pandas as pd
from model_response import residual_record


def attach_market_feed_prices(model, state, *, ces, feed_coefficients,
                              price_reference, relative_price, response_records,
                              output_dir=None, currency_per_quote=None):
    """Use the exact B04 wet-feed tonnes per product tonne already in demand."""
    model.update()
    supply = {r['key']:r for r in response_records if r['kind']=='supply'}
    entries=[]; skipped=[]
    for (region,feed,animal,year),coefficient in feed_coefficients.items():
        coefficient=float(coefficient); key=(region,animal,year); source=(region,feed,year)
        if not math.isfinite(coefficient) or coefficient<0.:
            raise ValueError(f'Invalid physical feed coefficient: {(source,key,coefficient)}')
        if coefficient==0.:continue
        if key not in state['resource_costs']:
            skipped.append(dict(region=region,feed=feed,animal=animal,year=year,
                reason='no_active_price_responsive_supply'));continue
        if source not in ces['records']:
            raise ValueError(f'Feed purchase has no CES market: {source}')
        if supply[key]['cross'].get(feed,0.)!=0.:
            raise ValueError(f'Explicit feed cost and existing feed cross-price response would overlap: {(key,feed)}')
        rec=ces['records'][source]; account=rec['account']
        if account.domestic_price!=account.import_price:
            raise ValueError(f'Physical-feed benchmark requires the reviewed common source-price reference: {source}')
        if currency_per_quote is None:
            factor=float(price_reference[feed]) if relative_price else 1.
            output_factor=float(price_reference[animal]) if relative_price else 1.
        else:
            factor,output_factor=currency_per_quote[feed],currency_per_quote[animal]
        if not all(math.isfinite(v) and v>0. for v in (factor,output_factor)):
            raise ValueError(f'Invalid feed/output price units: {(source,key)}')
        entries.append((key,source,coefficient,factor/output_factor,account.price))
    feed_prices={}
    for source in sorted({entry[1] for entry in entries}):
        rec=ces['records'][source]; account=rec['account']
        mass=rec['source_pool']['mass'];pdvar=rec['pd'];pmvar=rec['pm']
        lower=min(float(pdvar.LB),float(pmvar.LB)/float(mass.UB))
        upper=max(float(pdvar.UB),float(pmvar.UB)/float(mass.LB))
        price=model.addVar(lb=lower,ub=upper,name=f'PhysicalFeedPrice{source}')
        hd,hi=rec['domestic_hicks_factor'],rec['import_hicks_factor']
        physical_mass=hd+hi*mass
        model.addGenConstrNL(price,rec['price']/physical_mass,name=f'physical_feed_price{source}')
        feed_prices[source]=dict(variable=price,record=rec,reference=account.price)
    costs={}; terms={}
    for key,source,coefficient,conversion,reference in entries:
        if key not in terms:terms[key]=[]
        terms[key].append((source,coefficient,conversion,reference))
    for key,items in terms.items():
        expression=gp.quicksum(coefficient*conversion*(feed_prices[source]['variable']-reference)
                              for source,coefficient,conversion,reference in items)
        delta=model.addVar(lb=-gp.GRB.INFINITY,name=f'MarketFeedCostDelta{key}')
        model.addConstr(delta==expression,name=f'market_feed_cost_delta{key}')
        row=model.getConstrByName(f'net_resource_return{key}')
        if row is None:raise ValueError(f'Producer net-return equation missing: {key}')
        # Ps - Pc + resource_cost - quota_credit + feed_cost_delta = 0.
        model.chgCoeff(row,delta,1.)
        costs[key]=dict(variable=delta,terms=items)
    state.update(market_feed_price_feedback='physical_price_change',physical_feed_prices=feed_prices,
                 market_feed_costs=costs)
    if output_dir:
        dest=Path(output_dir)/'Diagnostics';dest.mkdir(parents=True,exist_ok=True)
        pd.DataFrame([dict(region=k[0],livestock=k[1],year=k[2],feed=s[1],
            wet_feed_t_per_product_t=c,feed_to_product_price_unit=f,reference_feed_price=p,
            specification='future_recipe_fixed_at_reference_prices_then_price_changes_only')
            for k,s,c,f,p in entries]).to_csv(dest/'market_feed_price_links.csv',index=False)
        pd.DataFrame(skipped,columns=['region','feed','animal','year','reason']).to_csv(
            dest/'market_feed_price_unresponsive_accounts.csv',index=False)
    model.update()


def audit_market_feed_prices(state,options):
    """Independently re-evaluate source expenditures per physical feed tonne."""
    rows=[];prices={}
    for source,entry in state['physical_feed_prices'].items():
        rec=entry['record'];cost,hd,hi=rec['account'].hicks(float(rec['pd'].X),float(rec['pm'].X))
        price=cost/(hd+hi*float(rec['source_pool']['mass'].X));prices[source]=price
        rows.append(residual_record(float(entry['variable'].X),price,unit='price',options=options,
            account=source,equation='physical_market_feed_price'))
    for key,entry in state['market_feed_costs'].items():
        expected=math.fsum(c*f*(prices[s]-p) for s,c,f,p in entry['terms'])
        rows.append(residual_record(float(entry['variable'].X),expected,unit='price',options=options,
            account=key,equation='market_feed_price_change_cost'))
    return rows
