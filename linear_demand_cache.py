"""Exact baseline-relative updates for supported first-order demand rows.

All other equations, inputs and structural choices must remain unchanged.
Unsupported dependencies request a fresh model before changing any row.
"""
from copy import deepcopy
import math


class DemandRebuildRequired(ValueError):
    pass


def plan_demand_updates(model, *, population=None, income=None):
    from model_response import resolve_model_options
    cache=model._nzf_cache;options=resolve_model_options(resolved=cache['response_options'])
    if cache.get('processing_feed_state'):
        raise DemandRebuildRequired('Processing feed priority must be reoptimized on a fresh model')
    if options.uses_native_solver or options.demand_method not in {'elasticity','nutrition_anchor'}:
        raise DemandRebuildRequired('Demand mode requires a fresh model for population/income updates')
    reference=cache.get('demand_update_reference')
    if reference is None:
        candidates=cache.get('demand_update_candidates')
        if candidates is None:
            raise DemandRebuildRequired('Demand cache predates complete row metadata; rebuild')
        prices={v.index for key,v in cache['Pc'].items() if key[-1]>cache['hist_end_year']}
        prices.update(rec['price'].index for rec in cache.get('armington_ces',{}).get('records',{}).values())
        reference={}
        for key,metadata in candidates.items():
            con=cache['constr_demand'][key];row=model.getRow(con)
            reference[key]={**deepcopy(metadata),'constraint':con,
                'rhs':float(con.RHS),'alpha_d':float(cache['alpha_d'][key]),'terms':[(row.getVar(i),float(row.getCoeff(i))) for i in range(row.size()) if row.getVar(i).index in prices],
                'reference_account':deepcopy(cache['response_equations'].reference_accounts.get(('demand',*key),{})),
                'food_reference':cache.get('response_food_reference',{}).get(key),
                'food_income':cache.get('response_food_income',{}).get(key,1.),
                'food_base_prices':cache.get('response_food_base_prices',{}).get(key)}
    known=set(cache['regions'])
    for name,mapping in [('population',population),('income',income)]:
        if mapping is not None:
            if set(mapping)-known:raise DemandRebuildRequired(f'Unknown {name} regions: {set(mapping)-known}')
            if any(not math.isfinite(float(v)) or float(v)<=0 for v in mapping.values()):
                raise DemandRebuildRequired(f'{name} factors must be finite and positive; otherwise rebuild')
    # None preserves the previous group's shock; {} explicitly resets it.
    prior=cache.get('demand_update_factors',{'population':{},'income':{}})
    pop=dict(prior['population'] if population is None else population)
    inc=dict(prior['income'] if income is None else income)
    threshold=float(cache.get('sample_update_eligibility',{}).get('demand_coefficient_threshold',1e-6/float(cache['qty_scale'])))
    updates=[]
    for key,base in reference.items():
        country,commodity,year=key;p=float(pop.get(country,1.));i=float(inc.get(country,1.))
        if base['population']*p < 1e-6 or base['income']*i < 1e-6:
            raise DemandRebuildRequired('Demand driver crosses builder minimum; rebuild exact clamped response')
        if options.demand_method=='nutrition_anchor':
            # A changed population also changes the external food profile and
            # nutrition requirement. That complete dependency chain rebuilds.
            if p!=1.:raise DemandRebuildRequired('Nutrition profile population changed; rebuild profile, nutrition and trade bounds')
            if i!=1. and cache.get('sample_update_eligibility',{}).get('trade_cap_enabled'):
                raise DemandRebuildRequired('Income-sensitive nutrition trade caps require a fresh model')
        factor=p**float(cache['eps_pop'].get(key,0.))*i**float(cache['eps_inc'].get(key,0.))
        if not math.isfinite(factor) or factor<=0:
            raise DemandRebuildRequired('Population/income response is outside the finite positive update domain')
        if any((abs(value)<threshold)!=(abs(value*factor)<threshold) for value in base['raw_coefficients']):
            raise DemandRebuildRequired('Demand coefficient crosses the builder filtering threshold; rebuild exact row structure')
        fixed=base['rhs']-base['price_rhs']
        updates.append((key,base,fixed+base['price_rhs']*factor,factor,p,i))
    return {'reference':reference,'updates':updates,'population':pop,'income':inc}


def apply_demand_updates(model, plan):
    cache=model._nzf_cache
    for key,base,rhs,factor,pop,inc in plan['updates']:
        con=base['constraint'];con.RHS=rhs
        for variable,coefficient in base['terms']:
            model.chgCoeff(con,variable,coefficient*factor)
        cache['alpha_d'][key]=base['alpha_d']+base['price_rhs']*(factor-1.)
        cache['idx'][key]['pop_t']=base['population']*pop
        cache['idx'][key]['inc_t']=base['income']*inc
        account=deepcopy(base['reference_account'])
        if 'price_response_reference' in account:account['price_response_reference']*=factor
        account['population_ratio']=base['reference_account'].get('population_ratio',1.)*pop
        account['raw_gdp_ratio']=base['reference_account'].get('raw_gdp_ratio',1.)*inc
        cache['response_equations'].reference_accounts[('demand',*key)]=account
        if base['food_reference'] is not None and account.get('response_kind')=='food':
            cache['response_food_income'][key]=base['food_income']*factor
            cache['response_food_base_prices'][key]=base['food_base_prices']*factor
            account['food_income_multiplier']=cache['response_food_income'][key]
            account['food_reference_at_base_prices']=cache['response_food_base_prices'][key]
    cache['demand_update_reference']=plan['reference']
    cache['demand_update_factors']={'population':plan['population'],'income':plan['income']}


class LinearDemandReuse:
    """Process-local, explicitly owned FO demand cache; never serialized.

    Pass the same session to ``solve_linear_regional(model_reuse=session)``.
    Results' ``model`` is borrowed until the next call/close. Every solve still
    traverses the ordinary optimizer, physical checks and result extraction.
    Unsupported changes rebuild and record the reason, including yield/EF.
    """
    def __init__(self):
        self.model=None
        self.signature=None
        self.baseline_drivers={}
        self.events=[]
        self._last_status=None

    def close(self):
        if self.model is not None:self.model.dispose()
        self.model=None;self.signature=None;self._last_status=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    @staticmethod
    def _signature(kwargs,regional_aggregation):
        import hashlib,pickle
        from pathlib import Path
        from response_data_provenance import response_input_signature,_file_sha256
        omitted={'population_by_country_year','income_mult_by_country_year','output_dir','gurobi_log_path'}
        values={k:v for k,v in kwargs.items() if k not in omitted}
        files={}
        for key,value in values.items():
            if isinstance(value,(str,Path)) and ('path' in key or 'xlsx' in key):
                path=Path(value)
                if path.is_file():
                    stat=path.stat()
                    files[key]=_file_sha256(str(path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        return hashlib.sha256(pickle.dumps((values,files,response_input_signature(),bool(regional_aggregation)),protocol=5)).hexdigest()

    def _multipliers(self,name,current,kwargs):
        original=self.baseline_drivers[name]
        if set(original)!=set(current):raise DemandRebuildRequired(f'{name} coverage changed')
        hist=int(kwargs.get('hist_end_year',2020));factors={}
        for key,base in original.items():
            country,year=key;value=current[key]
            if int(year)<=hist:
                if value!=base:raise DemandRebuildRequired(f'{name} historical calibration changed')
                continue
            if not math.isfinite(float(base)) or float(base)<1e-6 or not math.isfinite(float(value)) or float(value)<1e-6:
                raise DemandRebuildRequired(f'{name} crosses the finite builder driver range')
            factor=float(value)/float(base)
            if country in factors and factors[country]!=factor:
                raise DemandRebuildRequired(f'{name} varies across future years')
            factors[country]=factor
        return factors

    def build(self,builder,kwargs,*,regional_aggregation=False):
        import gurobipy as gp
        from model_response import resolve_model_options
        from types import SimpleNamespace
        from S3_0_ds_linear_regional import apply_linear_sample_updates
        options=resolve_model_options(resolved=kwargs['response_options'])
        signature=self._signature(kwargs,regional_aggregation)
        reason='first_build'
        unsupported=(options.uses_native_solver or options.demand_method not in {'elasticity','nutrition_anchor'}
            or regional_aggregation or kwargs.get('enable_output_diagnostics',False)
            or str(kwargs.get('market_clearing_mode') or 'country_trade').strip().lower() in {'regional','region','armington','regional_armington'}
            or bool(self.model is not None and self.model._nzf_cache.get('armington_ces',{}).get('records'))
            or len([y for y in kwargs['years'] if y>kwargs.get('hist_end_year',2020)])!=1)
        if unsupported:reason='unsupported_response_structure'
        elif self.model is not None and self.signature==signature and self._last_status==gp.GRB.OPTIMAL:
            try:
                population=self._multipliers('population_by_country_year',kwargs.get('population_by_country_year') or {},kwargs)
                income=self._multipliers('income_mult_by_country_year',kwargs.get('income_mult_by_country_year') or {},kwargs)
                # Plan everything before changing bounds, rows, or selection pins.
                plan_demand_updates(self.model,population=population,income=income)
                basis=None
                try:
                    basis=({v.VarName:int(v.VBasis) for v in self.model.getVars()},
                           {c.ConstrName:int(c.CBasis) for c in self.model.getConstrs()})
                except gp.GurobiError:pass
                apply_linear_sample_updates(SimpleNamespace(model=self.model,**self.model._nzf_cache),
                    pop_mult_by_region=population,income_mult_by_region=income)
                lex=[c for c in self.model.getConstrs() if c.ConstrName=='lexicographic_slack_fix']
                if lex:self.model.remove(lex)
                self.model.setObjective(self.model._nzf_cache['objective_single_stage'],gp.GRB.MINIMIZE)
                self.model._nzf_cache['output_dir']=kwargs.get('output_dir')
                self.model.Params.LogFile=kwargs.get('gurobi_log_path') or ''
                self.model.update()
                warm=False
                if basis is not None:
                    vs,cs=self.model.getVars(),self.model.getConstrs()
                    if all(v.VarName in basis[0] for v in vs) and all(c.ConstrName in basis[1] for c in cs):
                        self.model.setAttr('VBasis',vs,[basis[0][v.VarName] for v in vs])
                        self.model.setAttr('CBasis',cs,[basis[1][c.ConstrName] for c in cs])
                        self.model.Params.LPWarmStart=2;warm=True
                event={'fresh_model':False,'reason':'exact_first_order_demand_update','basis_restored':warm}
                self.events.append(event);self.model._nzf_cache['model_reuse_event']=event
                self._last_status=None
                return self.model
            except DemandRebuildRequired as exc:reason=str(exc)
        elif self.model is not None:
            reason='structural_input_or_file_changed' if self.signature!=signature else 'previous_solve_not_optimal'
        self.close()
        model=builder(**kwargs)
        self.model=model;self.signature=signature
        self.baseline_drivers={name:deepcopy(kwargs.get(name) or {}) for name in ('population_by_country_year','income_mult_by_country_year')}
        event={'fresh_model':True,'reason':reason,'basis_restored':False}
        self.events.append(event);model._nzf_cache['model_reuse_event']=event
        return model

    def solved(self,model,status):
        if model is self.model:self._last_status=status
