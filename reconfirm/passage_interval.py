"""Conditional, paired cluster bootstrap of D on the public DARS evaluation passages."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse
import json
import numpy as np
import pandas as pd
from external_replay import external_data
from replay import COSTS, SPEEDS, TARGETS, ORDERS, effect
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from omega_inf_v4.src.predictors.quality_tournament import TournamentQualityPredictor
from src.routing.validated_budget import select_validation_lambda
from src.routing.policies import StreamBatch
from omega_inf_v4.src.controllers.horizon_pacing import run_horizon_policy

def setup(source):
    d,q,c,(tr,va,te),_=external_data(source,'DARS-DROP','canonical_group')
    pf=PromptFeaturizer(max_features=8000,svd_dim=40,ctx_svd_dim=8,random_state=202)
    f=pf.fit_transform_all(d.prompt.to_numpy()[tr]); fv,ft=[pf.transform_all(d.prompt.to_numpy()[i]) for i in (va,te)]
    model=TournamentQualityPredictor('ExtraTreesRegressor',seed=202).fit(f,q[tr])
    qv,qt=[model.predict_quality(v) for v in (fv,ft)]
    pc=c[tr].mean(axis=0); pq=q[tr].mean(axis=0)
    budgets=pc.min()+np.array(TARGETS)*(pc[pq==pq.max()].max()-pc.min())
    predictors={}
    for name in COSTS:
        alpha=10 if len(tr)<1000 else 3
        m=ExAnteRoutingPredictors(backbone=name,alpha_q=alpha,alpha_c=alpha,n_ensemble=1,random_state=202).fit(f,q[tr],c[tr])
        lambdas=[select_validation_lambda(qv,m.predict_cost(fv),c[va],b).lambda_value for b in budgets]
        predictors[name]=(m.predict_cost(ft),lambdas)
    bygroup=d.canonical_group.iloc[te].reset_index(drop=True).groupby(d.canonical_group.iloc[te].to_numpy()).indices
    return q[te],c[te],qt,ft['bicar_ctx'],pc,budgets,predictors,list(bygroup.values())

def one(rep):
    q,c,qt,ctx,pc,budgets,pred,groups=STATE
    if rep<0:
        pool=np.arange(len(q))
    else:
        rg=np.random.default_rng(700000+rep)
        pool=np.concatenate([groups[i] for i in rg.integers(len(groups), size=len(groups))])
    rows=[]
    for seed in ORDERS:
        rng=np.random.default_rng(seed)
        order=pool[np.concatenate([rng.permutation(len(pool)) for _ in range((300+len(pool)-1)//len(pool))])[:300]]
        for name,(chat,lambdas) in pred.items():
            qmat=q[order]
            stream=StreamBatch(order,np.zeros(300,dtype=bool),qmat,c[order],qt[order],chat[order],np.zeros(300),np.zeros_like(qmat),'paired_cached',0.0,0)
            for target,lam in zip(budgets,lambdas):
                for eta in SPEEDS:
                    for method,cal in [('EWMA-PM','EWMA-PM'),('identity','PD-Base')]:
                        r=run_horizon_policy(stream,ctx[order],target,int(pc.argmin()),pc,lam,cost_calibrator_name=cal,
                                             controller='pd_fixed_tuned',eta=eta,receipt_reserve=True)
                        rows.append(dict(target_b=target,eta=eta,method=method,cost=name,mean_cost=r['mean_cost'],mean_quality=r['mean_quality'],validation_feasible=True))
    e=effect(pd.DataFrame(rows),'pooled')
    return {'rep':rep,'supported':e['supported'],'D':e.get('D',np.nan)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('results',type=Path);p.add_argument('--draws',type=int,default=399);args=p.parse_args()
    STATE=setup(args.source)
    actual=json.loads((args.results/'DARS-DROP_effects.json').read_text())[-1]['D']
    assert abs(one(-1)['D']-actual)<1e-9
    with ProcessPoolExecutor(6,mp_context=get_context('fork')) as pool:
        reps=pd.DataFrame(pool.map(one,range(args.draws),chunksize=4))
    valid=reps.loc[reps.supported,'D']
    result={'observed_D':actual,'draws':len(reps),'supported':len(valid),'interval95_percentile':valid.quantile([.025,.975]).tolist(),
            'resampling':'passage clusters; fixed source fits, validation penalties and paired order seeds; sequential controller rerun'}
    reps.to_csv(args.results/'DARS-DROP_passage_bootstrap.csv',index=False)
    (args.results/'DARS-DROP_interval.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
