"""Execute the frozen WinoGrande and FusionBench controlled replays."""
import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from omega_inf_v4.experiments.validated_replay import evaluate_cached_pair
from omega_inf_v4.src.predictors.quality_tournament import TournamentQualityPredictor

WINO = ('omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet','8f25af2fc97cd9aec468e41098ca4e0a4e4b64c34a2bb9dba7ff8cdedaab2d53')
FUSION = ('path_b/data/fusionbench_partial_test_compact.parquet','1571eb595d975a24df1371391b31d7058f7be1f280f0e35847d51e7b180e2371')
THINK = 'omega_inf_v2/data/fusionbench_think_test_compact.parquet'
SOURCE_HASH = '268d666fdf796b0d43ec17b8594a26d4ff96efb2a8e4a23d020d1e43e58cb51f'
COSTS = ['ridge_dense', 'hgb']
ORDERS = [1701, 1702]
TARGETS = [.1,.2,.5]
SPEEDS = [.020,.005]

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def stem(text, wino):
    if wino:
        if 'Cloze Sentence:' not in text or 'Options:' not in text:
            raise ValueError('Unexpected cloze prompt')
        text = text.split('Cloze Sentence:')[1].split('Options:')[0]
    text = re.sub(r"\s*let['’]s think step by step\.?\s*$", '', text, flags=re.I)
    return ' '.join(text.lower().split())[:120]

def panel_data(name, repo, source):
    wino = name == 'WinoGrande'
    rel, wanted = WINO if wino else FUSION
    path = repo/rel
    assert digest(path.read_bytes()) == wanted
    data = pd.read_parquet(path).reset_index(drop=True)
    raw = len(data)
    meta = {'dataset':name, 'input_rows':raw, 'input_sha256':wanted}
    if not wino:
        think_file=repo/THINK
        assert digest(think_file.read_bytes()).startswith('39724718091ec107')
        other = {stem(s,False) for s in pd.read_parquet(think_file,columns=['prompt']).prompt}
        data = data[~data.prompt.map(lambda s: stem(s,False) in other)].copy()
        meta['excluded_think_stem_rows']=raw-len(data)
    data['partition']='target'
    if not wino and source:
        compact_hash=digest(source.read_bytes())
        if compact_hash != SOURCE_HASH:
            raw_source=source.with_name('fusionbench_train_official.parquet')
            assert compact_hash=='69d4e7e6a4e699f15f4e3b2d6c2335ed43038fdf75fefc642f661795588be433'
            assert digest(raw_source.read_bytes())=='947168399dd431022e5604a795f70808efc61bf7b7f8c794718139c588efb0f0'
        meta['train_compact_sha256']=compact_hash
        src=pd.read_parquet(source)
        assert set(c for c in src if c.startswith(('score__','cost__'))) == set(c for c in data if c.startswith(('score__','cost__')))
        data=pd.concat([src.assign(partition='source'),data],ignore_index=True)
    arms=sorted(c.removeprefix('score__') for c in data if c.startswith('score__'))
    qc=['score__'+a for a in arms]; cc=['cost__'+a for a in arms]
    keep=np.isfinite(data[qc+cc]).all(axis=1)&(data[cc]>0).all(axis=1)
    meta['excluded_incomplete_or_nonpositive']=int((~keep).sum())
    data=data.loc[keep].reset_index(drop=True)
    data['stem']=data.prompt.map(lambda s: stem(s,wino))
    rng=np.random.default_rng(101)
    if wino:
        keys=data.prompt_hash.unique().copy();rng.shuffle(keys)
        n=len(keys); half=round(n*.5); train=round(half*.8); dev=round(n*.25)
        masks=[data.prompt_hash.isin(k) for k in [keys[:train],keys[train:half],keys[half+dev:]]]
        meta['mode']='previously exposed held25'
    elif source:
        keys=np.array(sorted(set(data.loc[data.partition=='source','stem'])));rng.shuffle(keys)
        train=round(len(keys)*.8)
        masks=[(data.partition=='source') & data.stem.isin(g) for g in [keys[:train],keys[train:]]]+[data.partition=='target']
        meta['mode']='pinned official train to partial_test'
    else:
        keys=np.array(sorted(set(data.stem)));rng.shuffle(keys)
        train=round(len(keys)*.50);val=round(len(keys)*.15)
        masks=[data.stem.isin(g) for g in [keys[:train],keys[train:train+val],keys[train+val:]]]
        meta['mode']='within previously exposed PartialTest, grouped split'
    splits=[]; used=set()
    for mask in masks:
        sub=data.loc[mask & ~data.stem.isin(used)]
        splits.append(sub.index.to_numpy());used.update(sub.stem)
    assert all(len(ids)>0 for ids in splits)
    groups=[set(data.stem.iloc[ids]) for ids in splits]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    meta['removed_cross_role_rows']=[int(m.sum())-len(v) for m,v in zip(masks,splits)]
    meta['split_rows']=[len(g) for g in splits];meta['split_stems']=[len(g) for g in groups]
    meta['models']=arms
    q=data[qc].to_numpy(dtype=float); assert np.all((q>=0)&(q<=1))
    c=data[cc].to_numpy(dtype=float)*(1 if wino else 1e-6)
    return data,q,c,splits,meta

def run(name,repo,source,out,prepared=None):
    data,q,c,(tr,va,te),meta=prepared if prepared is not None else panel_data(name,repo,source)
    if len(tr)==0 or len(va)==0 or len(te)==0:
        raise ValueError('Empty source training, validation or testing group')
    pf=PromptFeaturizer(max_features=8000,svd_dim=40,ctx_svd_dim=8,random_state=202)
    ftr=pf.fit_transform_all(data.prompt.to_numpy()[tr])
    fv,ft=[pf.transform_all(data.prompt.to_numpy()[v]) for v in (va,te)]
    qm=TournamentQualityPredictor('ExtraTreesRegressor',seed=202).fit(ftr,q[tr])
    qv,qt=[qm.predict_quality(f) for f in (fv,ft)]
    meta['fixed_quality_sha256']=digest(qv.tobytes()+qt.tobytes())
    pc=c[tr].mean(axis=0); pq=q[tr].mean(axis=0); upper=pc[pq==pq.max()].max()
    if upper<=pc.min():
        (out/(name+'_meta.json')).write_text(json.dumps(meta,indent=2))
        (out/(name+'_effects.json')).write_text(json.dumps([{'order':'pooled','supported':False,'reason':'zero width training anchor interval'}],indent=2))
        print(name, 'zero width training anchor interval', flush=True)
        return
    budgets=pc.min()+np.array(TARGETS)*(upper-pc.min())
    train_alpha=10 if len(tr)<1000 else 3
    rows=[];choices=[];order_hashes={}
    for cost in COSTS:
        model=ExAnteRoutingPredictors(backbone=cost,alpha_q=train_alpha,alpha_c=train_alpha,n_ensemble=1,random_state=202).fit(ftr,q[tr],c[tr])
        cv,ct=[model.predict_cost(f) for f in (fv,ft)]
        for seed in ORDERS:
            rng=np.random.default_rng(seed)
            order=np.concatenate([rng.permutation(len(te)) for _ in range((300+len(te)-1)//len(te))])[:300]
            order_hashes[seed]=digest(order.tobytes())
            for eta in SPEEDS:
                records=evaluate_cached_pair(q_val=qv,cost_val_estimate=cv,cost_val_real=c[va],
                    q_eval_estimate=qt,cost_eval_estimate=ct,q_eval_real=q[te],cost_eval_real=c[te],
                    context=ft['bicar_ctx'],prior_cost=pc,target_budgets=budgets,order=order,eta=eta)
                for record in records:
                    row=dict(dataset=name,cost=cost,seed=seed,eta=eta,**record)
                    chosen=row.pop('chosen',None)
                    if chosen is not None:
                        chosen=np.asarray(chosen)
                        scores=q[te[order],chosen]; paid=c[te[order],chosen]
                        assert np.isclose(row['mean_quality'],scores.mean()) and np.isclose(row['mean_cost'],paid.mean(),rtol=1e-10,atol=1e-14)
                        choices.append((cost,seed,eta,record['method'],record['target_b'],digest(chosen.tobytes())))
                    rows.append(row)
    meta['order_hashes']=order_hashes
    frame=pd.DataFrame(rows)
    stats=[effect(frame[frame.seed==s],s) for s in ORDERS]+[effect(frame,'pooled')]
    (out/(name+'_meta.json')).write_text(json.dumps(meta,indent=2))
    pd.DataFrame(choices,columns=['cost','order','eta','method','budget','chosen_sha256']).to_csv(out/(name+'_routes.csv'),index=False)
    frame.to_csv(out/(name+'_replays.csv'),index=False)
    (out/(name+'_effects.json')).write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(name,meta['split_rows'],meta.get('split_stems',meta.get('split_groups')),stats,flush=True)

def effect(frame,order):
    curves={}
    for k,g in frame.groupby(['cost','eta','method']):
        agg=g[g.validation_feasible].groupby('target_b')[['mean_cost','mean_quality']].mean()
        a=agg.groupby('mean_cost').mean_quality.max().sort_index()
        if len(a)<2: return {'order':order,'supported':False,'reason':'fewer than two feasible distinct spend knots'}
        curves[k]=a
    if len(curves)!=8: return {'order':order,'supported':False,'reason':'missing arm'}
    low=max(a.index.min() for a in curves.values());high=min(a.index.max() for a in curves.values())
    if high-low<1e-12: return {'order':order,'supported':False,'reason':'no shared spend interval'}
    knots=np.unique([low,high]+[k for a in curves.values() for k in a.index if low<k<high])
    val={k:100*np.average(np.interp((knots[:-1]+knots[1:])/2,a.index,a.values),weights=np.diff(knots)) for k,a in curves.items()}
    res={'order':order,'supported':True,'low':low,'high':high}
    for cost in COSTS:
        fast,slow=[val[cost,s,'EWMA-PM']-val[cost,s,'identity'] for s in SPEEDS]
        res[cost]={'fast':fast,'slow':slow,'interaction':slow-fast}
    res['D']=res['ridge_dense']['interaction']-res['hgb']['interaction']
    return res

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--panel',choices=['WinoGrande','FusionBench'],required=True);ap.add_argument('--fusion-source',type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    run(args.panel,args.repo,args.fusion_source,args.out)
