"""Apply the locked experiment to a separately prepared, provenance-checked matrix."""
from pathlib import Path
import argparse
import hashlib
import unicodedata

import numpy as np
import pandas as pd
from replay import run

def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC',str(text)).casefold().split())

def external_data(path, name, group):
    d=pd.read_parquet(path).reset_index(drop=True)
    arms=sorted(c.removeprefix('score__') for c in d if c.startswith('score__'))
    assert sorted(c.removeprefix('cost__') for c in d if c.startswith('cost__'))==arms
    assert len(arms)>=2
    q=d[['score__'+a for a in arms]].to_numpy(dtype=float)
    c=d[['cost__'+a for a in arms]].to_numpy(dtype=float)
    assert np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
    assert np.isfinite(c).all() and (c>0).all() and not d[group].isna().any()
    exposure=d['source_split'].str.lower().replace({'val':'validation','dev':'validation','valid':'validation'})
    if set(exposure)=={'train','test'}:
        groups=np.array(sorted(d.loc[exposure=='train',group].unique()))
        np.random.default_rng(101).shuffle(groups); n=round(len(groups)*.8)
        exposure=exposure.mask((exposure=='train')&d[group].isin(groups[n:]),'validation')
    assert set(exposure)=={'train','validation','test'}
    splits=[]; seen_groups=set();seen_text=set();text=d.prompt.map(normalized)
    for role in ['train','validation','test']:
        subset=d.index[(exposure==role)&~d[group].isin(seen_groups)&~text.isin(seen_text)].to_numpy()
        seen_groups.update(d.loc[subset,group]);seen_text.update(text.loc[subset])
        splits.append(subset)
    meta={'dataset':name,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'input_rows':len(d),
          'mode':'separate public benchmark; historical exposure audited separately','models':arms,
          'role_rows_before_local_group_filter':[int((exposure==s).sum()) for s in ['train','validation','test']],
          'split_rows':[len(s) for s in splits],'split_groups':[int(d.loc[s,group].nunique()) for s in splits]}
    return d,q,c,splits,meta

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--group',required=True);parser.add_argument('--name',required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    run(args.name,None,None,args.out,external_data(args.input,args.name,args.group))
