"""Rebuild the compact matrix from the verified official FusionBench training shard."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

def prepare(raw, output):
    assert sha256(raw.read_bytes()).hexdigest()=='947168399dd431022e5604a795f70808efc61bf7b7f8c794718139c588efb0f0'
    df=pd.read_parquet(raw)
    df['prompt_hash']=[sha256(p.encode('utf-8',errors='ignore')).hexdigest()[:16] for p in df['query'].astype(str)]
    df['llm']=df.llm.str.strip()
    df=df.loc[~df.llm.str.endswith('_think')].drop_duplicates(['prompt_hash','llm'],keep='first')
    fields=[('score','performance'),('cost','cost'),('in_tok','input_tokens_num'),('out_tok','output_tokens_num'),('p_in','input_price'),('p_out','output_price')]
    tables={alias:df.pivot(index='prompt_hash',columns='llm',values=src).astype(np.float64) for alias,src in fields}
    idx=tables['score'].index[np.isfinite(tables['score']).all(axis=1)&np.isfinite(tables['cost']).all(axis=1)&(tables['cost']>0).all(axis=1)]
    meta=df.drop_duplicates('prompt_hash').set_index('prompt_hash').loc[idx]
    cols={'prompt_hash':idx.to_numpy().astype(str),'prompt':meta['query'].to_numpy().astype(str),'domain':meta.task_name.str.strip().str.lower().to_numpy().astype(str)}
    for block in [('score','cost'),('in_tok','out_tok'),('p_in','p_out')]:
        for model in sorted(df.llm.unique()):
            for field in block:
                cols[f'{field}__{model}']=tables[field].loc[idx,model].to_numpy(dtype=np.float64)
    pd.DataFrame(cols).to_parquet(output,index=False,compression='snappy')
    assert sha256(output.read_bytes()).hexdigest()=='69d4e7e6a4e699f15f4e3b2d6c2335ed43038fdf75fefc642f661795588be433'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();prepare(a.raw,a.out)
