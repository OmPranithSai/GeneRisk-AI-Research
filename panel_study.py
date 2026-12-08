"""Fetch public Phase 3 calls and evaluate genetic-group prediction across populations."""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from benchmark import search_network, network, smote

ROOT = Path(__file__).resolve().parent
MARKERS = ['rs5051','rs5050','rs4762','rs7079','rs2004776','rs2493132','rs2493137','rs2148582']
PANEL_URL = 'https://1000genomes.s3.amazonaws.com/release/20130502/integrated_call_samples_v3.20130502.ALL.panel'
TARGET = 'rs699'

def fetch(folder, name, url):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/name
    if not path.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=45) as response:
                    data=response.read()
                tmp=path.with_suffix('.part')
                tmp.write_bytes(data)
                os.replace(tmp,path)
                break
            except OSError:
                if attempt==2:raise
                time.sleep(2)
    return path

def load(folder):
    panel=pd.read_csv(fetch(folder,'populations.tsv',PANEL_URL),sep='\t',index_col='sample')
    calls={}; meta={}
    for marker in [TARGET]+MARKERS:
        url=f'https://rest.ensembl.org/variation/human/{marker}?genotypes=1;content-type=application/json'
        record=json.loads(fetch(folder,marker+'.json',url).read_bytes())
        m=next(m for m in record['mappings'] if m['assembly_name']=='GRCh38' and m['seq_region_name']=='1')
        if m['strand']!=1 or record['name']!=marker or m['start']!=m['end']:
            raise ValueError(f'Unexpected mapping for {marker}')
        series={}
        for row in record['genotypes']:
            if not row['sample'].startswith('1000GENOMES:phase_3:'):continue
            sample=row['sample'].split(':')[-1]
            if sample not in panel.index:continue
            value=row['genotype'].replace('|','').replace('/','')
            if len(value)!=2 or not set(value)<=set('ACGT'):continue
            call=''.join(sorted(value))
            if sample in series and series[sample]!=call:raise ValueError('Conflicting calls')
            series[sample]=call
        calls[marker]=pd.Series(series)
        meta[marker]={'position':m['start'],'alleles':sorted(set(''.join(series.values())))}
    frame=panel[['super_pop']].join(pd.DataFrame(calls)).dropna()
    for k in MARKERS:
        if len(meta[k]['alleles'])!=2 or meta[k]['position']==meta[TARGET]['position']:
            raise ValueError(f'Invalid predictor {k}')
    if set(meta[TARGET]['alleles'])!={'A','G'}:raise ValueError('Unexpected target alleles')
    x=np.column_stack([frame[k].str.count(meta[k]['alleles'][1]) for k in MARKERS])
    y=(frame[TARGET]!='AA').astype(int).to_numpy()
    return x,y,frame.super_pop.to_numpy(),meta,len(panel)

def boosted(x,y):
    return CatBoostClassifier(iterations=160,depth=4,learning_rate=.1,verbose=False,
        random_seed=73,thread_count=2,allow_writing_files=False).fit(x,y)

def metrics(y,guess):
    return dict(correct=int(np.sum(y==guess)),accuracy=float(accuracy_score(y,guess)),
                balanced=float(balanced_accuracy_score(y,guess)),
                matrix=confusion_matrix(y,guess,labels=[0,1]).tolist())

def run(folder):
    x,y,pop,meta,total=load(folder)
    outputs={k:np.zeros(len(y),int) for k in ['Majority','Single marker (rs5051)','GA neural network','Eight-marker CatBoost']}
    folds=[]
    for p in sorted(set(pop)):
        tr=np.flatnonzero(pop!=p);te=np.flatnonzero(pop==p)
        inner,val=train_test_split(tr,test_size=.25,stratify=y[tr],random_state=73)
        xx,yy=smote(x[inner].astype('float32'),y[inner],73)
        conf,_=search_network(xx,yy,x[val],y[val])
        xx,yy=smote(x[tr].astype('float32'),y[tr],73)
        n=network(conf,xx,yy); b=boosted(x[tr],y[tr])
        prior=int(y[tr].mean()>=.5)
        rules=[int(y[tr][x[tr,0]==v].mean()>=.5) if np.any(x[tr,0]==v) else prior for v in range(3)]
        values=[prior,np.take(rules,x[te,0]),n.predict(x[te]),b.predict(x[te]).ravel()]
        for a,guess in zip(outputs.values(),values):a[te]=guess
        folds.append(dict(population=p,n=len(te),metrics={k:metrics(y[te],v[te]) for k,v in outputs.items()}))
    overall={k:metrics(y,v) for k,v in outputs.items()}
    report=dict(eligible=total,n=len(y),folds=folds,overall=overall,meta=meta,markers=MARKERS)
    # Evaluate all folds first, then fit the fixed live model on the full research panel.
    bundle=dict(model=boosted(x,y),report=report)
    dest=ROOT/'models'
    dest.mkdir(exist_ok=True)
    joblib.dump(bundle,dest/'local-panel.tmp',compress=3)
    os.replace(dest/'local-panel.tmp',dest/'local-panel.joblib')
    (dest/'local-panel.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(overall),len(y))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path)
    with threadpool_limits(limits=2):run(p.parse_args().cache)
