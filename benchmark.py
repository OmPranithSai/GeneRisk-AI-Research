"""Five grouped outer folds with a separate grouped validation split for tuning."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train import group_records
from genetics import CALLS

ROOT = Path(__file__).resolve().parent
NAMES = ['Majority baseline', 'GA neural network', 'CatBoost', 'Tuned ensemble']
CONFIGS = [(16, .001), (32, .001), (16, .003), (48, .0005)]
BASES = 'ACGT'

def project(x, y):
    scaler = StandardScaler().fit(x)
    standardized = scaler.transform(x)
    pca = PCA(n_components=24, svd_solver='randomized',random_state=12).fit(standardized)
    with np.errstate(invalid='ignore',divide='ignore'):
        assoc = f_classif(x,y)[0]
    top = np.argsort(np.nan_to_num(assoc,nan=-1))[-32:]
    return dict(scaler=scaler,pca=pca,top=top)

def transform(x, projection):
    standardized = projection['scaler'].transform(x)
    components = projection['pca'].transform(standardized)
    components /= np.sqrt(np.maximum(projection['pca'].explained_variance_,1e-6))
    return np.column_stack((components,standardized[:,projection['top']]))

def smote(x,y,seed):
    rng=np.random.default_rng(seed)
    counts=np.bincount(y); minority=np.argmin(counts)
    small=x[y==minority]; k=min(6,len(small))
    if k<2 or counts[0]==counts[1]:return x,y
    candidates=NearestNeighbors(n_neighbors=k).fit(small).kneighbors(small,return_distance=False)[:,1:]
    source=rng.integers(len(small),size=int(np.ptp(counts)))
    neighbour=candidates[source,rng.integers(k-1,size=len(source))]
    delta=rng.random((len(source),1)).astype(np.float32)
    return np.vstack((x,small[source]+delta*(small[neighbour]-small[source]))),np.r_[y,np.full(len(source),minority)]

def network(config,x,y):
    width,rate=config
    return MLPClassifier(hidden_layer_sizes=(width,12),learning_rate_init=rate,
                         max_iter=55,random_state=21,batch_size=96).fit(x,y)

def search_network(x,y,v,vy):
    # Two generations with parent selection, crossover and width mutation.
    scores={}
    def evaluate(config):
        m=network(config,x,y)
        p=m.predict_proba(v)[:,1]
        scores[config]=(accuracy_score(vy,p>=.5),balanced_accuracy_score(vy,p>=.5),p)
    for config in CONFIGS:evaluate(config)
    a,b=sorted(scores,key=lambda c:scores[c][:2],reverse=True)[:2]
    for child in [(a[0],b[1]),(max(8,b[0]//2+4),a[1])]:
        if child not in scores:evaluate(child)
    best=max(scores,key=lambda c:scores[c][:2])
    return best,scores[best][2]

def tree(x,y):
    return CatBoostClassifier(iterations=125,depth=4,learning_rate=.08,random_seed=42,
        thread_count=2,allow_writing_files=False,verbose=False).fit(x,y)

def metrics(y,p):
    cls=p>=.5
    return dict(accuracy=float(accuracy_score(y,cls)),balanced=float(balanced_accuracy_score(y,cls)),
                correct=int((y==cls).sum()),matrix=confusion_matrix(y,cls,labels=[0,1]).tolist())

def run(path):
    raw=pd.read_csv(path,dtype=str)
    cols=[c for c in raw if c.startswith('rs') and c[2:].isdigit() and c!='rs699']
    y=raw.target.astype(int).to_numpy()
    groups=group_records(raw,cols)
    # Encode each unique call reversibly, then look up dosage in each training fold.
    vocabulary=sorted(CALLS)
    codes=raw[cols].apply(lambda s:s.map({v:i for i,v in enumerate(vocabulary)})).to_numpy(dtype=np.uint8)
    lookup=np.array([[v.count(r) for v in vocabulary] for r in BASES],dtype=np.float32)
    def inputs(fit,other):
        # Choose a reference base observed in the fitting set for each marker.
        base_ids=np.array([min(BASES.index(min(vocabulary[k])) for k in np.unique(codes[fit,j])) for j in range(len(cols))])
        return (lookup[base_ids,codes[fit]],lookup[base_ids,codes[other]], [BASES[k] for k in base_ids])
    folds=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    report=[]; actuals=[]; predictions=[]
    for fold,(fit,test) in enumerate(folds.split(codes,y,groups),1):
        inside,valid=next(StratifiedGroupKFold(4,shuffle=True,random_state=71).split(codes[fit],y[fit],groups[fit]))
        inner,val=fit[inside],fit[valid]
        assert not set(groups[inner])&set(groups[val]) and not set(groups[fit])&set(groups[test])
        x,v,_=inputs(inner,val);pr=project(x,y[inner]);z=transform(x,pr);vz=transform(v,pr)
        sx,sy=smote(z,y[inner],42); cfg,n=search_network(sx,sy,vz,y[val])
        c=tree(z,y[inner]).predict_proba(vz)[:,1];prior=float(y[inner].mean())
        # Fixed grid; use accuracy first, balanced accuracy to break ties.
        candidates=[(w,sh) for w in (0,.25,.5,.75,1) for sh in (0,.25,.5,.75)]
        def score(pair):
            w,sh=pair
            guess=(1-sh)*(w*n+(1-w)*c)+sh*prior >= .5
            return accuracy_score(y[val],guess),balanced_accuracy_score(y[val],guess)
        w,sh=max(candidates,key=score)
        x,t,refs=inputs(fit,test);pr=project(x,y[fit]);z=transform(x,pr);tz=transform(t,pr)
        sx,sy=smote(z,y[fit],42);net=network(cfg,sx,sy);cat=tree(z,y[fit])
        n=net.predict_proba(tz)[:,1];c=cat.predict_proba(tz)[:,1];prior=float(y[fit].mean())
        scores=np.column_stack((np.full(len(test),prior),n,c,(1-sh)*(w*n+(1-w)*c)+sh*prior))
        actuals.extend(y[test]);predictions.extend(scores)
        report.append(dict(fold=fold,size=len(test),config=cfg,weight=w,shrink=sh,
                    metrics={k:metrics(y[test],scores[:,i]) for i,k in enumerate(NAMES)}))
        if fold==1:
            # One preselected deployable fold, kept separate from the aggregate CV report.
            deployed=dict(cols=cols,refs=refs,projection=pr,net=net,cat=cat,prior=prior,w=w,sh=sh)
        print('Completed fold',fold, flush=True)
    p=np.array(predictions); labels=np.array(actuals)
    study=dict(folds=report,records=len(labels),source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              overall={k:metrics(labels,p[:,i]) for i,k in enumerate(NAMES)})
    dest=ROOT/'models'
    deployed['report']=study
    joblib.dump(deployed,dest/'benchmark.tmp',compress=3);os.replace(dest/'benchmark.tmp',dest/'benchmark.joblib')
    (dest/'benchmark.json').write_text(json.dumps(study,indent=2))
    print(study['overall'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('csv')
    with threadpool_limits(limits=2),warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=ConvergenceWarning)
        run(parser.parse_args().csv)
