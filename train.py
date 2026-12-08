"""Run: python train.py authors.csv. Writes one locally trusted model bundle."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse, hashlib, re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from genetics import CALLS, encode

ROOT = Path(__file__).resolve().parent

def group_records(data, cols):
    # Union records sharing an identifier prefix or an identical unphased genotype.
    parent = list(range(len(data)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, (sample, calls) in enumerate(zip(data.rsid, data[cols].itertuples(index=False,name=None))):
        digest = hashlib.sha256(''.join(CALLS[v] for v in calls).encode()).hexdigest()
        for key in [('profile',sample.split('.')[0]), ('calls',digest)]:
            parent[root(i)] = root(seen.setdefault(key,i))
    return np.array([root(i) for i in range(len(data))])

def train(path):
    data = pd.read_csv(path,dtype=str)
    cols = [c for c in data if re.fullmatch(r'rs[0-9]+',c) and c != 'rs699']
    if not cols or not {'rsid','target'} <= set(data):
        raise ValueError('Expected the authors’ CSV with rsid, target and named genetic markers.')
    y = data.target.astype(int).to_numpy()
    if set(y) != {0,1}: raise ValueError('Expected two groups, 0 and 1.')
    groups = group_records(data,cols)
    fit, test = next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(data,y,groups))
    x, refs = encode(data.iloc[fit][cols]); xt,_ = encode(data.iloc[test][cols],refs)
    net = make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,24),alpha=.01,
            max_iter=60,random_state=42,batch_size=64))
    tree = CatBoostClassifier(iterations=180,depth=4,learning_rate=.12,verbose=False,
            thread_count=3,random_seed=42,allow_writing_files=False)
    with threadpool_limits(limits=2):
        net.fit(x,y[fit]); tree.fit(x,y[fit])
    p = net.predict_proba(xt)[:,1]; q = tree.predict_proba(xt)[:,1]
    metrics = []
    for name, scores in zip(['Neural network','CatBoost','Combined model'],[p,q,(p+q)/2]):
        pred = scores >= .5
        metrics.append(dict(name=name,accuracy=accuracy_score(y[test],pred),
                            balanced=balanced_accuracy_score(y[test],pred),
                            correct=int(sum(pred==y[test])),matrix=confusion_matrix(y[test],pred).tolist()))
    bundle = dict(cols=cols,refs=refs,net=net,tree=tree,metrics=metrics,n=len(y),
                  test=len(test),train=len(fit),groups=len(set(groups)))
    folder = ROOT/'models'; folder.mkdir(exist_ok=True)
    joblib.dump(bundle,folder/'new.tmp',compress=3); os.replace(folder/'new.tmp',folder/'study.joblib')
    # Artificial example created independently per marker. No participant row exported.
    rng=np.random.default_rng(73)
    training=data.iloc[fit]
    example={c:[rng.choice(training[c].unique())] for c in cols}
    pd.DataFrame(example).to_csv(folder/'practice.csv',index=False)
    print(metrics,len(test),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('csv'); train(parser.parse_args().csv)
