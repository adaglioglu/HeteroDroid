"""Portable fixed HeteroDroid evaluator derived from the archived D1.02 execution.

The estimator, OOF stacking, checkpointing, metrics and threshold are preserved.
Only data locations, released manifest fields, and input/configuration checks are adapted.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import argparse, hashlib, json, time, sys, warnings
import numpy as np
import pandas as pd
import sklearn
# XGBoost is imported lazily; data-only checks do not require it.
xgb = None
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9984075dbae0e95e452e2cd1023e4f7f22d8084b3addb53c1ba7a83cf1e5c150"
CONFIG_HASH = "76eed4e9211f5dbe0f16934cfbf9890179e0c65ee39d3fe67604e3cab0fe2735"
BRANCHES = {"permission":"qwen15_perm", "api":"llama32_1b_api", "risk":"risk"}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def jread(p):return json.loads(p.read_text(encoding='utf-8'))
def atomic_json(p,obj):
    tmp=p.with_suffix('.tmp.json'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(p)
def atomic_npz(p,**kw):
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kw);tmp.replace(p)
def atomic_csv(p,df):
    tmp=p.with_suffix('.tmp.csv');df.to_csv(tmp,index=False);tmp.replace(p)
def metrics(y,p):
    pred=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,p),pr_auc_ap=average_precision_score(y,p),fpr=fp/(fp+tn),fnr=fn/(fn+tp),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
def model_for(branch,params):
    if branch in ('permission','meta'):return xgb.XGBClassifier(**params[branch])
    if branch=='api':return make_pipeline(StandardScaler(),LogisticRegression(**params[branch]))
    if branch=='risk':return RandomForestClassifier(**params[branch])
    raise ValueError(branch)
def fit_score(branch,params,X,y,tr,te):
    model=model_for(branch,params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(X[tr],y[tr])
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
        raise RuntimeError(f'{branch} convergence warning; no checkpoint written')
    for w in caught: print('WARNING:',str(w.message),flush=True)
    assert np.array_equal(model.classes_,[0,1])
    p=model.predict_proba(X[te])[:,1].astype(np.float32)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    return p
def verify_split(tr,te,y,g):
    assert len(tr)>0 and len(te)>0 and not np.intersect1d(tr,te).size
    assert not np.intersect1d(g[tr],g[te]).size
    assert np.unique(y[tr]).size==np.unique(y[te]).size==2

def require(condition, message):
    if not condition:
        raise ValueError(message)

def inspect_inputs(feature_dir, require_features=True):
    data_dir=ROOT/'data'
    with (ROOT/'config'/'input_hashes.json').open() as f:
        hashes=json.load(f)
    for path,h in hashes.items():
        require(sha(ROOT/path)==h, f"Packaged input hash mismatch: {path}")
    m=pd.read_csv(data_dir/'apk_manifest.csv',dtype={'filename_sha256':str})
    n=len(m)
    y=m.label.to_numpy(int);g=m.final_group.to_numpy(int)
    require(n==8994 and np.array_equal(m.global_csv_index,np.arange(n)), "Row order mismatch")
    require(m.filename_sha256.str.fullmatch(r'[A-Fa-f0-9]{64}').all() and m.filename_sha256.nunique()==n,"Invalid filename SHA-256")
    require(np.bincount(y).tolist()==[4497,4497] and np.unique(g).size==4119,'Cohort mismatch')
    flagged=m.loc[m.identity_status.eq('unresolved_filename_vs_internal_hash'),'global_csv_index'].tolist()
    require(flagged==[7164,8638],'Identity flag mismatch')
    all_folds={}
    count=0
    with np.load(data_dir/'fold_assignments.npz',allow_pickle=False) as z:
        for seed in (42,101,202):
            outer=z[f's{seed}_outer'].copy()
            require(np.array_equal(outer,m[f'outer_fold_seed_{seed}']), 'Outer folds differ from manifest')
            require(set(outer)==set(range(1,6)), 'Invalid outer assignments')
            inners={}
            for o in range(1,6):
                tr=np.flatnonzero(outer!=o);te=np.flatnonzero(outer==o)
                verify_split(tr,te,y,g);count+=1
                inner=z[f's{seed}_o{o}_inner'].copy()
                require(np.array_equal(np.flatnonzero(inner>0),tr) and set(inner[tr])==set(range(1,6)) and np.all(inner[te]==0),'Invalid inner assignments')
                for i in range(1,6):
                    it=np.flatnonzero((inner>0)&(inner!=i));iv=np.flatnonzero(inner==i)
                    verify_split(it,iv,y,g);count+=1
                inners[o]=inner
            all_folds[seed]=(outer,inners)
    print(f'COHORT VERIFIED: {n} APKs; {len(np.unique(g))} groups; {count} outer/inner checks; 2 identity flags')
    records=pd.read_csv(data_dir/'feature_manifest.csv').set_index('feature')
    arrays={}; names={}
    for branch,name in BRANCHES.items():
        rec=records.loc[name];path=feature_dir/(name+'.npy')
        if not path.exists():
            if require_features: raise FileNotFoundError(f"Required exact feature file missing: {path}")
            print('FEATURE NOT PRESENT:',name);continue
        require(sha(path)==rec.sha256,f"Frozen feature hash mismatch: {name}")
        a=np.load(path,allow_pickle=False,mmap_mode='r')
        require(a.shape==(n,int(rec.dim)) and a.dtype==np.float32 and np.isfinite(a).all(),f"Invalid array: {name}")
        arrays[branch]=a; names[name]=str(rec.sha256)
        print('FEATURE VERIFIED:',name,a.shape)
    return m,y,g,all_folds,arrays,names

def main():
    global xgb
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[42,101,202],default=42)
    parser.add_argument('--features-dir',type=Path,default=ROOT/'data'/'features')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'runs')
    parser.add_argument('--verify-only',action='store_true',help='Validate manifest/folds and any available feature inputs without training')
    args=parser.parse_args();seed=args.seed
    m,y,g,folds,arrays,feature_hashes=inspect_inputs(args.features_dir,require_features=not args.verify_only)
    if args.verify_only:
        print('VERIFY ONLY: no training; feature matrices present:',len(arrays),'of 3')
        return
    import xgboost as xgb
    n=len(m);outer,inners=folds[seed]
    cfg=jread(ROOT/'config'/'model_config.json')
    require(cfg['source_original_protocol_sha256']==CONFIG_HASH,'Configuration provenance mismatch')
    params={name:dict(v) for name,v in cfg['params'].items()}
    for k,v in params.items():
        v['random_state']=seed
        if 'n_jobs' in v:v['n_jobs']=2
    out=args.output_dir/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    protocol={'experiment':'fixed HeteroDroid, grouped OOF stacking; no model selection','seed':seed,
              'dataset_sha256':EXPECTED,'release_input_hashes':jread(ROOT/'config'/'input_hashes.json'),
              'feature_hashes':feature_hashes,'original_protocol_sha256':CONFIG_HASH,'params':params,
              'api_scaler':'StandardScaler fit inside each training split','threshold':0.5,
              'sklearn':sklearn.__version__,'xgboost':xgb.__version__,'numpy':np.__version__,
              'pandas':pd.__version__,'python':sys.version.split()[0],'threads':2,'checkpoint_version':'portable-1',
              'evaluator_sha256':sha(Path(__file__))}
    pp=out/'D1_02_protocol.json'
    if pp.exists(): require(jread(pp)==protocol,'Run config changed; use a new output directory')
    else: atomic_json(pp,protocol)
    fingerprint=sha(pp)
    rows=[]; predictions=[]; start=time.monotonic()
    print('D1.2 FIXED HETERODROID | seed',seed,'| 4119 groups | CPU 2 threads',flush=True)
    for o in range(1,6):
        tr=np.flatnonzero(outer!=o);te=np.flatnonzero(outer==o);verify_split(tr,te,y,g);inner=inners[o]
        assert np.array_equal(np.flatnonzero(inner>0),tr) and set(inner[tr])==set(range(1,6))
        od=out/f'fold_{o}';od.mkdir(exist_ok=True); oo=[]; tt=[]
        print('OUTER',o,'train',len(tr),'test',len(te),flush=True)
        for branch,X in arrays.items():
            cp=od/f'{branch}_oof.npz'
            if cp.exists():
                with np.load(cp,allow_pickle=False) as z:
                    assert z['fingerprint'].item()==fingerprint and np.array_equal(z['train_idx'],tr) and np.array_equal(z['test_idx'],te)
                    assert np.array_equal(z['inner_assignment'],inner[tr]);oof=z['oof'].copy();test=z['test'].copy()
                print('RESUME',branch,flush=True)
            else:
                all_oof=np.full(n,np.nan,np.float32);hit=np.zeros(n,np.int8)
                for i in range(1,6):
                    it=np.flatnonzero((inner>0)&(inner!=i));iv=np.flatnonzero(inner==i);verify_split(it,iv,y,g)
                    assert not np.intersect1d(it,te).size and not np.intersect1d(iv,te).size
                    all_oof[iv]=fit_score(branch,params,X,y,it,iv);hit[iv]+=1
                    print(branch,'inner',i,'/5 complete',flush=True)
                assert np.all(hit[tr]==1) and np.all(hit[te]==0);oof=all_oof[tr];test=fit_score(branch,params,X,y,tr,te)
                atomic_npz(cp,fingerprint=fingerprint,train_idx=tr,test_idx=te,inner_assignment=inner[tr],oof=oof,test=test)
                print('SAVED',branch,'outer',o,flush=True)
            assert oof.shape==(len(tr),) and test.shape==(len(te),) and np.isfinite(oof).all() and np.isfinite(test).all()
            assert np.all((oof>=0)&(oof<=1)) and np.all((test>=0)&(test<=1));oo.append(oof);tt.append(test)
        Ztr=np.column_stack(oo);Zte=np.column_stack(tt);cp=od/'meta_predictions.npz'
        if cp.exists():
            with np.load(cp,allow_pickle=False) as z:
                assert z['fingerprint'].item()==fingerprint and np.array_equal(z['test_idx'],te) and np.array_equal(z['meta_train'],Ztr) and np.array_equal(z['meta_test'],Zte);prob=z['prob'].copy()
        else:
            meta=model_for('meta',params);meta.fit(Ztr,y[tr]);prob=meta.predict_proba(Zte)[:,1].astype(np.float32)
            # Only branch probabilities and predictions are required for the paired analyses.
            atomic_npz(cp,fingerprint=fingerprint,train_idx=tr,test_idx=te,meta_train=Ztr,meta_test=Zte,prob=prob)
        assert prob.shape==(len(te),) and np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1))
        rec={'seed':seed,'fold':o,'test_n':len(te),**metrics(y[te],prob)};rows.append(rec)
        predictions.append(pd.DataFrame({'global_csv_index':te,'filename_sha256':m.filename_sha256.iloc[te].to_numpy(),'group_id':g[te],'seed':seed,'fold':o,'y_true':y[te],'p_permission':Zte[:,0],'p_api':Zte[:,1],'p_risk':Zte[:,2],'y_score':prob,'y_pred':(prob>=.5).astype(int)}))
        atomic_csv(out/'D1_02_partial_fold_metrics.csv',pd.DataFrame(rows));print('OUTER RESULT:',rec,flush=True)
    met=pd.DataFrame(rows);pred=pd.concat(predictions,ignore_index=True).sort_values('global_csv_index');assert np.array_equal(pred.global_csv_index,np.arange(n)) and np.array_equal(pred.y_true,y)
    summary={'seed':seed,'model':'fixed_heterodroid',**{f'mean_fold_{k}':float(met[k].mean()) for k in ['accuracy','precision','recall','f1','roc_auc','pr_auc_ap','fpr','fnr']},**{f'sd_fold_{k}':float(met[k].std(ddof=1)) for k in ['accuracy','precision','recall','f1','roc_auc','pr_auc_ap','fpr','fnr']},**{f'pooled_{k}':v for k,v in metrics(y,pred.y_score.to_numpy()).items()}}
    atomic_csv(out/'D1_02_fold_metrics.csv',met);atomic_csv(out/'D1_02_predictions.csv',pred);atomic_csv(out/'D1_02_summary.csv',pd.DataFrame([summary]));print('SUMMARY:',summary,flush=True);print('RUN elapsed sec (including resumed tasks):',time.monotonic()-start);print('Fixed HeteroDroid evaluation completed. Reports:',out)
if __name__=='__main__':main()
