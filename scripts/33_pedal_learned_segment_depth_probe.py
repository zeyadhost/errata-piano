# validation probe: can segment-local score/duration features predict depth bins better than the current head?
import sys,pickle,numpy as np,importlib.util,time
sys.path.insert(0,'.');sys.path.insert(0,'src')
from piano_perf.midi_io import js_divergence_hist
spec=importlib.util.spec_from_file_location('s15','scripts/15_cpass_step3_pedal_interval_head.py');s15=importlib.util.module_from_spec(spec);spec.loader.exec_module(s15)
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
ED=np.array([32.,56.,80.,104.,120.,128.]);DB=np.linspace(32.,128.,21)
def expand(segs,step=.1):
 out=[]
 for s,e,d in segs:out.extend([float(d)]*max(1,int(round((e-s)/step))))
 return np.asarray(out,float)
def score(px,rx):
 px=px[px>=32];rx=rx[rx>=32]
 if len(px)==0 and len(rx)==0:return 0.0
 return float(js_divergence_hist(px,rx,DB))
def ctx(it):return s15.compute_piece_score_context(it['score_feats'],it['pitches'],it['score_onsets'])
def segfeat(it,s,e):
 on=np.asarray(it['score_onsets']);lo=int(np.searchsorted(on,s));hi=min(len(on),max(lo+1,int(np.searchsorted(on,e))+1))
 sf=np.asarray(it['score_feats'][lo:hi],float);pit=np.asarray(it['pitches'][lo:hi],float)
 if len(sf)==0:sf=np.zeros((1,18));pit=np.array([60.])
 return np.concatenate([[np.log1p(e-s),(s-it['b0'])/max(1e-6,it['b1']-it['b0']),len(sf)/max(.1,e-s)],ctx(it),sf.mean(0),sf.std(0),[pit.mean()/127,pit.std()/24]])
def build_rows(items):
 X=[];y=[]
 for it in items:
  for s,e,d in it['ref_segs']:
   bi=int(np.clip(np.digitize(d,ED)-1,0,4));X.append(segfeat(it,s,e));y.append(bi)
 return np.asarray(X,np.float32),np.asarray(y)
def main():
 t=time.time();cache=pickle.load(open('outputs/asap_pedal_segment_item_cache.pkl','rb'));raw=pickle.load(open('outputs/pedal_raw_active_depths_train_val.pkl','rb'));z=pickle.load(open('outputs/pedal_val_bounds_probs_tau20.pkl','rb'));bounds=z['bounds'];probs=z['probs']
 print('building train rows',flush=True);Xtr,ytr=build_rows(cache['train']);print('rows',Xtr.shape,'time',time.time()-t,flush=True)
 models=[('hgb',HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,max_depth=3,random_state=42)),('rf',RandomForestClassifier(n_estimators=160,min_samples_leaf=4,random_state=42,n_jobs=8))]
 # validation features for decoded segments
 Xv=[]
 for it,segs in zip(cache['val'],bounds):
  Xv.append(np.asarray([segfeat(it,s,e) for s,e,d in segs],np.float32) if segs else np.zeros((0,Xtr.shape[1]),np.float32))
 trainall=np.concatenate([raw[it['id']] for it in cache['train'] if len(raw[it['id']])])
 tb=[]
 for bi in range(5):
  vv=trainall[(trainall>=ED[bi])&(trainall<ED[bi+1])];tb.append(vv if len(vv) else trainall)
 trainhist=np.array([len(x) for x in tb],float);trainhist/=trainhist.sum()
 # reference segment validation accuracy as a probe
 Xvr,yvr=build_rows(cache['val'])
 for name,model in models:
  print('fitting',name,flush=True);model.fit(Xtr,ytr);acc=model.score(Xvr,yvr);print(name,'ref-seg val acc',acc,'fit time',time.time()-t,flush=True)
  pv=[]
  for x in Xv:pv.append(model.predict_proba(x) if len(x) else np.zeros((0,5)))
  for alpha in [0,.25,.5,.75,1.0]:
   vals=[]
   for ii,it in enumerate(cache['val']):
    if not bounds[ii]:continue
    rng=np.random.default_rng(42+150000+ii);ds=[]
    for lp,gp in zip(probs[ii],pv[ii]):
     lp=np.asarray(lp,float);lp=lp/max(lp.sum(),1e-9);lp=lp**1.5;lp/=lp.sum();lp=.7*lp+.3*trainhist;lp/=lp.sum()
     pp=(1-alpha)*lp+alpha*gp;pp/=pp.sum();bi=int(rng.choice(5,p=pp));ds.append(float(rng.choice(tb[bi])))
    vals.append(score(expand([(s,e,d) for (s,e,_),d in zip(bounds[ii],ds)]),np.asarray(raw[it['id']],float)))
   print(name,'alpha',alpha,'depth',round(np.mean(vals),4),round(np.median(vals),4),round(np.percentile(vals,90),4),flush=True)
if __name__=='__main__':main()
