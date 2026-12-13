# validation-only within-bin continuous spread calibration on tau20 decode
import pickle,numpy as np,sys
sys.path.insert(0,'src')
from piano_perf.midi_io import js_divergence_hist
ED=np.array([32.,56.,80.,104.,120.,128.]);DB=np.linspace(32.,128.,21)
def expand(segs,step=.1):
 out=[]
 for s,e,d in segs:out.extend([float(d)]*max(1,int(round((e-s)/step))))
 return np.asarray(out,float)
def score(px,rx):
 px=px[px>=32];rx=rx[rx>=32]
 if len(px)==0 and len(rx)==0:return 0.0
 return float(js_divergence_hist(px,rx,DB))
cache=pickle.load(open('outputs/asap_pedal_segment_item_cache.pkl','rb'));items=cache['val'];raw=pickle.load(open('outputs/pedal_raw_active_depths_train_val.pkl','rb'));z=pickle.load(open('outputs/pedal_val_bounds_probs_tau20.pkl','rb'));bounds=z['bounds'];probs=z['probs']
trainall=np.concatenate([raw[it['id']] for it in cache['train'] if len(raw[it['id']])])
tb=[];med=[]
for bi in range(5):
 vv=trainall[(trainall>=ED[bi])&(trainall<ED[bi+1])];tb.append(vv);med.append(float(np.median(vv)))
trainhist=np.array([len(x) for x in tb],float);trainhist/=trainhist.sum()
print('bin medians',med)
def ev(shrink,mode,gamma=1.5,mix=.3):
 vals=[]
 for ii,it in enumerate(items):
  rng=np.random.default_rng(42+140000+ii);ds=[]
  for p in probs[ii]:
   p=np.asarray(p,float);p=p/max(p.sum(),1e-9);p=p**gamma;p/=p.sum();p=(1-mix)*p+mix*trainhist;p/=p.sum();bi=int(rng.choice(5,p=p))
   if mode=='fixed':d=med[bi]
   else:
    x=float(rng.choice(tb[bi]));d=med[bi]+shrink*(x-med[bi])
   ds.append(float(np.clip(d,32,127)))
  vals.append(score(expand([(s,e,d) for (s,e,_),d in zip(bounds[ii],ds)]),np.asarray(raw[it['id']],float)))
 return round(np.mean(vals),4),round(np.median(vals),4),round(np.percentile(vals,90),4)
for mode,sh in [('fixed',0),('shrink',0),('shrink',.25),('shrink',.5),('shrink',.75),('shrink',1),('shrink',1.25)]:print(mode,sh,ev(sh,mode))
