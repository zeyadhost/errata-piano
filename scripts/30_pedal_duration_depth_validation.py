# validation-only duration-conditioned depth prior for tau20/ton45 cached decode
import sys,pickle,numpy as np,collections
sys.path.insert(0,'src')
from piano_perf.midi_io import js_divergence_hist
ED=np.array([32.,56.,80.,104.,120.,128.]);DB=np.linspace(32.,128.,21)
def expand(segs,step=.1):
 out=[]
 for s,e,d in segs:out.extend([float(d)]*max(1,int(round((e-s)/step))))
 return np.asarray(out,float)
def depth_score(px,rx):
 px=px[px>=32];rx=rx[rx>=32]
 if len(px)==0 and len(rx)==0:return 0.0
 return float(js_divergence_hist(px,rx,DB))
cache=pickle.load(open('outputs/asap_pedal_segment_item_cache.pkl','rb'));items=cache['val'];raw=pickle.load(open('outputs/pedal_raw_active_depths_train_val.pkl','rb'));z=pickle.load(open('outputs/pedal_val_bounds_probs_tau20.pkl','rb'));bounds=z['bounds'];probs=z['probs']
# train raw empirical baseline arrays
trainall=np.concatenate([raw[it['id']] for it in cache['train'] if len(raw[it['id']])])
tb=[]
for bi in range(5):
 vv=trainall[(trainall>=ED[bi])&(trainall<ED[bi+1])];tb.append(vv if len(vv) else trainall)
trainhist=np.array([len(x) for x in tb],float);trainhist/=trainhist.sum()
# duration bucket object-depth arrays and within-depth-bin values
edges=[0,.5,1,2,4,8,1e9]
dur_arr=[[] for _ in range(6)]
for it in cache['train']:
 for s,e,d in it['ref_segs']:
  dur=e-s;di=max(0,min(5,int(np.searchsorted(edges,dur,side='right')-1)));dur_arr[di].append(d)
dur_arr=[np.array(x) if len(x) else np.array([127.]) for x in dur_arr]
dur_bins=[];dur_hist=[]
for arr in dur_arr:
 h=np.histogram(arr,bins=ED)[0].astype(float)+1e-4;h/=h.sum();dur_hist.append(h)
 dur_bins.append([arr[(arr>=ED[bi])&(arr<ED[bi+1])] for bi in range(5)])
print('duration priors')
for i,x in enumerate(dur_arr):print(i,len(x),round(float(x.mean()),1),np.round(dur_hist[i],3))
def assign(ii,alpha,gamma,mix,mode):
 rng=np.random.default_rng(42+130000+ii);ds=[]
 for p,(s,e,_) in zip(probs[ii],bounds[ii]):
  lp=np.asarray(p,float);lp=lp/max(lp.sum(),1e-9);lp=lp**gamma;lp=lp/max(lp.sum(),1e-9)
  dur=e-s;di=max(0,min(5,int(np.searchsorted(edges,dur,side='right')-1)));arr=dur_arr[di]
  if mode=='duration_mix':
   pp=(1-alpha)*lp+alpha*dur_hist[di];pp/=pp.sum()
   if mix:pp=(1-mix)*pp+mix*trainhist;pp/=pp.sum()
   bi=int(rng.choice(5,p=pp));vv=dur_bins[di][bi];d=float(rng.choice(vv if len(vv) else arr))
  elif mode=='baseline':
   pp=lp
   if mix:pp=(1-mix)*pp+mix*trainhist;pp/=pp.sum()
   bi=int(rng.choice(5,p=pp));d=float(rng.choice(tb[bi]))
  ds.append(d)
 return ds
def eval_mode(mode,alpha=0,gamma=1,mix=0):
 vals=[]
 for ii,it in enumerate(items):
  ds=assign(ii,alpha,gamma,mix,mode);rx=np.asarray(raw[it['id']],float)
  vals.append(depth_score(expand([(s,e,d) for (s,e,_),d in zip(bounds[ii],ds)]),rx))
 return round(float(np.mean(vals)),4),round(float(np.median(vals)),4),round(float(np.percentile(vals,90)),4)
print('baseline')
for gamma in [1,1.5]:
 for mix in [0,.3]:print(gamma,mix,eval_mode('baseline',0,gamma,mix))
print('duration mix')
for alpha in [.25,.5,.75,1.0]:
 for gamma in [1,1.5]:
  print('alpha',alpha,'gamma',gamma,eval_mode('duration_mix',alpha,gamma,.15))
# composer detail best rough alpha .5 gamma1
for comp in sorted(set(it['canonical_piece'].split('/')[0] for it in items)):
 vals=[]
 for ii,it in enumerate(items):
  if it['canonical_piece'].split('/')[0]!=comp:continue
  ds=assign(ii,.5,1,0,'duration_mix');rx=np.asarray(raw[it['id']],float);vals.append(depth_score(expand([(s,e,d) for (s,e,_),d in zip(bounds[ii],ds)]),rx))
 print('comp',comp,round(float(np.mean(vals)),4),len(vals))
