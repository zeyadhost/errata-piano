# validation test of train-derived autoregressive depth transitions on tau20 explicit segments
import pickle,numpy as np,sys,collections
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
tb=[]
for bi in range(5):
 vv=trainall[(trainall>=ED[bi])&(trainall<ED[bi+1])];tb.append(vv if len(vv) else trainall)
th=np.array([len(x) for x in tb],float);th/=th.sum()
# transition matrices by gap bucket from train ref segments
cats=['lt.1','lt.25','lt1','ge1']
trans={k:np.zeros((5,5)) for k in cats};transall=np.zeros((5,5))
def cat(g):return 'lt.1' if g<.1 else 'lt.25' if g<.25 else 'lt1' if g<1 else 'ge1'
for it in cache['train']:
 ss=it['ref_segs']
 for k in range(len(ss)-1):
  a,b=ss[k],ss[k+1];bi=int(np.clip(np.digitize(a[2],ED)-1,0,4));bj=int(np.clip(np.digitize(b[2],ED)-1,0,4));trans[cat(b[0]-a[1])][bi,bj]+=1;transall[bi,bj]+=1
for m in list(trans.values())+[transall]:m+=.05;m/=m.sum(axis=1,keepdims=True)
print('transition same rates',{k:round(float(np.mean([trans[k][i,i] for i in range(5)])),3) for k in cats})
def transform(p,gamma=1.5,mix=.3):
 p=np.asarray(p,float);p=p/max(p.sum(),1e-9);p=p**gamma;p/=p.sum();p=(1-mix)*p+mix*th;p/=p.sum();return p
def ev(alpha,mode='mix',gapcond=True):
 vals=[]
 for ii,it in enumerate(items):
  segs=bounds[ii]
  if not segs:continue
  rng=np.random.default_rng(42+170000+ii);ds=[];prev=None
  for j,(lp,(s,e,_)) in enumerate(zip(probs[ii],segs)):
   lp=transform(lp)
   if prev is None:pp=lp
   else:
    gap=s-segs[j-1][1];tk=trans[cat(gap) if gapcond else 'ge1'] if gapcond else transall
    tp=tk[prev]
    if mode=='mix':pp=(1-alpha)*lp+alpha*tp
    elif mode=='product':pp=lp*(tp**alpha)
    elif mode=='reverse':pp=alpha*lp+(1-alpha)*tp
    pp=pp/max(pp.sum(),1e-9)
   bi=int(rng.choice(5,p=pp));ds.append(float(rng.choice(tb[bi])));prev=bi
  vals.append(score(expand([(s,e,d) for (s,e,_),d in zip(segs,ds)]),np.asarray(raw[it['id']],float)))
 return round(float(np.mean(vals)),4),round(float(np.median(vals)),4),round(float(np.percentile(vals,90)),4)
for gapcond in [True,False]:
 for mode in ['mix','product']:
  for a in [0,.15,.3,.5,.7,1.0]:print('gap',gapcond,'mode',mode,'alpha',a,ev(a,mode,gapcond))
# composer breakdown for promising mix .3/.5
for a in [.3,.5]:
 print('composer mix alpha',a)
 for comp in sorted(set(it['canonical_piece'].split('/')[0] for it in items)):
  vv=[]
  for ii,it in enumerate(items):
   if it['canonical_piece'].split('/')[0]!=comp:continue
   segs=bounds[ii];rng=np.random.default_rng(42+170000+ii);ds=[];prev=None
   for j,(lp,(s,e,_)) in enumerate(zip(probs[ii],segs)):
    lp=transform(lp)
    if prev is None:pp=lp
    else:pp=(1-a)*lp+a*trans[cat(s-segs[j-1][1])][prev];pp/=pp.sum()
    bi=int(rng.choice(5,p=pp));ds.append(float(rng.choice(tb[bi])));prev=bi
   vv.append(score(expand([(s,e,d) for (s,e,_),d in zip(segs,ds)]),np.asarray(raw[it['id']],float)))
  print(comp,round(np.mean(vv),4),len(vv))
