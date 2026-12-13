# validation-only depth calibration for two decode candidates; segmentation fixed because RNG streams decoupled
import sys,pickle,importlib.util,numpy as np,multiprocessing as mp,json
sys.path.insert(0,'.');sys.path.insert(0,'src')
from piano_perf.midi_io import js_divergence_hist
spec23=importlib.util.spec_from_file_location('s23','scripts/23_pedal_segment_representation.py');s23=importlib.util.module_from_spec(spec23);spec23.loader.exec_module(s23)
ED=np.array([32.,56.,80.,104.,120.,128.]);DB=np.linspace(32.,128.,21);DWB=np.concatenate([[0.0],np.geomspace(.05,32,20)])
def expand(segs,step=.1):
 out=[]
 for s,e,d in segs:out.extend([float(d)]*max(1,int(round((e-s)/step))))
 return np.asarray(out,float)
def depth_score(px,rx):
 px=px[px>=32];rx=rx[rx>=32]
 if len(px)==0 and len(rx)==0:return 0.0
 return float(js_divergence_hist(px,rx,DB))
def segprobs(it,pr,segs):
 on=np.asarray(it['score_onsets']);out=[]
 for s,e,_ in segs:
  si=int(np.searchsorted(on,s));ei=min(len(on)-1,int(np.searchsorted(on,e)))
  dd=np.asarray(pr['depth_probs'][si:max(si+1,ei+1)],float).mean(0);out.append(dd/max(dd.sum(),1e-9))
 return out
def job(args):
 name,cfg,ii,it,pr=args
 segs=s23.decode_segments(it,pr,cfg,42+60000+ii)
 return name,ii,segs,segprobs(it,pr,segs)
def main():
 cache=pickle.load(open('outputs/asap_pedal_segment_item_cache.pkl','rb'));items=cache['val'];preds=pickle.load(open('outputs/pedal_segment_head_val_predictions.pkl','rb'));raw=pickle.load(open('outputs/pedal_raw_active_depths_train_val.pkl','rb'))
 trainall=np.concatenate([raw[it['id']] for it in cache['train'] if len(raw[it['id']])])
 tb=[]
 for bi in range(5):
  vv=trainall[(trainall>=ED[bi])&(trainall<ED[bi+1])];tb.append(vv if len(vv) else trainall)
 trainhist=np.array([len(x) for x in tb],float);trainhist/=trainhist.sum()
 base={'duration_mode':'empirical_train','depth_mode':'sample_empirical','dur_scale':1,'dur_bias':0,'repress_gap':.05,'end_pad':.5,'min_before_split':.75,'onset_pick':'strongest','fallback_single':False}
 variants={
  'tau20_ton45':dict(base,tau_hold=.2,bridge_gap=1.0,tau_onset=.45),
  'tau25_ton45':dict(base,tau_hold=.25,bridge_gap=1.0,tau_onset=.45),
  'tau25_ton55':dict(base,tau_hold=.25,bridge_gap=1.0,tau_onset=.55),
  'current':dict(base,tau_hold=.3,bridge_gap=1.5,tau_onset=.55),
 }
 jobs=[(name,cfg,ii,it,pr) for name,cfg in variants.items() for ii,(it,pr) in enumerate(zip(items,preds))]
 with mp.get_context('fork').Pool(8) as pool:rr=pool.map(job,jobs,chunksize=4)
 for name,cfg in variants.items():
  rows=sorted([r for r in rr if r[0]==name],key=lambda x:x[1]);bounds=[r[2] for r in rows];probs=[r[3] for r in rows]
  dv=[];iv=[];nn=[]
  for ii,it in enumerate(items):
   segs=bounds[ii];pd=np.clip([e-s for s,e,d in segs],0,32);rd=np.clip([e-s for s,e,d in it['ref_segs']],0,32)
   dv.append(0.0 if len(pd)==0 and len(rd)==0 else float(js_divergence_hist(pd,rd,DWB)));iv.append(s23.interval_score(segs,it['ref_segs'])[0]);nn.append(len(segs))
  print(name,'dwell',round(np.mean(dv),4),'iou',round(np.mean(iv),4),'n',round(np.mean(nn),1),'empty',sum(x==0 for x in nn))
  outs=[]
  for gamma in [1.0,1.25,1.5,2.0]:
   for mix in [0,.15,.3]:
    vals=[]
    for ii,it in enumerate(items):
     rng=np.random.default_rng(42+111000+ii);ds=[]
     for p in probs[ii]:
      p=np.asarray(p,float);p=p/max(p.sum(),1e-9);p=p**gamma;p=p/max(p.sum(),1e-9)
      if mix:p=(1-mix)*p+mix*trainhist;p/=p.sum()
      bi=int(rng.choice(5,p=p));ds.append(float(rng.choice(tb[bi])))
     vals.append(depth_score(expand([(s,e,d) for (s,e,_),d in zip(bounds[ii],ds)]),np.asarray(raw[it['id']],float)))
    outs.append((float(np.mean(vals)),float(np.median(vals)),gamma,mix))
  for x in sorted(outs)[:6]:print(' depth',round(x[0],4),'med',round(x[1],4),'gamma',x[2],'mix',x[3])
if __name__=='__main__':main()
