# broad validation-only decode sweep after RNG decoupling
import sys,pickle,importlib.util,numpy as np,multiprocessing as mp,json,time
sys.path.insert(0,'.');sys.path.insert(0,'src')
from piano_perf.midi_io import js_divergence_hist
spec23=importlib.util.spec_from_file_location('s23','scripts/23_pedal_segment_representation.py');s23=importlib.util.module_from_spec(spec23);spec23.loader.exec_module(s23)
EDB=np.linspace(32.,128.,21);DWB=np.concatenate([[0.0],np.geomspace(.05,32,20)])
def expand(segs,step=.1):
 out=[]
 for s,e,d in segs:out.extend([float(d)]*max(1,int(round((e-s)/step))))
 return np.asarray(out,float)
def depth_score(px,rx):
 px=px[px>=32];rx=rx[rx>=32]
 if len(px)==0 and len(rx)==0:return 0.0
 return float(js_divergence_hist(px,rx,EDB))
def job(args):
 ci,cfg,ii,it,pr=args
 segs=s23.decode_segments(it,pr,cfg,42+60000+ii)
 pd=np.clip([e-s for s,e,d in segs],0,32);rd=np.clip([e-s for s,e,d in it['ref_segs']],0,32)
 dwell=0.0 if len(pd)==0 and len(rd)==0 else float(js_divergence_hist(pd,rd,DWB))
 iou,se,ee=s23.interval_score(segs,it['ref_segs'])
 return ci,ii,segs,dwell,iou,se,ee
def main():
 t=time.time();cache=pickle.load(open('outputs/asap_pedal_segment_item_cache.pkl','rb'));items=cache['val'];preds=pickle.load(open('outputs/pedal_segment_head_val_predictions.pkl','rb'));raw=pickle.load(open('outputs/pedal_raw_active_depths_train_val.pkl','rb'))
 base={'duration_mode':'empirical_train','depth_mode':'sample_empirical','dur_bias':0,'repress_gap':.05,'end_pad':.5,'min_before_split':.75,'onset_pick':'strongest','fallback_single':False}
 configs=[]
 for tau in [.2,.25,.3]:
  for bridge in [1.0,1.5,2.5]:
   for ton in [.45,.55,.7,1.1]:
    for ds in [.9,1.0]:
     c=dict(base);c.update({'tau_hold':tau,'bridge_gap':bridge,'tau_onset':ton,'dur_scale':ds});configs.append(c)
 jobs=[(ci,cfg,ii,it,pr) for ci,cfg in enumerate(configs) for ii,(it,pr) in enumerate(zip(items,preds))]
 with mp.get_context('fork').Pool(8) as pool:rr=pool.map(job,jobs,chunksize=4)
 rows=[]
 for ci,cfg in enumerate(configs):
  rs=[r for r in rr if r[0]==ci];vals=[];dv=[];iv=[];nn=[]
  for _,ii,segs,dwell,iou,se,ee in rs:
   vals.append(depth_score(expand(segs),np.asarray(raw[items[ii]['id']],float)));dv.append(dwell);iv.append(iou);nn.append(len(segs))
  rows.append({'cfg':cfg,'depth':float(np.mean(vals)),'dwell':float(np.mean(dv)),'iou':float(np.mean(iv)),'n':float(np.mean(nn)),'empty':sum(x==0 for x in nn),'obj':float(np.mean(vals)+np.mean(dv)-.1*np.mean(iv))})
 print('wall',time.time()-t)
 for r in sorted(rows,key=lambda x:x['obj'])[:20]:print(json.dumps({'depth':round(r['depth'],4),'dwell':round(r['dwell'],4),'iou':round(r['iou'],4),'n':round(r['n'],1),'empty':r['empty'],'tau':r['cfg']['tau_hold'],'bridge':r['cfg']['bridge_gap'],'ton':r['cfg']['tau_onset'],'ds':r['cfg']['dur_scale'],'obj':round(r['obj'],4)}))
 json.dump(rows,open('outputs/pedal_decode_broad_validation_sweep.json','w'))
 print('wrote outputs/pedal_decode_broad_validation_sweep.json')
if __name__=='__main__':main()
