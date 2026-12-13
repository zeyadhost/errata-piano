"""Expanded validation-only decode sweep for the experimental pedal segment head."""
import importlib.util, json, multiprocessing as mp, pickle, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from piano_perf.config import DEFAULT_SEED, OUTPUTS_DIR

spec=importlib.util.spec_from_file_location('s23',ROOT/'scripts/23_pedal_segment_representation.py')
s23=importlib.util.module_from_spec(spec);spec.loader.exec_module(s23)
items=pickle.load(open(OUTPUTS_DIR/'asap_pedal_segment_item_cache.pkl','rb'))['val']
preds=pickle.load(open(OUTPUTS_DIR/'pedal_segment_head_val_predictions_v2.pkl','rb'))
dwell_bins=np.concatenate([[0.0],np.geomspace(.05,32,20)])
depth_bins=np.linspace(32,128,21)

def eval_one(job):
 ci,cfg=job
 per=[]
 for ii,(it,pr) in enumerate(zip(items,preds)):
  segs=s23.decode_segments(it,pr,cfg,DEFAULT_SEED+20000+ci*1000+ii)
  per.append(s23.score_segments(it,segs,dwell_bins,depth_bins))
 row=dict(cfg)
 for k in ['iou','start_err','end_err','dwell_jsd','depth_jsd','n_pred','coverage']:
  row[k]=float(np.mean([x[k] for x in per]))
 return row

def main():
 t=time.time();configs=[]
 for tau_hold in [.3,.45,.55]:
  for bridge in [.35,.75,1.5]:
   for tau_onset in [.55,.7,1.1]:
    for duration_mode in ['center','sample','expected']:
     for end_pad in [.15,.5,1.0]:
      configs.append({'tau_hold':tau_hold,'bridge_gap':bridge,'tau_onset':tau_onset,'duration_mode':duration_mode,'depth_mode':'sample_uniform','dur_scale':1.0,'dur_bias':0.0,'repress_gap':.15,'end_pad':end_pad,'min_before_split':.75,'onset_pick':'strongest'})
 # add gap variants around promising broad settings
 for tau_onset in [.7,1.1]:
  for gap in [.05,.3]:
   for bridge in [.75,1.5]:
    configs.append({'tau_hold':.45,'bridge_gap':bridge,'tau_onset':tau_onset,'duration_mode':'center','depth_mode':'sample_uniform','dur_scale':1.0,'dur_bias':0.0,'repress_gap':gap,'end_pad':.5,'min_before_split':.75,'onset_pick':'strongest'})
 with mp.get_context('fork').Pool(8) as pool:
  rows=pool.map(eval_one,list(enumerate(configs)),chunksize=1)
 out={'wall_clock_sec':round(time.time()-t,2),'script':'scripts/25_pedal_segment_decode_val_sweep.py','selection_split':'validation only','n_configs':len(rows),'rows':rows,'top_dwell':sorted(rows,key=lambda r:r['dwell_jsd'])[:15],'top_joint':sorted(rows,key=lambda r:r['dwell_jsd']+0.5*r['depth_jsd']-0.15*r['iou'])[:15],'top_iou_constrained':sorted([r for r in rows if r['iou']>=.63],key=lambda r:r['dwell_jsd'])[:15]}
 path=OUTPUTS_DIR/'pedal_segment_decode_val_sweep_v2.json';path.write_text(json.dumps(out,indent=2,allow_nan=False))
 print(json.dumps({'top_dwell':out['top_dwell'][:5],'top_joint':out['top_joint'][:5],'top_iou_constrained':out['top_iou_constrained'][:5]},indent=2),flush=True)
 print('wrote',path,flush=True)
if __name__=='__main__':main()
