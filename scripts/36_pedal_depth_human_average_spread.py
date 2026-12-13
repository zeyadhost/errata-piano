"""Frozen-test depth style-spread test.

For each multi-human test piece, build the equal-weight mean of individual human
active-depth histograms. Compare each human to that mean and the explicit-segment
model to that mean, using the same active-only 20-bin CC64 depth JSD.
"""
import argparse,importlib.util,json,pickle,sys,collections
from pathlib import Path
from typing import Any,Dict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from piano_perf.config import CHECKPOINTS_DIR,DEFAULT_SEED,OUTPUTS_DIR,seed_everything
from piano_perf.midi_io import NoteEvent,PedalEvent,extract_performance_distributions

def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def nl(rows):return [NoteEvent(pitch=p,onset=o,offset=off,velocity=v,note_id=nid) for p,o,off,v,nid in rows]
def active_hist(x,bins):
 x=np.asarray(x,float);x=x[x>=32]
 if len(x)==0:return np.zeros(len(bins)-1)
 h=np.histogram(x,bins=bins)[0].astype(float);return h/max(h.sum(),1e-12)
def jsd_hist(p,q):
 p=np.asarray(p,float);q=np.asarray(q,float);p=p/max(p.sum(),1e-12);q=q/max(q.sum(),1e-12);m=.5*(p+q)
 def kl(a,b):
  mask=(a>0)&(b>0);return float(np.sum(a[mask]*np.log(a[mask]/b[mask])))
 return float(np.sqrt(max(0.0,.5*kl(p,m)+.5*kl(q,m))))
def main():
 seed_everything(DEFAULT_SEED)
 eval_rows=json.loads((OUTPUTS_DIR/'pedal_segment_test_eval.json').read_text())
 cfg=eval_rows['provenance']['decode_config'];pedal_ckpt=eval_rows['provenance']['pedal_checkpoint'].split('/')[-1]
 items=pickle.load(open(OUTPUTS_DIR/'asap_pedal_segment_item_cache.pkl','rb'))['test']
 s2rows=pickle.load(open(OUTPUTS_DIR/'stage2_test_performance_cache.pkl','rb'))
 s15=load_module('s15',ROOT/'scripts/15_cpass_step3_pedal_interval_head.py');s23=load_module('s23',ROOT/'scripts/23_pedal_segment_representation.py')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 model=s23.PedalSegmentTransformer().to(device);ck=torch.load(CHECKPOINTS_DIR/pedal_ckpt,map_location=device,weights_only=False);model.load_state_dict(ck['model_state']);model.eval()
 bins=np.linspace(32.,128.,21)
 by=collections.defaultdict(list)
 for i,it in enumerate(items):by[it['canonical_piece']].append(i)
 rows=[]
 for piece,inds in sorted(by.items()):
  if len(inds)<2:continue
  hh=[];ids=[]
  for i in inds:
   rn=nl(s2rows[i]['ref_notes']);rp=[PedalEvent(time=float(t),value=int(v)) for t,v in s2rows[i]['ref_pedals']]
   rx=extract_performance_distributions(rn,rp)['pedal'];hh.append(active_hist(rx,bins));ids.append(items[i]['id'])
  mean_h=np.mean(hh,axis=0);mean_h/=mean_h.sum()
  human_vals=[]
  for idx,h in zip(inds,hh):human_vals.append({'id':items[idx]['id'],'jsd_to_piece_mean':jsd_hist(h,mean_h)})
  model_vals=[]
  for idx in inds:
   it=items[idx];pr=s23.predict_piece(model,it,device);segs=s23.decode_segments(it,pr,cfg,DEFAULT_SEED+12000+idx)
   pn=nl(s2rows[idx]['notes']);po=np.asarray(s2rows[idx]['perf_onsets_sorted_by_score_index'],float)
   pevs=s15.segments_to_pedal_events(segs,it['score_onsets'],po,float(s2rows[idx]['t_end']))
   px=extract_performance_distributions(pn,pevs)['pedal'];mh=active_hist(px,bins)
   model_vals.append({'id':it['id'],'jsd_to_piece_mean':jsd_hist(mh,mean_h)})
  rows.append({'canonical_piece':piece,'n_humans':len(inds),'human':human_vals,'model':model_vals,'human_mean':float(np.mean([x['jsd_to_piece_mean'] for x in human_vals])),'model_mean':float(np.mean([x['jsd_to_piece_mean'] for x in model_vals]))})
 all_h=[x['jsd_to_piece_mean'] for r in rows for x in r['human']]
 all_m=[x['jsd_to_piece_mean'] for r in rows for x in r['model']]
 piece_diffs=[r['model_mean']-r['human_mean'] for r in rows]
 pct=float(100.0*np.mean(np.asarray(all_h)<=np.mean(all_m)))
 # Also report per-piece percentile of model_mean within that piece's human spread.
 for r in rows:
  hv=[x['jsd_to_piece_mean'] for x in r['human']]
  r['model_mean_percentile_in_human_spread']=float(100.0*np.mean(np.asarray(hv)<=r['model_mean']))
 out={'script':'scripts/36_pedal_depth_human_average_spread.py','split':'harness/asap_split_v1.json frozen ASAP test','metric':'active-only 20-bin CC64 depth JSD against equal-weight piece-mean human histogram','decode_config':cfg,'pedal_checkpoint':pedal_ckpt,'n_pieces':len(rows),'summary':{'human_to_piece_mean_all_values_mean':float(np.mean(all_h)),'model_to_piece_mean_all_values_mean':float(np.mean(all_m)),'human_to_piece_mean_piece_mean':float(np.mean([r['human_mean'] for r in rows])),'model_to_piece_mean_piece_mean':float(np.mean([r['model_mean'] for r in rows])),'mean_model_minus_human_by_piece':float(np.mean(piece_diffs)),'model_percentile_vs_all_human_values':pct,'pieces_model_mean_inside_or_below_max_human':int(sum(r['model_mean']<=max(x['jsd_to_piece_mean'] for x in r['human']) for r in rows)),'model_piece_mean_percentile_mean':float(np.mean([r['model_mean_percentile_in_human_spread'] for r in rows])),'model_piece_mean_percentile_median':float(np.median([r['model_mean_percentile_in_human_spread'] for r in rows]))},'rows':rows}
 path=OUTPUTS_DIR/'pedal_depth_human_average_spread.json';path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps(out['summary'],indent=2),flush=True);print('wrote',path,flush=True)
if __name__=='__main__':main()
