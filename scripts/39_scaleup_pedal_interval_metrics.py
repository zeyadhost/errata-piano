"""Complete pedal dwell/interval metrics for the controlled T4 scale-up.

Extracts thresholded beat-domain pedal segments from the raw continuous Stage 2
CC64 output using the same pedals_to_beat_segments/score_pedal_intervals definitions
as the explicit-segment evaluation. No checkpoint retraining or test-piece use.
"""
import importlib.util,json,pickle,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from piano_perf.config import OUTPUTS_DIR,DATA_PROCESSED
from piano_perf.evaluation import item_to_score_notes
from piano_perf.midi_io import js_divergence_hist

def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
s08=load_module('s08',ROOT/'scripts/08_step2_3_duration_and_data_policy.py')
s15=load_module('s15',ROOT/'scripts/15_cpass_step3_pedal_interval_head.py')

def dwells(segs):return np.array([max(0.0,e-s) for s,e,_ in segs],dtype=np.float64)
def generated_beat_segments(item,pred_t):
 sn=item_to_score_notes(item)
 pn,pp=s08.reconstruct_decoupled_performance(sn,pred_t)
 by_id={int(n.note_id[1:]):n for n in pn}
 n=len(sn)
 perf_onsets=np.array([by_id[i].onset for i in range(n)],dtype=np.float64)
 score_onsets=np.asarray(item['score_onsets'],dtype=np.float64)
 order=np.argsort(score_onsets)
 sb=score_onsets[order];po=np.maximum.accumulate(perf_onsets[order])
 keep=np.concatenate([[True],np.diff(sb)>1e-4])
 t_arr=po[keep];b_arr=sb[keep]
 b0=float(item['score_onsets'][0]);b1=float(item['score_onsets'][-1]+item['score_durs'][-1])
 return s15.pedals_to_beat_segments(pp,t_arr,b_arr,b0,b1)

def main():
 t0=time.time()
 items=pickle.load(open(DATA_PROCESSED/'scaleup_asap_bundle.pkl','rb'))['asap_test']
 refs=pickle.load(open(OUTPUTS_DIR/'asap_pedal_segment_item_cache.pkl','rb'))['test']
 preds=pickle.load(open(OUTPUTS_DIR/'stage2_t4_scaleup_predictions.pkl','rb'))
 dwell_bins=np.concatenate([[0.0],np.geomspace(0.05,32.0,20)])
 variants=['baseline_1p3m_stochastic_sigma1','scale14m_t4_stochastic_sigma1','baseline_1p3m_mean_ode_sigma0','scale14m_t4_mean_ode_sigma0']
 out={'script':'scripts/39_scaleup_pedal_interval_metrics.py','split':'harness/asap_split_v1.json frozen ASAP test','metric_definition':'thresholded beat-domain segments from raw continuous Stage 2 CC64; same bins and exact interval scoring as scripts/24','variants':{}}
 for variant in variants:
  rows=[]
  for idx,(it,rit) in enumerate(zip(items,refs)):
   assert it['id']==rit['id']
   segs=generated_beat_segments(it,preds[variant][idx])
   pdw=np.clip(dwells(segs),0,32);rdw=np.clip(dwells(rit['ref_segs']),0,32)
   interval=s15.score_pedal_intervals(segs,rit['ref_segs'],rit['b0'],rit['b1'])
   rows.append({'idx':idx,'id':it['id'],'canonical_piece':it['canonical_piece'],'dwell_jsd':float(js_divergence_hist(pdw,rdw,dwell_bins)) if len(pdw) or len(rdw) else 0.0,'pedal_interval_iou':float(interval['pedal_interval_iou']),'pedal_start_err_beats':float(interval['pedal_start_err_beats']),'pedal_end_err_beats':float(interval['pedal_end_err_beats']),'n_pred_segments':len(segs),'n_ref_segments':len(rit['ref_segs'])})
  out['variants'][variant]={'summary':{'dwell_jsd_mean':float(np.mean([r['dwell_jsd'] for r in rows])),'pedal_interval_iou_mean':float(np.mean([r['pedal_interval_iou'] for r in rows])),'pedal_start_err_beats_mean':float(np.mean([r['pedal_start_err_beats'] for r in rows])),'pedal_end_err_beats_mean':float(np.mean([r['pedal_end_err_beats'] for r in rows])),'n_pred_segments_mean':float(np.mean([r['n_pred_segments'] for r in rows])),'n_ref_segments_mean':float(np.mean([r['n_ref_segments'] for r in rows]))},'rows':rows}
 out['wall_clock_sec']=round(time.time()-t0,2)
 path=OUTPUTS_DIR/'scaleup_pedal_interval_metrics.json';path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({k:v['summary'] for k,v in out['variants'].items()},indent=2));print('wrote',path)
if __name__=='__main__':main()
