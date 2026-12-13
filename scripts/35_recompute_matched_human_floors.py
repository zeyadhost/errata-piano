"""Recompute frozen-test human floors with performance-matched leave-one-out weighting.

Equal-pair and performance-matched floors for overall mean JSD, velocity, duration,
IOI, and pooled pedal JSD. Uses the same 20-bin metric definitions as
`compute_expressive_jsds` and the same frozen ASAP test references.
"""
import json,pickle,collections,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from piano_perf.midi_io import compute_expressive_jsds,NoteEvent,PedalEvent
from piano_perf.config import OUTPUTS_DIR

def nl(rows):return [NoteEvent(pitch=p,onset=o,offset=off,velocity=v,note_id=nid) for p,o,off,v,nid in rows]
def pl(rows):return [PedalEvent(time=float(t),value=int(v)) for t,v in rows]

def main():
 items=pickle.load(open(OUTPUTS_DIR/'asap_pedal_segment_item_cache.pkl','rb'))['test']
 rows=pickle.load(open(OUTPUTS_DIR/'stage2_test_performance_cache.pkl','rb'))
 assert len(items)==len(rows) and all(it['id']==r['id'] for it,r in zip(items,rows))
 by=collections.defaultdict(list)
 for i,it in enumerate(items):by[it['canonical_piece']].append(i)
 pair_rows=[]
 perf_rows=[]
 for piece,inds in by.items():
  if len(inds)<2:continue
  vals={i:[] for i in inds}
  for ai in range(len(inds)):
   for bi in range(ai+1,len(inds)):
    ia,ib=inds[ai],inds[bi]
    dj=compute_expressive_jsds(nl(rows[ia]['ref_notes']),pl(rows[ia]['ref_pedals']),nl(rows[ib]['ref_notes']),pl(rows[ib]['ref_pedals']))
    rec={'piece':piece,'ia':ia,'ib':ib,'mean_jsd':float(np.mean([dj['jsd_velocity'],dj['jsd_duration'],dj['jsd_ioi'],dj['jsd_pedal']])),**{k:float(dj[k]) for k in ['jsd_velocity','jsd_duration','jsd_ioi','jsd_pedal']}}
    pair_rows.append(rec);vals[ia].append(rec);vals[ib].append(rec)
  for i in inds:
   if vals[i]:perf_rows.append({'idx':i,'id':items[i]['id'],'piece':piece,'mean_jsd':float(np.mean([x['mean_jsd'] for x in vals[i]])),'jsd_velocity':float(np.mean([x['jsd_velocity'] for x in vals[i]])),'jsd_duration':float(np.mean([x['jsd_duration'] for x in vals[i]])),'jsd_ioi':float(np.mean([x['jsd_ioi'] for x in vals[i]])),'jsd_pedal':float(np.mean([x['jsd_pedal'] for x in vals[i]]))})
 keys=['mean_jsd','jsd_velocity','jsd_duration','jsd_ioi','jsd_pedal']
 equal={k:float(np.mean([r[k] for r in pair_rows])) for k in keys}
 matched={k:float(np.mean([r[k] for r in perf_rows])) for k in keys}
 delta={k:float(matched[k]-equal[k]) for k in keys}
 out={'script':'scripts/35_recompute_matched_human_floors.py','split':'harness/asap_split_v1.json frozen ASAP test','metric':'compute_expressive_jsds 20-bin JSD; overall mean is mean of velocity/duration/IOI/pedal','n_pairs':len(pair_rows),'n_performances_with_pairs':len(perf_rows),'equal_pair_floor':equal,'performance_matched_loo_floor':matched,'delta_matched_minus_equal':delta,'rows':perf_rows,'pair_rows':pair_rows}
 path=OUTPUTS_DIR/'human_floor_all_metrics_weighting.json';path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'equal_pair_floor':equal,'performance_matched_loo_floor':matched,'delta':delta,'n_pairs':len(pair_rows),'n_perf':len(perf_rows)},indent=2))
 print('wrote',path)
if __name__=='__main__':main()
