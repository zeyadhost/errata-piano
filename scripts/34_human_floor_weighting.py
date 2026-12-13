# exact frozen-test leave-one-performance-out human floors matched to per-performance metric weighting
import pickle,numpy as np,collections,importlib.util,sys,json
sys.path.insert(0,'.');sys.path.insert(0,'src')
spec=importlib.util.spec_from_file_location('s15','scripts/15_cpass_step3_pedal_interval_head.py');s15=importlib.util.module_from_spec(spec);spec.loader.exec_module(s15)
from piano_perf.midi_io import extract_performance_distributions,NoteEvent,PedalEvent,js_divergence_hist
items=pickle.load(open('outputs/asap_pedal_segment_item_cache.pkl','rb'))['test'];rows=pickle.load(open('outputs/stage2_test_performance_cache.pkl','rb'))
db=np.linspace(32,128,21);dwb=np.concatenate([[0.0],np.geomspace(.05,32,20)])
def nl(rr):return [NoteEvent(pitch=p,onset=o,offset=off,velocity=v,note_id=nid) for p,o,off,v,nid in rr]
def actarr(i):
 x=extract_performance_distributions(nl(rows[i]['ref_notes']),[PedalEvent(time=float(t),value=int(v)) for t,v in rows[i]['ref_pedals']])['pedal'];return x[x>=32]
def dwell(it):return np.clip([e-s for s,e,d in it['ref_segs']],0,32)
by=collections.defaultdict(list)
for i,it in enumerate(items):by[it['canonical_piece']].append(i)
out=[]
for piece,inds in by.items():
 acts={i:actarr(i) for i in inds}
 for i in inds:
  ds=[];ws=[];ios=[]
  for j in inds:
   if i==j:continue
   a,b=acts[i],acts[j]
   ds.append(js_divergence_hist(a,b,db) if len(a) or len(b) else 0)
   ws.append(js_divergence_hist(dwell(items[i]),dwell(items[j]),dwb))
   sc=s15.score_pedal_intervals(items[i]['ref_segs'],items[j]['ref_segs'],min(items[i]['b0'],items[j]['b0']),max(items[i]['b1'],items[j]['b1']))
   ios.append(sc['pedal_interval_iou'])
  out.append({'id':items[i]['id'],'piece':piece,'depth':float(np.mean(ds)) if ds else np.nan,'dwell':float(np.mean(ws)) if ws else np.nan,'iou':float(np.mean(ios)) if ios else np.nan})
print('leave-one-out floor per-performance mean',np.nanmean([x['depth'] for x in out]),np.nanmean([x['dwell'] for x in out]),np.nanmean([x['iou'] for x in out]))
print('median',np.nanmedian([x['depth'] for x in out]),np.nanmedian([x['dwell'] for x in out]),np.nanmedian([x['iou'] for x in out]))
json.dump(out,open('/tmp/loo_human_floor_rows.json','w'))
