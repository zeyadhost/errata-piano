"""Human-average active-depth spread test for the controlled T4 scale-up."""
import collections,importlib.util,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from piano_perf.config import OUTPUTS_DIR,DATA_PROCESSED
from piano_perf.midi_io import NoteEvent,PedalEvent,extract_performance_distributions
from piano_perf.evaluation import item_to_score_notes

def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
s08=load_module('s08',ROOT/'scripts/08_step2_3_duration_and_data_policy.py')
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
 bundle=pickle.load(open(DATA_PROCESSED/'scaleup_asap_bundle.pkl','rb'))
 items=bundle['asap_test'];s2rows=pickle.load(open(OUTPUTS_DIR/'stage2_test_performance_cache.pkl','rb'))
 preds=pickle.load(open(OUTPUTS_DIR/'stage2_t4_scaleup_predictions.pkl','rb'))
 bins=np.linspace(32.,128.,21);by=collections.defaultdict(list)
 for i,it in enumerate(items):by[it['canonical_piece']].append(i)
 variants=['baseline_1p3m_stochastic_sigma1','scale14m_t4_stochastic_sigma1']
 allout={'script':'scripts/38_scaleup_depth_human_average_spread.py','split':'harness/asap_split_v1.json frozen ASAP test','metric':'active-only 20-bin CC64 depth JSD against equal-weight piece-mean human histogram','variants':{}}
 for variant in variants:
  rows=[]
  for piece,inds in sorted(by.items()):
   if len(inds)<2:continue
   hh=[]
   for i in inds:
    rn=nl(s2rows[i]['ref_notes']);rp=[PedalEvent(time=float(t),value=int(v)) for t,v in s2rows[i]['ref_pedals']]
    rx=extract_performance_distributions(rn,rp)['pedal'];hh.append(active_hist(rx,bins))
   mean_h=np.mean(hh,axis=0);mean_h/=mean_h.sum()
   human_vals=[]
   for idx,h in zip(inds,hh):human_vals.append({'id':items[idx]['id'],'jsd_to_piece_mean':jsd_hist(h,mean_h)})
   model_vals=[]
   for idx in inds:
    it=items[idx];sn=item_to_score_notes(it);pn,pp=s08.reconstruct_decoupled_performance(sn,preds[variant][idx])
    px=extract_performance_distributions(pn,pp)['pedal'];mh=active_hist(px,bins)
    model_vals.append({'id':it['id'],'jsd_to_piece_mean':jsd_hist(mh,mean_h)})
   row={'canonical_piece':piece,'n_humans':len(inds),'human':human_vals,'model':model_vals,'human_mean':float(np.mean([x['jsd_to_piece_mean'] for x in human_vals])),'model_mean':float(np.mean([x['jsd_to_piece_mean'] for x in model_vals]))}
   hv=[x['jsd_to_piece_mean'] for x in human_vals]
   row['model_mean_percentile_in_human_spread']=float(100.0*np.mean(np.asarray(hv)<=row['model_mean']))
   rows.append(row)
  all_h=[x['jsd_to_piece_mean'] for r in rows for x in r['human']]
  all_m=[x['jsd_to_piece_mean'] for r in rows for x in r['model']]
  piece_diffs=[r['model_mean']-r['human_mean'] for r in rows]
  summ={'human_to_piece_mean_all_values_mean':float(np.mean(all_h)),'model_to_piece_mean_all_values_mean':float(np.mean(all_m)),'human_to_piece_mean_piece_mean':float(np.mean([r['human_mean'] for r in rows])),'model_to_piece_mean_piece_mean':float(np.mean([r['model_mean'] for r in rows])),'mean_model_minus_human_by_piece':float(np.mean(piece_diffs)),'model_percentile_vs_all_human_values':float(100.0*np.mean(np.asarray(all_h)<=np.mean(all_m))),'pieces_model_mean_inside_or_below_max_human':int(sum(r['model_mean']<=max(x['jsd_to_piece_mean'] for x in r['human']) for r in rows)),'model_piece_mean_percentile_mean':float(np.mean([r['model_mean_percentile_in_human_spread'] for r in rows])),'model_piece_mean_percentile_median':float(np.median([r['model_mean_percentile_in_human_spread'] for r in rows]))}
  allout['variants'][variant]={'summary':summ,'rows':rows}
 path=OUTPUTS_DIR/'scaleup_depth_human_average_spread.json';path.write_text(json.dumps(allout,indent=2),encoding='utf-8')
 print(json.dumps({k:v['summary'] for k,v in allout['variants'].items()},indent=2));print('wrote',path)
if __name__=='__main__':main()
