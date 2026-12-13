"""Validation-only depth decoding diagnosis using raw human CC64 distributions."""
from __future__ import annotations
import importlib.util, json, multiprocessing as mp, pickle, sys, time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from piano_perf.config import DEFAULT_SEED, OUTPUTS_DIR
from piano_perf.midi_io import extract_performance_distributions, js_divergence_hist, parse_midi_performance

spec=importlib.util.spec_from_file_location('s23',ROOT/'scripts/23_pedal_segment_representation.py')
s23=importlib.util.module_from_spec(spec);spec.loader.exec_module(s23)

EDGES=np.array([32.,56.,80.,104.,120.,128.])
CENTERS=np.array([44.,68.,92.,112.,126.])
DEPTH_BINS=np.linspace(32.,128.,21)
CFG={'tau_hold':.3,'bridge_gap':1.5,'tau_onset':.55,'duration_mode':'empirical_train','depth_mode':'argmax_center','dur_scale':1,'dur_bias':0,'repress_gap':.05,'end_pad':.5,'min_before_split':.75,'onset_pick':'strongest'}

def raw_job(job):
 split,midi_path=job
 rn,rp,_=parse_midi_performance(midi_path)
 x=np.asarray(extract_performance_distributions(rn,rp)['pedal'],float)
 return split,x[x>=32].astype(np.float32)

def load_raw_depths(cache):
 root=ROOT/'data/raw/asap-dataset';meta=pd.read_csv(root/'metadata.csv');mpath={str(r['midi_performance']):str(root/str(r['midi_performance'])) for _,r in meta.iterrows()}
 jobs=[]
 for sp in ['train','val']:
  for it in cache[sp]:jobs.append((it['id'],mpath[it['id']]))
 path=OUTPUTS_DIR/'pedal_raw_active_depths_train_val.pkl'
 if path.exists():return pickle.load(open(path,'rb'))
 with mp.get_context('fork').Pool(8) as p:rows=p.map(raw_job,jobs,chunksize=2)
 out={k:v for k,v in rows}
 pickle.dump(out,open(path,'wb'))
 return out

def expand_beat_constant(segs,step=.1):
 out=[]
 for s,e,d in segs:
  n=max(1,int(round((e-s)/step)));out.extend([float(d)]*n)
 return np.asarray(out,dtype=float)

def segment_depth_probs(it,pr,segs):
 on=np.asarray(it['score_onsets']);out=[]
 for s,e,_ in segs:
  si=int(np.searchsorted(on,s));ei=min(len(on)-1,int(np.searchsorted(on,e)))
  dd=np.asarray(pr['depth_probs'][si:max(si+1,ei+1)],float).mean(0)
  out.append(dd/max(dd.sum(),1e-9))
 return out

def assign_depths(probs,mode,rng,train_bins=None,train_all=None):
 ds=[]
 for p in probs:
  p=p/max(p.sum(),1e-9)
  if mode=='argmax_center':ds.append(float(CENTERS[np.argmax(p)]))
  elif mode=='expected':ds.append(float(np.sum(p*CENTERS)))
  elif mode=='sample_uniform':
   bi=int(rng.choice(5,p=p));ds.append(float(rng.uniform(EDGES[bi],min(127.,EDGES[bi+1]-.1))))
  elif mode=='sample_empirical':
   bi=int(rng.choice(5,p=p));ds.append(float(rng.choice(train_bins[bi])))
  elif mode=='independent_empirical':ds.append(float(rng.choice(train_all)))
  elif mode.startswith('sharp'):
   gamma=float(mode.split(':')[1]);pp=p**gamma;pp=pp/max(pp.sum(),1e-9);bi=int(rng.choice(5,p=pp));ds.append(float(rng.choice(train_bins[bi])))
  else:raise ValueError(mode)
 return ds

def main():
 t=time.time();cache=pickle.load(open(OUTPUTS_DIR/'asap_pedal_segment_item_cache.pkl','rb'))
 preds=pickle.load(open(OUTPUTS_DIR/'pedal_segment_head_val_predictions.pkl','rb'))
 raw=load_raw_depths(cache)
 train_all=np.concatenate([raw[it['id']] for it in cache['train'] if len(raw[it['id']])])
 train_bins=[]
 for bi in range(5):
  lo,hi=EDGES[bi],EDGES[bi+1]
  vals=train_all[(train_all>=lo)&(train_all<hi)]
  train_bins.append(vals if len(vals) else np.array([CENTERS[bi]]))
 val_items=cache['val']
 base_bounds=[];prob_rows=[]
 for ii,(it,pr) in enumerate(zip(val_items,preds)):
  segs=s23.decode_segments(it,pr,CFG,DEFAULT_SEED+60000+ii)
  base_bounds.append(segs);prob_rows.append(segment_depth_probs(it,pr,segs))
 modes=['argmax_center','expected','sample_uniform','sample_empirical','independent_empirical','sharp:0.5','sharp:1.5','sharp:2.0','sharp:3.0']
 rows=[]
 for mi,mode in enumerate(modes):
  vals=[];allpred=[]
  for ii,it in enumerate(val_items):
   rng=np.random.default_rng(DEFAULT_SEED+61000+mi*1000+ii)
   ds=assign_depths(prob_rows[ii],mode,rng,train_bins,train_all)
   segs=[(s,e,d) for (s,e,_),d in zip(base_bounds[ii],ds)]
   px=expand_beat_constant(segs);rx=raw[it['id']]
   vals.append(float(js_divergence_hist(px,rx,DEPTH_BINS)) if len(rx) else np.nan)
   allpred.extend(px.tolist())
  rows.append({'mode':mode,'depth_jsd_mean':float(np.nanmean(vals)),'depth_jsd_median':float(np.nanmedian(vals)),'hist':np.histogram(np.asarray(allpred),bins=DEPTH_BINS)[0].tolist()})
 # oracle medians and raw marginal reference hist
 oracle=[];allref=[]
 for it in val_items:
  rx=raw[it['id']];allref.extend(rx.tolist())
  if len(rx):oracle.append(float(js_divergence_hist(expand_beat_constant(it['ref_segs']),rx,DEPTH_BINS)))
 out={'wall_clock_sec':round(time.time()-t,2),'script':'scripts/27_pedal_depth_validation_diagnosis.py','note':'validation only; predicted depths are beat-weighted approximations, human depths are raw continuous 10Hz performance samples','rows':rows,'constant_segment_oracle_mean':float(np.nanmean(oracle)),'constant_segment_oracle_median':float(np.nanmedian(oracle)),'train_bin_counts':[len(x) for x in train_bins],'raw_val_hist':np.histogram(np.asarray(allref),bins=DEPTH_BINS)[0].tolist()}
 path=OUTPUTS_DIR/'pedal_depth_validation_diagnosis.json';path.write_text(json.dumps(out,indent=2,allow_nan=False))
 print(json.dumps({'rows':[{k:r[k] for k in ['mode','depth_jsd_mean','depth_jsd_median']} for r in rows],'oracle':out['constant_segment_oracle_mean'],'train_bin_counts':out['train_bin_counts']},indent=2),flush=True)
 print('wrote',path,flush=True)
if __name__=='__main__':main()
