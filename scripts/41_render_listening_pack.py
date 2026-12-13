"""Render the fixed Errata launch listening pack.

Frozen-test excerpts only. Every file uses the same Salamander/FluidSynth renderer,
loudness normalisation, cfg/sigma/steps, and central 256-note excerpt windows. Batch mode
writes index.md with the exact single-file command needed to reproduce each artifact.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))

from piano_perf.config import CHECKPOINTS_DIR,DATA_PROCESSED,OUTPUTS_DIR
from piano_perf.evaluation import predict_full_piece_batched
from piano_perf.midi_io import NoteEvent,write_performance_midi


def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

s08=load_module('s08',ROOT/'scripts/08_step2_3_duration_and_data_policy.py')
s37=load_module('s37',ROOT/'scripts/37_stage2_t4_scaleup.py')
s11=load_module('s11',ROOT/'scripts/11_step5_render_audio_and_ab_site.py')

OUT=OUTPUTS_DIR/'listening-pack'
EXCERPTS={
 'chopin-etude-op25-10':{'canonical_piece':'chopin/etudes_op_25/10','performance_id':'Chopin/Etudes_op_25/10/Ahn02.mid','start':1518,'end':1774,'label':'Chopin Etude op.25 no.10','quadrant':1},
 'bach-fugue-bwv862':{'canonical_piece':'bach/fugue/bwv_862','performance_id':'Bach/Fugue/bwv_862/Song04M.mid','start':303,'end':559,'label':'Bach Fugue BWV 862','quadrant':2},
 'rachmaninoff-prelude-op23-4':{'canonical_piece':'rachmaninoff/preludes_op_23/4','performance_id':'Rachmaninoff/Preludes_op_23/4/ChenGuang12M.mid','start':517,'end':773,'label':'Rachmaninoff Prelude op.23 no.4','quadrant':2},
}
MODELS={
 'errata-1.3m':{'checkpoint':CHECKPOINTS_DIR/'errata-1.3m.pt','display':'Errata-1.3M'},
 'errata-14m':{'checkpoint':CHECKPOINTS_DIR/'errata-14m.pt','display':'Errata-14M'},
}
SEEDS=[42,7]
DEFAULTS={'cfg':1.60,'sigma0':1.0,'steps':12}


def find_item(bundle,ex):
 hits=[x for x in bundle['asap_test'] if x['canonical_piece']==ex['canonical_piece'] and x['id']==ex['performance_id']]
 assert len(hits)==1,(ex,hits)
 return hits[0]


def excerpt_item(it,ex):
 st,en=ex['start'],ex['end']
 return {'score_feats':it['score_feats'][st:en],'pitches':it['pitches'][st:en],'score_onsets':it['score_onsets'][st:en],'score_durs':it['score_durs'][st:en]}


def generate_excerpt(model,norm,sub,vat,txt,seed,cfg,sigma0,steps):
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 def cb(sf_b,pit_b,pm_b,b_st):
  # Deterministic child stream per window; the CLI seed is the base seed shown in the filename.
  child_seed=int(seed+b_st[0])
  return s37.sample_v2_batch_gpu(model,norm,sf_b,pit_b,pm_b,vat,txt,mode='both_on',num_steps=steps,cfg_scale=cfg,sigma_0=sigma0,seed=child_seed,device=device)
 return predict_full_piece_batched(sub,cb,window_len=128,stride=96)


def command_for(piece,model,seed,cfg,sigma0,steps):
 return f"python scripts/41_render_listening_pack.py --piece {piece} --model {model} --seed {seed} --cfg {cfg:.2f} --sigma0 {sigma0:.2f} --steps {steps}"


def midi_stats(mid_path):
 import pretty_midi
 pm=pretty_midi.PrettyMIDI(str(mid_path))
 notes=[n for inst in pm.instruments for n in inst.notes]
 vels=np.array([n.velocity for n in notes],dtype=float)
 dur=max((n.end for n in notes),default=0.0)
 cc=[]
 for inst in pm.instruments:
  cc.extend([c for c in inst.control_changes if c.number==64])
 active=sum(1 for c in cc if c.value>=64);total=max(len(cc),1)
 beats=pm.get_beats()
 tempo=float((len(beats)-1)/max(beats[-1]-beats[0],1e-6)*60) if len(beats)>2 else 0.0
 return {'n_notes':len(notes),'duration_sec':float(dur),'velocity_mean':float(vels.mean()),'velocity_std':float(vels.std()),'velocity_min':int(vels.min()),'velocity_max':int(vels.max()),'pedal_events':len(cc),'pedal_active_fraction_of_events':active/total,'approx_beats_per_min':tempo}


def render_one(bundle,empkg,piece,model_key,seed,cfg,sigma0,steps):
 ex=EXCERPTS[piece];mspec=MODELS[model_key]
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'wav').mkdir(exist_ok=True)
 ck,model,norm=s37.load_model(mspec['checkpoint'])
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 model=model.to(device);model.eval()
 it=find_item(bundle,ex);sub=excerpt_item(it,ex)
 q=int(ex['quadrant'])
 vat=np.array(empkg['quad_vats'][q],dtype=np.float32)
 txt=np.asarray(empkg['quad_text_embs_all'][q][0],dtype=np.float32)
 sn=[NoteEvent(int(p),float(o),float(o+max(.05,d))) for p,o,d in zip(sub['pitches'],sub['score_onsets'],sub['score_durs'])]
 pred=generate_excerpt(model,norm,sub,vat,txt,seed,cfg,sigma0,steps)
 pn,pp=s08.reconstruct_decoupled_performance(sn,pred)
 stem=f'{piece}-{model_key}-seed{seed}'
 mid=write_performance_midi(pn,pp,OUT/f'{stem}.mid')
 aud=s11.render_and_normalize_midi(mid,OUT/'wav'/f'{stem}.wav',OUT/f'{stem}.mp3')
 model=model.cpu()
 if device.type=='cuda':torch.cuda.empty_cache()
 st=midi_stats(mid)
 rec={'piece':piece,'piece_label':ex['label'],'model':model_key,'model_display':mspec['display'],'seed':seed,'cfg':cfg,'sigma0':sigma0,'steps':steps,'quadrant':q,'command':command_for(piece,model_key,seed,cfg,sigma0,steps),'midi':f'{stem}.mid','mp3':f'{stem}.mp3','audio':aud,'midi_stats':st,'checkpoint':str(mspec['checkpoint']),'window':{'performance_id':ex['performance_id'],'start_note':ex['start'],'end_note':ex['end'],'notes':ex['end']-ex['start']}}
 return rec


def honest_note(rec):
 s=rec['midi_stats']
 return (f"{s['n_notes']} notes over {s['duration_sec']:.1f}s; velocity mean {s['velocity_mean']:.1f}, "
         f"spread {s['velocity_std']:.1f}, range {s['velocity_min']}–{s['velocity_max']}; "
         f"{s['pedal_events']} pedal events.")


def comparison_note(a,b):
 sa,sb=a['midi_stats'],b['midi_stats']
 dt=sb['duration_sec']-sa['duration_sec']
 dv=sb['velocity_mean']-sa['velocity_mean']
 ds=sb['velocity_std']-sa['velocity_std']
 dp=sb['pedal_events']-sa['pedal_events']
 return (f"{b['model_display']} is {abs(dt):.1f}s {'slower' if dt>=0 else 'faster'}, "
         f"mean velocity {abs(dv):.1f} {'higher' if dv>=0 else 'lower'}, "
         f"velocity spread {abs(ds):.1f} {'wider' if ds>=0 else 'narrower'}, "
         f"and uses {abs(dp)} {'more' if dp>=0 else 'fewer'} pedal events than {a['model_display']}.")


def seed_note(a,b):
 sa,sb=a['midi_stats'],b['midi_stats']
 dt=sb['duration_sec']-sa['duration_sec']
 dv=sb['velocity_mean']-sa['velocity_mean']
 return (f"seed {b['seed']} is {abs(dt):.1f}s {'slower' if dt>=0 else 'faster'} and "
         f"mean velocity {abs(dv):.1f} {'higher' if dv>=0 else 'lower'} than seed {a['seed']}.")


def write_index(records):
 lines=['# Errata listening pack','','Frozen ASAP test excerpts. Every render uses the Salamander Grand Piano SF2, FluidSynth `-ni -g 0.65 -R 1 -C 0 -r 48000`, 192 kbps MP3, -16.0 LUFS integrated loudness, -1.0 dBFS true-peak ceiling, cfg 1.60, sigma0 1.00, and 12 Euler ODE steps. Seeds are the stochastic decode base seeds 42 and 7; per-window child streams add the window start. These are performance renders, not preference claims.','','The slow lyrical excerpt is Rachmaninoff Prelude op.23 no.4, selected from the frozen test split because the existing 14M per-piece evaluation places it among the model\'s weakest slow lyrical pieces.','','| file | command | honest note |','| --- | --- | --- |']
 for r in records:
  lines.append(f"| `{r['mp3']}` | `{r['command']}` | {honest_note(r)} |")
 lines += ['','## Model-pair observations','','Objective differences only; neither line is a preference claim.']
 for piece in EXCERPTS:
  for seed in SEEDS:
   pair=[r for r in records if r['piece']==piece and r['seed']==seed]
   a=next(r for r in pair if r['model']=='errata-1.3m');b=next(r for r in pair if r['model']=='errata-14m')
   lines.append(f"- {a['piece_label']}, seed {seed}: {comparison_note(a,b)}")
 lines += ['','## Seed-pair observations']
 for piece in EXCERPTS:
  for model in MODELS:
   pair=[r for r in records if r['piece']==piece and r['model']==model]
   a=next(r for r in pair if r['seed']==42);b=next(r for r in pair if r['seed']==7)
   lines.append(f"- {a['piece_label']}, {a['model_display']}: {seed_note(a,b)}")
 lines += ['','## Excerpt windows','','| piece | frozen-test performance | notes | quadrant |','| --- | --- | --- | --- |']
 seen=set()
 for r in records:
  if r['piece'] in seen:continue
  seen.add(r['piece']);w=r['window']
  lines.append(f"| {r['piece_label']} | `{w['performance_id']}` | {w['start_note']}–{w['end_note']} exclusive, {w['notes']} notes | {r['quadrant']} |")
 lines += ['','## Decode settings','','cfg 1.60; sigma0 1.00; 12 explicit Euler steps; window length 128; stride 96; emotion quadrant fixed per excerpt as listed above. The same fixed settings were used for both models and both seeds.']
 (OUT/'index.md').write_text('\n'.join(lines)+'\n')
 (OUT/'manifest.json').write_text(json.dumps({'records':records,'settings':{'cfg':1.60,'sigma0':1.0,'steps':12,'soundfont':'SalamanderGrandPiano-V3+20200602.sf2','loudness_lufs':-16.0,'peak_dbfs':-1.0}},indent=2))


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--piece',choices=list(EXCERPTS))
 ap.add_argument('--model',choices=list(MODELS))
 ap.add_argument('--seed',type=int,choices=SEEDS)
 ap.add_argument('--cfg',type=float,default=DEFAULTS['cfg'])
 ap.add_argument('--sigma0',type=float,default=DEFAULTS['sigma0'])
 ap.add_argument('--steps',type=int,default=DEFAULTS['steps'])
 ap.add_argument('--all',action='store_true')
 args=ap.parse_args()
 t0=time.time()
 bundle=pickle.load(open(DATA_PROCESSED/'scaleup_asap_bundle.pkl','rb'))
 empkg=pickle.load(open(DATA_PROCESSED/'scaleup_emopia_classifiers.pkl','rb'))
 if args.all or not (args.piece and args.model and args.seed is not None):
  records=[]
  for piece in EXCERPTS:
   for model in MODELS:
    for seed in SEEDS:
     rec=render_one(bundle,empkg,piece,model,seed,args.cfg,args.sigma0,args.steps)
     records.append(rec)
     print(json.dumps({'done':rec['mp3'],'duration_sec':rec['audio']['audio_duration_sec']}),flush=True)
  write_index(records)
  print(json.dumps({'index':str(OUT/'index.md'),'n_mp3':len(list(OUT.glob('*.mp3'))),'n_midi':len(list(OUT.glob('*.mid'))),'wall_clock_sec':time.time()-t0},indent=2))
 else:
  rec=render_one(bundle,empkg,args.piece,args.model,args.seed,args.cfg,args.sigma0,args.steps)
  print(json.dumps(rec,indent=2))

if __name__=='__main__':main()
