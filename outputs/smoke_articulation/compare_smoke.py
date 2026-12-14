import importlib.util,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path('.').resolve()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
import infer
from piano_perf.midi_io import parse_score_any, compute_score_features, parse_midi_performance, write_performance_midi

def load_mod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
s50=load_mod('s50',ROOT/'scripts'/'50_stage3_articulation_duration_head.py')

score=Path('/home/ubuntu/repos/errata-piano-data/asap/asap-dataset/Bach/Fugue/bwv_862/midi_score.mid')
notes=parse_score_any(score)
feats,_=compute_score_features(notes)
pitches=np.array([x.pitch for x in notes],dtype=np.int64)
model,normalizer,hp,ckpt=infer.load_model(ROOT/'checkpoints'/'errata-14m-30ep-durationw.pt')
targets=infer.predict_piece(model,normalizer,feats,pitches,list(infer.QUADRANT_VATS[2]),np.zeros(384,dtype=np.float32),12,1.6,1.0,42)
z_infer,info=infer.apply_articulation_head(targets,notes,feats,pitches,ROOT/'checkpoints'/'errata-14m-30ep-durationw-articulation-head.pt')

item={
    'score_feats':feats.astype(np.float32),
    'pitches':pitches,
    'score_onsets':np.array([x.onset for x in notes],dtype=np.float64),
    'score_durs':np.array([max(0.05,x.offset-x.onset) for x in notes],dtype=np.float64),
    'targets_v2':np.zeros((len(notes),5),dtype=np.float32),
}
head_payload=torch.load(ROOT/'checkpoints'/'errata-14m-30ep-durationw-articulation-head.pt',map_location='cpu',weights_only=False)
hp2=head_payload['hyperparams']
head=s50.ArticulationDurationHead(hp2['d_model'],hp2['nhead'],hp2['num_layers'],hp2['dim_ff'],hp2['dropout']).cuda().eval()
head.load_state_dict(head_payload['model_state'])
z_eval,off_eval,pr_eval=s50.infer_piece(head,item,targets.astype(np.float32),np.asarray(head_payload['feature_mean'],dtype=np.float32),np.asarray(head_payload['feature_std'],dtype=np.float32))

col2_diff=np.max(np.abs(z_infer[:,2]-z_eval[:,2]))
pn_infer,pp_infer=infer.reconstruct(notes,z_infer)
pn_eval,pp_eval=infer.reconstruct(notes,z_eval)
d_infer=np.array([x.offset-x.onset for x in pn_infer])
d_eval=np.array([x.offset-x.onset for x in pn_eval])
rec_diff=np.max(np.abs(d_infer-d_eval))
# Compare the CLI-written MIDI with a MIDI written from the independent Stage 3 evaluation path.
eval_midi_path=write_performance_midi(pn_eval,pp_eval,ROOT/'outputs'/'smoke_articulation'/'bwv862_head_stage3_reference.mid')
midi_notes,_,_=parse_midi_performance(str(ROOT/'outputs'/'smoke_articulation'/'bwv862_head.mid'))
eval_midi_notes,_,_=parse_midi_performance(str(eval_midi_path))
midi_notes=sorted(midi_notes,key=lambda x:(round(x.onset,5),x.pitch))
eval_midi_notes=sorted(eval_midi_notes,key=lambda x:(round(x.onset,5),x.pitch))
midi_d=np.array([x.offset-x.onset for x in midi_notes])
eval_midi_d=np.array([x.offset-x.onset for x in eval_midi_notes])
midi_diff=np.max(np.abs(midi_d-eval_midi_d)) if len(midi_d)==len(eval_midi_d) else float('nan')
sorted_midi_diff=np.max(np.abs(np.sort(midi_d)-np.sort(eval_midi_d))) if len(midi_d)==len(eval_midi_d) else float('nan')
bins=np.concatenate([[0.0],np.geomspace(0.02,6.0,20)])
h_cli=np.histogram(midi_d,bins=bins)[0]/max(len(midi_d),1)
h_eval=np.histogram(eval_midi_d,bins=bins)[0]/max(len(eval_midi_d),1)
hist_max_diff=float(np.max(np.abs(h_cli-h_eval)))
hist_l1=float(np.sum(np.abs(h_cli-h_eval)))
import hashlib,json
sha_cli=hashlib.sha256(open(ROOT/'outputs'/'smoke_articulation'/'bwv862_head.mid','rb').read()).hexdigest()
sha_eval=hashlib.sha256(open(eval_midi_path,'rb').read()).hexdigest()
print(json.dumps({
    'notes':len(notes),
    'target_col2_max_abs_diff_infer_vs_stage3_eval':float(col2_diff),
    'reconstructed_duration_max_abs_diff_seconds':float(rec_diff),
    'written_midi_duration_max_abs_diff_seconds':float(midi_diff),
    'written_midi_sorted_duration_max_abs_diff_seconds':float(sorted_midi_diff),
    'written_midi_duration_hist_max_abs_prob_diff':hist_max_diff,
    'written_midi_duration_hist_l1':hist_l1,
    'written_midi_sha256_equal':sha_cli==sha_eval,
    'written_midi_sha256':sha_cli,
    'stage3_reference_midi_sha256':sha_eval,
    'mean_abs_applied_offset':info['mean_abs_offset'],
    'max_abs_applied_offset':info['max_abs_offset'],
    'duration_seconds_infer_mean':float(np.mean(d_infer)),
    'duration_seconds_eval_mean':float(np.mean(d_eval)),
}))