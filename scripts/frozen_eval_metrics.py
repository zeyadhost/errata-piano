"""Shared frozen-test metric worker for controlled rows."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))

def load_module(name: str,path: Path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

s08=load_module("s08",ROOT/"scripts"/"08_step2_3_duration_and_data_policy.py")
s37=load_module("s37",ROOT/"scripts"/"37_stage2_t4_scaleup.py")
s39=load_module("s39",ROOT/"scripts"/"39_scaleup_pedal_interval_metrics.py")

def dwell_jsd(predicted, reference):
    bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])
    pred = np.clip(s39.dwells(predicted), 0, 32)
    ref = np.clip(s39.dwells(reference), 0, 32)
    return float(s39.js_divergence_hist(pred, ref, bins)) if len(pred) or len(ref) else 0.0


def performance_metric_job(args):
    it,pred_t,rit=args
    from piano_perf.evaluation import item_to_score_notes
    from piano_perf.midi_io import compute_expressive_jsds,extract_performance_distributions,js_divergence_hist,parse_midi_performance
    sn=item_to_score_notes(it)
    true_v2=it["targets_v2"]
    pn,pp=s08.reconstruct_decoupled_performance(sn,pred_t)
    rn_al,_=s08.reconstruct_decoupled_performance(sn,true_v2)
    rn_disk,rp_disk,_=parse_midi_performance(it["midi_performance_path"])
    dists=compute_expressive_jsds(pn,pp,rn_disk,rp_disk)
    px=extract_performance_distributions(pn,pp)["pedal"]
    rx=extract_performance_distributions(rn_disk,rp_disk)["pedal"]
    pa=np.asarray(px)[np.asarray(px)>=32];ra=np.asarray(rx)[np.asarray(rx)>=32]
    depth=float(js_divergence_hist(pa,ra,np.linspace(32.0,128.0,21)))
    pn_by={n.note_id:n for n in pn};rn_by={n.note_id:n for n in rn_al}
    on_p=np.array([pn_by[f"s{k}"].onset for k in range(len(sn))])
    on_r=np.array([rn_by[f"s{k}"].onset for k in range(len(sn))])
    dur_p=np.maximum(.05,it["score_durs"])*np.exp(np.clip(pred_t[:,2],-3.2,2.8))
    dur_r=np.maximum(.05,it["score_durs"])*np.exp(np.clip(true_v2[:,2],-3.2,2.8))
    vel_p=np.clip(pred_t[:,3]*127,1,127);vel_r=np.clip(true_v2[:,3]*127,1,127)
    mag=s37.s13.compute_matched_agreement_arrays(it["score_onsets"],vel_p,vel_r,on_p,on_r,dur_p,dur_r)
    segs=s39.generated_beat_segments(it,pred_t)
    interval=s39.s15.score_pedal_intervals(segs,rit["ref_segs"],rit["b0"],rit["b1"])
    return {
        "id":it["id"],"canonical_piece":it["canonical_piece"],
        "mean_ia":float(np.mean([dists[f"ia_{k}"] for k in ("velocity", "duration", "ioi", "pedal")])),
        "jsd_velocity":float(dists["jsd_velocity"]),"jsd_duration":float(dists["jsd_duration"]),"jsd_ioi":float(dists["jsd_ioi"]),"jsd_pedal":float(dists["jsd_pedal"]),
        "active_depth_jsd":depth,**{k:float(v) for k,v in mag.items()},
        "dwell_jsd":dwell_jsd(segs, rit["ref_segs"]),
        "pedal_interval_iou":float(interval["pedal_interval_iou"]),"pedal_start_err_beats":float(interval["pedal_start_err_beats"]),"pedal_end_err_beats":float(interval["pedal_end_err_beats"]),
    }

def metric_rows(items,refs,preds,executor):
    rows=list(executor.map(performance_metric_job,zip(items,preds,refs),chunksize=1))
    mag=s37.s13.aggregate_per_piece(rows)
    return {
        "mean_jsd":float(np.mean([np.mean([r["jsd_velocity"],r["jsd_duration"],r["jsd_ioi"],r["jsd_pedal"]]) for r in rows])),
        "jsd_velocity":float(np.mean([r["jsd_velocity"] for r in rows])),
        "jsd_duration":float(np.mean([r["jsd_duration"] for r in rows])),
        "jsd_ioi":float(np.mean([r["jsd_ioi"] for r in rows])),
        "jsd_pedal":float(np.mean([r["jsd_pedal"] for r in rows])),
        "matched_pearson_vel_r":mag["pearson_vel_r"],"matched_pearson_ioi_r":mag["pearson_ioi_r"],"matched_pearson_dur_r":mag["pearson_dur_r"],
        "active_depth_jsd":float(np.mean([r["active_depth_jsd"] for r in rows])),
        "dwell_jsd":float(np.mean([r["dwell_jsd"] for r in rows])),
        "pedal_interval_iou":float(np.mean([r["pedal_interval_iou"] for r in rows])),
        "pedal_start_err_beats":float(np.mean([r["pedal_start_err_beats"] for r in rows])),
        "pedal_end_err_beats":float(np.mean([r["pedal_end_err_beats"] for r in rows])),
    },rows
