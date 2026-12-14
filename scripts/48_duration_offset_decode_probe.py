"""Stage 2a decode-only probe: sampled per-performance log-duration offsets.

No training. The primary empirical offset distribution is the within-piece residual of each
ASAP training performance's mean log beat-duration ratio around that piece's training mean.
This is the performance-specific duration degree of freedom available for unseen pieces. A
global-deviation sensitivity row is reported separately because it conflates piece identity
with performance variation and is not the primary estimate.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

s08=load_module("s08",ROOT/"scripts"/"08_step2_3_duration_and_data_policy.py")
s37=load_module("s37",ROOT/"scripts"/"37_stage2_t4_scaleup.py")

from piano_perf.config import DEFAULT_SEED,OUTPUTS_DIR,seed_everything
from piano_perf.evaluation import item_to_score_notes
from piano_perf.midi_io import compute_expressive_jsds,parse_midi_performance

PRED_CACHE=OUTPUTS_DIR/"quality14m30_stagec_predictions.pkl"
STAGE1=OUTPUTS_DIR/"quality14m30_duration_stage1_diagnosis.json"
OUT_JSON=OUTPUTS_DIR/"quality14m30_duration_offset_probe.json"
OUT_MD=OUTPUTS_DIR/"quality14m30_duration_offset_probe.md"
N_SAMPLES=8


def duration_jsd(it,pred_t):
    sn=item_to_score_notes(it)
    pn,pp=s08.reconstruct_decoupled_performance(sn,pred_t)
    rn,rp,_=parse_midi_performance(it["midi_performance_path"])
    return float(compute_expressive_jsds(pn,pp,rn,rp)["jsd_duration"])


def job(args):
    idx,it,pred_t,offsets=args
    vals=[]
    for off in offsets:
        z=pred_t.copy()
        z[:,2]=np.clip(z[:,2].astype(float)+float(off),-3.2,2.8)
        vals.append(duration_jsd(it,z))
    return idx,vals


def summarize(name,baseline,rows):
    arr=np.asarray([r["offset_jsds"] for r in rows],float)  # perf x sample
    base=np.asarray(baseline,float)
    first=arr[:,0]
    flat=arr.reshape(-1)
    return {
        "scheme":name,
        "baseline_duration_jsd":float(np.mean(base)),
        "one_sample_mean_jsd":float(np.mean(first)),
        "one_sample_mean_improvement":float(np.mean(base)-np.mean(first)),
        "one_sample_median_jsd":float(np.median(first)),
        "eight_sample_expected_mean_jsd":float(np.mean(flat)),
        "eight_sample_expected_improvement":float(np.mean(base)-np.mean(flat)),
        "eight_sample_per_perf_mean_jsd":float(np.mean(arr)),
        "eight_sample_sd_over_samples":float(np.mean(np.std(arr,axis=1))),
        "oracle_best_of_8_mean_jsd":float(np.mean(np.min(arr,axis=1))),
        "oracle_best_of_8_improvement":float(np.mean(base)-np.mean(np.min(arr,axis=1))),
        "oracle_worst_of_8_mean_jsd":float(np.mean(np.max(arr,axis=1))),
        "per_performance_rows":rows,
    }


def main():
    t0=time.time();seed_everything(DEFAULT_SEED)
    data=s37.load_training_arrays()
    train=data["bundle"]["asap_train"];items=data["bundle"]["asap_test"]
    preds=pickle.load(open(PRED_CACHE,"rb"))
    s1=json.loads(STAGE1.read_text())
    perf_base={r["id"]:float(r["official_duration_jsd"]) for r in s1["bias_spread"]["pieces"] for _ in []}  # unused placeholder
    # Recompute per-performance baseline only when needed; stage1 stores it per performance
    # internally only in aggregated form, so use the official cached diagnostic rows when present.
    baseline=[]
    for it,pred_t in zip(items,preds):
        baseline.append(duration_jsd(it,pred_t))

    means=[];by={}
    for it in train:
        x=float(np.mean(np.clip(it["targets_v2"][:,2],-3.2,2.8)))
        means.append(x);by.setdefault(it["canonical_piece"],[]).append(x)
    piece_res=[];global_dev=[]
    gmean=float(np.mean(means))
    for it in train:
        x=float(np.mean(np.clip(it["targets_v2"][:,2],-3.2,2.8)))
        piece_res.append(x-float(np.mean(by[it["canonical_piece"]])))
        global_dev.append(x-gmean)
    dists={
        "piece_residual_primary":np.asarray(piece_res,float),
        "global_deviation_sensitivity":np.asarray(global_dev,float),
    }

    summaries={}
    for name,dist in dists.items():
        jobs=[]
        all_offsets=[]
        for idx,(it,pred_t) in enumerate(zip(items,preds)):
            rng=np.random.default_rng(DEFAULT_SEED+77000+idx*1000)
            offs=rng.choice(dist,size=N_SAMPLES,replace=True).astype(float)
            all_offsets.append(offs)
            jobs.append((idx,it,pred_t,offs))
        rows=[]
        with ProcessPoolExecutor(max_workers=8) as ex:
            for idx,vals in ex.map(job,jobs,chunksize=1):
                it=items[idx]
                rows.append({
                    "idx":idx,"id":it["id"],"canonical_piece":it["canonical_piece"],
                    "baseline_duration_jsd":baseline[idx],
                    "offsets":[float(x) for x in all_offsets[idx]],
                    "offset_jsds":[float(x) for x in vals],
                })
        rows.sort(key=lambda x:x["idx"])
        summaries[name]=summarize(name,baseline,rows)

    oracle=float(np.mean([r["mean_corrected_jsd"] for r in s1["bias_spread"]["pieces"]]))
    # The line above is piece-aggregated; use the exact performance-level number reported in Stage 1.
    oracle=float(s1["bias_spread"]["summary_mean_per_performance"]["mean_corrected_jsd"])
    out={
        "script":"scripts/48_duration_offset_decode_probe.py",
        "checkpoint":"checkpoints/errata-14m-30ep.pt",
        "decode":"cached primary stochastic cfg1.60 sigma0 1.00; only target col2 shifted per performance",
        "n_train_performances":len(train),"n_test_performances":len(items),"n_samples_per_performance":N_SAMPLES,
        "offset_distribution":{
            name:{
                "definition":"within-piece residual of per-performance mean log beat-duration ratio" if name.startswith("piece") else "per-performance mean log beat-duration ratio minus global training mean",
                "n":int(len(dist)),"mean":float(np.mean(dist)),"std":float(np.std(dist)),
                "quantiles":{str(q):float(np.quantile(dist,q)) for q in [0,.05,.25,.5,.75,.95,1]},
            } for name,dist in dists.items()
        },
        "baseline_duration_jsd":float(np.mean(baseline)),
        "oracle_per_performance_mean_matched_jsd_from_stage1":oracle,
        "summaries":summaries,
        "wall_clock_sec":time.time()-t0,
    }
    OUT_JSON.write_text(json.dumps(out,indent=2))

    lines=["# Stage 2a duration-offset decode probe\n",
    "Decode-only probe on the published Errata-14M 30ep checkpoint. One sampled offset is added to every note's log beat-duration ratio within a performance. Positive offsets make all durations longer. The primary distribution is the ASAP train within-piece residual of per-performance mean log duration ratio; the global-deviation row is a sensitivity analysis, not the primary estimate.\n",
    "| scheme | baseline JSD | 1-sample mean JSD | 1-sample gain | 8-sample expected JSD | 8-sample gain | oracle best-of-8 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,s in summaries.items():
        lines.append(f"| {name} | {s['baseline_duration_jsd']:.4f} | {s['one_sample_mean_jsd']:.4f} | {s['one_sample_mean_improvement']:+.4f} | {s['eight_sample_expected_mean_jsd']:.4f} | {s['eight_sample_expected_improvement']:+.4f} | {s['oracle_best_of_8_mean_jsd']:.4f} |")
    lines.append(f"\nOracle per-performance mean matching from Stage 1 leaves **{oracle:.4f}** duration JSD. Best-of-8 is an oracle diagnostic only, not a valid decode rule.\n")
    for name,dist in dists.items():
        lines.append(f"{name}: std {float(np.std(dist)):.4f}, 5–95% range {float(np.quantile(dist,.05)):+.3f} to {float(np.quantile(dist,.95)):+.3f} log units.\n")
    OUT_MD.write_text("\n".join(lines))
    print(json.dumps({k:{kk:v[kk] for kk in v if kk!='per_performance_rows'} for k,v in summaries.items()},indent=2))
    print("wrote",OUT_JSON,OUT_MD)

if __name__=="__main__":
    main()
