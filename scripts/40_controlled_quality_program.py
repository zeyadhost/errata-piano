"""Controlled 109M quality programme: capacity-only vs capacity+distributional-loss.

Rows are intentionally limited to one controlled change:
  A capacity109: same pool/split/mixture/recipe as the 14M T4 run, only capacity changes.
  B distloss109: same as A, plus a small endpoint 1D sliced-Wasserstein term on velocity/duration.

Frozen ASAP test is evaluated only after validation-selected training finishes. Primary
stochastic metrics use the exact seed-42 rule; two extra stochastic decode seeds are measured
only to report run-to-run variance.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pickle
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.models.stage2_cfm import Stage2CFMModel


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s08 = load_module("s08", ROOT / "scripts" / "08_step2_3_duration_and_data_policy.py")
s37 = load_module("s37", ROOT / "scripts" / "37_stage2_t4_scaleup.py")
s39 = load_module("s39", ROOT / "scripts" / "39_scaleup_pedal_interval_metrics.py")

RESULT_OUT = OUTPUTS_DIR / "quality109_controlled_eval.json"
PRED_CACHE = OUTPUTS_DIR / "quality109_controlled_predictions.pkl"
METRIC_CACHE = OUTPUTS_DIR / "quality109_controlled_metric_cache.json"
SUMMARY_MD = OUTPUTS_DIR / "quality109_controlled_report.md"

HP = {
    "d_model": 768, "nhead": 12, "num_layers": 10, "dim_ff": 3072, "dropout": 0.10,
    "epochs": 10, "windows_per_epoch": 8960, "batch_size": 64,
    "lr": 1.6e-3, "weight_decay": 3e-4, "grad_clip": 1.0,
    "p_emo": 0.20, "p_txt": 0.20, "p_both": 0.15, "seed": DEFAULT_SEED,
    "ode_steps": 12, "precision": "fp16_gradscaler",
}

RUNS = {
    "capacity109": {
        "checkpoint": CHECKPOINTS_DIR / "errata-109m-capacity.pt",
        "train_out": OUTPUTS_DIR / "quality109_capacity_train.json",
        "dist_lambda": 0.0,
        "description": "capacity only; same recipe as Errata-14M except width/depth",
    },
    "distloss109": {
        "checkpoint": CHECKPOINTS_DIR / "errata-109m-distloss.pt",
        "train_out": OUTPUTS_DIR / "quality109_distloss_train.json",
        "dist_lambda": 0.10,
        "description": "same capacity/recipe plus endpoint sliced-Wasserstein velocity+duration marginal loss",
    },
}

MATCHED_FLOORS = {
    "mean_jsd": 0.05905285419227847,
    "jsd_velocity": 0.031780625894843526,
    "jsd_duration": 0.03999959161011976,
    "jsd_ioi": 0.03317083630031059,
    "jsd_pedal": 0.13126036296384,
    "active_depth_jsd": 0.14260342239029744,
    "dwell_jsd": 0.23939357439974512,
    "pedal_interval_iou": 0.6743507170550394,
    "matched_velocity_r_human": 0.6525,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cfm_components(model, batch, p_emo=0.20, p_txt=0.20, p_both=0.15, dim_weights=(1.0,1.0,1.35,1.25,1.25), dist_lambda=0.0):
    """CFM MSE plus optional endpoint empirical 1D Wasserstein marginal term on duration/velocity.

    For rectified flow, x_t + (1-t) v_theta is the implied endpoint when the learned field is
    locally consistent. The distributional term compares sorted valid-note endpoint values with
    sorted target values per batch for log duration ratio (dim 2) and velocity (dim 3). Sorting
    paired empirical samples is the standard exact 1D empirical Wasserstein-1 estimator up to the
    mean absolute quantile error. It uses the same note/loss masks as the main objective.
    """
    x1=batch["tgt"];b=x1.size(0);device=x1.device
    x0=torch.randn_like(x1)
    t=torch.rand(b,device=device)*(1.0-2e-4)+1e-4
    tv=t.view(b,1,1)
    xt=(1.0-tv)*x0+tv*x1
    ut=x1-x0
    if model.training:
        u=torch.rand(b,device=device)
        d_both=u<p_both
        d_emo=d_both|((u>=p_both)&(u<p_both+p_emo))
        d_txt=d_both|((u>=p_both+p_emo)&(u<p_both+p_emo+p_txt))
    else:
        d_emo=d_txt=None
    vp=model.forward(xt,t,batch["sf"],batch["pit"],batch["vat"],batch["txt"],pad_mask=batch["pm"],drop_mask_vat=d_emo,drop_mask_text=d_txt,domain_ids=batch["dom"])
    valid=(~batch["pm"]).unsqueeze(-1).float()
    w_dim=torch.tensor(dim_weights,dtype=torch.float32,device=device).view(1,1,5)
    m_dim=batch["lmask"].unsqueeze(1)*w_dim
    w=valid*m_dim
    cfm=(((vp-ut)**2)*w).sum()/torch.clamp(w.sum(),min=1.0)

    if dist_lambda <= 0.0:
        z=torch.zeros((),device=device,dtype=torch.float32)
        return cfm,cfm.detach().float(),z

    pred_end=xt+(1.0-tv)*vp
    base_mask=valid*batch["lmask"].unsqueeze(1)
    sw=torch.zeros((),device=device,dtype=torch.float32)
    for dim in (2,3):
        m=base_mask[...,dim] > 0.5
        pv=pred_end[...,dim][m].float()
        tvv=x1[...,dim][m].float()
        if pv.numel() >= 8:
            ps=torch.sort(pv).values
            ts=torch.sort(tvv).values
            sw=sw+torch.mean(torch.abs(ps-ts))
    total=cfm+float(dist_lambda)*sw
    return total,cfm.detach().float(),sw.detach().float()


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_run(run_name: str) -> Dict[str, Any]:
    spec=RUNS[run_name]
    seed_everything(DEFAULT_SEED)
    device=torch.device("cuda")
    assert torch.cuda.is_available()
    data=s37.load_training_arrays()
    a_sf,a_pit,a_tgt,a_pm,a_q=data["a"]
    v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt=data["val"]
    m_sf,m_pit,m_tgt,m_pm,m_q=data["m"]
    e_sf,e_pit,e_tgt,e_pm,e_q=data["e"]
    normalizer=data["normalizer"]
    quad_vats=data["quad_vats"];quad_text_embs_all=data["quad_text_embs_all"]

    hp=dict(HP)
    hp["dist_lambda"]=spec["dist_lambda"]
    hp["controlled_change"]=spec["description"]
    model=Stage2CFMModel(d_model=hp["d_model"],nhead=hp["nhead"],num_layers=hp["num_layers"],dim_ff=hp["dim_ff"],dropout=hp["dropout"],use_emotion_vec=True,use_text_emb=True,cond_dropout_prob=0.0).to(device)
    n_params=sum(p.numel() for p in model.parameters())
    print(f"{run_name} params={n_params} dist_lambda={spec['dist_lambda']} device={torch.cuda.get_device_name(0)}",flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=hp["lr"],weight_decay=hp["weight_decay"])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=hp["epochs"])
    scaler=torch.amp.GradScaler("cuda")

    val_ds=s08.MaskedCFMDataset(v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt,np.zeros(len(v_sf),dtype=np.int8),np.ones((len(v_sf),5),dtype=np.float32))
    val_loader=DataLoader(val_ds,batch_size=64,shuffle=False,pin_memory=True)
    rng_r=np.random.default_rng(DEFAULT_SEED)
    weights={"asap":0.56,"maestro":0.32,"emopia":0.12}
    n_ep=hp["windows_per_epoch"]
    hist=[]
    best_val=float("inf");best_ep=0;best_state=None
    nan_total=0
    t0=time.time()

    for ep in range(1,hp["epochs"]+1):
        ep_t=time.time()
        if ep >= hp["epochs"]-1:
            wa,wm,we=0.78,0.10,0.12
        else:
            wa,wm,we=weights["asap"],weights["maestro"],weights["emopia"]
        parts=[]
        na=int(n_ep*wa)
        idx=rng_r.choice(len(a_sf),size=na,replace=True)
        parts.append((a_sf[idx],a_pit[idx],a_tgt[idx],a_pm[idx],a_q[idx],np.zeros(na,dtype=np.int8),np.ones((na,5),dtype=np.float32)))
        nm=int(n_ep*wm)
        idx=rng_r.choice(len(m_sf),size=nm,replace=True)
        lm=np.tile(np.array([0.0,1.0,1.0,1.0,1.0],dtype=np.float32),(nm,1))
        parts.append((m_sf[idx],m_pit[idx],m_tgt[idx],m_pm[idx],m_q[idx],np.ones(nm,dtype=np.int8),lm))
        ne=n_ep-na-nm
        idx=rng_r.choice(len(e_sf),size=ne,replace=True)
        lm=np.tile(np.array([0.0,1.0,1.0,1.0,1.0],dtype=np.float32),(ne,1))
        parts.append((e_sf[idx],e_pit[idx],e_tgt[idx],e_pm[idx],e_q[idx],np.full(ne,3,dtype=np.int8),lm))

        ep_sf=np.concatenate([p[0] for p in parts]);ep_pit=np.concatenate([p[1] for p in parts]);ep_tgt=np.concatenate([p[2] for p in parts]);ep_pm=np.concatenate([p[3] for p in parts]);ep_q=np.concatenate([p[4] for p in parts]);ep_dom=np.concatenate([p[5] for p in parts]);ep_lm=np.concatenate([p[6] for p in parts])
        ep_vat=np.array([quad_vats[int(q)] for q in ep_q],dtype=np.float32)
        ep_txt=np.stack([quad_text_embs_all[int(q)][int(rng_r.integers(0,len(quad_text_embs_all[int(q)])))] for q in ep_q],axis=0)
        loader=DataLoader(s08.MaskedCFMDataset(ep_sf,ep_pit,ep_tgt,ep_pm,ep_vat,ep_txt,ep_dom,ep_lm),batch_size=hp["batch_size"],shuffle=True,pin_memory=True)
        model.train();tr_cfm=tr_dist=tr_obj=0.0;tr_n=0;nan_batches=0
        for batch in tqdm(loader,desc=f"{run_name} train ep{ep}",leave=False):
            batch=move_batch(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                loss,cfm,dist=cfm_components(model,batch,p_emo=hp["p_emo"],p_txt=hp["p_txt"],p_both=hp["p_both"],dist_lambda=spec["dist_lambda"])
            if not torch.isfinite(loss):
                nan_batches+=1;nan_total+=1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),hp["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tr_obj+=float(loss.detach().cpu());tr_cfm+=float(cfm.cpu());tr_dist+=float(dist.cpu());tr_n+=1
        sched.step()

        model.eval();va_cfm=va_dist=va_obj=0.0;va_n=0
        with torch.no_grad():
            for batch in val_loader:
                batch=move_batch(batch,device)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss,cfm,dist=cfm_components(model,batch,p_emo=0.0,p_txt=0.0,p_both=0.0,dist_lambda=spec["dist_lambda"])
                va_obj+=float(loss.cpu());va_cfm+=float(cfm.cpu());va_dist+=float(dist.cpu());va_n+=1
        rec={
            "epoch":ep,
            "train_objective":tr_obj/max(tr_n,1),"train_cfm":tr_cfm/max(tr_n,1),"train_dist_w1":tr_dist/max(tr_n,1),
            "val_objective":va_obj/max(va_n,1),"val_cfm":va_cfm/max(va_n,1),"val_dist_w1":va_dist/max(va_n,1),
            "nan_batches":nan_batches,"lr":float(sched.get_last_lr()[0]),
            "elapsed_sec":time.time()-t0,"epoch_sec":time.time()-ep_t,"gpu_mem_mb":torch.cuda.max_memory_allocated()/1e6,
        }
        hist.append(rec)
        print(json.dumps(rec),flush=True)
        if rec["val_objective"] < best_val:
            best_val=rec["val_objective"];best_ep=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save({
                "stage":f"errata-109m-{run_name}","model_state":best_state,"normalizer":normalizer.state_dict(),"hyperparams":hp,
                "selected_cfg_scale":1.6,"selected_sigma_0":1.0,"best_val_objective":best_val,"best_epoch":best_ep,
                "n_train_perfs":1377,"target_version":"v2_decoupled_bar_spb_beat_dur_keyrel","eval_source_id":0,
                "quality_programme":"controlled row; frozen test evaluated only after validation-selected training",
            },spec["checkpoint"])
        state={"run":run_name,"n_params":n_params,"hyperparams":hp,"history":hist,"best_val_objective":best_val,"best_epoch":best_ep,"nan_batches_total":nan_total,"train_wall_sec":time.time()-t0,"train_gpu_hours_single_t4":(time.time()-t0)/3600.0}
        spec["train_out"].write_text(json.dumps(state,indent=2))

    train_sec=time.time()-t0
    state={"run":run_name,"n_params":n_params,"hyperparams":hp,"history":hist,"best_val_objective":best_val,"best_epoch":best_ep,"nan_batches_total":nan_total,"train_wall_sec":train_sec,"train_gpu_hours_single_t4":train_sec/3600.0,"checkpoint":str(spec["checkpoint"])}
    spec["train_out"].write_text(json.dumps(state,indent=2))
    print(f"{run_name} training done best_ep={best_ep} best_val={best_val:.5f} sec={train_sec:.1f}",flush=True)
    return state


def load_model(path: Path):
    return s37.load_model(path)


@torch.no_grad()
def predict_split_gpu_seed(model,normalizer,items,em_perf_clf,quad_vats,quad_text_embs,sigma_0=1.0,cfg_scale=1.6,num_steps=12,seed_offset=0):
    device=torch.device("cuda")
    model=model.to(device);model.eval()
    preds=[]
    for idx_i,it in enumerate(tqdm(items,desc=f"predict seed+{seed_offset}",leave=False)):
        q=int(em_perf_clf.predict(it["perf_emo_feats"][None,:])[0])
        v=np.array(quad_vats[q],dtype=np.float32)
        tx=np.asarray(quad_text_embs[q][0],dtype=np.float32)
        def cb(sf_b,pit_b,pm_b,b_st,_i=idx_i,_v=v,_t=tx,_sg=sigma_0,_off=seed_offset):
            return s37.sample_v2_batch_gpu(model,normalizer,sf_b,pit_b,pm_b,_v,_t,mode="both_on",num_steps=num_steps,cfg_scale=cfg_scale,sigma_0=_sg,seed=DEFAULT_SEED+_off+_i*1000+b_st[0],device=device)
        preds.append(s37.predict_full_piece_batched(it,cb,window_len=128,stride=96))
    model=model.cpu()
    torch.cuda.empty_cache()
    return preds


def pedal_interval_summary(items,refs,preds):
    dwell_bins=np.concatenate([[0.0],np.geomspace(0.05,32.0,20)])
    rows=[]
    for idx,(it,rit) in enumerate(zip(items,refs)):
        assert it["id"]==rit["id"]
        segs=s39.generated_beat_segments(it,preds[idx])
        pdw=np.clip(s39.dwells(segs),0,32);rdw=np.clip(s39.dwells(rit["ref_segs"]),0,32)
        interval=s39.s15.score_pedal_intervals(segs,rit["ref_segs"],rit["b0"],rit["b1"])
        rows.append({"dwell_jsd":float(s39.js_divergence_hist(pdw,rdw,dwell_bins)) if len(pdw) or len(rdw) else 0.0,"pedal_interval_iou":float(interval["pedal_interval_iou"]),"pedal_start_err_beats":float(interval["pedal_start_err_beats"]),"pedal_end_err_beats":float(interval["pedal_end_err_beats"])})
    return {
        "dwell_jsd":float(np.mean([r["dwell_jsd"] for r in rows])),
        "pedal_interval_iou":float(np.mean([r["pedal_interval_iou"] for r in rows])),
        "pedal_start_err_beats":float(np.mean([r["pedal_start_err_beats"] for r in rows])),
        "pedal_end_err_beats":float(np.mean([r["pedal_end_err_beats"] for r in rows])),
    }


def _performance_metric_job(args):
    """Per-performance frozen-test metrics in one worker, using the same formulas as scripts 08/13/39."""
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
    dwell_bins=np.concatenate([[0.0],np.geomspace(0.05,32.0,20)])
    pdw=np.clip(s39.dwells(segs),0,32);rdw=np.clip(s39.dwells(rit["ref_segs"]),0,32)
    interval=s39.s15.score_pedal_intervals(segs,rit["ref_segs"],rit["b0"],rit["b1"])

    return {
        "id":it["id"],"canonical_piece":it["canonical_piece"],
        "jsd_velocity":float(dists["jsd_velocity"]),"jsd_duration":float(dists["jsd_duration"]),"jsd_ioi":float(dists["jsd_ioi"]),"jsd_pedal":float(dists["jsd_pedal"]),
        "active_depth_jsd":depth,
        **{k:float(v) for k,v in mag.items()},
        "dwell_jsd":float(s39.js_divergence_hist(pdw,rdw,dwell_bins)) if len(pdw) or len(rdw) else 0.0,
        "pedal_interval_iou":float(interval["pedal_interval_iou"]),
        "pedal_start_err_beats":float(interval["pedal_start_err_beats"]),
        "pedal_end_err_beats":float(interval["pedal_end_err_beats"]),
    }


def metric_rows(items,refs,preds,human_pair_by_piece,executor=None):
    if executor is None:
        rows=[_performance_metric_job(x) for x in zip(items,preds,refs)]
    else:
        rows=list(executor.map(_performance_metric_job,zip(items,preds,refs),chunksize=1))
    mag=s37.s13.aggregate_per_piece(rows)
    out={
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
    }
    out["ratios_to_matched_floor"]={
        "mean_jsd":out["mean_jsd"]/MATCHED_FLOORS["mean_jsd"],
        "jsd_velocity":out["jsd_velocity"]/MATCHED_FLOORS["jsd_velocity"],
        "jsd_duration":out["jsd_duration"]/MATCHED_FLOORS["jsd_duration"],
        "jsd_ioi":out["jsd_ioi"]/MATCHED_FLOORS["jsd_ioi"],
        "jsd_pedal":out["jsd_pedal"]/MATCHED_FLOORS["jsd_pedal"],
        "active_depth_jsd":out["active_depth_jsd"]/MATCHED_FLOORS["active_depth_jsd"],
        "dwell_jsd":out["dwell_jsd"]/MATCHED_FLOORS["dwell_jsd"],
        "pedal_interval_iou":out["pedal_interval_iou"]/MATCHED_FLOORS["pedal_interval_iou"],
    }
    return out


def evaluate_runs() -> Dict[str, Any]:
    t0=time.time()
    data=s37.load_training_arrays()
    bundle=data["bundle"];items=bundle["asap_test"]
    refs=pickle.load(open(OUTPUTS_DIR/"asap_pedal_segment_item_cache.pkl","rb"))["test"]
    em_perf_clf=data["em_perf_clf"];quad_vats=data["quad_vats"];qte=data["quad_text_embs_all"]
    hp_dist=json.loads((OUTPUTS_DIR/"human_pair_distributions.json").read_text())
    human_pair_by_piece=hp_dist["by_piece"]

    generated=pickle.load(open(PRED_CACHE,"rb")) if PRED_CACHE.exists() else {}
    metric_cache=json.loads(METRIC_CACHE.read_text()) if METRIC_CACHE.exists() else {}
    out={
        "programme":"controlled quality rows A/B",
        "frozen_split":"harness/asap_split_v1.json",
        "cfg_scale":1.6,"sigma0_primary":1.0,"seed_rule_primary":"42+piece_index*1000+first_window_start_in_batch (inherited batched implementation)",
        "window_len":128,"stride":96,"matched_floors":MATCHED_FLOORS,
        "seed_variance_offsets":[0,500000,1000000],"metric_script":"scripts/40_controlled_quality_program.py",
        "recovered_cache_decode_sec":432.0 if generated else 0.0,
        "models":{},
    }
    metric_keys=["mean_jsd","jsd_velocity","jsd_duration","jsd_ioi","jsd_pedal","matched_pearson_vel_r","active_depth_jsd","dwell_jsd","pedal_interval_iou"]
    mp_ctx=multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8,mp_context=mp_ctx) as executor:
        for run_name,spec in RUNS.items():
            ck,model,norm=load_model(spec["checkpoint"])
            train_state=json.loads(spec["train_out"].read_text())
            out["models"][run_name]={
                "checkpoint":str(spec["checkpoint"]),"checkpoint_sha256":sha256_file(spec["checkpoint"]),"n_params":sum(p.numel() for p in model.parameters()),
                "best_epoch":ck.get("best_epoch"),"best_val_objective":ck.get("best_val_objective"),"hyperparams":ck.get("hyperparams"),
                "train_curve":train_state["history"],"train_gpu_hours_single_t4":train_state.get("train_gpu_hours_single_t4"),
                "variants":{},
            }
            for sigtag,sig,offsets in [("stochastic_sigma1",1.0,[0,500000,1000000]),("mean_ode_sigma0",0.0,[0])]:
                rows=[]
                for off in offsets:
                    key=f"{run_name}_{sigtag}_seedoffset{off}"
                    if key in generated:
                        print("using cached predictions",key,flush=True)
                        preds=generated[key]
                    else:
                        print("predicting",key,flush=True)
                        preds=predict_split_gpu_seed(model,norm,items,em_perf_clf,quad_vats,qte,sigma_0=sig,cfg_scale=1.6,num_steps=12,seed_offset=off)
                        generated[key]=preds
                        with open(PRED_CACHE,"wb") as f:pickle.dump(generated,f)
                    if key in metric_cache:
                        print("using cached metrics",key,flush=True)
                        mr=metric_cache[key]
                    else:
                        print("scoring",key,flush=True)
                        mr=metric_rows(items,refs,preds,human_pair_by_piece,executor=executor)
                        metric_cache[key]=mr
                        METRIC_CACHE.write_text(json.dumps(metric_cache,indent=2))
                    rows.append((off,mr))
                primary=dict(rows[0][1])
                variance={}
                if len(rows)>1:
                    for k in metric_keys:
                        vals=[r[1][k] for r in rows]
                        variance[k]={"mean":float(np.mean(vals)),"std_population":float(np.std(vals)),"min":float(np.min(vals)),"max":float(np.max(vals)),"values":vals}
                out["models"][run_name]["variants"][sigtag]={"primary_seed_offset0":primary,"decode_seed_variance":variance,"seed_offsets":offsets}
    with open(PRED_CACHE,"wb") as f:pickle.dump(generated,f)
    eval_sec=time.time()-t0+float(out["recovered_cache_decode_sec"])
    out["evaluation_wall_sec"]=eval_sec
    out["evaluation_gpu_hours_single_t4_upper_bound"]=eval_sec/3600.0
    total_gpu=sum(float(json.loads(spec["train_out"].read_text()).get("train_gpu_hours_single_t4",0.0)) for spec in RUNS.values())+eval_sec/3600.0
    out["total_gpu_hours_single_t4_upper_bound"]=total_gpu
    RESULT_OUT.write_text(json.dumps(out,indent=2))
    write_summary(out)
    print(json.dumps({"total_gpu_hours_single_t4_upper_bound":total_gpu,"result":str(RESULT_OUT)},indent=2),flush=True)
    return out


def fmt(x):return f"{x:.4f}"


def write_summary(out):
    lines=["# Controlled 109M quality rows","","Frozen ASAP test, primary stochastic decode seed offset 0; matched floors in `quality109_controlled_eval.json`."]
    hdr=["model","mean JSD","vel JSD","dur JSD","IOI JSD","pedal JSD","stoch vel r","mean-ODE vel r","depth","dwell","IoU"]
    lines.append("| "+" | ".join(hdr)+" |")
    lines.append("|"+"---|"*len(hdr))
    for name,m in out["models"].items():
        s=m["variants"]["stochastic_sigma1"]["primary_seed_offset0"];z=m["variants"]["mean_ode_sigma0"]["primary_seed_offset0"]
        row=[name,fmt(s["mean_jsd"]),fmt(s["jsd_velocity"]),fmt(s["jsd_duration"]),fmt(s["jsd_ioi"]),fmt(s["jsd_pedal"]),fmt(s["matched_pearson_vel_r"]),fmt(z["matched_pearson_vel_r"]),fmt(s["active_depth_jsd"]),fmt(s["dwell_jsd"]),fmt(s["pedal_interval_iou"])]
        lines.append("| "+" | ".join(row)+" |")
    lines.append("\n## Train/validation curves")
    for name,m in out["models"].items():
        lines.append(f"\n### {name}")
        lines.append("| epoch | train objective | train CFM | train dist W1 | val objective | val CFM | val dist W1 | epoch sec |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in m["train_curve"]:
            lines.append(f"| {r['epoch']} | {r['train_objective']:.5f} | {r['train_cfm']:.5f} | {r['train_dist_w1']:.5f} | {r['val_objective']:.5f} | {r['val_cfm']:.5f} | {r['val_dist_w1']:.5f} | {r['epoch_sec']:.1f} |")
    lines.append("\n## Stochastic decode seed variance")
    for name,m in out["models"].items():
        v=m["variants"]["stochastic_sigma1"]["decode_seed_variance"]
        lines.append(f"- {name}: mean JSD {v['mean_jsd']['mean']:.4f}±{v['mean_jsd']['std_population']:.4f}; velocity JSD {v['jsd_velocity']['mean']:.4f}±{v['jsd_velocity']['std_population']:.4f}; velocity r {v['matched_pearson_vel_r']['mean']:.4f}±{v['matched_pearson_vel_r']['std_population']:.4f}")
    lines.append(f"\nTotal GPU hours on one T4: {out.get('total_gpu_hours_single_t4_upper_bound',out.get('total_gpu_hours_single_t4',0.0)):.3f}.")
    SUMMARY_MD.write_text("\n".join(lines)+"\n")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["train","evaluate","all","testmetrics"],nargs="?",default="all")
    ap.add_argument("--run",choices=list(RUNS)+["both"],default="both")
    args=ap.parse_args()
    if args.mode=="testmetrics":
        data=s37.load_training_arrays();items=data["bundle"]["asap_test"][:8]
        refs=pickle.load(open(OUTPUTS_DIR/"asap_pedal_segment_item_cache.pkl","rb"))["test"][:8]
        preds=pickle.load(open(PRED_CACHE,"rb"))["capacity109_stochastic_sigma1_seedoffset0"][:8]
        mp_ctx=multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=8,mp_context=mp_ctx) as ex:
            print(metric_rows(items,refs,preds,None,executor=ex)["mean_jsd"])
        return
    if args.mode in ("train","all"):
        names=list(RUNS) if args.run=="both" else [args.run]
        for name in names:train_run(name)
    if args.mode in ("evaluate","all"):
        evaluate_runs()


if __name__=="__main__":
    main()
