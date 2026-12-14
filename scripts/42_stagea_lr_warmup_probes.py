"""Stage A optimisation probes for the 109M model.

Validation-only probes: no frozen-test data is loaded or evaluated here. Each probe runs the
first four epochs of the full ten-epoch schedule so the warmup/cosine shape and the mixture
curriculum match the run they are probing.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import importlib.util

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

s08 = load_module("s08", ROOT / "scripts" / "08_step2_3_duration_and_data_policy.py")
s37 = load_module("s37", ROOT / "scripts" / "37_stage2_t4_scaleup.py")
q40 = load_module("q40", ROOT / "scripts" / "40_controlled_quality_program.py")

from piano_perf.config import CHECKPOINTS_DIR, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.models.stage2_cfm import Stage2CFMModel

PROBE_EPOCHS = 4
FULL_EPOCHS = 10
WINDOWS_PER_EPOCH = 8960
BATCH_SIZE = 64
STEPS_PER_EPOCH = WINDOWS_PER_EPOCH // BATCH_SIZE
TOTAL_FULL_STEPS = FULL_EPOCHS * STEPS_PER_EPOCH
COSINE_FLOOR_FRac = 0.10

PROBES = {
    "a1_lr4e-4_w500": {"peak_lr": 4e-4, "warmup_steps": 500},
    "a2_lr1e-3_w1000": {"peak_lr": 1e-3, "warmup_steps": 1000},
}

def lr_at_step(step: int, peak_lr: float, warmup_steps: int, total_steps: int = TOTAL_FULL_STEPS) -> float:
    step = int(step)
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(denom))
    floor = COSINE_FLOOR_FRac * peak_lr
    return floor + 0.5 * (peak_lr - floor) * (1.0 + np.cos(np.pi * progress))

def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

def train_probe(run_name: str, spec: dict, data: dict) -> dict:
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda")
    hp = dict(q40.HP)
    hp.update({
        "epochs": PROBE_EPOCHS,
        "schedule_horizon_epochs": FULL_EPOCHS,
        "lr": spec["peak_lr"],
        "warmup_steps": spec["warmup_steps"],
        "cosine_floor_frac": COSINE_FLOOR_FRac,
        "schedule_total_steps": TOTAL_FULL_STEPS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "probe_note": "first 4 epochs of the full 10-epoch LR and mixture schedule; validation only",
    })
    model = Stage2CFMModel(d_model=hp["d_model"], nhead=hp["nhead"], num_layers=hp["num_layers"], dim_ff=hp["dim_ff"], dropout=hp["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=spec["peak_lr"], weight_decay=hp["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")

    v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt = data["val"]
    val_ds = s08.MaskedCFMDataset(v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt,np.zeros(len(v_sf),dtype=np.int8),np.ones((len(v_sf),5),dtype=np.float32))
    val_loader = DataLoader(val_ds,batch_size=64,shuffle=False,pin_memory=True)

    a_sf,a_pit,a_tgt,a_pm,a_q = data["a"]
    m_sf,m_pit,m_tgt,m_pm,m_q = data["m"]
    e_sf,e_pit,e_tgt,e_pm,e_q = data["e"]
    quad_vats = data["quad_vats"]
    quad_text_embs_all = data["quad_text_embs_all"]
    rng_r = np.random.default_rng(DEFAULT_SEED)
    weights = {"asap":0.56,"maestro":0.32,"emopia":0.12}
    n_ep = WINDOWS_PER_EPOCH
    hist=[]
    best_val=float("inf");best_ep=0;nan_total=0;step=0
    t0=time.time()
    print(f"{run_name} params={n_params} peak_lr={spec['peak_lr']} warmup={spec['warmup_steps']} full_schedule_steps={TOTAL_FULL_STEPS}", flush=True)

    for ep in range(1, PROBE_EPOCHS+1):
        ep_t=time.time()
        # Use the full ten-epoch curriculum threshold. For epochs 1-4 this is the unchanged base mixture.
        wa,wm,we = (0.78,0.10,0.12) if ep >= FULL_EPOCHS-1 else (weights["asap"],weights["maestro"],weights["emopia"])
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
        loader=DataLoader(s08.MaskedCFMDataset(ep_sf,ep_pit,ep_tgt,ep_pm,ep_vat,ep_txt,ep_dom,ep_lm),batch_size=BATCH_SIZE,shuffle=True,pin_memory=True)
        model.train();tr_cfm=tr_obj=0.0;tr_n=0;nan_batches=0;lrs=[]
        for batch in tqdm(loader,desc=f"{run_name} train ep{ep}",leave=False):
            lr = float(lr_at_step(step, spec["peak_lr"], spec["warmup_steps"]))
            for g in opt.param_groups:
                g["lr"] = lr
            lrs.append(lr)
            batch=move_batch(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                loss,cfm,dist=q40.cfm_components(model,batch,p_emo=hp["p_emo"],p_txt=hp["p_txt"],p_both=hp["p_both"],dist_lambda=0.0)
            if not torch.isfinite(loss):
                nan_batches += 1; nan_total += 1
                step += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),hp["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tr_obj += float(loss.detach().cpu()); tr_cfm += float(cfm.cpu()); tr_n += 1
            step += 1

        model.eval();va_cfm=va_obj=0.0;va_n=0
        with torch.no_grad():
            for batch in val_loader:
                batch=move_batch(batch,device)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss,cfm,dist=q40.cfm_components(model,batch,p_emo=0.0,p_txt=0.0,p_both=0.0,dist_lambda=0.0)
                va_obj += float(loss.cpu()); va_cfm += float(cfm.cpu()); va_n += 1
        rec={
            "epoch": ep,
            "train_objective": tr_obj/max(tr_n,1), "train_cfm": tr_cfm/max(tr_n,1),
            "val_objective": va_obj/max(va_n,1), "val_cfm": va_cfm/max(va_n,1),
            "nan_batches": nan_batches,
            "lr_epoch_start": float(lrs[0]) if lrs else None, "lr_epoch_end": float(lrs[-1]) if lrs else None,
            "optimizer_steps_total": step,
            "elapsed_sec": time.time()-t0, "epoch_sec": time.time()-ep_t,
            "gpu_mem_mb": torch.cuda.max_memory_allocated()/1e6,
        }
        hist.append(rec)
        print(json.dumps(rec),flush=True)
        if rec["val_objective"] < best_val:
            best_val=rec["val_objective"];best_ep=ep
        out=OUTPUTS_DIR / f"quality109_stagea_{run_name}_train.json"
        state={"run":run_name,"n_params":n_params,"hyperparams":hp,"history":hist,"best_val_objective":best_val,"best_epoch":best_ep,"nan_batches_total":nan_total,"train_wall_sec":time.time()-t0,"train_gpu_hours_single_t4":(time.time()-t0)/3600.0,"validation_only":True}
        out.write_text(json.dumps(state,indent=2))
    return state

def main():
    assert torch.cuda.is_available()
    data=s37.load_training_arrays()
    results={}
    for name,spec in PROBES.items():
        results[name]=train_probe(name,spec,data)
    summary={
        "stage":"A validation-only lr/warmup probes",
        "probe_epochs":PROBE_EPOCHS,
        "schedule_horizon_epochs":FULL_EPOCHS,
        "windows_per_epoch":WINDOWS_PER_EPOCH,
        "batch_size":BATCH_SIZE,
        "steps_per_epoch":STEPS_PER_EPOCH,
        "total_full_schedule_steps":TOTAL_FULL_STEPS,
        "results":{k:{"history":v["history"],"best_val_objective":v["best_val_objective"],"best_epoch":v["best_epoch"],"train_gpu_hours_single_t4":v["train_gpu_hours_single_t4"],"hyperparams":v["hyperparams"]} for k,v in results.items()},
        "total_train_gpu_hours_single_t4":sum(v["train_gpu_hours_single_t4"] for v in results.values()),
    }
    (OUTPUTS_DIR/"quality109_stagea_probes.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({"total_train_gpu_hours_single_t4":summary["total_train_gpu_hours_single_t4"]},indent=2),flush=True)

if __name__ == "__main__":
    main()
