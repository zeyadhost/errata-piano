"""Stage D: train Errata-14M for 100 epochs with the published recipe extended only in horizon.

Exact-epoch snapshots are preserved at epochs 30, 60 and 100. Validation alone selects the
single best checkpoint across the whole run; frozen ASAP test is generated/scored exactly once.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))

def load_module(name: str,path: Path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

s08=load_module("s08",ROOT/"scripts"/"08_step2_3_duration_and_data_policy.py")
s37=load_module("s37",ROOT/"scripts"/"37_stage2_t4_scaleup.py")
q40=load_module("q40",ROOT/"scripts"/"40_controlled_quality_program.py")
import frozen_eval_metrics as fem

from piano_perf.config import CHECKPOINTS_DIR,DEFAULT_SEED,OUTPUTS_DIR,seed_everything
from piano_perf.models.stage2_cfm import Stage2CFMModel

RUN_NAME="errata14m100"
CKPT=CHECKPOINTS_DIR/"errata-14m-100ep.pt"
SNAPSHOT_CKPTS={ep:CHECKPOINTS_DIR/f"errata-14m-100ep-epoch{ep}.pt" for ep in (30,60,100)}
TRAIN_OUT=OUTPUTS_DIR/"quality14m100_staged_train.json"
EVAL_OUT=OUTPUTS_DIR/"quality14m100_staged_eval.json"
PRED_CACHE=OUTPUTS_DIR/"quality14m100_staged_predictions.pkl"
REPORT_OUT=OUTPUTS_DIR/"quality14m100_staged_report.md"

HP={
    "d_model":384,"nhead":6,"num_layers":6,"dim_ff":960,"dropout":0.10,
    "epochs":100,"windows_per_epoch":8960,"batch_size":64,
    "lr":1.6e-3,"weight_decay":3e-4,"grad_clip":1.0,
    "p_emo":0.20,"p_txt":0.20,"p_both":0.15,"seed":DEFAULT_SEED,
    "ode_steps":12,"precision":"fp16_gradscaler",
    "staged_control":"same architecture/data/tokenisation/mixture/windows/batch/lr/weight decay/clip/fp16/seed as Errata-14M; only training horizon and cosine T_max extend to 100 epochs",
}

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def move_batch(batch,device):
    return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

def save_ckpt(model_state,normalizer,best_val,best_ep,path,tag):
    torch.save({
        "stage":tag,"model_state":model_state,"normalizer":normalizer.state_dict(),"hyperparams":HP,
        "selected_cfg_scale":1.6,"selected_sigma_0":1.0,"best_val_cfm":best_val,"best_val_objective":best_val,"best_epoch":best_ep,
        "n_train_perfs":1377,"target_version":"v2_decoupled_bar_spb_beat_dur_keyrel","eval_source_id":0,
        "staged_control":HP["staged_control"],
    },path)

def train() -> dict:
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
    model=Stage2CFMModel(d_model=HP["d_model"],nhead=HP["nhead"],num_layers=HP["num_layers"],dim_ff=HP["dim_ff"],dropout=HP["dropout"],use_emotion_vec=True,use_text_emb=True,cond_dropout_prob=0.0).to(device)
    n_params=sum(p.numel() for p in model.parameters())
    print(f"{RUN_NAME} params={n_params} epochs={HP['epochs']}",flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=HP["lr"],weight_decay=HP["weight_decay"])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=HP["epochs"])
    scaler=torch.amp.GradScaler("cuda")
    val_ds=s08.MaskedCFMDataset(v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt,np.zeros(len(v_sf),dtype=np.int8),np.ones((len(v_sf),5),dtype=np.float32))
    val_loader=DataLoader(val_ds,batch_size=64,shuffle=False,pin_memory=True)
    rng_r=np.random.default_rng(DEFAULT_SEED)
    weights={"asap":0.56,"maestro":0.32,"emopia":0.12}
    n_ep=HP["windows_per_epoch"]
    hist=[];best_val=float("inf");best_ep=0;nan_total=0
    t0=time.time()
    for ep in range(1,HP["epochs"]+1):
        ep_t=time.time()
        wa,wm,we=(0.78,0.10,0.12) if ep>=HP["epochs"]-1 else (weights["asap"],weights["maestro"],weights["emopia"])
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
        loader=DataLoader(s08.MaskedCFMDataset(ep_sf,ep_pit,ep_tgt,ep_pm,ep_vat,ep_txt,ep_dom,ep_lm),batch_size=HP["batch_size"],shuffle=True,pin_memory=True)
        model.train();tr_sum=0.0;tr_n=0;nan_batches=0
        for batch in tqdm(loader,desc=f"{RUN_NAME} train ep{ep}",leave=False):
            batch=move_batch(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                loss=s37.masked_cfm_loss_gpu(model,batch,p_emo=HP["p_emo"],p_txt=HP["p_txt"],p_both=HP["p_both"])
            if not torch.isfinite(loss):
                nan_batches+=1;nan_total+=1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),HP["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tr_sum+=float(loss.detach().cpu());tr_n+=1
        sched.step()
        model.eval();va_sum=0.0;va_n=0
        with torch.no_grad():
            for batch in val_loader:
                batch=move_batch(batch,device)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss=s37.masked_cfm_loss_gpu(model,batch,p_emo=0.0,p_txt=0.0,p_both=0.0)
                va_sum+=float(loss.cpu());va_n+=1
        tr_l=tr_sum/max(tr_n,1);va_l=va_sum/max(va_n,1)
        state_cpu={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if ep in SNAPSHOT_CKPTS:
            save_ckpt(state_cpu,normalizer,va_l,ep,SNAPSHOT_CKPTS[ep],f"errata-14m-100ep-epoch{ep}-snapshot")
        if va_l<best_val:
            best_val=va_l;best_ep=ep
            save_ckpt(state_cpu,normalizer,best_val,best_ep,CKPT,"errata-14m-100ep")
        rec={"epoch":ep,"train_loss":tr_l,"train_cfm":tr_l,"val_loss":va_l,"val_cfm":va_l,"nan_batches":nan_batches,"lr":float(sched.get_last_lr()[0]),"elapsed_sec":time.time()-t0,"epoch_sec":time.time()-ep_t,"gpu_mem_mb":torch.cuda.max_memory_allocated()/1e6}
        hist.append(rec)
        print(json.dumps(rec),flush=True)
        state={"run":RUN_NAME,"n_params":n_params,"hyperparams":HP,"history":hist,"best_val_objective":best_val,"best_val_cfm":best_val,"best_epoch":best_ep,"nan_batches_total":nan_total,"train_wall_sec":time.time()-t0,"train_gpu_hours_single_t4":(time.time()-t0)/3600.0,"checkpoint":str(CKPT),"snapshot_checkpoints":{str(ep):str(path) for ep,path in SNAPSHOT_CKPTS.items()}}
        TRAIN_OUT.write_text(json.dumps(state,indent=2))
    print(f"training done best_ep={best_ep} best_val={best_val:.5f} sec={time.time()-t0:.1f}",flush=True)
    return state

@torch.no_grad()
def predict_frozen_test_once(model,normalizer,items,em_perf_clf,quad_vats,quad_text_embs):
    device=torch.device("cuda")
    model=model.to(device);model.eval()
    preds=[]
    for idx_i,it in enumerate(tqdm(items,desc="frozen-test predict once",leave=False)):
        q=int(em_perf_clf.predict(it["perf_emo_feats"][None,:])[0])
        v=np.array(quad_vats[q],dtype=np.float32)
        tx=np.asarray(quad_text_embs[q][0],dtype=np.float32)
        def cb(sf_b,pit_b,pm_b,b_st,_i=idx_i,_v=v,_t=tx):
            return s37.sample_v2_batch_gpu(model,normalizer,sf_b,pit_b,pm_b,_v,_t,mode="both_on",num_steps=12,cfg_scale=1.6,sigma_0=1.0,seed=DEFAULT_SEED+_i*1000+b_st[0],device=device)
        preds.append(s37.predict_full_piece_batched(it,cb,window_len=128,stride=96))
    model=model.cpu();torch.cuda.empty_cache()
    return preds

def evaluate() -> dict:
    if EVAL_OUT.exists():
        raise RuntimeError("frozen-test evaluation output already exists; refusing a second pass")
    t0=time.time()
    train_state=json.loads(TRAIN_OUT.read_text())
    ck,model,norm=s37.load_model(CKPT)
    data=s37.load_training_arrays()
    items=data["bundle"]["asap_test"]
    refs=pickle.load(open(OUTPUTS_DIR/"asap_pedal_segment_item_cache.pkl","rb"))["test"]
    if PRED_CACHE.exists():
        print("loading cached frozen-test predictions; not generating again",flush=True)
        preds=pickle.load(open(PRED_CACHE,"rb"))
    else:
        preds=predict_frozen_test_once(model,norm,items,data["em_perf_clf"],data["quad_vats"],data["quad_text_embs_all"])
        with open(PRED_CACHE,"wb") as f:pickle.dump(preds,f)
    mp_ctx=multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8,mp_context=mp_ctx) as ex:
        metrics,rows=fem.metric_rows(items,refs,preds,ex)
    eval_sec=time.time()-t0
    ratios={k:metrics[k]/q40.MATCHED_FLOORS[k] for k in ["mean_jsd","jsd_velocity","jsd_duration","jsd_ioi","jsd_pedal","active_depth_jsd","dwell_jsd","pedal_interval_iou"]}
    metrics["ratios_to_matched_floor"]=ratios
    out={
        "stage":"D Errata-14M 100-epoch training-horizon extension","run":RUN_NAME,"checkpoint":str(CKPT),"checkpoint_sha256":sha256_file(CKPT),
        "snapshot_checkpoints":{str(ep):str(path) for ep,path in SNAPSHOT_CKPTS.items()},"snapshot_checkpoint_sha256":{str(ep):sha256_file(path) for ep,path in SNAPSHOT_CKPTS.items()},
        "n_params":sum(p.numel() for p in model.parameters()),"best_epoch":ck.get("best_epoch"),"best_val_cfm":ck.get("best_val_cfm"),
        "hyperparams":ck.get("hyperparams"),"train_curve":train_state["history"],"train_gpu_hours_single_t4":train_state.get("train_gpu_hours_single_t4"),
        "frozen_split":"harness/asap_split_v1.json","cfg_scale":1.6,"sigma0":1.0,"steps":12,"seed_rule_primary":"42+piece_index*1000+first_window_start_in_batch (inherited batched implementation)",
        "frozen_test_passes":1,"decode_variant":"primary stochastic only","matched_floors":q40.MATCHED_FLOORS,
        "errata14m_reference":{
            "mean_jsd":0.1003,"jsd_velocity":0.0468,"jsd_duration":0.1018,"jsd_ioi":0.0895,"jsd_pedal":0.1632,
            "matched_pearson_vel_r":0.2969,"active_depth_jsd":0.1446,"dwell_jsd":0.2849,"pedal_interval_iou":0.6217,
        },
        "errata14m30_reference":{
            "mean_jsd":0.0988,"jsd_velocity":0.0435,"jsd_duration":0.1085,"jsd_ioi":0.0875,"jsd_pedal":0.1557,
            "matched_pearson_vel_r":0.3434,"active_depth_jsd":0.1479,"dwell_jsd":0.2676,"pedal_interval_iou":0.6281,
        },
        "metrics":metrics,"evaluation_wall_sec":eval_sec,"evaluation_gpu_hours_single_t4_upper_bound":eval_sec/3600.0,
    }
    out["total_gpu_hours_single_t4_upper_bound"]=float(train_state.get("train_gpu_hours_single_t4",0.0))+eval_sec/3600.0
    EVAL_OUT.write_text(json.dumps(out,indent=2))
    write_report(out)
    print(json.dumps({"mean_jsd":metrics["mean_jsd"],"best_epoch":out["best_epoch"],"total_gpu_hours":out["total_gpu_hours_single_t4_upper_bound"]},indent=2),flush=True)
    return out

def write_report(out):
    m=out["metrics"];f=q40.MATCHED_FLOORS;r=out["errata14m_reference"];r30=out["errata14m30_reference"]
    lines=["# Stage D: Errata-14M extended to 100 epochs","","Frozen ASAP test, exactly one primary stochastic decode pass at cfg 1.60, sigma0 1.00, 12 Euler steps, seed offset 0.","","| measure | matched floor | published Errata-14M | Errata-14M 30ep | Errata-14M 100ep |","|---|---:|---:|---:|---:|"]
    keys=[("mean JSD","mean_jsd"),("velocity JSD","jsd_velocity"),("duration JSD","jsd_duration"),("IOI JSD","jsd_ioi"),("pedal JSD","jsd_pedal"),("stochastic matched velocity r","matched_pearson_vel_r"),("active depth JSD","active_depth_jsd"),("dwell JSD","dwell_jsd"),("pedal interval IoU","pedal_interval_iou")]
    for label,k in keys:
        fv=f.get(k,0.6525 if k=="matched_pearson_vel_r" else float("nan"))
        lines.append(f"| {label} | {fv:.4f} | {r[k]:.4f} | {r30[k]:.4f} | {m[k]:.4f} |")
    lines += ["","## Validation curve","","| epoch | train CFM | val CFM | LR after epoch | sec |","|---|---:|---:|---:|---:|"]
    for x in out["train_curve"]:
        lines.append(f"| {x['epoch']} | {x['train_cfm']:.5f} | {x['val_cfm']:.5f} | {x['lr']:.6f} | {x['epoch_sec']:.1f} |")
    lines += ["",f"Validation selected epoch {out['best_epoch']} at val CFM {out['best_val_cfm']:.5f}.",f"GPU hours upper bound: train {out['train_gpu_hours_single_t4']:.3f}, evaluation {out['evaluation_gpu_hours_single_t4_upper_bound']:.3f}, total {out['total_gpu_hours_single_t4_upper_bound']:.3f}.",f"Checkpoint SHA256 `{out['checkpoint_sha256']}`. Snapshot SHA256 values `{out['snapshot_checkpoint_sha256']}`."]
    REPORT_OUT.write_text("\n".join(lines)+"\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["train","evaluate","all"],nargs="?",default="all")
    args=ap.parse_args()
    if args.mode in ("train","all") and not TRAIN_OUT.exists():train()
    if args.mode in ("evaluate","all"):evaluate()

if __name__=="__main__":
    main()
