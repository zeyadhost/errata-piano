"""Stage 2b duration-marginal loss probe: Errata-14M 30ep plus duration-only endpoint W1.

Everything is identical to the published 30-epoch recipe except an endpoint batch empirical
1D sliced-Wasserstein marginal term on the duration target alone at lambda 0.10. Validation
selects the epoch using the same objective the row trains; frozen ASAP test is read once.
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

RUN_NAME="errata14m30durw"
CKPT=CHECKPOINTS_DIR/"errata-14m-30ep-durationw.pt"
EPOCH10_CKPT=CHECKPOINTS_DIR/"errata-14m-30ep-durationw-epoch10.pt"
TRAIN_OUT=OUTPUTS_DIR/"quality14m30durw_train.json"
EVAL_OUT=OUTPUTS_DIR/"quality14m30durw_eval.json"
PRED_CACHE=OUTPUTS_DIR/"quality14m30durw_predictions.pkl"
REPORT_OUT=OUTPUTS_DIR/"quality14m30durw_report.md"

HP={
    "d_model":384,"nhead":6,"num_layers":6,"dim_ff":960,"dropout":0.10,
    "epochs":30,"windows_per_epoch":8960,"batch_size":64,
    "lr":1.6e-3,"weight_decay":3e-4,"grad_clip":1.0,
    "p_emo":0.20,"p_txt":0.20,"p_both":0.15,"seed":DEFAULT_SEED,
    "ode_steps":12,"precision":"fp16_gradscaler",
    "stage2b_control":"same architecture/data/tokenisation/mixture/windows/batch/lr/weight decay/clip/fp16/seed/30-epoch schedule as published Errata-14M 30ep; only duration-only endpoint W1 marginal loss lambda 0.10 added",
    "dist_lambda":0.10,
}

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def move_batch(batch,device):
    return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

def save_ckpt(model_state,normalizer,best_val,best_ep,path,tag,val_cfm=None):
    torch.save({
        "stage":tag,"model_state":model_state,"normalizer":normalizer.state_dict(),"hyperparams":HP,
        "selected_cfg_scale":1.6,"selected_sigma_0":1.0,"best_val_cfm":best_val if val_cfm is None else val_cfm,"best_val_objective":best_val,"best_epoch":best_ep,
        "n_train_perfs":1377,"target_version":"v2_decoupled_bar_spb_beat_dur_keyrel","eval_source_id":0,
        "stage2b_control":HP["stage2b_control"],
    },path)

def cfm_duration_w(model,batch,p_emo=0.20,p_txt=0.20,p_both=0.15,dist_lambda=0.10):
    """Published masked CFM loss plus endpoint empirical duration-marginal W1 term.

    The endpoint estimate is x_t+(1-t)v_theta. Sorted valid-note endpoint duration values are
    compared with sorted valid-note target duration values for target dimension 2 only. This
    is the same controlled term used in the 109M row B, reduced to duration alone.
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
    w_dim=torch.tensor((1.0,1.0,1.35,1.25,1.25),dtype=torch.float32,device=device).view(1,1,5)
    w=valid*batch["lmask"].unsqueeze(1)*w_dim
    cfm=(((vp-ut)**2)*w).sum()/torch.clamp(w.sum(),min=1.0)
    pred_end=xt+(1.0-tv)*vp
    base_mask=valid*batch["lmask"].unsqueeze(1)
    m=base_mask[...,2]>0.5
    pv=pred_end[...,2][m].float();tvv=x1[...,2][m].float()
    if pv.numel()>=8:
        dw=torch.mean(torch.abs(torch.sort(pv).values-torch.sort(tvv).values))
    else:
        dw=torch.zeros((),device=device,dtype=torch.float32)
    return cfm+float(dist_lambda)*dw,cfm.detach().float(),dw.detach().float()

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
    hist=[];best_val=float("inf");best_ep=0;best_cfm=float("nan");nan_total=0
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
        model.train();tr_sum=tr_cfm_sum=tr_dw_sum=0.0;tr_n=0;nan_batches=0
        for batch in tqdm(loader,desc=f"{RUN_NAME} train ep{ep}",leave=False):
            batch=move_batch(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                loss,cfm_l,dw_l=cfm_duration_w(model,batch,p_emo=HP["p_emo"],p_txt=HP["p_txt"],p_both=HP["p_both"],dist_lambda=HP["dist_lambda"])
            if not torch.isfinite(loss):
                nan_batches+=1;nan_total+=1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),HP["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tr_sum+=float(loss.detach().cpu());tr_cfm_sum+=float(cfm_l.cpu());tr_dw_sum+=float(dw_l.cpu());tr_n+=1
        sched.step()
        model.eval();va_sum=va_cfm_sum=va_dw_sum=0.0;va_n=0
        with torch.no_grad():
            for batch in val_loader:
                batch=move_batch(batch,device)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss,cfm_l,dw_l=cfm_duration_w(model,batch,p_emo=0.0,p_txt=0.0,p_both=0.0,dist_lambda=HP["dist_lambda"])
                va_sum+=float(loss.cpu());va_cfm_sum+=float(cfm_l.cpu());va_dw_sum+=float(dw_l.cpu());va_n+=1
        tr_l=tr_sum/max(tr_n,1);va_l=va_sum/max(va_n,1);tr_cfm=tr_cfm_sum/max(tr_n,1);va_cfm=va_cfm_sum/max(va_n,1);tr_dw=tr_dw_sum/max(tr_n,1);va_dw=va_dw_sum/max(va_n,1)
        state_cpu={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if ep==10:
            save_ckpt(state_cpu,normalizer,va_l,ep,EPOCH10_CKPT,"errata-14m-30ep-durationw-epoch10-snapshot")
        if va_l<best_val:
            best_val=va_l;best_ep=ep
            save_ckpt(state_cpu,normalizer,best_val,best_ep,CKPT,"errata-14m-30ep-durationw",val_cfm=va_cfm)
            best_cfm=va_cfm
        rec={"epoch":ep,"train_loss":tr_l,"train_objective":tr_l,"train_cfm":tr_cfm,"train_duration_w1":tr_dw,"val_loss":va_l,"val_objective":va_l,"val_cfm":va_cfm,"val_duration_w1":va_dw,"nan_batches":nan_batches,"lr":float(sched.get_last_lr()[0]),"elapsed_sec":time.time()-t0,"epoch_sec":time.time()-ep_t,"gpu_mem_mb":torch.cuda.max_memory_allocated()/1e6}
        hist.append(rec)
        print(json.dumps(rec),flush=True)
        state={"run":RUN_NAME,"n_params":n_params,"hyperparams":HP,"history":hist,"best_val_objective":best_val,"best_val_cfm_at_selected_epoch":best_cfm,"best_epoch":best_ep,"nan_batches_total":nan_total,"train_wall_sec":time.time()-t0,"train_gpu_hours_single_t4":(time.time()-t0)/3600.0,"checkpoint":str(CKPT),"epoch10_checkpoint":str(EPOCH10_CKPT)}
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
        "stage":"2b Errata-14M 30ep duration-only W1 marginal loss","run":RUN_NAME,"checkpoint":str(CKPT),"checkpoint_sha256":sha256_file(CKPT),
        "epoch10_checkpoint":str(EPOCH10_CKPT),"epoch10_checkpoint_sha256":sha256_file(EPOCH10_CKPT),
        "n_params":sum(p.numel() for p in model.parameters()),"best_epoch":ck.get("best_epoch"),"best_val_cfm":ck.get("best_val_cfm"),"best_val_objective":ck.get("best_val_objective"),
        "hyperparams":ck.get("hyperparams"),"train_curve":train_state["history"],"train_gpu_hours_single_t4":train_state.get("train_gpu_hours_single_t4"),
        "frozen_split":"harness/asap_split_v1.json","cfg_scale":1.6,"sigma0":1.0,"steps":12,"seed_rule_primary":"42+piece_index*1000+first_window_start_in_batch (inherited batched implementation)",
        "frozen_test_passes":1,"decode_variant":"primary stochastic only","matched_floors":q40.MATCHED_FLOORS,
        "published30ep_reference":{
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
    m=out["metrics"];f=q40.MATCHED_FLOORS;r=out["published30ep_reference"]
    lines=["# Stage 2b: duration-only endpoint W1 marginal loss","","Frozen ASAP test, exactly one primary stochastic decode pass at cfg 1.60, sigma0 1.00, 12 Euler steps, seed offset 0.","","| measure | matched floor | published Errata-14M 30ep | duration-W1 30ep |","|---|---:|---:|---:|"]
    keys=[("mean JSD","mean_jsd"),("velocity JSD","jsd_velocity"),("duration JSD","jsd_duration"),("IOI JSD","jsd_ioi"),("pedal JSD","jsd_pedal"),("stochastic matched velocity r","matched_pearson_vel_r"),("active depth JSD","active_depth_jsd"),("dwell JSD","dwell_jsd"),("pedal interval IoU","pedal_interval_iou")]
    for label,k in keys:
        fv=f.get(k,0.6525 if k=="matched_pearson_vel_r" else float("nan"))
        lines.append(f"| {label} | {fv:.4f} | {r[k]:.4f} | {m[k]:.4f} |")
    lines += ["","## Validation curve","","| epoch | train objective | train CFM | train duration W1 | val objective | val CFM | val duration W1 | LR after epoch | sec |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in out["train_curve"]:
        lines.append(f"| {x['epoch']} | {x['train_objective']:.5f} | {x['train_cfm']:.5f} | {x['train_duration_w1']:.5f} | {x['val_objective']:.5f} | {x['val_cfm']:.5f} | {x['val_duration_w1']:.5f} | {x['lr']:.6f} | {x['epoch_sec']:.1f} |")
    lines += ["",f"Validation selected epoch {out['best_epoch']} at val objective {out['best_val_objective']:.5f}; val CFM at that epoch was {out['best_val_cfm']:.5f}.",f"GPU hours upper bound: train {out['train_gpu_hours_single_t4']:.3f}, evaluation {out['evaluation_gpu_hours_single_t4_upper_bound']:.3f}, total {out['total_gpu_hours_single_t4_upper_bound']:.3f}.",f"Checkpoint SHA256 `{out['checkpoint_sha256']}`. Epoch-10 snapshot SHA256 `{out['epoch10_checkpoint_sha256']}`."]
    REPORT_OUT.write_text("\n".join(lines)+"\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["train","evaluate","all"],nargs="?",default="all")
    args=ap.parse_args()
    if args.mode in ("train","all") and not TRAIN_OUT.exists():train()
    if args.mode in ("evaluate","all"):evaluate()

if __name__=="__main__":
    main()
