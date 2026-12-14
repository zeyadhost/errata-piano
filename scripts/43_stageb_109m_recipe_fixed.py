"""Stage B: full 109M run with the Stage-A winning optimisation schedule.

One controlled change relative to the failed capacity109 row: optimisation schedule only.
Validation selects the epoch. Frozen ASAP test is generated/scored exactly once, with the
primary stochastic decode only (cfg 1.60, sigma0 1.00, 12 Euler steps, seed offset 0).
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

def load_module(name: str,path: Path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

s08=load_module("s08",ROOT/"scripts"/"08_step2_3_duration_and_data_policy.py")
s37=load_module("s37",ROOT/"scripts"/"37_stage2_t4_scaleup.py")
s39=load_module("s39",ROOT/"scripts"/"39_scaleup_pedal_interval_metrics.py")
q40=load_module("q40",ROOT/"scripts"/"40_controlled_quality_program.py")

from piano_perf.config import CHECKPOINTS_DIR,DEFAULT_SEED,OUTPUTS_DIR,seed_everything
from piano_perf.models.stage2_cfm import Stage2CFMModel

RUN_NAME="recipefixed109"
CKPT=CHECKPOINTS_DIR/"errata-109m-recipefixed.pt"
TRAIN_OUT=OUTPUTS_DIR/"quality109_stageb_recipefixed_train.json"
EVAL_OUT=OUTPUTS_DIR/"quality109_stageb_recipefixed_eval.json"
PRED_CACHE=OUTPUTS_DIR/"quality109_stageb_recipefixed_predictions.pkl"
REPORT_OUT=OUTPUTS_DIR/"quality109_stageb_recipefixed_report.md"

HP=dict(q40.HP)
HP.update({
    "lr":1e-3,
    "warmup_steps":1000,
    "cosine_floor_frac":0.10,
    "schedule_total_steps":1400,
    "steps_per_epoch":140,
    "controlled_change":"optimisation schedule only: lr 1e-3, 1000-step linear warmup, cosine floor 10%; all other row-A settings unchanged",
})

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def lr_at_step(step:int) -> float:
    peak=HP["lr"];warm=HP["warmup_steps"];total=HP["schedule_total_steps"]
    if step<warm:
        return peak*float(step+1)/float(warm)
    progress=min(1.0,float(step-warm)/float(max(1,total-warm)))
    floor=HP["cosine_floor_frac"]*peak
    return float(floor+0.5*(peak-floor)*(1.0+np.cos(np.pi*progress)))

def move_batch(batch,device):
    return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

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
    hp=dict(HP)
    model=Stage2CFMModel(d_model=hp["d_model"],nhead=hp["nhead"],num_layers=hp["num_layers"],dim_ff=hp["dim_ff"],dropout=hp["dropout"],use_emotion_vec=True,use_text_emb=True,cond_dropout_prob=0.0).to(device)
    n_params=sum(p.numel() for p in model.parameters())
    print(f"{RUN_NAME} params={n_params} schedule=lr{hp['lr']} warmup{hp['warmup_steps']} floor{hp['cosine_floor_frac']}",flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=hp["lr"],weight_decay=hp["weight_decay"])
    scaler=torch.amp.GradScaler("cuda")
    val_ds=s08.MaskedCFMDataset(v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt,np.zeros(len(v_sf),dtype=np.int8),np.ones((len(v_sf),5),dtype=np.float32))
    val_loader=DataLoader(val_ds,batch_size=64,shuffle=False,pin_memory=True)
    rng_r=np.random.default_rng(DEFAULT_SEED)
    weights={"asap":0.56,"maestro":0.32,"emopia":0.12}
    n_ep=hp["windows_per_epoch"]
    hist=[];best_val=float("inf");best_ep=0;best_state=None;nan_total=0;step=0
    t0=time.time()
    for ep in range(1,hp["epochs"]+1):
        ep_t=time.time()
        wa,wm,we=(0.78,0.10,0.12) if ep>=hp["epochs"]-1 else (weights["asap"],weights["maestro"],weights["emopia"])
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
        model.train();tr_cfm=tr_obj=0.0;tr_n=0;nan_batches=0;lrs=[]
        for batch in tqdm(loader,desc=f"{RUN_NAME} train ep{ep}",leave=False):
            lr=lr_at_step(step)
            for g in opt.param_groups:g["lr"]=lr
            lrs.append(lr)
            batch=move_batch(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                loss,cfm,dist=q40.cfm_components(model,batch,p_emo=hp["p_emo"],p_txt=hp["p_txt"],p_both=hp["p_both"],dist_lambda=0.0)
            if not torch.isfinite(loss):
                nan_batches+=1;nan_total+=1;step+=1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),hp["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tr_obj+=float(loss.detach().cpu());tr_cfm+=float(cfm.cpu());tr_n+=1
            step+=1
        model.eval();va_cfm=va_obj=0.0;va_n=0
        with torch.no_grad():
            for batch in val_loader:
                batch=move_batch(batch,device)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss,cfm,dist=q40.cfm_components(model,batch,p_emo=0.0,p_txt=0.0,p_both=0.0,dist_lambda=0.0)
                va_obj+=float(loss.cpu());va_cfm+=float(cfm.cpu());va_n+=1
        rec={
            "epoch":ep,"train_objective":tr_obj/max(tr_n,1),"train_cfm":tr_cfm/max(tr_n,1),
            "val_objective":va_obj/max(va_n,1),"val_cfm":va_cfm/max(va_n,1),
            "nan_batches":nan_batches,"lr_epoch_start":float(lrs[0]) if lrs else None,"lr_epoch_end":float(lrs[-1]) if lrs else None,
            "optimizer_steps_total":step,"elapsed_sec":time.time()-t0,"epoch_sec":time.time()-ep_t,
            "gpu_mem_mb":torch.cuda.max_memory_allocated()/1e6,
        }
        hist.append(rec)
        print(json.dumps(rec),flush=True)
        if rec["val_objective"]<best_val:
            best_val=rec["val_objective"];best_ep=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save({
                "stage":"errata-109m-recipefixed","model_state":best_state,"normalizer":normalizer.state_dict(),"hyperparams":hp,
                "selected_cfg_scale":1.6,"selected_sigma_0":1.0,"best_val_objective":best_val,"best_val_cfm":best_val,"best_epoch":best_ep,
                "n_train_perfs":1377,"target_version":"v2_decoupled_bar_spb_beat_dur_keyrel","eval_source_id":0,
                "quality_programme":"stage B optimisation-schedule correction; validation selected before one frozen-test pass",
            },CKPT)
        state={"run":RUN_NAME,"n_params":n_params,"hyperparams":hp,"history":hist,"best_val_objective":best_val,"best_epoch":best_ep,"nan_batches_total":nan_total,"train_wall_sec":time.time()-t0,"train_gpu_hours_single_t4":(time.time()-t0)/3600.0,"checkpoint":str(CKPT)}
        TRAIN_OUT.write_text(json.dumps(state,indent=2))
    print(f"training done best_ep={best_ep} best_val={best_val:.5f} sec={time.time()-t0:.1f}",flush=True)
    return state

def _performance_metric_job(args):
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
        "active_depth_jsd":depth,**{k:float(v) for k,v in mag.items()},
        "dwell_jsd":float(s39.js_divergence_hist(pdw,rdw,dwell_bins)) if len(pdw) or len(rdw) else 0.0,
        "pedal_interval_iou":float(interval["pedal_interval_iou"]),"pedal_start_err_beats":float(interval["pedal_start_err_beats"]),"pedal_end_err_beats":float(interval["pedal_end_err_beats"]),
    }

def metric_rows(items,refs,preds,executor):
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
    out["ratios_to_matched_floor"]={k:out[k]/q40.MATCHED_FLOORS[k] for k in ["mean_jsd","jsd_velocity","jsd_duration","jsd_ioi","jsd_pedal","active_depth_jsd","dwell_jsd","pedal_interval_iou"]}
    return out,rows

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
        metrics,rows=metric_rows(items,refs,preds,ex)
    eval_sec=time.time()-t0
    out={
        "stage":"B 109M optimisation-schedule correction",
        "run":RUN_NAME,"checkpoint":str(CKPT),"checkpoint_sha256":sha256_file(CKPT),
        "n_params":sum(p.numel() for p in model.parameters()),"best_epoch":ck.get("best_epoch"),"best_val_cfm":ck.get("best_val_cfm"),
        "hyperparams":ck.get("hyperparams"),"train_curve":train_state["history"],"train_gpu_hours_single_t4":train_state.get("train_gpu_hours_single_t4"),
        "frozen_split":"harness/asap_split_v1.json","cfg_scale":1.6,"sigma0":1.0,"steps":12,"seed_rule_primary":"42+piece_index*1000+first_window_start_in_batch (inherited batched implementation)",
        "frozen_test_passes":1,"decode_variant":"primary stochastic only","matched_floors":q40.MATCHED_FLOORS,
        "errata14m_reference":{
            "mean_jsd":0.1003,"jsd_velocity":0.0468,"jsd_duration":0.1018,"jsd_ioi":0.0895,"jsd_pedal":0.1632,
            "matched_pearson_vel_r":0.2969,"active_depth_jsd":0.1446,"dwell_jsd":0.2849,"pedal_interval_iou":0.6217,
        },
        "metrics":metrics,"evaluation_wall_sec":eval_sec,"evaluation_gpu_hours_single_t4_upper_bound":eval_sec/3600.0,
    }
    out["total_gpu_hours_single_t4_upper_bound"]=float(train_state.get("train_gpu_hours_single_t4",0.0))+eval_sec/3600.0
    EVAL_OUT.write_text(json.dumps(out,indent=2))
    write_report(out)
    print(json.dumps({"mean_jsd":metrics["mean_jsd"],"best_epoch":out["best_epoch"],"total_gpu_hours":out["total_gpu_hours_single_t4_upper_bound"]},indent=2),flush=True)
    return out

def write_report(out):
    m=out["metrics"];f=q40.MATCHED_FLOORS;r=out["errata14m_reference"]
    lines=["# Stage B: 109M optimisation-schedule correction","", "Frozen ASAP test, exactly one primary stochastic decode pass at cfg 1.60, sigma0 1.00, 12 Euler steps, seed offset 0.","", "| measure | matched floor | Errata-14M | recipefixed109 |","|---|---:|---:|---:|"]
    keys=[("mean JSD","mean_jsd"),("velocity JSD","jsd_velocity"),("duration JSD","jsd_duration"),("IOI JSD","jsd_ioi"),("pedal JSD","jsd_pedal"),("stochastic matched velocity r","matched_pearson_vel_r"),("active depth JSD","active_depth_jsd"),("dwell JSD","dwell_jsd"),("pedal interval IoU","pedal_interval_iou")]
    for label,k in keys:
        fv=f.get(k,0.6525 if k=="matched_pearson_vel_r" else float("nan"))
        lines.append(f"| {label} | {fv:.4f} | {r[k]:.4f} | {m[k]:.4f} |")
    lines += ["","## Validation curve","","| epoch | train CFM | val CFM | LR end | sec |","|---|---:|---:|---:|---:|"]
    for x in out["train_curve"]:
        lines.append(f"| {x['epoch']} | {x['train_cfm']:.5f} | {x['val_cfm']:.5f} | {x['lr_epoch_end']:.6f} | {x['epoch_sec']:.1f} |")
    lines += ["",f"Validation selected epoch {out['best_epoch']} at val CFM {out['best_val_cfm']:.5f}.",f"GPU hours upper bound: train {out['train_gpu_hours_single_t4']:.3f}, evaluation {out['evaluation_gpu_hours_single_t4_upper_bound']:.3f}, total {out['total_gpu_hours_single_t4_upper_bound']:.3f}.",f"Checkpoint SHA256 `{out['checkpoint_sha256']}`."]
    REPORT_OUT.write_text("\n".join(lines)+"\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["train","evaluate","all"],nargs="?",default="all")
    args=ap.parse_args()
    if args.mode in ("train","all") and not TRAIN_OUT.exists(): train()
    if args.mode in ("evaluate","all"): evaluate()

if __name__=="__main__":
    main()
