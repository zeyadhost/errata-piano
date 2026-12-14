"""Stage 3 articulation/duration head composed with the duration-W1 Errata-14M backbone.

The head is a separate checkpoint in the style of the pedal segment head. It predicts, per
score note, the human articulation class (overlap, abutting, detached) and a class-conditional
log beat-duration-ratio offset. Inputs are score features plus the backbone's full expressive
output. Training and validation use only their respective splits. Validation selects the epoch
by exact duration-marginal JSD; frozen ASAP test is evaluated exactly once for the composed
candidate.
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
import torch.nn as nn
import torch.nn.functional as F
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
from piano_perf.midi_io import extract_performance_distributions,js_divergence_hist,parse_midi_performance

RUN_NAME="errata14m30durw_stage3_articulation"
BACKBONE_CKPT=CHECKPOINTS_DIR/"errata-14m-30ep-durationw.pt"
HEAD_CKPT=CHECKPOINTS_DIR/"errata-14m-30ep-durationw-articulation-head.pt"
HEAD_LAST_CKPT=CHECKPOINTS_DIR/"errata-14m-30ep-durationw-articulation-head-last.pt"
TRAIN_PRED_CACHE=OUTPUTS_DIR/"quality14m30durw_backbone_train_predictions.pkl"
VAL_PRED_CACHE=OUTPUTS_DIR/"quality14m30durw_backbone_val_predictions.pkl"
TEST_PRED_CACHE=OUTPUTS_DIR/"quality14m30durw_predictions.pkl"
CORRECTED_TEST_CACHE=OUTPUTS_DIR/"quality14m30stage3_corrected_test_predictions.pkl"
WINDOW_CACHE=OUTPUTS_DIR/"quality14m30stage3_window_cache_v3_nodurationinput.pkl"
TRAIN_OUT=OUTPUTS_DIR/"quality14m30stage3_train.json"
EVAL_OUT=OUTPUTS_DIR/"quality14m30stage3_eval.json"
REPORT_OUT=OUTPUTS_DIR/"quality14m30stage3_report.md"

WINDOW_LEN=128
STRIDE=96
ART_TOL_BEATS=0.02
CLASS_NAMES=["overlap","abutting","detached"]
HP={
    "d_model":128,"nhead":4,"num_layers":4,"dim_ff":256,"dropout":0.10,
    "epochs":20,"batch_size":64,"lr":5e-4,"weight_decay":1e-4,"grad_clip":1.0,
    "seed":DEFAULT_SEED,"window_len":WINDOW_LEN,"stride":STRIDE,
    "input":"18 score features + 4 non-duration backbone outputs + 4 local score duration/gap features + 4 piece-mean non-duration backbone outputs + pitch embedding; backbone duration output is deliberately excluded because validation showed it turns the correction into noise-reinforcing regression-to-the-mean",
    "target":"human articulation class and residual target_log_duration_ratio_minus_backbone_log_duration_ratio, clipped to +/-1.5",
    "validation_selection":"mean exact duration-marginal JSD on ASAP validation split after hard-argmax class-conditional composition",
    "composition":"argmax articulation class, then that class's learned scalar log beat-duration-ratio offset",
    "backbone":"errata-14m-30ep-durationw.pt, the validation-selected Stage 2b checkpoint",
}
DUR_BINS=np.concatenate([[0.0],np.geomspace(0.02,6.0,20)])


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle_and_emotion():
    with open(s37.ASAP_BUNDLE,"rb") as f:bundle=pickle.load(f)
    with open(s37.EMOPIA_CLF,"rb") as f:em=pickle.load(f)
    return bundle,em["perf_clf"],em["quad_vats"],em["quad_text_embs_all"]


@torch.no_grad()
def generate_backbone_split(split: str) -> None:
    """Generate deterministic primary stochastic backbone outputs for train/validation input caching."""
    cache={"asap_train":TRAIN_PRED_CACHE,"asap_val":VAL_PRED_CACHE}[split]
    if cache.exists():
        print(f"backbone cache exists: {cache}",flush=True)
        return
    bundle,em_perf_clf,quad_vats,quad_text_embs=load_bundle_and_emotion()
    ck,model,normalizer=s37.load_model(BACKBONE_CKPT)
    device=torch.device("cuda")
    model=model.to(device);model.eval()
    preds=[]
    for idx_i,it in enumerate(tqdm(bundle[split],desc=f"{split} backbone decode",leave=False)):
        q=int(em_perf_clf.predict(it["perf_emo_feats"][None,:])[0])
        v=np.array(quad_vats[q],dtype=np.float32)
        tx=np.asarray(quad_text_embs[q][0],dtype=np.float32)
        def cb(sf_b,pit_b,pm_b,b_st,_i=idx_i,_v=v,_t=tx):
            return s37.sample_v2_batch_gpu(model,normalizer,sf_b,pit_b,pm_b,_v,_t,mode="both_on",num_steps=12,cfg_scale=1.6,sigma_0=1.0,seed=DEFAULT_SEED+_i*1000+b_st[0],device=device)
        preds.append(s37.predict_full_piece_batched(it,cb,window_len=WINDOW_LEN,stride=STRIDE).astype(np.float32))
    model=model.cpu();torch.cuda.empty_cache()
    with open(cache,"wb") as f:pickle.dump(preds,f,protocol=4)
    print(f"wrote {cache}",flush=True)


def window_starts(n: int) -> list[int]:
    starts=list(range(0,max(1,n-WINDOW_LEN+1),STRIDE))
    if not starts or starts[-1]+WINDOW_LEN<n:
        starts.append(max(0,n-WINDOW_LEN))
    return sorted(set(starts))


def next_gap_beats(score_onsets: np.ndarray) -> np.ndarray:
    """Next distinct score onset more than 0.03 beats after the current onset."""
    on=np.asarray(score_onsets,dtype=np.float64)
    out=np.full(len(on),np.nan,dtype=np.float32)
    i=0
    while i<len(on):
        j=i+1
        while j<len(on) and on[j]<=on[i]+0.03:
            j+=1
        if j<len(on):
            for k in range(i,j):
                out[k]=on[j]-on[k]
        i=j
    return out


def piece_features_labels(item: dict, backbone_pred: np.ndarray):
    """Per-note input features, human articulation labels, and duration residuals."""
    n=len(item["pitches"])
    sf=np.asarray(item["score_feats"],dtype=np.float32)
    bb=np.asarray(backbone_pred,dtype=np.float32)
    ref=np.asarray(item["targets_v2"],dtype=np.float32)
    sd=np.maximum(0.05,np.asarray(item["score_durs"],dtype=np.float32))
    gaps=next_gap_beats(item["score_onsets"])
    has_gap=np.isfinite(gaps).astype(np.float32)
    gap_fill=np.where(np.isfinite(gaps),gaps,4.0).astype(np.float32)
    score_gap_logratio=np.where(has_gap>0.5,np.log(sd/np.maximum(gap_fill,1e-4)),0.0).astype(np.float32)
    bb_nondur=bb[:,[0,1,3,4]]
    piece_mean=np.repeat(bb_nondur.mean(axis=0,keepdims=True),n,axis=0)
    feats=np.concatenate([
        sf,bb_nondur,
        np.log1p(sd)[:,None].astype(np.float32),
        np.log1p(gap_fill)[:,None],
        has_gap[:,None],
        score_gap_logratio[:,None],
        piece_mean,
    ],axis=1).astype(np.float32)

    ref_log=np.clip(ref[:,2].astype(np.float32),-3.2,2.8)
    dur_beats=sd*np.exp(ref_log)
    cls=np.full(n,-1,dtype=np.int8)
    valid=np.isfinite(gaps)
    ov=valid&(dur_beats>gaps+ART_TOL_BEATS)
    ab=valid&(~ov)&(np.abs(dur_beats-gaps)<=ART_TOL_BEATS)
    de=valid&(~ov)&(~ab)
    cls[ov]=0;cls[ab]=1;cls[de]=2
    residual=np.clip(ref_log-np.clip(bb[:,2],-3.2,2.8),-1.5,1.5).astype(np.float32)
    return feats,cls,residual


def feature_stats(items: list[dict],preds: list[np.ndarray]) -> tuple[np.ndarray,np.ndarray]:
    cnt=0
    s=np.zeros(30,dtype=np.float64);ss=np.zeros(30,dtype=np.float64)
    for it,pred in zip(items,preds):
        x,_,_=piece_features_labels(it,pred)
        s+=x.astype(np.float64).sum(axis=0)
        ss+=(x.astype(np.float64)**2).sum(axis=0)
        cnt+=len(x)
    mean=s/max(cnt,1)
    var=np.maximum(ss/max(cnt,1)-mean**2,1e-8)
    std=np.maximum(np.sqrt(var),0.05)
    return mean.astype(np.float32),std.astype(np.float32)


def fill_windows(items: list[dict],preds: list[np.ndarray],mean: np.ndarray,std: np.ndarray):
    total=sum(len(window_starts(len(it["pitches"]))) for it in items)
    x=np.zeros((total,WINDOW_LEN,30),dtype=np.float16)
    pit=np.full((total,WINDOW_LEN),60,dtype=np.int16)
    pm=np.ones((total,WINDOW_LEN),dtype=bool)
    cls=np.full((total,WINDOW_LEN),-1,dtype=np.int8)
    res=np.zeros((total,WINDOW_LEN),dtype=np.float16)
    meta=np.zeros((total,3),dtype=np.int32)
    k=0
    for pi,(it,pred) in enumerate(zip(items,preds)):
        feats,c,r=piece_features_labels(it,pred)
        feats=np.clip((feats-mean)/std,-10.0,10.0)
        n=len(feats)
        for st in window_starts(n):
            en=min(n,st+WINDOW_LEN);L=en-st
            x[k,:L]=feats[st:en].astype(np.float16)
            pit[k,:L]=it["pitches"][st:en].astype(np.int16)
            pm[k,:L]=False
            cls[k,:L]=c[st:en]
            res[k,:L]=r[st:en].astype(np.float16)
            meta[k]=(pi,st,en)
            k+=1
    assert k==total
    return {"x":x,"pit":pit,"pm":pm,"cls":cls,"res":res,"meta":meta}


def build_window_cache() -> None:
    if WINDOW_CACHE.exists():
        print(f"window cache exists: {WINDOW_CACHE}",flush=True)
        return
    bundle,_,_,_=load_bundle_and_emotion()
    train_preds=pickle.load(open(TRAIN_PRED_CACHE,"rb"))
    val_preds=pickle.load(open(VAL_PRED_CACHE,"rb"))
    mean,std=feature_stats(bundle["asap_train"],train_preds)
    out={
        "feature_mean":mean,"feature_std":std,
        "train":fill_windows(bundle["asap_train"],train_preds,mean,std),
        "val":fill_windows(bundle["asap_val"],val_preds,mean,std),
        "definitions":{
            "articulation_gap":"next distinct score onset more than 0.03 beats after the current onset; no-next positions have class -1",
            "classes":CLASS_NAMES,"articulation_tolerance_beats":ART_TOL_BEATS,
        },
    }
    with open(WINDOW_CACHE,"wb") as f:pickle.dump(out,f,protocol=4)
    print(f"wrote {WINDOW_CACHE}",flush=True)


class ArticulationDurationHead(nn.Module):
    def __init__(self,d_model=128,nhead=4,num_layers=4,dim_ff=256,dropout=0.10):
        super().__init__()
        self.pitch_emb=nn.Embedding(128,32)
        self.input_proj=nn.Linear(62,d_model)
        self.pos_emb=nn.Parameter(torch.zeros(1,WINDOW_LEN,d_model))
        layer=nn.TransformerEncoderLayer(d_model,nhead,dim_ff,dropout=dropout,activation="gelu",batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=num_layers)
        self.class_head=nn.Linear(d_model,3)
        self.class_offsets=nn.Parameter(torch.zeros(3))

    def forward(self,x: torch.Tensor,pitches: torch.Tensor,pad_mask: torch.Tensor):
        pe=self.pitch_emb(pitches.clamp(0,127))
        h=self.input_proj(torch.cat([x,pe],dim=-1))+self.pos_emb[:,:x.shape[1]]
        h=self.encoder(h,src_key_padding_mask=pad_mask)
        return self.class_head(h),self.class_offsets.view(1,1,3).expand(x.shape[0],x.shape[1],3)


def infer_arrays(model: nn.Module,arr: dict,batch_size=128):
    device=next(model.parameters()).device
    model.eval()
    offs=np.zeros((len(arr["x"]),WINDOW_LEN),dtype=np.float32)
    probs=np.zeros((len(arr["x"]),WINDOW_LEN,3),dtype=np.float32)
    with torch.no_grad():
        for i in range(0,len(arr["x"]),batch_size):
            j=min(len(arr["x"]),i+batch_size)
            x=torch.from_numpy(arr["x"][i:j]).float().to(device)
            pit=torch.from_numpy(arr["pit"][i:j].astype(np.int64)).to(device)
            pm=torch.from_numpy(arr["pm"][i:j]).to(device)
            with torch.autocast("cuda",dtype=torch.float16):
                lg,off=model(x,pit,pm)
            pr=torch.softmax(lg.float(),dim=-1)
            pred_cls=torch.argmax(pr,dim=-1,keepdim=True)
            hard_off=torch.gather(off.float(),2,pred_cls).squeeze(-1)
            offs[i:j]=hard_off.cpu().numpy()
            probs[i:j]=pr.cpu().numpy()
    return offs,probs


def blend_piece_outputs(n: int,starts: list[int],vals: np.ndarray) -> np.ndarray:
    width=vals.shape[-1] if vals.ndim==3 else 1
    acc=np.zeros((n,width),dtype=np.float64)
    wsum=np.zeros((n,1),dtype=np.float64)
    for row,st in enumerate(starts):
        en=min(n,st+WINDOW_LEN);L=en-st
        v=vals[row,:L]
        if vals.ndim==2:v=v[:,None]
        w=np.ones((L,1),dtype=np.float64)
        if len(starts)>1:
            ramp=min(16,L//4)
            if st>0 and ramp>0:w[:ramp,0]=np.linspace(0.2,1.0,ramp)
            if en<n and ramp>0:w[-ramp:,0]=np.linspace(1.0,0.2,ramp)
        acc[st:en]+=v*w
        wsum[st:en]+=w
    out=(acc/np.maximum(wsum,1e-6)).astype(np.float32)
    return out[:,0] if width==1 else out


def compose_from_window_arrays(model: nn.Module,items: list[dict],base_preds: list[np.ndarray],arr: dict):
    offs,probs=infer_arrays(model,arr)
    meta=arr["meta"]
    corrected=[]
    diag=[]
    for pi,it in enumerate(items):
        rows=np.where(meta[:,0]==pi)[0]
        starts=[int(meta[r,1]) for r in rows]
        n=len(it["pitches"])
        off=blend_piece_outputs(n,starts,offs[rows])
        pr=blend_piece_outputs(n,starts,probs[rows])
        z=np.asarray(base_preds[pi],dtype=np.float32).copy()
        z[:,2]=np.clip(z[:,2]+np.clip(off,-1.5,1.5),-3.2,2.8)
        corrected.append(z)
        diag.append({"offset":off,"prob":pr})
    return corrected,diag


def duration_values_seconds(item: dict,pred: np.ndarray) -> np.ndarray:
    score_onsets=np.asarray(item["score_onsets"],dtype=np.float64)
    score_durs=np.maximum(0.05,np.asarray(item["score_durs"],dtype=np.float64))
    tgt=np.asarray(pred,dtype=np.float64)
    bar_idx=s08.compute_bar_indices(score_onsets,bar_beats=4.0)
    uniq=np.unique(bar_idx)
    bar_log=np.array([float(np.mean(tgt[bar_idx==b,0])) for b in uniq],dtype=np.float64)
    if len(bar_log)>=3:
        bar_log=np.convolve(np.pad(bar_log,1,mode="edge"),[0.2,0.6,0.2],mode="valid")
    spb_map={int(b):float(np.exp(np.clip(v,-1.85,1.25))) for b,v in zip(uniq,bar_log)}
    spb=np.array([spb_map[int(b)] for b in bar_idx],dtype=np.float64)
    return np.clip(score_durs*np.exp(np.clip(tgt[:,2],-3.2,2.8))*spb,0.02,10.0)


def reference_duration_values(items: list[dict]) -> list[np.ndarray]:
    out=[]
    for it in items:
        rn,rp,_=parse_midi_performance(it["midi_performance_path"])
        out.append(np.asarray(extract_performance_distributions(rn,rp)["duration"],dtype=np.float64))
    return out


def duration_jsd_rows(items: list[dict],preds: list[np.ndarray],refs: list[np.ndarray]) -> list[float]:
    vals=[]
    for it,pred,rd in zip(items,preds,refs):
        vals.append(float(js_divergence_hist(duration_values_seconds(it,pred),rd,DUR_BINS)))
    return vals


def validation_duration(model: nn.Module,items: list[dict],base_preds: list[np.ndarray],arr: dict,refs: list[np.ndarray]):
    corrected,diag=compose_from_window_arrays(model,items,base_preds,arr)
    rows=duration_jsd_rows(items,corrected,refs)
    valid=(~arr["pm"])&(arr["cls"]>=0)
    _,probs=infer_arrays(model,arr,batch_size=128)
    pred_cls=np.argmax(probs,axis=-1)
    acc=float(np.mean(pred_cls[valid]==arr["cls"][valid])) if np.any(valid) else float("nan")
    mean_abs_off=float(np.mean(np.abs(np.concatenate([d["offset"] for d in diag]))))
    err0=[];err1=[]
    for it,b,z in zip(items,base_preds,corrected):
        ref=np.asarray(it["targets_v2"],dtype=np.float32)[:,2]
        err0.append(np.clip(b[:,2],-3.2,2.8)-ref)
        err1.append(z[:,2]-ref)
    e0=np.concatenate(err0);e1=np.concatenate(err1)
    residual_stats={"val_mean_abs_error_before":float(np.mean(np.abs(e0))),"val_mean_abs_error_after":float(np.mean(np.abs(e1))),"val_mse_error_before":float(np.mean(e0**2)),"val_mse_error_after":float(np.mean(e1**2)),"val_signed_error_before":float(np.mean(e0)),"val_signed_error_after":float(np.mean(e1))}
    return float(np.mean(rows)),rows,acc,mean_abs_off,corrected,residual_stats


def save_head(model: nn.Module,mean: np.ndarray,std: np.ndarray,epoch: int,val_dur: float,path: Path,extra: dict|None=None):
    payload={
        "model_state":{k:v.detach().cpu() for k,v in model.state_dict().items()},
        "hyperparams":HP,"feature_mean":mean.tolist(),"feature_std":std.tolist(),
        "best_epoch":epoch,"best_val_duration_jsd":val_dur,
        "backbone_checkpoint":str(BACKBONE_CKPT),"backbone_sha256":sha256_file(BACKBONE_CKPT),
        "class_names":CLASS_NAMES,"script":"scripts/50_stage3_articulation_duration_head.py",
    }
    if extra:payload.update(extra)
    torch.save(payload,path)


def train() -> dict:
    seed_everything(DEFAULT_SEED)
    assert torch.cuda.is_available()
    t0=time.time()
    generate_backbone_split("asap_train")
    generate_backbone_split("asap_val")
    build_window_cache()
    cache=pickle.load(open(WINDOW_CACHE,"rb"))
    bundle,_,_,_=load_bundle_and_emotion()
    val_preds=pickle.load(open(VAL_PRED_CACHE,"rb"))
    val_refs=reference_duration_values(bundle["asap_val"])
    arr_tr=cache["train"];arr_va=cache["val"]
    mean=cache["feature_mean"];std=cache["feature_std"]
    counts=np.bincount(arr_tr["cls"][arr_tr["cls"]>=0].astype(np.int64),minlength=3).astype(np.float32)
    weights=counts.sum()/np.maximum(counts,1.0)/3.0
    device=torch.device("cuda")
    model=ArticulationDurationHead(HP["d_model"],HP["nhead"],HP["num_layers"],HP["dim_ff"],HP["dropout"]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=HP["lr"],weight_decay=HP["weight_decay"])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=HP["epochs"])
    scaler=torch.cuda.amp.GradScaler()
    cls_w=torch.tensor(weights,dtype=torch.float32,device=device)

    base_rows=duration_jsd_rows(bundle["asap_val"],val_preds,val_refs)
    base_val=float(np.mean(base_rows))
    best_val=base_val;best_ep=0
    save_head(model,mean,std,0,best_val,HEAD_CKPT,{"selection_note":"epoch 0 is the zero-offset initialization baseline"})
    hist=[]
    rng=np.random.default_rng(DEFAULT_SEED)
    ntr=len(arr_tr["x"])
    for ep in range(1,HP["epochs"]+1):
        ep_t=time.time();model.train()
        order=rng.permutation(ntr)
        loss_sum=ce_sum=mse_sum=0.0;nb=0;nan_batches=0
        for bi in range(0,ntr,HP["batch_size"]):
            idx=order[bi:bi+HP["batch_size"]]
            x=torch.from_numpy(arr_tr["x"][idx]).float().to(device)
            pit=torch.from_numpy(arr_tr["pit"][idx].astype(np.int64)).to(device)
            pm=torch.from_numpy(arr_tr["pm"][idx]).to(device)
            ycls=torch.from_numpy(arr_tr["cls"][idx].astype(np.int64)).to(device)
            yres=torch.from_numpy(arr_tr["res"][idx]).float().to(device)
            valid=(~pm)&(ycls>=0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                logits,off=model(x,pit,pm)
                ce=F.cross_entropy(logits[valid],ycls[valid],weight=cls_w)
                true_off=off[valid].gather(1,ycls[valid].unsqueeze(1)).squeeze(1).float()
                mse=F.mse_loss(true_off,yres[valid])
                loss=ce+mse
            if not torch.isfinite(loss):
                nan_batches+=1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),HP["grad_clip"])
            scaler.step(opt);scaler.update()
            loss_sum+=float(loss.detach().cpu());ce_sum+=float(ce.detach().cpu());mse_sum+=float(mse.detach().cpu());nb+=1
        sched.step()
        val_dur,val_rows,val_acc,mean_abs_off,_,val_stats=validation_duration(model,bundle["asap_val"],val_preds,arr_va,val_refs)
        save_head(model,mean,std,ep,val_dur,HEAD_LAST_CKPT,{"selection_note":"last epoch diagnostic checkpoint; not the validation-selected checkpoint"})
        improved=val_dur<best_val
        if improved:
            best_val=val_dur;best_ep=ep
            save_head(model,mean,std,ep,best_val,HEAD_CKPT)
        rec={"epoch":ep,"train_loss":loss_sum/max(nb,1),"train_class_ce":ce_sum/max(nb,1),"train_residual_mse":mse_sum/max(nb,1),"val_duration_jsd":val_dur,"val_class_accuracy":val_acc,"val_mean_abs_offset":mean_abs_off,**val_stats,"selected":improved,"nan_batches":nan_batches,"epoch_sec":time.time()-ep_t,"lr":float(sched.get_last_lr()[0])}
        hist.append(rec)
        print(json.dumps(rec),flush=True)
        state={"run":RUN_NAME,"hyperparams":HP,"backbone_checkpoint":str(BACKBONE_CKPT),"backbone_sha256":sha256_file(BACKBONE_CKPT),"baseline_validation_duration_jsd":base_val,"best_epoch":best_ep,"best_validation_duration_jsd":best_val,"history":hist,"class_counts_train_windows":counts.tolist(),"class_weights":weights.tolist(),"train_wall_sec":time.time()-t0,"train_gpu_hours_single_t4":(time.time()-t0)/3600.0,"checkpoint":str(HEAD_CKPT)}
        TRAIN_OUT.write_text(json.dumps(state,indent=2))
    print(f"training done best_ep={best_ep} val_duration_jsd={best_val:.5f} baseline={base_val:.5f}",flush=True)
    return state


def infer_piece(model: nn.Module,item: dict,base_pred: np.ndarray,mean: np.ndarray,std: np.ndarray,batch_size=64):
    feats,_,_=piece_features_labels(item,base_pred)
    feats=np.clip((feats-mean)/std,-10.0,10.0)
    n=len(feats);starts=window_starts(n)
    arr={"x":np.zeros((len(starts),WINDOW_LEN,30),dtype=np.float16),"pit":np.full((len(starts),WINDOW_LEN),60,dtype=np.int16),"pm":np.ones((len(starts),WINDOW_LEN),dtype=bool)}
    for k,st in enumerate(starts):
        en=min(n,st+WINDOW_LEN);L=en-st
        arr["x"][k,:L]=feats[st:en].astype(np.float16)
        arr["pit"][k,:L]=item["pitches"][st:en].astype(np.int16)
        arr["pm"][k,:L]=False
    offs,probs=infer_arrays(model,arr,batch_size=batch_size)
    off=blend_piece_outputs(n,starts,offs)
    pr=blend_piece_outputs(n,starts,probs)
    z=np.asarray(base_pred,dtype=np.float32).copy()
    z[:,2]=np.clip(z[:,2]+np.clip(off,-1.5,1.5),-3.2,2.8)
    return z,off,pr


def compose_test(head_payload: dict,items: list[dict],base_preds: list[np.ndarray]):
    device=torch.device("cuda")
    hp=head_payload["hyperparams"]
    model=ArticulationDurationHead(hp["d_model"],hp["nhead"],hp["num_layers"],hp["dim_ff"],hp["dropout"]).to(device)
    model.load_state_dict(head_payload["model_state"]);model.eval()
    mean=np.asarray(head_payload["feature_mean"],dtype=np.float32);std=np.asarray(head_payload["feature_std"],dtype=np.float32)
    corrected=[];diags=[]
    for it,pred in tqdm(zip(items,base_preds),total=len(items),desc="compose frozen-test once",leave=False):
        z,off,pr=infer_piece(model,it,pred,mean,std)
        corrected.append(z);diags.append({"offset":off,"prob":pr})
    model=model.cpu();torch.cuda.empty_cache()
    return corrected,diags


def test_diagnostics(items: list[dict],base_preds: list[np.ndarray],corrected: list[np.ndarray],diags: list[dict]):
    rows=[]
    all_true=[];all_pred=[]
    abs_before=[];abs_after=[];signed_before=[];signed_after=[];offsets=[];valid_masks=[]
    for it,b,z,d in zip(items,base_preds,corrected,diags):
        _,cls,_=piece_features_labels(it,b)
        valid=cls>=0
        valid_masks.append(valid)
        pc=np.argmax(d["prob"],axis=-1)
        if np.any(valid):
            all_true.append(cls[valid]);all_pred.append(pc[valid])
        ref=np.asarray(it["targets_v2"],dtype=np.float32)[:,2]
        e0=np.clip(b[:,2],-3.2,2.8)-ref
        e1=z[:,2]-ref
        abs_before.append(np.abs(e0));abs_after.append(np.abs(e1));signed_before.append(e0);signed_after.append(e1);offsets.append(d["offset"])
        rows.append({"id":it["id"],"valid_notes":int(np.sum(valid)),"class_accuracy":float(np.mean(pc[valid]==cls[valid])) if np.any(valid) else float("nan"),"mean_abs_duration_error_before":float(np.mean(np.abs(e0))),"mean_abs_duration_error_after":float(np.mean(np.abs(e1))),"mean_abs_applied_offset":float(np.mean(np.abs(d["offset"])))})
    yt=np.concatenate(all_true);yp=np.concatenate(all_pred)
    cm=np.zeros((3,3),dtype=np.int64)
    for a,b in zip(yt,yp):cm[int(a),int(b)]+=1
    out={"overall_class_accuracy":float(np.mean(yp==yt)),"confusion_rows_true_cols_pred":cm.tolist(),"mean_abs_duration_error_before":float(np.mean(np.concatenate(abs_before))),"mean_abs_duration_error_after":float(np.mean(np.concatenate(abs_after))),"mean_signed_duration_error_before":float(np.mean(np.concatenate(signed_before))),"mean_signed_duration_error_after":float(np.mean(np.concatenate(signed_after))),"mean_abs_applied_offset":float(np.mean(np.abs(np.concatenate(offsets)))),"pieces":rows}
    valid_flat=np.concatenate(valid_masks)
    eb=np.concatenate(signed_before)[valid_flat]
    ea=np.concatenate(signed_after)[valid_flat]
    offv=np.concatenate(offsets)[valid_flat]
    by={}
    for c,name in enumerate(CLASS_NAMES):
        m=yt==c
        by[name]={"true_count":int(m.sum()),"pred_count":int((yp==c).sum()),"confusion_row_recall":float(cm[c,c]/max(cm[c].sum(),1)),"signed_error_before":float(np.mean(eb[m])),"signed_error_after":float(np.mean(ea[m])),"abs_error_before":float(np.mean(np.abs(eb[m]))),"abs_error_after":float(np.mean(np.abs(ea[m]))),"mean_applied_offset":float(np.mean(offv[m]))}
    out["by_class"]=by
    return out


def evaluate() -> dict:
    if EVAL_OUT.exists():
        raise RuntimeError("frozen-test evaluation output already exists; refusing a second pass")
    if not TRAIN_OUT.exists():
        raise RuntimeError("train first")
    t0=time.time()
    train_state=json.loads(TRAIN_OUT.read_text())
    head_payload=torch.load(HEAD_CKPT,map_location="cpu",weights_only=False)
    bundle,_,_,_=load_bundle_and_emotion()
    items=bundle["asap_test"]
    base_preds=pickle.load(open(TEST_PRED_CACHE,"rb"))
    corrected,diags=compose_test(head_payload,items,base_preds)
    with open(CORRECTED_TEST_CACHE,"wb") as f:pickle.dump(corrected,f,protocol=4)
    refs=pickle.load(open(OUTPUTS_DIR/"asap_pedal_segment_item_cache.pkl","rb"))["test"]
    mp_ctx=multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8,mp_context=mp_ctx) as ex:
        metrics,rows=fem.metric_rows(items,refs,corrected,ex)
    eval_sec=time.time()-t0
    ratios={k:metrics[k]/q40.MATCHED_FLOORS[k] for k in ["mean_jsd","jsd_velocity","jsd_duration","jsd_ioi","jsd_pedal","active_depth_jsd","dwell_jsd","pedal_interval_iou"]}
    metrics["ratios_to_matched_floor"]=ratios
    out={
        "stage":"3 articulation/duration head","run":RUN_NAME,"backbone_checkpoint":str(BACKBONE_CKPT),"backbone_sha256":sha256_file(BACKBONE_CKPT),"head_checkpoint":str(HEAD_CKPT),"head_sha256":sha256_file(HEAD_CKPT),
        "best_epoch":head_payload.get("best_epoch"),"best_validation_duration_jsd":head_payload.get("best_val_duration_jsd"),"hyperparams":head_payload.get("hyperparams"),"train_curve":train_state["history"],
        "baseline_validation_duration_jsd":train_state["baseline_validation_duration_jsd"],"train_gpu_hours_single_t4":train_state.get("train_gpu_hours_single_t4"),
        "frozen_split":"harness/asap_split_v1.json","frozen_test_passes":1,"decode_variant":"cached Stage 2b primary stochastic backbone decode plus one deterministic articulation-head composition",
        "durationw_backbone_reference":{"mean_jsd":0.09422936146522934,"jsd_velocity":0.043337679974765855,"jsd_duration":0.09637305650738406,"jsd_ioi":0.0848291208692665,"jsd_pedal":0.15237758850950092,"matched_pearson_vel_r":0.336,"active_depth_jsd":0.1460928778336172,"dwell_jsd":0.2856207958604471,"pedal_interval_iou":0.6291015511068269},
        "published30ep_reference":{"mean_jsd":0.0988,"jsd_velocity":0.0435,"jsd_duration":0.1085,"jsd_ioi":0.0875,"jsd_pedal":0.1557,"matched_pearson_vel_r":0.3434,"active_depth_jsd":0.1479,"dwell_jsd":0.2676,"pedal_interval_iou":0.6281},
        "metrics":metrics,"diagnostics":test_diagnostics(items,base_preds,corrected,diags),
        "evaluation_wall_sec":eval_sec,"evaluation_gpu_hours_single_t4_upper_bound":eval_sec/3600.0,
    }
    out["total_gpu_hours_single_t4_upper_bound"]=float(train_state.get("train_gpu_hours_single_t4",0.0))+eval_sec/3600.0
    EVAL_OUT.write_text(json.dumps(out,indent=2))
    write_report(out)
    print(json.dumps({"mean_jsd":metrics["mean_jsd"],"duration_jsd":metrics["jsd_duration"],"total_gpu_hours":out["total_gpu_hours_single_t4_upper_bound"]},indent=2),flush=True)
    return out


def write_report(out: dict):
    m=out["metrics"];f=q40.MATCHED_FLOORS;b=out["durationw_backbone_reference"];p=out["published30ep_reference"]
    lines=["# Stage 3: articulation/duration head","","Frozen ASAP test, exactly one composed evaluation. The backbone decode is the already fixed Stage 2b primary stochastic decode; the head composition is deterministic.","","| measure | matched floor | published Errata-14M 30ep | duration-W1 backbone | + articulation head |","|---|---:|---:|---:|---:|"]
    keys=[("mean JSD","mean_jsd"),("velocity JSD","jsd_velocity"),("duration JSD","jsd_duration"),("IOI JSD","jsd_ioi"),("pedal JSD","jsd_pedal"),("stochastic matched velocity r","matched_pearson_vel_r"),("active depth JSD","active_depth_jsd"),("dwell JSD","dwell_jsd"),("pedal interval IoU","pedal_interval_iou")]
    for label,k in keys:
        fv=f.get(k,0.6525 if k=="matched_pearson_vel_r" else float("nan"))
        lines.append(f"| {label} | {fv:.4f} | {p[k]:.4f} | {b[k]:.4f} | {m[k]:.4f} |")
    d=out["diagnostics"]
    lines += ["","## Validation and selection","",f"Backbone-only validation duration JSD {out['baseline_validation_duration_jsd']:.5f}; validation-selected head epoch {out['best_epoch']} at validation duration JSD {out['best_validation_duration_jsd']:.5f}.","","| epoch | train loss | class CE | residual MSE | validation duration JSD | validation class acc | mean abs offset | selected |","|---|---:|---:|---:|---:|---:|---:|---|"]
    for x in out["train_curve"]:
        lines.append(f"| {x['epoch']} | {x['train_loss']:.5f} | {x['train_class_ce']:.5f} | {x['train_residual_mse']:.5f} | {x['val_duration_jsd']:.5f} | {x['val_class_accuracy']:.4f} | {x['val_mean_abs_offset']:.4f} | {str(x['selected']).lower()} |")
    lines += ["","## Frozen-test articulation diagnostics","",f"Human articulation-class accuracy {d['overall_class_accuracy']:.4f}; mean absolute applied offset {d['mean_abs_applied_offset']:.4f} log units. Mean absolute per-note duration log-ratio error {d['mean_abs_duration_error_before']:.4f} before composition and {d['mean_abs_duration_error_after']:.4f} after. Signed mean error {d['mean_signed_duration_error_before']:.4f} before and {d['mean_signed_duration_error_after']:.4f} after.","",f"Confusion matrix rows=true classes {CLASS_NAMES}, columns=predicted classes: `{d['confusion_rows_true_cols_pred']}`.","",f"GPU hours upper bound: train {out['train_gpu_hours_single_t4']:.3f}, evaluation {out['evaluation_gpu_hours_single_t4_upper_bound']:.3f}, total {out['total_gpu_hours_single_t4_upper_bound']:.3f}.",f"Head checkpoint SHA256 `{out['head_sha256']}`. Backbone SHA256 `{out['backbone_sha256']}`."]
    REPORT_OUT.write_text("\n".join(lines)+"\n")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["generate","cache","train","evaluate","all"],nargs="?",default="all")
    args=ap.parse_args()
    if args.mode in ("generate","all"):
        generate_backbone_split("asap_train");generate_backbone_split("asap_val")
    if args.mode in ("cache","all"):
        build_window_cache()
    if args.mode in ("train","all") and not TRAIN_OUT.exists():
        train()
    if args.mode in ("evaluate","all"):
        evaluate()


if __name__=="__main__":
    main()
