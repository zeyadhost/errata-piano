"""Decode-only card metrics for the Errata-14M 30-epoch checkpoint.

No training. Uses the already generated primary stochastic frozen-test predictions and adds
one requested mean-ODE decode for the same checkpoint. Re-evaluates the existing explicit
pedal-segment head against the 30-epoch backbone without retraining it.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

s08=load_module("s08",ROOT/"scripts"/"08_step2_3_duration_and_data_policy.py")
s13=load_module("s13",ROOT/"scripts"/"13_cpass_step1_matched_agreement.py")
s15=load_module("s15",ROOT/"scripts"/"15_cpass_step3_pedal_interval_head.py")
s23=load_module("s23",ROOT/"scripts"/"23_pedal_segment_representation.py")
s37=load_module("s37",ROOT/"scripts"/"37_stage2_t4_scaleup.py")
s39=load_module("s39",ROOT/"scripts"/"39_scaleup_pedal_interval_metrics.py")

from piano_perf.config import CHECKPOINTS_DIR,DEFAULT_SEED,OUTPUTS_DIR,seed_everything
from piano_perf.evaluation import item_to_score_notes
from piano_perf.midi_io import NoteEvent,PedalEvent,compute_expressive_jsds,extract_performance_distributions,js_divergence_hist

CKPT=CHECKPOINTS_DIR/"errata-14m-30ep.pt"
STOCH_CACHE=OUTPUTS_DIR/"quality14m30_stagec_predictions.pkl"
MEAN_CACHE=OUTPUTS_DIR/"quality14m30_meanode_predictions.pkl"
OUT=OUTPUTS_DIR/"quality14m30_card_decode_metrics.json"


def nl(rows):
    return [NoteEvent(pitch=p,onset=o,offset=off,velocity=v,note_id=nid) for p,o,off,v,nid in rows]

def active_hist(x,bins):
    x=np.asarray(x,float);x=x[x>=32]
    if len(x)==0:return np.zeros(len(bins)-1)
    h=np.histogram(x,bins=bins)[0].astype(float)
    return h/max(h.sum(),1e-12)

def jsd_hist(p,q):
    p=np.asarray(p,float);q=np.asarray(q,float);p=p/max(p.sum(),1e-12);q=q/max(q.sum(),1e-12);m=.5*(p+q)
    def kl(a,b):
        mask=(a>0)&(b>0)
        return float(np.sum(a[mask]*np.log(a[mask]/b[mask])))
    return float(np.sqrt(max(0.0,.5*kl(p,m)+.5*kl(q,m))))

def active_depth_jsd(px,rx,bins):
    pa=np.asarray(px)[np.asarray(px)>=32];ra=np.asarray(rx)[np.asarray(rx)>=32]
    if len(pa)==0 and len(ra)==0:return 0.0
    return float(js_divergence_hist(pa,ra,bins))

def dwells(segs):
    return np.array([max(0.0,e-s) for s,e,_ in segs],dtype=np.float64)

def matched_agreement(items,preds):
    rows=[]
    for it,pred_t in zip(items,preds):
        sn=item_to_score_notes(it);true=it["targets_v2"]
        pn,_=s08.reconstruct_decoupled_performance(sn,pred_t)
        rn,_=s08.reconstruct_decoupled_performance(sn,true)
        pn_by={n.note_id:n for n in pn};rn_by={n.note_id:n for n in rn}
        onp=np.array([pn_by[f"s{k}"].onset for k in range(len(sn))])
        onr=np.array([rn_by[f"s{k}"].onset for k in range(len(sn))])
        durp=np.maximum(.05,it["score_durs"])*np.exp(np.clip(pred_t[:,2],-3.2,2.8))
        durr=np.maximum(.05,it["score_durs"])*np.exp(np.clip(true[:,2],-3.2,2.8))
        velp=np.clip(pred_t[:,3]*127,1,127);velr=np.clip(true[:,3]*127,1,127)
        m=s13.compute_matched_agreement_arrays(it["score_onsets"],velp,velr,onp,onr,durp,durr)
        m["canonical_piece"]=it["canonical_piece"]
        rows.append(m)
    return s13.aggregate_per_piece(rows),rows

@torch.no_grad()
def generate_meanode(model,norm,items,data):
    device=torch.device("cuda")
    model=model.to(device);model.eval()
    preds=[]
    for idx_i,it in enumerate(tqdm(items,desc="30ep mean-ODE decode",leave=False)):
        q=int(data["em_perf_clf"].predict(it["perf_emo_feats"][None,:])[0])
        v=np.array(data["quad_vats"][q],dtype=np.float32)
        tx=np.asarray(data["quad_text_embs_all"][q][0],dtype=np.float32)
        def cb(sf_b,pit_b,pm_b,b_st,_i=idx_i,_v=v,_t=tx):
            return s37.sample_v2_batch_gpu(model,norm,sf_b,pit_b,pm_b,_v,_t,mode="both_on",num_steps=12,cfg_scale=1.6,sigma_0=0.0,seed=DEFAULT_SEED+_i*1000+b_st[0],device=device)
        preds.append(s37.predict_full_piece_batched(it,cb,window_len=128,stride=96))
    model=model.cpu();torch.cuda.empty_cache()
    return preds

def build_stage2_rows_from_preds(items,preds,ref_rows):
    rows=[]
    for idx,(it,pred_t) in enumerate(zip(items,preds)):
        assert it["id"]==ref_rows[idx]["id"]
        sn=item_to_score_notes(it)
        pn,_=s08.reconstruct_decoupled_performance(sn,pred_t)
        pn_sorted=sorted(pn,key=lambda x:int(x.note_id[1:]))
        po=np.array([n.onset for n in pn_sorted],dtype=np.float64)
        rows.append({
            "idx":idx,"id":it["id"],
            "notes":[(int(n.pitch),float(n.onset),float(n.offset),int(n.velocity),str(n.note_id)) for n in pn],
            "perf_onsets_sorted_by_score_index":po.astype(np.float32),
            "t_end":float(max(n.offset for n in pn)),
            "ref_notes":ref_rows[idx]["ref_notes"],"ref_pedals":ref_rows[idx]["ref_pedals"],
        })
    return rows

def depth_spread(items,ref_rows,model_pedal_rows,bins):
    by=collections.defaultdict(list)
    for i,it in enumerate(items):by[it["canonical_piece"]].append(i)
    rows=[]
    for piece,inds in sorted(by.items()):
        if len(inds)<2:continue
        hh=[]
        for i in inds:
            rn=nl(ref_rows[i]["ref_notes"]);rp=[PedalEvent(time=float(t),value=int(v)) for t,v in ref_rows[i]["ref_pedals"]]
            rx=extract_performance_distributions(rn,rp)["pedal"]
            hh.append(active_hist(rx,bins))
        mean_h=np.mean(hh,axis=0);mean_h/=mean_h.sum()
        human_vals=[]
        for idx,h in zip(inds,hh):human_vals.append({"id":items[idx]["id"],"jsd_to_piece_mean":jsd_hist(h,mean_h)})
        model_vals=[]
        for idx in inds:
            mh=model_pedal_rows[idx]
            model_vals.append({"id":items[idx]["id"],"jsd_to_piece_mean":jsd_hist(mh,mean_h)})
        row={"canonical_piece":piece,"human":human_vals,"model":model_vals,"human_mean":float(np.mean([x["jsd_to_piece_mean"] for x in human_vals])),"model_mean":float(np.mean([x["jsd_to_piece_mean"] for x in model_vals]))}
        hv=[x["jsd_to_piece_mean"] for x in human_vals]
        row["model_mean_percentile_in_human_spread"]=float(100.0*np.mean(np.asarray(hv)<=row["model_mean"]))
        rows.append(row)
    all_h=[x["jsd_to_piece_mean"] for r in rows for x in r["human"]]
    all_m=[x["jsd_to_piece_mean"] for r in rows for x in r["model"]]
    return {
        "n_pieces":len(rows),
        "human_to_piece_mean_piece_mean":float(np.mean([r["human_mean"] for r in rows])),
        "model_to_piece_mean_piece_mean":float(np.mean([r["model_mean"] for r in rows])),
        "model_percentile_vs_all_human_values":float(100.0*np.mean(np.asarray(all_h)<=np.mean(all_m))),
        "pieces_model_mean_inside_or_below_max_human":int(sum(r["model_mean"]<=max(x["jsd_to_piece_mean"] for x in r["human"]) for r in rows)),
        "model_piece_mean_percentile_mean":float(np.mean([r["model_mean_percentile_in_human_spread"] for r in rows])),
        "model_piece_mean_percentile_median":float(np.median([r["model_mean_percentile_in_human_spread"] for r in rows])),
        "rows":rows,
    }

def main():
    t0=time.time();seed_everything(DEFAULT_SEED)
    data=s37.load_training_arrays()
    items=data["bundle"]["asap_test"]
    seg_items=pickle.load(open(OUTPUTS_DIR/"asap_pedal_segment_item_cache.pkl","rb"))["test"]
    assert [x["id"] for x in items]==[x["id"] for x in seg_items]
    ref_rows=pickle.load(open(OUTPUTS_DIR/"stage2_test_performance_cache.pkl","rb"))
    assert [x["id"] for x in items]==[x["id"] for x in ref_rows]
    stoch=pickle.load(open(STOCH_CACHE,"rb"))
    ck,model,norm=s37.load_model(CKPT)
    if MEAN_CACHE.exists():
        mean=pickle.load(open(MEAN_CACHE,"rb"))
    else:
        mean=generate_meanode(model,norm,items,data)
        with open(MEAN_CACHE,"wb") as f:pickle.dump(mean,f)
    mean_agg,mean_rows=matched_agreement(items,mean)

    # Raw-backbone depth spread, using the primary stochastic predictions and the same active-depth histogram test as script 38.
    bins=np.linspace(32.,128.,21)
    raw_hists=[]
    stage2_rows=[]
    for idx,(it,pred_t) in enumerate(zip(items,stoch)):
        sn=item_to_score_notes(it)
        pn,pp=s08.reconstruct_decoupled_performance(sn,pred_t)
        px=extract_performance_distributions(pn,pp)["pedal"]
        raw_hists.append(active_hist(px,bins))
        pn_sorted=sorted(pn,key=lambda x:int(x.note_id[1:]))
        po=np.array([n.onset for n in pn_sorted],dtype=np.float64)
        stage2_rows.append({
            "idx":idx,"id":it["id"],
            "notes":[(int(n.pitch),float(n.onset),float(n.offset),int(n.velocity),str(n.note_id)) for n in pn],
            "perf_onsets_sorted_by_score_index":po.astype(np.float32),
            "t_end":float(max(n.offset for n in pn)),
            "ref_notes":ref_rows[idx]["ref_notes"],"ref_pedals":ref_rows[idx]["ref_pedals"],
        })
    raw_depth=depth_spread(items,ref_rows,raw_hists,bins)

    # Re-evaluate, but do not retrain, the existing explicit pedal-segment head against the 30ep note timing.
    eval0=json.loads((OUTPUTS_DIR/"pedal_segment_test_eval.json").read_text())
    cfg=eval0["provenance"]["decode_config"]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ped=s23.PedalSegmentTransformer().to(device)
    pck=torch.load(CHECKPOINTS_DIR/"stage3_pedal_segment_head_v1.pt",map_location=device,weights_only=False)
    ped.load_state_dict(pck["model_state"]);ped.eval()
    depth_bins=bins
    dwell_bins=np.concatenate([[0.0],np.geomspace(0.05,32.0,20)])
    rows=[];seg_hists=[]
    for idx,(it,s2) in enumerate(zip(seg_items,stage2_rows)):
        pr=s23.predict_piece(ped,it,device)
        segs=s23.decode_segments(it,pr,cfg,DEFAULT_SEED+12000+idx)
        pn=nl(s2["notes"])
        po=np.asarray(s2["perf_onsets_sorted_by_score_index"],dtype=np.float64)
        pevs=s15.segments_to_pedal_events(segs,it["score_onsets"],po,float(s2["t_end"]))
        rn=nl(s2["ref_notes"])
        rp=[PedalEvent(time=float(t),value=int(v)) for t,v in s2["ref_pedals"]]
        pdist=extract_performance_distributions(pn,pevs)
        rdist=extract_performance_distributions(rn,rp)
        px=np.asarray(pdist["pedal"],dtype=np.float64);rx=np.asarray(rdist["pedal"],dtype=np.float64)
        interval=s15.score_pedal_intervals(segs,it["ref_segs"],it["b0"],it["b1"])
        pdw=np.clip(dwells(segs),0,32);rdw=np.clip(dwells(it["ref_segs"]),0,32)
        rows.append({
            "active_depth_jsd":active_depth_jsd(px,rx,depth_bins),
            "dwell_jsd":float(js_divergence_hist(pdw,rdw,dwell_bins)) if len(pdw) or len(rdw) else 0.0,
            "pedal_interval_iou":float(interval["pedal_interval_iou"]),
            "pedal_start_err_beats":float(interval["pedal_start_err_beats"]),
            "pedal_end_err_beats":float(interval["pedal_end_err_beats"]),
            "pooled_pedal_jsd":compute_expressive_jsds(pn,pevs,rn,rp)["jsd_pedal"],
            "n_pred_segments":len(segs),
        })
        seg_hists.append(active_hist(px,bins))
    seg_summary={
        "active_depth_jsd_mean":float(np.mean([r["active_depth_jsd"] for r in rows])),
        "dwell_jsd_mean":float(np.mean([r["dwell_jsd"] for r in rows])),
        "pedal_interval_iou_mean":float(np.mean([r["pedal_interval_iou"] for r in rows])),
        "pedal_start_err_beats_mean":float(np.mean([r["pedal_start_err_beats"] for r in rows])),
        "pedal_end_err_beats_mean":float(np.mean([r["pedal_end_err_beats"] for r in rows])),
        "pooled_pedal_jsd_mean":float(np.mean([r["pooled_pedal_jsd"] for r in rows])),
        "n_pred_segments_mean":float(np.mean([r["n_pred_segments"] for r in rows])),
    }
    seg_depth=depth_spread(seg_items,ref_rows,seg_hists,bins)

    # Reference raw-backbone boundary errors for the earlier cached decodes, because the public
    # headline 1.63/1.61 row belongs to the original 1.3M interval head, not to Errata-14M.
    scale_preds=pickle.load(open(OUTPUTS_DIR/"stage2_t4_scaleup_predictions.pkl","rb"))
    boundary_refs={}
    for key in ["baseline_1p3m_stochastic_sigma1","scale14m_t4_stochastic_sigma1","scale14m_t4_mean_ode_sigma0"]:
        ss=[];ee=[];ious=[]
        for it,pred_t,rit in zip(items,scale_preds[key],seg_items):
            sc=s39.s15.score_pedal_intervals(s39.generated_beat_segments(it,pred_t),rit["ref_segs"],rit["b0"],rit["b1"])
            ss.append(sc["pedal_start_err_beats"]);ee.append(sc["pedal_end_err_beats"]);ious.append(sc["pedal_interval_iou"])
        boundary_refs[key]={"pedal_start_err_beats":float(np.mean(ss)),"pedal_end_err_beats":float(np.mean(ee)),"pedal_interval_iou":float(np.mean(ious))}

    stagec=json.loads((OUTPUTS_DIR/"quality14m30_stagec_eval.json").read_text())
    out={
        "script":"scripts/46_card_14m30_decode_metrics.py",
        "checkpoint":"checkpoints/errata-14m-30ep.pt",
        "wall_clock_sec":time.time()-t0,
        "mean_ode":{
            "matched_velocity_r":mean_agg["pearson_vel_r"],
            "velocity_contour_direction_accuracy":mean_agg["vel_contour_dir_acc"],
            "full_aggregate":mean_agg,
        },
        "raw_backbone_stochastic":{
            "pedal_start_err_beats":stagec["metrics"]["pedal_start_err_beats"],
            "pedal_end_err_beats":stagec["metrics"]["pedal_end_err_beats"],
            "depth_spread":raw_depth,
        },
        "explicit_segment_head_reevaluation":{
            "retrained":False,
            "pedal_checkpoint":"checkpoints/stage3_pedal_segment_head_v1.pt",
            "backbone_checkpoint":"checkpoints/errata-14m-30ep.pt",
            "decode_config":cfg,
            "summary":seg_summary,
            "depth_spread":seg_depth,
        },
        "reference_values":{
            "explicit_segment_head_prior_summary":eval0["summary"],
            "raw_backbone_boundary_references":boundary_refs,
            "published_card_context":{
                "meanode_velocity_r_10ep":0.5309,
                "velocity_contour_direction_1p3m":0.728,
                "raw_depth_spread_14m10ep":{"percentile":68.8,"inside":"11/22"},
                "explicit_depth_spread_prior":{"percentile":95.0,"inside":"5/22"},
            },
        },
    }
    OUT.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps({k:out[k] for k in ["mean_ode","explicit_segment_head_reevaluation"]},indent=2)[:5000])
    print("raw_depth",json.dumps({k:v for k,v in raw_depth.items() if k!="rows"},indent=2))
    print("wrote",OUT)

if __name__=="__main__":
    main()
