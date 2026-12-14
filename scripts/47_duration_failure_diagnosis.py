"""Decode-only Stage-1 diagnosis of the published Errata-14M 30ep duration failure.

No training. Uses the cached primary stochastic frozen-test decode (cfg 1.60, sigma0 1.00,
seed rule 42+piece_index*1000+window_start) and decomposes duration error in beat-ratio and
second units. Duration JSD remains the published seconds-histogram metric; beat ratios are
used for note-level bias/error because they are tempo-invariant.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr,spearmanr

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
from piano_perf.midi_io import compute_expressive_jsds,extract_performance_distributions,parse_midi_performance

PRED_CACHE=OUTPUTS_DIR/"quality14m30_stagec_predictions.pkl"
OUT_JSON=OUTPUTS_DIR/"quality14m30_duration_stage1_diagnosis.json"
OUT_MD=OUTPUTS_DIR/"quality14m30_duration_stage1_diagnosis.md"
DUR_BINS=np.concatenate([[0.0],np.geomspace(0.02,6.0,20)])
ART_TOL_BEATS=0.02


def sorted_notes(notes):
    return sorted(notes,key=lambda n:int(n.note_id[1:]))


def aligned_second_durations(it,pred_t,ref_t):
    sn=item_to_score_notes(it)
    pn,_=s08.reconstruct_decoupled_performance(sn,pred_t)
    rn,_=s08.reconstruct_decoupled_performance(sn,ref_t)
    pns=sorted_notes(pn);rns=sorted_notes(rn)
    pd=np.array([max(.01,n.offset-n.onset) for n in pns],dtype=np.float64)
    rd=np.array([max(.01,n.offset-n.onset) for n in rns],dtype=np.float64)
    return pd,rd


def official_duration_jsd(it,pred_t):
    sn=item_to_score_notes(it)
    pn,pp=s08.reconstruct_decoupled_performance(sn,pred_t)
    rn,rp,_=parse_midi_performance(it["midi_performance_path"])
    return float(compute_expressive_jsds(pn,pp,rn,rp)["jsd_duration"])


def diagnostic_jsd(pd,rd):
    ph,_=np.histogram(np.clip(pd,0,6),bins=DUR_BINS)
    qh,_=np.histogram(np.clip(rd,0,6),bins=DUR_BINS)
    eps=1e-8
    p=(ph.astype(float)+eps);q=(qh.astype(float)+eps)
    p/=p.sum();q/=q.sum();m=.5*(p+q)
    return float(np.clip(.5*np.sum(p*np.log2(p/m))+.5*np.sum(q*np.log2(q/m)),0,1))


def hist_js_parts(pd,rd):
    ph,_=np.histogram(np.clip(pd,0,6),bins=DUR_BINS)
    qh,_=np.histogram(np.clip(rd,0,6),bins=DUR_BINS)
    eps=1e-8
    p=(ph.astype(float)+eps);q=(qh.astype(float)+eps)
    p/=p.sum();q/=q.sum();m=.5*(p+q)
    contrib=.5*p*np.log2(p/m)+.5*q*np.log2(q/m)
    return ph,qh,contrib


def counterfactual_jsd(it,pred_t,ref_t,mode):
    lp=np.clip(pred_t[:,2].astype(float),-3.2,2.8)
    lr=np.clip(ref_t[:,2].astype(float),-3.2,2.8)
    mp=float(np.mean(lp));mr=float(np.mean(lr))
    sp=float(np.std(lp));sr=float(np.std(lr))
    z=pred_t.copy()
    if mode=="mean":
        z[:,2]=lp-(mp-mr)
    elif mode=="mean_spread":
        scale=sr/max(sp,1e-6)
        z[:,2]=(lp-mp)*scale+mr
    else:
        raise ValueError(mode)
    z[:,2]=np.clip(z[:,2],-3.2,2.8)
    return official_duration_jsd(it,z)


def next_gap_beats(it):
    on=np.asarray(it["score_onsets"],float)
    out=np.full(len(on),np.nan)
    for i,o in enumerate(on):
        js=np.where(on>o+0.03)[0]
        if len(js):out[i]=float(on[js[0]]-o)
    return out


def articulation_class(dur_beats,gap_beats):
    if not np.isfinite(gap_beats):return "no_next"
    if dur_beats>gap_beats+ART_TOL_BEATS:return "overlap"
    if abs(dur_beats-gap_beats)<=ART_TOL_BEATS:return "abutting"
    return "detached"


def alloc_js_contrib_by_model_bucket(pd,rd,model_bucket):
    """Exact histogram-integrand allocation to score positions, then partition by model bucket.

    Each bin's JS integrand is split half over predicted notes in that bin and half over
    reference notes in that bin. Both halves for a score position are assigned to the model's
    articulation bucket at that position. Thus bucket contributions sum to the diagnostic JSD
    over classified positions, apart from no-next exclusions.
    """
    ph,qh,cb=hist_js_parts(pd,rd)
    pb=np.clip(np.searchsorted(DUR_BINS,np.clip(pd,0,6),side="right")-1,0,len(cb)-1)
    rb=np.clip(np.searchsorted(DUR_BINS,np.clip(rd,0,6),side="right")-1,0,len(cb)-1)
    alloc=np.zeros(len(pd),float)
    for b in range(len(cb)):
        ip=np.where(pb==b)[0]
        if len(ip):alloc[ip]+=0.5*cb[b]/len(ip)
        ir=np.where(rb==b)[0]
        if len(ir):alloc[ir]+=0.5*cb[b]/len(ir)
    out={k:0.0 for k in ("overlap","abutting","detached")}
    classified=0.0
    for i,k in enumerate(model_bucket):
        if k in out:
            out[k]+=float(alloc[i]);classified+=float(alloc[i])
    return out,float(np.sum(alloc)),float(classified)


def mean_pair(a,b):
    return float(np.mean(a)),float(np.mean(b))


def main():
    t0=time.time();seed_everything(DEFAULT_SEED)
    data=s37.load_training_arrays()
    items=data["bundle"]["asap_test"]
    preds=pickle.load(open(PRED_CACHE,"rb"))
    assert len(items)==len(preds)==109

    perf_rows=[]
    all_err=[];all_onerr=[];all_abs_onerr=[];all_score_dur=[];all_lp=[];all_lr=[];all_piece=[]
    art_rows=[]
    quant_note_rows=[]
    for pi,(it,pred_t) in enumerate(zip(items,preds)):
        ref_t=it["targets_v2"]
        lp=np.clip(pred_t[:,2].astype(float),-3.2,2.8)
        lr=np.clip(ref_t[:,2].astype(float),-3.2,2.8)
        err=lp-lr
        onerr=pred_t[:,1].astype(float)-ref_t[:,1].astype(float)
        pd,rd=aligned_second_durations(it,pred_t,ref_t)
        base_official=official_duration_jsd(it,pred_t)
        base_diag=diagnostic_jsd(pd,rd)
        mean_cf=counterfactual_jsd(it,pred_t,ref_t,"mean")
        ms_cf=counterfactual_jsd(it,pred_t,ref_t,"mean_spread")
        mp,mr=float(np.mean(lp)),float(np.mean(lr))
        sp,sr=float(np.std(lp)),float(np.std(lr))
        perf_rows.append({
            "idx":pi,"id":it["id"],"canonical_piece":it["canonical_piece"],
            "official_duration_jsd":base_official,"diagnostic_aligned_duration_jsd":base_diag,
            "mean_corrected_jsd":mean_cf,"mean_spread_corrected_jsd":ms_cf,
            "mean_shift_jsd_delta":base_official-mean_cf,
            "spread_after_mean_jsd_delta":mean_cf-ms_cf,
            "residual_shape_jsd":ms_cf,
            "model_mean_log_dur_ratio":mp,"human_mean_log_dur_ratio":mr,
            "mean_log_ratio_bias_model_minus_human":mp-mr,
            "mean_duration_ratio_bias_exp":float(np.exp(mp-mr)),
            "model_log_ratio_spread_std":sp,"human_log_ratio_spread_std":sr,
            "spread_ratio_model_over_human":sp/max(sr,1e-9),
        })
        all_err.append(err);all_onerr.append(onerr);all_abs_onerr.append(np.abs(onerr))
        all_score_dur.append(np.asarray(it["score_durs"],float));all_lp.append(lp);all_lr.append(lr)
        all_piece += [it["canonical_piece"]]*len(err)

        gaps=next_gap_beats(it)
        sd=np.maximum(.05,np.asarray(it["score_durs"],float))
        pbeats=sd*np.exp(lp);rbeats=sd*np.exp(lr)
        pcls=np.array([articulation_class(x,g) for x,g in zip(pbeats,gaps)],dtype=object)
        rcls=np.array([articulation_class(x,g) for x,g in zip(rbeats,gaps)],dtype=object)
        valid=np.array([x!="no_next" for x in pcls])
        pcnt={k:float(np.mean(pcls[valid]==k)) for k in ("overlap","abutting","detached")}
        rcnt={k:float(np.mean(rcls[valid]==k)) for k in ("overlap","abutting","detached")}
        contrib,total_alloc,classified_alloc=alloc_js_contrib_by_model_bucket(pd,rd,pcls)
        for k in ("overlap","abutting","detached"):
            mask=valid&(pcls==k)
            art_rows.append({
                "idx":pi,"canonical_piece":it["canonical_piece"],"bucket":k,
                "model_share":pcnt[k],"human_share":rcnt[k],"n_model":int(mask.sum()),
                "mean_logratio_error":float(np.mean(err[mask])) if mask.any() else None,
                "mean_abs_logratio_error":float(np.mean(np.abs(err[mask]))) if mask.any() else None,
                "jsd_contribution_alloc":contrib[k],
                "jsd_contribution_share_of_classified":contrib[k]/max(classified_alloc,1e-12),
            })
        for qi in range(len(err)):
            quant_note_rows.append((float(sd[qi]),float(err[qi]),float(abs(err[qi])),str(pcls[qi]),str(rcls[qi])))

    # Per-piece ordered decomposition.
    by={}
    for r in perf_rows:by.setdefault(r["canonical_piece"],[]).append(r)
    piece_rows=[]
    keys=["official_duration_jsd","diagnostic_aligned_duration_jsd","mean_corrected_jsd","mean_spread_corrected_jsd","mean_shift_jsd_delta","spread_after_mean_jsd_delta","residual_shape_jsd","mean_log_ratio_bias_model_minus_human","mean_duration_ratio_bias_exp","model_log_ratio_spread_std","human_log_ratio_spread_std","spread_ratio_model_over_human"]
    for cp,rs in sorted(by.items()):
        row={"canonical_piece":cp,"n_performances":len(rs)}
        for k in keys:row[k]=float(np.mean([r[k] for r in rs]))
        piece_rows.append(row)
    decomp_summary={k:float(np.mean([r[k] for r in perf_rows])) for k in keys}
    decomp_summary["mean_shift_share_of_total"] = decomp_summary["mean_shift_jsd_delta"]/decomp_summary["official_duration_jsd"]
    decomp_summary["spread_after_mean_share_of_total"] = decomp_summary["spread_after_mean_jsd_delta"]/decomp_summary["official_duration_jsd"]
    decomp_summary["residual_shape_share_of_total"] = decomp_summary["residual_shape_jsd"]/decomp_summary["official_duration_jsd"]

    # Score-duration quartile split.
    sd_all=np.concatenate(all_score_dur)
    qs=np.quantile(sd_all,[0,.25,.5,.75,1.0])
    err_all=np.concatenate(all_err);lp_all=np.concatenate(all_lp);lr_all=np.concatenate(all_lr)
    quant_rows=[]
    for q in range(4):
        lo,hi=qs[q],qs[q+1]
        if q==3:mask=(sd_all>=lo)&(sd_all<=hi)
        else:mask=(sd_all>=lo)&(sd_all<hi)
        e=err_all[mask]
        quant_rows.append({
            "quantile":f"Q{q+1}","score_duration_range_beats":[float(lo),float(hi)],"n_notes":int(mask.sum()),
            "mean_signed_logratio_error":float(np.mean(e)),"mean_abs_logratio_error":float(np.mean(np.abs(e))),
            "median_error_ratio_exp":float(np.exp(np.median(e))),
            "share_too_long":float(np.mean(e>0)),
            "model_mean_logratio":float(np.mean(lp_all[mask])),"human_mean_logratio":float(np.mean(lr_all[mask])),
        })

    # Articulation aggregate. JSD allocation is exact histogram-integrand allocation within
    # classified score positions under the aligned diagnostic reconstruction, not additive proof
    # for the official disk-reference metric.
    art_summary=[]
    for k in ("overlap","abutting","detached"):
        rs=[r for r in art_rows if r["bucket"]==k]
        art_summary.append({
            "bucket":k,
            "model_share_mean":float(np.mean([r["model_share"] for r in rs])),
            "human_share_mean":float(np.mean([r["human_share"] for r in rs])),
            "share_gap_model_minus_human":float(np.mean([r["model_share"]-r["human_share"] for r in rs])),
            "mean_logratio_error":float(np.mean([r["mean_logratio_error"] for r in rs if r["mean_logratio_error"] is not None])),
            "mean_abs_logratio_error":float(np.mean([r["mean_abs_logratio_error"] for r in rs if r["mean_abs_logratio_error"] is not None])),
            "jsd_contribution_alloc_mean":float(np.mean([r["jsd_contribution_alloc"] for r in rs])),
            "jsd_contribution_share_mean":float(np.mean([r["jsd_contribution_share_of_classified"] for r in rs])),
        })

    # Cross-tab of articulation labels on valid positions.
    pair_counts={}
    for sd,e,ae,pc,rc in quant_note_rows:
        if pc!="no_next" and rc!="no_next":
            pair_counts[f"{pc}->{rc}"]=pair_counts.get(f"{pc}->{rc}",0)+1
    total_pairs=sum(pair_counts.values())
    pair_shares={k:v/total_pairs for k,v in sorted(pair_counts.items())}

    # Duration/onset coupling.
    on_all=np.concatenate(all_onerr);abs_on_all=np.concatenate(all_abs_onerr)
    pr=pearsonr(on_all,err_all);srp=spearmanr(on_all,err_all)
    abs_pr=pearsonr(abs_on_all,np.abs(err_all))
    per_perf=[]
    st=0
    for arr in all_err:
        n=len(arr);x=on_all[st:st+n];y=arr;st+=n
        per_perf.append(float(pearsonr(x,y).statistic) if np.std(x)>1e-9 and np.std(y)>1e-9 else 0.0)
    coupling={
        "pearson_pooled_durationlogerr_vs_onsetbeaterr":float(pr.statistic),"pearson_pooled_pvalue":float(pr.pvalue),
        "spearman_pooled":float(srp.statistic),"spearman_pooled_pvalue":float(srp.pvalue),
        "pearson_pooled_abs_durationerr_vs_abs_onseterr":float(abs_pr.statistic),"pearson_pooled_abs_pvalue":float(abs_pr.pvalue),
        "pearson_mean_per_performance":float(np.mean(per_perf)),"pearson_sd_per_performance":float(np.std(per_perf)),
        "mean_abs_duration_logratio_error":float(np.mean(np.abs(err_all))),
        "mean_abs_onset_error_beats":float(np.mean(np.abs(on_all))),
    }

    out={
        "script":"scripts/47_duration_failure_diagnosis.py",
        "checkpoint":"checkpoints/errata-14m-30ep.pt",
        "decode":"primary stochastic cfg1.60 sigma0 1.00, seed rule unchanged",
        "n_performances":len(items),"n_pieces":len(by),
        "definitions":{
            "duration_error":"log beat-duration-ratio error, model target col2 minus aligned human target col2; positive means too long",
            "articulation_gap":"next distinct score onset more than 0.03 beats after the current onset; final/no-next positions excluded",
            "articulation_tolerance_beats":ART_TOL_BEATS,
            "jsd_contribution":"exact allocation of the aligned diagnostic duration-histogram JS integrand to score positions, partitioned by the model articulation bucket; official JSD uses disk reference and is reported separately",
        },
        "bias_spread":{
            "summary_mean_per_performance":decomp_summary,
            "pieces":piece_rows,
        },
        "score_duration_quantiles":{
            "quartile_edges_beats":[float(x) for x in qs],
            "rows":quant_rows,
        },
        "articulation":{
            "rows":art_summary,
            "model_to_human_pair_shares":pair_shares,
        },
        "duration_onset_coupling":coupling,
        "wall_clock_sec":time.time()-t0,
    }
    OUT_JSON.write_text(json.dumps(out,indent=2))

    lines=[]
    lines.append("# Stage 1 duration diagnosis, Errata-14M 30ep\n")
    lines.append("Decode-only diagnosis on the frozen ASAP test primary stochastic decode. Positive duration error means the model is too long. Official duration JSD is the published seconds-histogram metric; note-level decomposition uses tempo-invariant beat-duration ratios.\n")
    lines.append("## A. Bias versus spread\n")
    lines.append("| measure | mean per performance |\n| --- | ---: |")
    for k in ["official_duration_jsd","mean_corrected_jsd","mean_spread_corrected_jsd","mean_shift_jsd_delta","spread_after_mean_jsd_delta","residual_shape_jsd","mean_log_ratio_bias_model_minus_human","mean_duration_ratio_bias_exp","model_log_ratio_spread_std","human_log_ratio_spread_std","spread_ratio_model_over_human"]:
        lines.append(f"| {k} | {decomp_summary[k]:.4f} |")
    lines.append("\nOrdered decomposition: mean-shift delta + spread-after-mean delta + residual shape JSD = official JSD by construction, but individual deltas can be negative because histogram JSD is not additive.\n")
    lines.append("| piece | official JSD | mean-shift Δ | spread-after-mean Δ | residual JSD | mean bias ratio | model spread | human spread |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(piece_rows,key=lambda x:x["official_duration_jsd"],reverse=True):
        lines.append(f"| {r['canonical_piece']} | {r['official_duration_jsd']:.4f} | {r['mean_shift_jsd_delta']:.4f} | {r['spread_after_mean_jsd_delta']:.4f} | {r['residual_shape_jsd']:.4f} | {r['mean_duration_ratio_bias_exp']:.3f}x | {r['model_log_ratio_spread_std']:.3f} | {r['human_log_ratio_spread_std']:.3f} |")
    lines.append("\n## B. Score-duration quantiles\n")
    lines.append("| bucket | score beats | n | signed log err | abs log err | median ratio error | too-long share |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in quant_rows:
        lines.append(f"| {r['quantile']} | {r['score_duration_range_beats'][0]:.3f}–{r['score_duration_range_beats'][1]:.3f} | {r['n_notes']} | {r['mean_signed_logratio_error']:+.3f} | {r['mean_abs_logratio_error']:.3f} | {r['median_error_ratio_exp']:.3f}x | {r['share_too_long']:.3f} |")
    lines.append("\n## C. Articulation\n")
    lines.append("| model bucket | model share | human share | gap | signed log err | abs log err | allocated JSD share |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in art_summary:
        lines.append(f"| {r['bucket']} | {r['model_share_mean']:.3f} | {r['human_share_mean']:.3f} | {r['share_gap_model_minus_human']:+.3f} | {r['mean_logratio_error']:+.3f} | {r['mean_abs_logratio_error']:.3f} | {r['jsd_contribution_share_mean']:.3f} |")
    lines.append("\n## D. Duration/onset coupling\n")
    lines.append(f"Pooled Pearson r **{coupling['pearson_pooled_durationlogerr_vs_onsetbeaterr']:.4f}** (Spearman {coupling['spearman_pooled']:.4f}); mean per-performance Pearson **{coupling['pearson_mean_per_performance']:.4f}**. Absolute-error correlation is {coupling['pearson_pooled_abs_durationerr_vs_abs_onseterr']:.4f}. Mean absolute duration error {coupling['mean_abs_duration_logratio_error']:.3f} log units versus mean absolute onset error {coupling['mean_abs_onset_error_beats']:.3f} beats.\n")
    OUT_MD.write_text("\n".join(lines))
    print(json.dumps({"decomp_summary":decomp_summary,"quant_rows":quant_rows,"art_summary":art_summary,"coupling":coupling},indent=2))
    print("wrote",OUT_JSON,OUT_MD)

if __name__=="__main__":
    main()
