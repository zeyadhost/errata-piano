"""Controlled T4 scale-up of the published Stage 2 CFM.

Same real-capture pool (ASAP train + clean non-test MAESTRO + EMOPIA), frozen ASAP split,
same training mixture/step budget/metric definitions as script 08. Only model width/depth
and fp16+GradScaler execution change.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, SPLIT_FILE, seed_everything
from piano_perf.datasets import matches_test_piece
from piano_perf.emotion import CachedSentenceEncoder, extract_performance_emotion_features
from piano_perf.evaluation import item_to_score_notes, predict_full_piece_batched
from piano_perf.midi_io import extract_pedal_curve, extract_performance_distributions, js_divergence_hist, parse_midi_performance
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s08 = load_module("s08", ROOT / "scripts" / "08_step2_3_duration_and_data_policy.py")
s00b = load_module("s00b", ROOT / "scripts" / "00b_scale_data_and_audit_emotion.py")
s13 = load_module("s13", ROOT / "scripts" / "13_cpass_step1_matched_agreement.py")

ASAP_BUNDLE = DATA_PROCESSED / "scaleup_asap_bundle.pkl"
MAESTRO_NPZ = DATA_PROCESSED / "scaleup_maestro_windows.npz"
EMOPIA_NPZ = DATA_PROCESSED / "scaleup_emopia_windows.npz"
EMOPIA_CLF = DATA_PROCESSED / "scaleup_emopia_classifiers.pkl"
CKPT_OUT = CHECKPOINTS_DIR / "stage2_cfm_v2_t4scale14m.pt"
RESULT_OUT = OUTPUTS_DIR / "stage2_t4_scaleup_eval.json"
TRAIN_OUT = OUTPUTS_DIR / "stage2_t4_scaleup_train.json"
PRED_CACHE = OUTPUTS_DIR / "stage2_t4_scaleup_predictions.pkl"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fill_v1_pedal_target(item: Dict[str, Any], asap_dir_s: str, pf_rel: str) -> None:
    """Supply item['targets'][:,4] exactly as extract_asap_aligned_performance would."""
    root = Path(asap_dir_s)
    pf_dir = root / pf_rel
    part_df = pd.read_csv(pf_dir / "part.csv")
    ppart_df = pd.read_csv(pf_dir / "ppart.csv")
    align_df = pd.read_csv(pf_dir / "align.csv")
    part_by_id = {str(r["id"]): r for _, r in part_df.iterrows()}
    ppart_by_id = {str(r["id"]): r for _, r in ppart_df.iterrows()}
    matched = []
    for _, a in align_df.iterrows():
        if int(a["matchtype"]) == 0:
            pid, ppid = str(a["partid"]), str(a["ppartid"])
            if pid in part_by_id and ppid in ppart_by_id:
                matched.append((part_by_id[pid], ppart_by_id[ppid]))
    matched.sort(key=lambda pair: (round(float(pair[0]["onset_beat"]), 4), int(pair[0]["pitch"])))
    perf_onsets = np.array([float(max(0.0, pr["onset_sec"])) for _sr, pr in matched], dtype=np.float64)
    _notes, pedals, _dur = parse_midi_performance(item["midi_performance_path"])
    tgt = np.zeros((len(matched), 5), dtype=np.float32)
    tgt[:, 4] = extract_pedal_curve(pedals, perf_onsets)
    item["targets"] = tgt


def asap_worker(job):
    item, asap_dir_s, pf_rel = job
    try:
        fill_v1_pedal_target(item, asap_dir_s, pf_rel)
        _id, tgt = s08.extract_decoupled_asap_item((item, asap_dir_s, pf_rel))
        notes, pedals, _ = parse_midi_performance(item["midi_performance_path"])
        pf, ff = extract_performance_emotion_features(notes, pedals)
        return item["id"], tgt, pf, ff, None
    except Exception as e:
        return item["id"], None, None, None, repr(e)


def maestro_worker(job):
    return s00b._process_maestro_worker(job)


def emopia_worker(job):
    return s00b._process_emopia_worker(job)


def prepare_asap(workers: int = 8) -> None:
    if ASAP_BUNDLE.exists():
        print(f"ASAP bundle exists: {ASAP_BUNDLE}")
        return
    root = DATA_RAW / "asap-dataset"
    meta = pd.read_csv(root / "metadata.csv")
    rows = {str(r["midi_performance"]): r for _, r in meta.iterrows()}
    with open(OUTPUTS_DIR / "asap_pedal_segment_item_cache.pkl", "rb") as f:
        base = pickle.load(f)
    bundle: Dict[str, List[Dict[str, Any]]] = {}
    jobs = []
    for split in ("train", "val", "test"):
        arr = []
        for x in base[split]:
            row = rows[x["id"]]
            it = {
                "id": x["id"],
                "canonical_piece": x["canonical_piece"],
                "composer": str(row["composer"]),
                "title": str(row["title"]),
                "score_feats": x["score_feats"].astype(np.float32),
                "pitches": x["pitches"].astype(np.int64),
                "score_onsets": x["score_onsets"].astype(np.float64),
                "score_durs": x["score_durs"].astype(np.float64),
                "midi_performance_path": str(root / x["id"]),
                "error_counts": {},
                "split": split,
            }
            arr.append(it)
            jobs.append((it, str(root), str(row["parangonada_data_folder"])))
        bundle[f"asap_{split}"] = arr

    n_ok = 0
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(asap_worker, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="ASAP v2+emotion"):
            pid, tgt, pf, ff, err = fut.result()
            if err is not None or tgt is None:
                errors.append((pid, err))
                continue
            for split in ("train", "val", "test"):
                hit = next((z for z in bundle[f"asap_{split}"] if z["id"] == pid), None)
                if hit is not None:
                    hit["targets_v2"] = tgt.astype(np.float32)
                    hit["perf_emo_feats"] = pf.astype(np.float32)
                    hit["full_emo_feats"] = ff.astype(np.float32)
                    n_ok += 1
                    break
    for split in ("train", "val", "test"):
        bundle[f"asap_{split}"] = [x for x in bundle[f"asap_{split}"] if "targets_v2" in x]
    print(f"ASAP prepared: train={len(bundle['asap_train'])}, val={len(bundle['asap_val'])}, test={len(bundle['asap_test'])}, errors={len(errors)}")
    if errors:
        print("first errors:", errors[:5])
    with open(ASAP_BUNDLE, "wb") as f:
        pickle.dump(bundle, f)


def prepare_maestro(workers: int = 8) -> None:
    if MAESTRO_NPZ.exists():
        print(f"MAESTRO windows exist: {MAESTRO_NPZ}")
        return
    split_obj = json.loads(SPLIT_FILE.read_text())
    test_ex = split_obj["test_exclusion_keys"]
    # Rebuild validation exclusion exactly as script 00b.
    with open(OUTPUTS_DIR / "asap_pedal_segment_item_cache.pkl", "rb") as f:
        base = pickle.load(f)
    val_ex = []
    seen = set()
    import re
    asap_meta = pd.read_csv(DATA_RAW / "asap-dataset" / "metadata.csv")
    asap_rows = {str(r["midi_performance"]): r for _, r in asap_meta.iterrows()}
    for x in base["val"]:
        if x["canonical_piece"] in seen:
            continue
        seen.add(x["canonical_piece"])
        row = asap_rows[x["id"]]
        title = str(row["title"]).lower()
        nums = re.findall(r"\d+", f"{x['canonical_piece']} {title}")
        val_ex.append({"canonical_piece": x["canonical_piece"], "composer": str(row["composer"]).lower(), "title": title, "numbers": sorted(set(nums)), "maestro_paths": []})
    holdout = test_ex + val_ex

    meta = pd.read_csv(DATA_RAW / "maestro" / "maestro-v3.0.0.csv")
    root = DATA_RAW / "maestro" / "maestro-v3.0.0"
    jobs = []
    n_test = n_val = 0
    for idx, r in meta.iterrows():
        if matches_test_piece(r["canonical_composer"], r["canonical_title"], r["midi_filename"], test_ex):
            n_test += 1
            continue
        if matches_test_piece(r["canonical_composer"], r["canonical_title"], r["midi_filename"], val_ex):
            n_val += 1
            continue
        mp = root / str(r["midi_filename"])
        if mp.exists():
            jobs.append((str(mp), str(r["canonical_composer"]), str(r["canonical_title"]), int(idx)))
    print(f"MAESTRO jobs={len(jobs)} excluded_test={n_test} excluded_val={n_val}")
    all_sf, all_pit, all_tgt, all_pm = [], [], [], []
    n_perf = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(maestro_worker, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="MAESTRO windows"):
            res = fut.result()
            if res is None:
                continue
            n_perf += 1
            for sf, pit, tg, pm in res["windows"]:
                all_sf.append(sf); all_pit.append(pit); all_tgt.append(tg); all_pm.append(pm)
    np.savez(
        MAESTRO_NPZ,
        score_feats=np.stack(all_sf), pitches=np.stack(all_pit), targets=np.stack(all_tgt), pad_mask=np.stack(all_pm),
        source_id=np.ones(len(all_sf), dtype=np.int8), n_performances=np.array([n_perf]),
    )
    print(f"MAESTRO windows={len(all_sf)} perfs={n_perf}")


def prepare_emopia(workers: int = 8) -> None:
    if EMOPIA_NPZ.exists() and EMOPIA_CLF.exists():
        print(f"EMOPIA caches exist: {EMOPIA_NPZ}, {EMOPIA_CLF}")
        return
    root = DATA_RAW / "emopia" / "EMOPIA_1.0"
    df = pd.read_csv(root / "label.csv")
    jobs = []
    for idx, r in df.iterrows():
        cid = str(r["ID"])
        mp = root / "midis" / f"{cid}.mid"
        if mp.exists():
            parts = cid.split("_")
            song = "_".join(parts[1:-1]) if len(parts) >= 3 else cid
            jobs.append((str(mp), cid, int(r["4Q"]) - 1, song, int(idx)))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in tqdm(ex.map(emopia_worker, jobs, chunksize=8), total=len(jobs), desc="EMOPIA windows"):
            if res is not None:
                results.append(res)
    songs = sorted({r["song_id"] for r in results})
    rng = np.random.default_rng(DEFAULT_SEED)
    perm = rng.permutation(len(songs))
    songs = [songs[i] for i in perm]
    n_te = max(1, int(round(len(songs) * 0.15)))
    n_va = max(1, int(round(len(songs) * 0.15)))
    test_songs, val_songs, train_songs = set(songs[:n_te]), set(songs[n_te:n_te+n_va]), set(songs[n_te+n_va:])

    arrs = {k: [] for k in ("tr_sf","tr_pit","tr_tgt","tr_pm","tr_q","va_sf","va_pit","va_tgt","va_pm","va_q")}
    for r in results:
        for sf, pit, tg, pm in r["windows"]:
            if r["song_id"] in train_songs:
                arrs["tr_sf"].append(sf);arrs["tr_pit"].append(pit);arrs["tr_tgt"].append(tg);arrs["tr_pm"].append(pm);arrs["tr_q"].append(r["quad_id"])
            elif r["song_id"] in val_songs:
                arrs["va_sf"].append(sf);arrs["va_pit"].append(pit);arrs["va_tgt"].append(tg);arrs["va_pm"].append(pm);arrs["va_q"].append(r["quad_id"])
    np.savez(
        EMOPIA_NPZ,
        train_score_feats=np.stack(arrs["tr_sf"]), train_pitches=np.stack(arrs["tr_pit"]), train_targets=np.stack(arrs["tr_tgt"]), train_pad_mask=np.stack(arrs["tr_pm"]), train_quad=np.array(arrs["tr_q"], dtype=np.int64),
        val_score_feats=np.stack(arrs["va_sf"]), val_pitches=np.stack(arrs["va_pit"]), val_targets=np.stack(arrs["va_tgt"]), val_pad_mask=np.stack(arrs["va_pm"]), val_quad=np.array(arrs["va_q"], dtype=np.int64),
    )

    tr_mask = np.array([r["song_id"] in train_songs for r in results])
    pf = np.stack([r["perf_feats"] for r in results])
    ff = np.stack([r["full_feats"] for r in results])
    y = np.array([r["quad_id"] for r in results], dtype=np.int64)
    perf_clf = HistGradientBoostingClassifier(max_depth=4, max_iter=150, l2_regularization=1.5, random_state=DEFAULT_SEED)
    full_clf = HistGradientBoostingClassifier(max_depth=4, max_iter=150, l2_regularization=1.5, random_state=DEFAULT_SEED)
    perf_clf.fit(pf[tr_mask], y[tr_mask])
    full_clf.fit(ff[tr_mask], y[tr_mask])
    enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs_all = {q: enc.encode(s00b.EMOPIA_QUAD_TEXTS[q]) for q in range(4)}
    with open(EMOPIA_CLF, "wb") as f:
        pickle.dump({
            "perf_clf": perf_clf, "full_clf": full_clf,
            "quad_texts": s00b.EMOPIA_QUAD_TEXTS, "quad_vats": s00b.EMOPIA_QUAD_VATS,
            "quad_text_embs_all": quad_text_embs_all,
            "train_songs": sorted(train_songs), "val_songs": sorted(val_songs), "test_songs": sorted(test_songs),
        }, f)
    print(f"EMOPIA train_windows={len(arrs['tr_sf'])} val_windows={len(arrs['va_sf'])} clips={len(results)}")


def prepare(workers: int = 8) -> None:
    prepare_asap(workers)
    prepare_maestro(workers)
    prepare_emopia(workers)


def fast_quad_from_raw(raw_tgt: np.ndarray, pm: np.ndarray) -> np.ndarray:
    v = np.where(~pm, raw_tgt[..., 3], np.nan)
    vm = np.nanmean(v, axis=1)
    p = np.where(~pm, raw_tgt[..., 4], np.nan)
    pmn = np.nanmean(p, axis=1)
    hi_a = vm >= np.nanmedian(vm)
    hi_v = pmn <= np.nanmedian(pmn)
    return np.where(hi_a & hi_v, 0, np.where(hi_a & (~hi_v), 1, np.where((~hi_a) & (~hi_v), 2, 3))).astype(np.int64)


def load_training_arrays():
    with open(ASAP_BUNDLE, "rb") as f:
        bundle = pickle.load(f)
    with open(EMOPIA_CLF, "rb") as f:
        empkg = pickle.load(f)
    em_perf_clf = empkg["perf_clf"]
    quad_vats = empkg["quad_vats"]
    quad_text_embs_all = empkg["quad_text_embs_all"]
    train_all = np.concatenate([it["targets_v2"] for it in bundle["asap_train"]], axis=0)
    normalizer = TargetNormalizer().fit(train_all)
    rng = np.random.default_rng(DEFAULT_SEED)
    a_sf, a_pit, a_tgt, a_pm, a_q = s08.make_asap_windows(bundle["asap_train"], normalizer, em_perf_clf, quad_vats, quad_text_embs_all, rng)
    v_sf, v_pit, v_tgt, v_pm, v_q = s08.make_asap_windows(bundle["asap_val"], normalizer, em_perf_clf, quad_vats, quad_text_embs_all, rng)
    v_vat = np.array([quad_vats[int(q)] for q in v_q], dtype=np.float32)
    v_txt = np.stack([quad_text_embs_all[int(q)][0] for q in v_q], axis=0)

    mz = np.load(MAESTRO_NPZ)
    def convert(sf, pit, raw, pm):
        raw = raw.astype(np.float32).copy()
        spb = np.exp(np.clip(raw[..., 0], -1.85, 1.25))
        raw[..., 1] = np.clip(raw[..., 1] / np.maximum(spb, 0.1), -0.45, 0.45)
        raw[..., 2] = np.clip(raw[..., 2], -3.20, 2.80)
        return sf, pit, ((raw - normalizer.mean) / normalizer.std).astype(np.float16), pm
    m_sf, m_pit, m_tgt, m_pm = convert(mz["score_feats"], mz["pitches"], mz["targets"], mz["pad_mask"])
    m_q = fast_quad_from_raw(mz["targets"].astype(np.float32), m_pm)

    ez = np.load(EMOPIA_NPZ)
    e_sf, e_pit, e_tgt, e_pm = convert(ez["train_score_feats"], ez["train_pitches"], ez["train_targets"], ez["train_pad_mask"])
    e_q = ez["train_quad"].astype(np.int64)
    return {
        "bundle": bundle, "normalizer": normalizer, "em_perf_clf": em_perf_clf, "quad_vats": quad_vats, "quad_text_embs_all": quad_text_embs_all,
        "a": (a_sf,a_pit,a_tgt,a_pm,a_q), "val": (v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt),
        "m": (m_sf,m_pit,m_tgt,m_pm,m_q), "e": (e_sf,e_pit,e_tgt,e_pm,e_q),
    }


def masked_cfm_loss_gpu(model, batch, p_emo=0.20, p_txt=0.20, p_both=0.15, dim_weights=(1.0,1.0,1.35,1.25,1.25)):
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
    return (((vp-ut)**2)*w).sum()/torch.clamp(w.sum(),min=1.0)


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train() -> None:
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    data = load_training_arrays()
    a_sf,a_pit,a_tgt,a_pm,a_q = data["a"]
    v_sf,v_pit,v_tgt,v_pm,v_vat,v_txt = data["val"]
    m_sf,m_pit,m_tgt,m_pm,m_q = data["m"]
    e_sf,e_pit,e_tgt,e_pm,e_q = data["e"]
    normalizer = data["normalizer"]
    quad_vats = data["quad_vats"]; quad_text_embs_all = data["quad_text_embs_all"]

    HP = {
        "d_model": 384, "nhead": 6, "num_layers": 6, "dim_ff": 960, "dropout": 0.10,
        "epochs": 10, "windows_per_epoch": 8960, "batch_size": 64,
        "lr": 1.6e-3, "weight_decay": 3e-4, "grad_clip": 1.0,
        "p_emo": 0.20, "p_txt": 0.20, "p_both": 0.15, "seed": DEFAULT_SEED,
        "ode_steps": 12, "precision": "fp16_gradscaler",
    }
    model = Stage2CFMModel(d_model=HP["d_model"], nhead=HP["nhead"], num_layers=HP["num_layers"], dim_ff=HP["dim_ff"], dropout=HP["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params={n_params} device={torch.cuda.get_device_name(0)}")
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HP["epochs"])
    scaler = torch.amp.GradScaler("cuda")

    val_ds = s08.MaskedCFMDataset(v_sf, v_pit, v_tgt, v_pm, v_vat, v_txt, np.zeros(len(v_sf), dtype=np.int8), np.ones((len(v_sf), 5), dtype=np.float32))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, pin_memory=True)
    rng_r = np.random.default_rng(DEFAULT_SEED)
    weights = {"asap": 0.56, "maestro": 0.32, "pianocore": 0.0, "emopia": 0.12}
    n_ep = HP["windows_per_epoch"]
    hist = []
    best_val = float("inf"); best_ep = 0; best_state = None
    t0 = time.time()

    for ep in range(1, HP["epochs"] + 1):
        ep_t = time.time()
        if ep >= HP["epochs"] - 1:
            wa, wm, we = 0.78, 0.10, 0.12
        else:
            wa, wm, we = weights["asap"], weights["maestro"], weights["emopia"]
        parts = []
        na = int(n_ep * wa)
        idx = rng_r.choice(len(a_sf), size=na, replace=True)
        parts.append((a_sf[idx],a_pit[idx],a_tgt[idx],a_pm[idx],a_q[idx],np.zeros(na,dtype=np.int8),np.ones((na,5),dtype=np.float32)))
        nm = int(n_ep * wm)
        idx = rng_r.choice(len(m_sf), size=nm, replace=True)
        lm = np.tile(np.array([0.0,1.0,1.0,1.0,1.0],dtype=np.float32),(nm,1))
        parts.append((m_sf[idx],m_pit[idx],m_tgt[idx],m_pm[idx],m_q[idx],np.ones(nm,dtype=np.int8),lm))
        ne = n_ep - na - nm
        idx = rng_r.choice(len(e_sf), size=ne, replace=True)
        lm = np.tile(np.array([0.0,1.0,1.0,1.0,1.0],dtype=np.float32),(ne,1))
        parts.append((e_sf[idx],e_pit[idx],e_tgt[idx],e_pm[idx],e_q[idx],np.full(ne,3,dtype=np.int8),lm))

        ep_sf=np.concatenate([p[0] for p in parts]);ep_pit=np.concatenate([p[1] for p in parts]);ep_tgt=np.concatenate([p[2] for p in parts]);ep_pm=np.concatenate([p[3] for p in parts]);ep_q=np.concatenate([p[4] for p in parts]);ep_dom=np.concatenate([p[5] for p in parts]);ep_lm=np.concatenate([p[6] for p in parts])
        ep_vat=np.array([quad_vats[int(q)] for q in ep_q],dtype=np.float32)
        ep_txt=np.stack([quad_text_embs_all[int(q)][int(rng_r.integers(0,len(quad_text_embs_all[int(q)])))] for q in ep_q],axis=0)
        loader=DataLoader(s08.MaskedCFMDataset(ep_sf,ep_pit,ep_tgt,ep_pm,ep_vat,ep_txt,ep_dom,ep_lm),batch_size=HP["batch_size"],shuffle=True,pin_memory=True)
        model.train();tr_sum=0.0;tr_n=0;nan_batches=0
        for batch in tqdm(loader,desc=f"train ep{ep}",leave=False):
            batch=move_batch(batch,device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                loss=masked_cfm_loss_gpu(model,batch,p_emo=HP["p_emo"],p_txt=HP["p_txt"],p_both=HP["p_both"])
            if not torch.isfinite(loss):
                nan_batches += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),HP["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tr_sum += float(loss.detach().cpu());tr_n += 1
        sched.step()

        model.eval();va_sum=0.0;va_n=0
        with torch.no_grad():
            for batch in val_loader:
                batch=move_batch(batch,device)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss=masked_cfm_loss_gpu(model,batch,p_emo=0.0,p_txt=0.0,p_both=0.0)
                va_sum += float(loss.cpu());va_n += 1
        tr_l=tr_sum/max(tr_n,1);va_l=va_sum/max(va_n,1)
        if va_l < best_val:
            best_val=va_l;best_ep=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save({"stage":"stage2_cfm_v2_t4scale14m","model_state":best_state,"normalizer":normalizer.state_dict(),"hyperparams":HP,"selected_cfg_scale":1.6,"selected_sigma_0":1.0,"best_val_cfm":best_val,"best_epoch":best_ep,"n_train_perfs":1377,"target_version":"v2_decoupled_bar_spb_beat_dur_keyrel","eval_source_id":0,"scaleup_control":"same_pool_same_split_same_step_budget; only capacity+fp16 execution changed"},CKPT_OUT)
        rec={"epoch":ep,"train_loss":tr_l,"val_loss":va_l,"nan_batches":nan_batches,"lr":float(sched.get_last_lr()[0]),"elapsed_sec":time.time()-t0,"epoch_sec":time.time()-ep_t,"gpu_mem_mb":torch.cuda.max_memory_allocated()/1e6}
        hist.append(rec)
        print(json.dumps(rec))
        TRAIN_OUT.write_text(json.dumps({"n_params":n_params,"hyperparams":HP,"history":hist,"best_val":best_val,"best_epoch":best_ep},indent=2))
    print(f"training done best_ep={best_ep} best_val={best_val:.5f} sec={time.time()-t0:.1f}")


@torch.no_grad()
def sample_v2_batch_gpu(model,normalizer,sf_b,pit_b,pm_b,vat_vec,txt_vec,mode="both_on",num_steps=12,cfg_scale=1.6,sigma_0=1.0,seed=42,device=None):
    device = device or torch.device("cuda")
    bs,L,_=sf_b.shape
    gen=torch.Generator().manual_seed(seed)
    x=(torch.randn((bs,L,5),generator=gen)*sigma_0).to(device)
    dt=1.0/num_steps
    sf_t=torch.from_numpy(sf_b).to(device)
    pit_t=torch.from_numpy(pit_b).to(device)
    pm_t=torch.from_numpy(pm_b).to(device)
    v_t=torch.from_numpy(np.repeat(vat_vec[None,:],bs,axis=0)).to(device)
    t_t=torch.from_numpy(np.repeat(txt_vec[None,:],bs,axis=0)).to(device)
    dom_t=torch.zeros(bs,dtype=torch.long,device=device)
    ones=torch.ones(bs,dtype=torch.bool,device=device);zeros=torch.zeros(bs,dtype=torch.bool,device=device)
    d_v=ones if mode in ("emotion_off","both_off") else zeros
    d_t=ones if mode in ("text_off","both_off") else zeros
    for s in range(num_steps):
        tv=torch.full((bs,),(s+0.5)*dt,device=device)
        if mode=="both_off" or abs(cfg_scale-1.0)<1e-4:
            vf=model.forward(x,tv,sf_t,pit_t,v_t,t_t,pad_mask=pm_t,drop_mask_vat=d_v,drop_mask_text=d_t,domain_ids=dom_t)
        else:
            vc=model.forward(x,tv,sf_t,pit_t,v_t,t_t,pad_mask=pm_t,drop_mask_vat=d_v,drop_mask_text=d_t,domain_ids=dom_t)
            vu=model.forward(x,tv,sf_t,pit_t,v_t,t_t,pad_mask=pm_t,drop_mask_vat=ones,drop_mask_text=ones,domain_ids=dom_t)
            vf=vu+cfg_scale*(vc-vu)
        x=x+dt*vf
    return normalizer.denormalize(x.detach().cpu().numpy())


def load_model(path: Path):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    hp=ck["hyperparams"]
    model=Stage2CFMModel(d_model=hp["d_model"],nhead=hp["nhead"],num_layers=hp["num_layers"],dim_ff=hp["dim_ff"],dropout=hp["dropout"],use_emotion_vec=True,use_text_emb=True,cond_dropout_prob=0.0)
    model.load_state_dict(ck["model_state"]);model.eval()
    norm=TargetNormalizer.from_state_dict(ck["normalizer"])
    return ck,model,norm


def predict_split_gpu(model,normalizer,items,em_perf_clf,quad_vats,quad_text_embs,sigma_0=1.0,cfg_scale=1.6,num_steps=12):
    device=torch.device("cuda")
    model=model.to(device);model.eval()
    preds=[]
    for idx_i,it in enumerate(tqdm(items,desc="predict",leave=False)):
        q=int(em_perf_clf.predict(it["perf_emo_feats"][None,:])[0])
        v=np.array(quad_vats[q],dtype=np.float32)
        tx=np.asarray(quad_text_embs[q][0],dtype=np.float32)
        def cb(sf_b,pit_b,pm_b,b_st,_i=idx_i,_v=v,_t=tx,_sg=sigma_0):
            return sample_v2_batch_gpu(model,normalizer,sf_b,pit_b,pm_b,_v,_t,mode="both_on",num_steps=num_steps,cfg_scale=cfg_scale,sigma_0=_sg,seed=DEFAULT_SEED+_i*1000+b_st[0],device=device)
        preds.append(predict_full_piece_batched(it,cb,window_len=128,stride=96))
    model=model.cpu()
    torch.cuda.empty_cache()
    return preds


def active_depth_rows(items,preds):
    vals=[]
    bins=np.linspace(32.0,128.0,21)
    for it,pt in zip(items,preds):
        sn=item_to_score_notes(it)
        pn,pp=s08.reconstruct_decoupled_performance(sn,pt)
        rn,rp,_=parse_midi_performance(it["midi_performance_path"])
        px=extract_performance_distributions(pn,pp)["pedal"]
        rx=extract_performance_distributions(rn,rp)["pedal"]
        pa=np.asarray(px)[np.asarray(px)>=32];ra=np.asarray(rx)[np.asarray(rx)>=32]
        vals.append(float(js_divergence_hist(pa,ra,bins)))
    return float(np.mean(vals)),vals


def matched_agreement(items,preds):
    rows=[]
    for it,pred_t in zip(items,preds):
        sn=item_to_score_notes(it);ref_t=it["targets_v2"]
        pn,_=s08.reconstruct_decoupled_performance(sn,pred_t)
        rn,_=s08.reconstruct_decoupled_performance(sn,ref_t)
        pn_by={n.note_id:n for n in pn};rn_by={n.note_id:n for n in rn}
        on_p=np.array([pn_by[f"s{k}"].onset for k in range(len(sn))])
        on_r=np.array([rn_by[f"s{k}"].onset for k in range(len(sn))])
        dur_p=np.maximum(.05,it["score_durs"])*np.exp(np.clip(pred_t[:,2],-3.2,2.8))
        dur_r=np.maximum(.05,it["score_durs"])*np.exp(np.clip(ref_t[:,2],-3.2,2.8))
        vel_p=np.clip(pred_t[:,3]*127,1,127);vel_r=np.clip(ref_t[:,3]*127,1,127)
        m=s13.compute_matched_agreement_arrays(it["score_onsets"],vel_p,vel_r,on_p,on_r,dur_p,dur_r)
        m["canonical_piece"]=it["canonical_piece"]
        rows.append(m)
    return s13.aggregate_per_piece(rows),rows


def evaluate() -> None:
    data=load_training_arrays()
    bundle=data["bundle"];items=bundle["asap_test"]
    em_perf_clf=data["em_perf_clf"];quad_vats=data["quad_vats"];qte=data["quad_text_embs_all"]
    hp_dist=json.loads((OUTPUTS_DIR/"human_pair_distributions.json").read_text())
    human_pair_by_piece=hp_dist["by_piece"]

    models={
        "baseline_1p3m": CHECKPOINTS_DIR/"stage2_cfm_v2.pt",
        "scale14m_t4": CKPT_OUT,
    }
    generated={}
    for name,path in models.items():
        ck,model,norm=load_model(path)
        for sigtag,sig in [("stochastic_sigma1",1.0),("mean_ode_sigma0",0.0)]:
            key=f"{name}_{sigtag}"
            print("predicting",key)
            generated[key]=predict_split_gpu(model,norm,items,em_perf_clf,quad_vats,qte,sigma_0=sig,cfg_scale=1.6,num_steps=12)
    with open(PRED_CACHE,"wb") as f:pickle.dump(generated,f)

    out={"frozen_split":"harness/asap_split_v1.json","cfg_scale":1.6,"seed_rule":"42+piece_index*1000+window_start","window_len":128,"stride":96,"metric_script":"scripts/37_stage2_t4_scaleup.py reusing scripts/08 evaluate_decoupled_on_split and scripts/13 matched agreement","models":{}}
    for name,path in models.items():
        ck,model,norm=load_model(path)
        sha=sha256_file(path)
        out["models"][name]={"checkpoint":str(path),"checkpoint_sha256":sha,"n_params":sum(p.numel() for p in model.parameters()),"best_epoch":ck.get("best_epoch"),"best_val_cfm":ck.get("best_val_cfm"),"variants":{}}
        for sigtag in ("stochastic_sigma1","mean_ode_sigma0"):
            key=f"{name}_{sigtag}";preds=generated[key]
            ev=s08.evaluate_decoupled_on_split(items,preds,human_pair_by_piece)
            mag,_rows=matched_agreement(items,preds)
            dep,_dv=active_depth_rows(items,preds)
            out["models"][name]["variants"][sigtag]={
                "mean_jsd":ev["mean_jsd"],"jsd_velocity":ev["jsd_velocity"],"jsd_duration":ev["jsd_duration"],"jsd_ioi":ev["jsd_ioi"],"jsd_pedal":ev["jsd_pedal"],"pooled_mean_jsd":ev["pooled_mean_jsd"],"vel_mae":ev["vel_mae"],
                "matched_pearson_vel_r":mag["pearson_vel_r"],"matched_pearson_ioi_r":mag["pearson_ioi_r"],"matched_pearson_dur_r":mag["pearson_dur_r"],"active_depth_jsd_secondary":dep,
            }
    out["comparison"]={
        "stochastic_delta_mean_jsd":out["models"]["scale14m_t4"]["variants"]["stochastic_sigma1"]["mean_jsd"]-out["models"]["baseline_1p3m"]["variants"]["stochastic_sigma1"]["mean_jsd"],
        "stochastic_delta_vel_r":out["models"]["scale14m_t4"]["variants"]["stochastic_sigma1"]["matched_pearson_vel_r"]-out["models"]["baseline_1p3m"]["variants"]["stochastic_sigma1"]["matched_pearson_vel_r"],
        "meanode_delta_mean_jsd":out["models"]["scale14m_t4"]["variants"]["mean_ode_sigma0"]["mean_jsd"]-out["models"]["baseline_1p3m"]["variants"]["mean_ode_sigma0"]["mean_jsd"],
        "meanode_delta_vel_r":out["models"]["scale14m_t4"]["variants"]["mean_ode_sigma0"]["matched_pearson_vel_r"]-out["models"]["baseline_1p3m"]["variants"]["mean_ode_sigma0"]["matched_pearson_vel_r"],
    }
    RESULT_OUT.write_text(json.dumps(out,indent=2))
    print(json.dumps(out["comparison"],indent=2))
    print("wrote",RESULT_OUT)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["prepare","train","evaluate","all"],nargs="?",default="all")
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    if args.mode in ("prepare","all"):
        prepare(args.workers)
    if args.mode in ("train","all"):
        train()
    if args.mode in ("evaluate","all"):
        evaluate()
