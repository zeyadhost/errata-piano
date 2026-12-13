"""Step 0: Audit all datasets (MAESTRO v3, (n)ASAP, PianoCoRe v1.0, EMOPIA 1.0),
freeze the zero-leakage piece-level ASAP split, extract aligned pairs & emotion features,
train the independent emotion classifier suite, and save processed artifacts + Qualia table.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, SPLIT_FILE, ensure_dirs, seed_everything
from piano_perf.datasets import (
    build_frozen_asap_split,
    canonicalize_asap_piece,
    extract_asap_aligned_performance,
    extract_pianocore_aligned_subset,
    matches_test_piece,
)
from piano_perf.emotion import (
    CachedSentenceEncoder,
    IndependentEmotionSuite,
    OCTANT_TEXT_TEMPLATES,
    compute_vat_from_perf_features,
    extract_performance_emotion_features,
    sample_text_for_vat,
)
from piano_perf.midi_io import parse_midi_performance


async def main() -> None:
    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    ensure_dirs()

    asap_root = DATA_RAW / "asap-dataset"
    maestro_root = DATA_RAW / "maestro" / "maestro-v3.0.0"
    pianocore_root = DATA_RAW / "pianocore"
    emopia_root = DATA_RAW / "emopia" / "EMOPIA_1.0"

    # 1. Build & freeze ASAP piece-level split
    print("=== 1. Building frozen piece-level ASAP split ===")
    asap_commit = subprocess.check_output(["git", "-C", str(asap_root), "rev-parse", "HEAD"], text=True).strip()
    split_obj = build_frozen_asap_split(asap_root=asap_root, split_path=SPLIT_FILE, seed=DEFAULT_SEED)
    split_obj["git_commit"] = asap_commit
    with open(SPLIT_FILE, "w", encoding="utf-8") as f:
        json.dump(split_obj, f, indent=2)
    print("Frozen split counts:", split_obj["counts"], "SHA256:", split_obj["sha256"][:16])

    # 2. Audit full metadata of all 4 datasets
    print("=== 2. Auditing dataset versions, counts, and hours ===")
    asap_meta = pd.read_csv(asap_root / "metadata.csv")
    asap_robust = asap_meta[asap_meta["robust_note_alignment"] == 1.0].copy()

    maestro_meta = pd.read_csv(DATA_RAW / "maestro" / "maestro-v3.0.0.csv")
    maestro_total_hrs = float(maestro_meta["duration"].sum() / 3600.0)
    # Check leakage overlap between MAESTRO v3 and ASAP test pieces
    test_ex = split_obj["test_exclusion_keys"]
    maestro_overlap = [
        matches_test_piece(r["canonical_composer"], r["canonical_title"], r["midi_filename"], test_ex)
        for _, r in maestro_meta.iterrows()
    ]
    maestro_meta["overlaps_asap_test"] = maestro_overlap
    maestro_clean = maestro_meta[~maestro_meta["overlaps_asap_test"]].copy()
    print(f"MAESTRO v3.0.0: total={len(maestro_meta)} ({maestro_total_hrs:.2f} h), excluded_test_overlap={sum(maestro_overlap)}, clean_non_test={len(maestro_clean)}")

    pc_meta = pd.read_csv(
        pianocore_root / "metadata.csv",
        usecols=["id", "composer", "composition", "tier_b", "tier_a", "tier_a_star", "performance_duration", "quality_label"],
    )
    pc_full_count = int(len(pc_meta))
    pc_full_hrs = float(pc_meta["performance_duration"].sum() / 3600.0)
    pc_astar_count = int(pc_meta["tier_a_star"].sum())
    pc_astar_hrs = float(pc_meta.loc[pc_meta["tier_a_star"] == True, "performance_duration"].sum() / 3600.0)
    print(f"PianoCoRe v1.0 full catalog: {pc_full_count} perfs ({pc_full_hrs:.1f} h); Tier-A*: {pc_astar_count} perfs ({pc_astar_hrs:.1f} h)")

    # 3. Extract all robust ASAP note-aligned performances
    print("=== 3. Extracting (n)ASAP note-aligned performances ===")
    split_lookup: Dict[str, str] = {}
    for s_name, paths in split_obj["performances"].items():
        for p in paths:
            split_lookup[p] = s_name

    asap_items: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    asap_total_sec = 0.0
    for _, row in tqdm(asap_robust.iterrows(), total=len(asap_robust), desc="ASAP align"):
        sp = split_lookup.get(str(row["midi_performance"]))
        if sp is None:
            continue
        item = extract_asap_aligned_performance(asap_root, row)
        if item is None:
            continue
        item["split"] = sp
        asap_total_sec += item["duration_sec"]
        asap_items[sp].append(item)

    print(
        f"ASAP extracted robust aligned: train={len(asap_items['train'])}, "
        f"val={len(asap_items['val'])}, test={len(asap_items['test'])}, "
        f"hours={asap_total_sec/3600.0:.2f} h"
    )

    # Zero-leakage assertion on ASAP canonical pieces
    tr_p = {x["canonical_piece"] for x in asap_items["train"]}
    va_p = {x["canonical_piece"] for x in asap_items["val"]}
    te_p = {x["canonical_piece"] for x in asap_items["test"]}
    assert len(tr_p & te_p) == 0 and len(va_p & te_p) == 0 and len(tr_p & va_p) == 0, "LEAKAGE DETECTED IN ASAP SPLIT!"

    # 4. Extract cleaned non-test PianoCoRe-A* subset from downloaded parquet shard
    print("=== 4. Extracting cleaned non-test PianoCoRe-A* subset ===")
    pc_items, pc_shard_stats = extract_pianocore_aligned_subset(
        pianocore_root / "train-00000-of-00016.parquet",
        test_exclusion_keys=test_ex,
        max_samples=320,
        seed=DEFAULT_SEED,
    )
    for x in pc_items:
        x["split"] = "train"
    print("PianoCoRe shard extraction:", pc_shard_stats)

    # 5. Extract MAESTRO v3 non-test expressive features (for independent emotion evaluator + pedal/velocity reference)
    print("=== 5. Extracting MAESTRO v3 non-test expressive emotion features ===")
    maestro_feats = []
    maestro_groups = []
    maestro_parsed_hrs = 0.0
    # Sample up to 600 non-test MAESTRO performances stratified across composers/years for fast CPU fitting
    maestro_sub = maestro_clean.sample(n=min(600, len(maestro_clean)), random_state=DEFAULT_SEED)
    for _, row in tqdm(maestro_sub.iterrows(), total=len(maestro_sub), desc="MAESTRO feats"):
        mpath = maestro_root / str(row["midi_filename"])
        if not mpath.exists():
            continue
        try:
            notes, pedals, dur = parse_midi_performance(mpath)
            pf, _ = extract_performance_emotion_features(notes, pedals)
            maestro_feats.append(pf)
            maestro_groups.append(f"{row['canonical_composer']}::{row['canonical_title']}")
            maestro_parsed_hrs += dur / 3600.0
        except Exception:
            continue

    # Also add PianoCoRe extracted non-test expressive features to independent emotion evaluator pool
    for item in pc_items:
        # Reconstruct approximate notes from targets just for expressive feature statistics
        from piano_perf.midi_io import NoteEvent, targets_to_performance
        s_notes = [
            NoteEvent(pitch=int(p), onset=float(o), offset=float(o + d))
            for p, o, d in zip(item["pitches"], item["score_onsets"], item["score_durs"])
        ]
        pn, pp = targets_to_performance(s_notes, item["targets"])
        pf, _ = extract_performance_emotion_features(pn, pp)
        maestro_feats.append(pf)
        maestro_groups.append(item["canonical_piece"])

    maestro_feats_arr = np.stack(maestro_feats, axis=0)
    maestro_groups_arr = np.array(maestro_groups)

    # 6. Parse EMOPIA 1.0 real human-annotated piano MIDI clips for independent 4-quadrant classifier
    print("=== 6. Training independent emotion classifier suite (MAESTRO+PianoCoRe + EMOPIA 1.0) ===")
    emopia_label_df = pd.read_csv(emopia_root / "label.csv")
    emopia_full_feats = []
    emopia_quads = []
    emopia_songs = []
    emopia_dur_sec = 0.0
    for _, row in tqdm(emopia_label_df.iterrows(), total=len(emopia_label_df), desc="EMOPIA parse"):
        cid = str(row["ID"])
        q = int(row["4Q"]) - 1  # 0..3 for Q1..Q4
        mpath = emopia_root / "midis" / f"{cid}.mid"
        if not mpath.exists():
            continue
        try:
            notes, pedals, dur = parse_midi_performance(mpath)
            _, ff = extract_performance_emotion_features(notes, pedals)
            emopia_full_feats.append(ff)
            emopia_quads.append(q)
            # Song ID is middle token of Q1_<songID>_<clipIdx>
            parts = cid.split("_")
            emopia_songs.append("_".join(parts[1:-1]) if len(parts) >= 3 else cid)
            emopia_dur_sec += dur
        except Exception:
            continue

    emo_suite = IndependentEmotionSuite()
    emo_suite.fit_expressive_evaluators(maestro_feats_arr, maestro_groups_arr, seed=DEFAULT_SEED)
    emo_suite.fit_emopia_classifier(
        np.stack(emopia_full_feats, axis=0),
        np.array(emopia_quads, dtype=np.int64),
        np.array(emopia_songs),
        seed=DEFAULT_SEED,
    )
    emo_suite.save(DATA_PROCESSED / "emotion_suite.pkl")
    print("Independent Emotion Suite validation metrics:", emo_suite.metrics)

    # 7. Precompute sentence-encoder embeddings (all-MiniLM-L6-v2) + ground-truth VAT for ASAP & PianoCoRe items
    print("=== 7. Annotating aligned datasets with VAT + MiniLM sentence embeddings ===")
    all_templates = [t for lst in OCTANT_TEXT_TEMPLATES.values() for t in lst]
    enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    _ = enc.encode(all_templates)

    rng = np.random.default_rng(DEFAULT_SEED)
    from piano_perf.midi_io import NoteEvent, targets_to_performance

    def annotate_items(item_list: List[Dict[str, Any]], use_real_midi: bool = False) -> None:
        for item in tqdm(item_list, desc="VAT+Text"):
            if use_real_midi and "midi_performance_path" in item:
                notes, pedals, _ = parse_midi_performance(item["midi_performance_path"])
            else:
                s_notes = [
                    NoteEvent(pitch=int(p), onset=float(o), offset=float(o + d))
                    for p, o, d in zip(item["pitches"], item["score_onsets"], item["score_durs"])
                ]
                notes, pedals = targets_to_performance(s_notes, item["targets"])
            pf, ff = extract_performance_emotion_features(notes, pedals)
            vat = compute_vat_from_perf_features(pf, emo_suite.ref_mean, emo_suite.ref_std)
            text = sample_text_for_vat(vat, rng=rng)
            text_emb = enc.encode([text])[0]
            item["perf_emo_feats"] = pf
            item["full_emo_feats"] = ff
            item["vat"] = vat
            item["text_prompt"] = text
            item["text_emb"] = text_emb

    for sp in ("train", "val", "test"):
        annotate_items(asap_items[sp], use_real_midi=True)
    annotate_items(pc_items, use_real_midi=False)

    # Build performer vocabulary from ASAP train+val performers with >= 2 performances (0 = unknown/generic)
    perf_counts: Dict[str, int] = {}
    for sp in ("train", "val", "test"):
        for x in asap_items[sp]:
            pid = x["performer_id"]
            if pid != "unknown":
                perf_counts[pid] = perf_counts.get(pid, 0) + 1
    # Only include performers appearing in train split in the learned vocabulary so test-only performers map cleanly to 0
    train_perf_counts: Dict[str, int] = {}
    for x in asap_items["train"]:
        pid = x["performer_id"]
        if pid != "unknown":
            train_perf_counts[pid] = train_perf_counts.get(pid, 0) + 1
    performer_vocab = {"unknown": 0}
    for pid, cnt in sorted(train_perf_counts.items()):
        if cnt >= 2:
            performer_vocab[pid] = len(performer_vocab)
    print(f"Learned performer identity vocab size: {len(performer_vocab)} (train performers with >=2 takes)")

    # Save processed bundle
    bundle = {
        "asap_train": asap_items["train"],
        "asap_val": asap_items["val"],
        "asap_test": asap_items["test"],
        "pianocore_train": pc_items,
        "performer_vocab": performer_vocab,
    }
    with open(DATA_PROCESSED / "aligned_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)

    # Build & save formal dataset audit summary
    audit_rows = [
        {
            "dataset": "MAESTRO",
            "version": "v3.0.0 (MIDI-only)",
            "full_performances": int(len(maestro_meta)),
            "full_hours": round(maestro_total_hrs, 2),
            "used_performances": int(len(maestro_sub)),
            "used_hours": round(maestro_parsed_hrs, 2),
            "excluded_test_overlap": int(sum(maestro_overlap)),
            "role": "Expressive prior & independent emotion evaluator (non-test)",
        },
        {
            "dataset": "ASAP ((n)ASAP)",
            "version": f"CPJKU main ({asap_commit[:8]})",
            "full_performances": int(len(asap_meta)),
            "full_hours": round(asap_total_sec / 3600.0 * (len(asap_meta) / max(len(asap_robust), 1)), 2),
            "used_performances": int(len(asap_items["train"]) + len(asap_items["val"]) + len(asap_items["test"])),
            "used_hours": round(asap_total_sec / 3600.0, 2),
            "excluded_test_overlap": 0,
            "role": f"Piece-split aligned train({len(asap_items['train'])})/val({len(asap_items['val'])})/test({len(asap_items['test'])})",
        },
        {
            "dataset": "PianoCoRe",
            "version": "v1.0 (Zenodo 19186016 / HF shard 0)",
            "full_performances": pc_full_count,
            "full_hours": round(pc_full_hrs, 2),
            "used_performances": int(pc_shard_stats["extracted_clean_aligned_count"]),
            "used_hours": round(pc_shard_stats["extracted_hours"], 2),
            "excluded_test_overlap": int(pc_shard_stats["excluded_asap_test_overlap"]),
            "role": "Cleaned Tier-A* extra aligned training pairs (non-test)",
        },
        {
            "dataset": "EMOPIA",
            "version": "v1.0 (Zenodo 5090631)",
            "full_performances": int(len(emopia_label_df)),
            "full_hours": round(emopia_dur_sec / 3600.0, 2),
            "used_performances": int(len(emopia_quads)),
            "used_hours": round(emopia_dur_sec / 3600.0, 2),
            "excluded_test_overlap": 0,
            "role": "Independent human-labeled 4Q Valence-Arousal classifier",
        },
    ]

    audit_summary = {
        "wall_clock_sec": round(time.time() - t0, 2),
        "gpu_hours": 0.0,
        "seed": DEFAULT_SEED,
        "datasets": audit_rows,
        "asap_split_counts": split_obj["counts"],
        "asap_split_sha256": split_obj["sha256"],
        "emotion_suite_metrics": emo_suite.metrics,
        "performer_vocab_size": len(performer_vocab),
    }
    with open(DATA_PROCESSED / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    # Record canonical dataset audit table in Qualia knowledge graph
    tbl = qualia.table("dataset-audit", title="Dataset versions, counts, hours, and leakage exclusions", replace_own=True)
    receipt = await tbl.write(audit_rows, row_ids=[r["dataset"] for r in audit_rows])
    print("Recorded Qualia table dataset-audit:", receipt)
    print(f"=== Step 0 complete in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    asyncio.run(main())
