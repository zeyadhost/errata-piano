"""Dataset auditing, zero-leakage piece-level ASAP splitting, alignment extraction, and PyTorch Datasets."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pretty_midi
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .config import DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, SPLIT_FILE, TARGET_BOUNDS, TARGET_NAMES
from .midi_io import (
    NoteEvent,
    PedalEvent,
    clip_targets,
    compute_score_features,
    extract_pedal_curve,
    parse_midi_performance,
)


def canonicalize_asap_piece(composer: str, folder: str) -> str:
    """Canonical piece key collapsing repeat/edition folder variants to guarantee zero piece leakage.

    Example: 'Beethoven/Piano_Sonatas/17-1_no_repeat' -> 'beethoven/piano_sonatas/17-1'
    """
    norm = folder.strip().lower().replace("\\", "/")
    # Collapse repeat variants documented in ASAP README
    norm = re.sub(r"(_no(_\d+)?_repeat(_\d+)?|_no_all_repeat|_repeat(_\d+)?|_alt|_v\d+)$", "", norm)
    return norm


def normalize_work_tokens(composer: str, title: str) -> Set[str]:
    """Extract normalized alphanumeric tokens for cross-corpus leakage detection (MAESTRO / PianoCoRe)."""
    s = f"{composer} {title}".lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    stop = {"in", "op", "no", "bwv", "hob", "k", "kv", "d", "s", "major", "minor", "flat", "sharp", "and", "the", "of", "for", "piano", "sonata", "prelude", "fugue", "etude", "ballade", "nocturne", "scherzo", "waltz", "mazurka", "impromptu", "polonaise", "mov", "movement"}
    toks = {w for w in s.split() if len(w) >= 2 and w not in stop}
    return toks


def extract_performer_stem(midi_perf_path: str) -> str:
    """Extract pianist stem from ASAP performance filename (e.g. 'Huang02M.mid' -> 'huang')."""
    base = Path(midi_perf_path).stem
    stem = re.sub(r"[0-9]+M?$", "", base).rstrip("_-").lower()
    return stem if len(stem) >= 2 else "unknown"


def build_frozen_asap_split(
    asap_root: Path = DATA_RAW / "asap-dataset",
    split_path: Path = SPLIT_FILE,
    seed: int = DEFAULT_SEED,
    test_frac: float = 0.15,
    val_frac: float = 0.15,
) -> Dict[str, Any]:
    """Create and freeze a piece-level stratified ASAP split (train/val/test) with zero repeat-variant leakage."""
    meta = pd.read_csv(asap_root / "metadata.csv")
    meta = meta[meta["robust_note_alignment"] == 1.0].copy()
    meta["canonical_piece"] = [
        canonicalize_asap_piece(c, f) for c, f in zip(meta["composer"], meta["folder"])
    ]
    meta["performer_id"] = [extract_performer_stem(p) for p in meta["midi_performance"]]

    # Group by canonical piece, stratify by composer
    piece_info = (
        meta.groupby("canonical_piece")
        .agg(
            composer=("composer", "first"),
            title=("title", "first"),
            n_perfs=("midi_performance", "count"),
            folders=("folder", lambda x: sorted(set(x))),
        )
        .reset_index()
    )

    rng = np.random.default_rng(seed)
    train_pieces: List[str] = []
    val_pieces: List[str] = []
    test_pieces: List[str] = []

    for comp, grp in piece_info.groupby("composer", sort=True):
        pieces = sorted(grp["canonical_piece"].tolist())
        perm = rng.permutation(len(pieces))
        pieces = [pieces[i] for i in perm]
        n = len(pieces)
        if n == 1:
            train_pieces.extend(pieces)
        elif n == 2:
            train_pieces.append(pieces[0])
            test_pieces.append(pieces[1])
        else:
            n_test = max(1, int(round(n * test_frac)))
            n_val = max(1, int(round(n * val_frac)))
            if n_test + n_val >= n:
                n_val = max(0, n - n_test - 1)
            test_pieces.extend(pieces[:n_test])
            val_pieces.extend(pieces[n_test : n_test + n_val])
            train_pieces.extend(pieces[n_test + n_val :])

    train_set, val_set, test_set = set(train_pieces), set(val_pieces), set(test_pieces)
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    def split_label(cp: str) -> str:
        if cp in test_set:
            return "test"
        if cp in val_set:
            return "val"
        return "train"

    meta["split"] = meta["canonical_piece"].map(split_label)

    # Also build cross-corpus exclusion signatures for test pieces (for MAESTRO & PianoCoRe)
    test_rows = meta[meta["split"] == "test"]
    test_exclusion_keys = []
    for _, r in test_rows.drop_duplicates("canonical_piece").iterrows():
        comp = str(r["composer"]).lower().strip()
        title = str(r["title"]).lower().strip()
        cp = str(r["canonical_piece"])
        # Extract catalog/opus numbers like bwv 848, op 10, 17-1, etc.
        nums = re.findall(r"\d+", f"{cp} {title}")
        test_exclusion_keys.append(
            {
                "canonical_piece": cp,
                "composer": comp,
                "title": title,
                "numbers": sorted(set(nums)),
                "maestro_paths": sorted(
                    set(
                        str(x)
                        for x in meta[meta["canonical_piece"] == cp]["maestro_midi_performance"].dropna().tolist()
                    )
                ),
            }
        )

    split_obj = {
        "version": "asap_split_v1",
        "dataset": "CPJKU/asap-dataset",
        "seed": seed,
        "filter": "robust_note_alignment == 1.0",
        "counts": {
            "total_pieces": int(len(piece_info)),
            "train_pieces": int(len(train_set)),
            "val_pieces": int(len(val_set)),
            "test_pieces": int(len(test_set)),
            "total_performances": int(len(meta)),
            "train_performances": int((meta["split"] == "train").sum()),
            "val_performances": int((meta["split"] == "val").sum()),
            "test_performances": int((meta["split"] == "test").sum()),
        },
        "pieces": {
            "train": sorted(train_set),
            "val": sorted(val_set),
            "test": sorted(test_set),
        },
        "performances": {
            s: sorted(meta[meta["split"] == s]["midi_performance"].tolist())
            for s in ("train", "val", "test")
        },
        "test_exclusion_keys": test_exclusion_keys,
    }
    raw_bytes = json.dumps(split_obj, sort_keys=True, indent=2).encode("utf-8")
    split_obj["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_obj, f, indent=2)
    return split_obj


def matches_test_piece(
    composer: str,
    title: str,
    midi_path: str,
    test_exclusion_keys: List[Dict[str, Any]],
) -> bool:
    """Conservative zero-leakage matcher: returns True if a MAESTRO/PianoCoRe row may overlap any ASAP test piece."""
    comp_l = str(composer).lower()
    title_l = str(title).lower()
    path_l = str(midi_path).lower()
    row_nums = set(re.findall(r"\d+", f"{title_l} {path_l}"))

    for ex in test_exclusion_keys:
        # Direct MAESTRO file path match
        for mp in ex.get("maestro_paths", []):
            if mp and mp.lower() in path_l:
                return True
        ex_comp = ex["composer"].split(",")[0].split()[-1]  # surname e.g. 'beethoven', 'chopin', 'bach'
        if ex_comp not in comp_l:
            continue
        # Same composer + matching catalog/opus/sonata numbers (conservative!)
        ex_nums = set(ex["numbers"])
        if ex_nums and ex_nums.issubset(row_nums):
            return True
        # Also match key work words if no numbers (e.g. 'gaspard', 'ondine', 'islamey')
        ex_words = normalize_work_tokens("", ex["title"])
        row_words = normalize_work_tokens("", title_l)
        if ex_words and len(ex_words & row_words) >= max(1, min(2, len(ex_words))):
            return True
    return False


def extract_asap_aligned_performance(
    asap_root: Path,
    row: pd.Series,
) -> Optional[Dict[str, Any]]:
    """Load one (n)ASAP robust note-aligned pair via parangonada CSVs + CC64 sustain pedal from MIDI.

    Also extracts exact human alignment error telemetry (deletions, insertions, substitutions,
    timing slips, dynamic outliers, pedal blur) for Stage 4 empirical human reference!
    """
    pf_rel = row.get("parangonada_data_folder")
    if pd.isna(pf_rel):
        return None
    pf_dir = asap_root / str(pf_rel)
    part_csv = pf_dir / "part.csv"
    ppart_csv = pf_dir / "ppart.csv"
    align_csv = pf_dir / "align.csv"
    midi_perf_path = asap_root / str(row["midi_performance"])
    if not (part_csv.exists() and ppart_csv.exists() and align_csv.exists() and midi_perf_path.exists()):
        return None

    try:
        part_df = pd.read_csv(part_csv)
        ppart_df = pd.read_csv(ppart_csv)
        align_df = pd.read_csv(align_csv)
    except Exception:
        return None

    if len(part_df) < 16 or len(ppart_df) < 16 or len(align_df) < 16:
        return None

    # Parse CC64 sustain pedals directly from performance MIDI
    try:
        perf_notes_full, pedals, perf_dur_sec = parse_midi_performance(midi_perf_path)
    except Exception:
        return None

    # Build lookup dicts by id
    part_by_id = {str(r["id"]): r for _, r in part_df.iterrows()}
    ppart_by_id = {str(r["id"]): r for _, r in ppart_df.iterrows()}

    matched_pairs = []
    n_deletions = 0
    n_insertions = 0
    deleted_score_ids: Set[str] = set()
    inserted_perf_ids: Set[str] = set()

    for _, a in align_df.iterrows():
        mt = int(a["matchtype"])
        pid = str(a["partid"])
        ppid = str(a["ppartid"])
        if mt == 0 and pid in part_by_id and ppid in ppart_by_id:
            matched_pairs.append((part_by_id[pid], ppart_by_id[ppid]))
        elif mt == 1:
            n_deletions += 1
            deleted_score_ids.add(pid)
        elif mt == 2:
            n_insertions += 1
            inserted_perf_ids.add(ppid)

    if len(matched_pairs) < 24:
        return None

    # Sort matched pairs by score onset_beat, then pitch
    matched_pairs.sort(key=lambda pair: (round(float(pair[0]["onset_beat"]), 4), int(pair[0]["pitch"])))

    score_notes: List[NoteEvent] = []
    perf_onsets = np.zeros(len(matched_pairs), dtype=np.float64)
    perf_durs = np.zeros(len(matched_pairs), dtype=np.float64)
    perf_vels = np.zeros(len(matched_pairs), dtype=np.float32)
    perf_pitches = np.zeros(len(matched_pairs), dtype=np.int32)
    score_onsets = np.zeros(len(matched_pairs), dtype=np.float64)
    score_durs = np.zeros(len(matched_pairs), dtype=np.float64)

    for i, (sr, pr) in enumerate(matched_pairs):
        sp = int(np.clip(int(sr["pitch"]), 21, 108))
        so = float(sr["onset_beat"])
        sd = float(max(0.05, sr["duration_beat"]))
        pp = int(np.clip(int(pr["pitch"]), 21, 108))
        po = float(max(0.0, pr["onset_sec"]))
        pdur = float(max(0.02, pr["duration_sec"]))
        pv = float(np.clip(float(pr["velocity"]), 1.0, 127.0))

        # Approximate beat-in-bar (4/4 fallback if not present)
        bib = so % 4.0
        is_db = (bib < 1e-3) or (abs(bib - 4.0) < 1e-3)
        score_notes.append(
            NoteEvent(
                pitch=sp,
                onset=so,
                offset=so + sd,
                velocity=80,
                note_id=str(sr["id"]),
                staff=1 if sp >= 60 else 2,
                beat_in_bar=bib,
                is_downbeat=is_db,
                ts_num=4.0,
            )
        )
        score_onsets[i] = so
        score_durs[i] = sd
        perf_onsets[i] = po
        perf_durs[i] = pdur
        perf_vels[i] = pv
        perf_pitches[i] = pp

    # Compute smooth local tempo curve (sec_per_beat) from monotonic beat->time pairs
    # Group simultaneous score onsets to get clean beat anchors
    uniq_beats = []
    uniq_times = []
    i = 0
    n = len(score_onsets)
    while i < n:
        j = i + 1
        while j < n and (score_onsets[j] - score_onsets[i]) <= 0.03:
            j += 1
        uniq_beats.append(float(np.mean(score_onsets[i:j])))
        uniq_times.append(float(np.median(perf_onsets[i:j])))
        i = j

    ub = np.array(uniq_beats, dtype=np.float64)
    ut = np.array(uniq_times, dtype=np.float64)
    if len(ub) < 8:
        return None

    # Local tempo via centered finite difference over ~2-beat neighborhood for smooth expressive tempo curve
    local_spb_anchors = np.zeros(len(ub), dtype=np.float64)
    for k in range(len(ub)):
        k0 = max(0, k - 2)
        k1 = min(len(ub) - 1, k + 2)
        db = ub[k1] - ub[k0]
        dt = ut[k1] - ut[k0]
        if db > 0.05 and dt > 0.01:
            local_spb_anchors[k] = np.clip(dt / db, 0.16, 3.2)
        else:
            local_spb_anchors[k] = 0.55
    # Median-smooth local tempo slightly to separate rubato tempo from micro-timing chord asynchrony
    if len(local_spb_anchors) >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
        local_spb_anchors = np.convolve(np.pad(local_spb_anchors, 2, mode="edge"), kernel, mode="valid")

    # Interpolate local sec_per_beat and beat-grid time to every aligned score note
    note_spb = np.interp(score_onsets, ub, local_spb_anchors)
    grid_times = np.interp(score_onsets, ub, ut)

    # Continuous 5D expressive target vector
    log_spb = np.log(np.clip(note_spb, 0.165, 3.3))
    onset_dev = np.clip(perf_onsets - grid_times, -0.25, 0.25)
    expected_dur = np.maximum(0.02, score_durs * note_spb)
    log_dur_ratio = np.clip(np.log(np.maximum(perf_durs, 0.02) / expected_dur), -2.0, 2.0)
    vel_norm = np.clip(perf_vels / 127.0, 0.05, 1.0)
    pedal_lvl = extract_pedal_curve(pedals, perf_onsets)

    targets = clip_targets(
        np.stack([log_spb, onset_dev, log_dur_ratio, vel_norm, pedal_lvl], axis=1).astype(np.float32)
    )
    score_feats, difficulty = compute_score_features(score_notes)

    # Human error telemetry directly measured from real ASAP alignment + performance dynamics/timing/pedal!
    # Distinguish pitch substitutions/octaves from unpaired deletions+insertions occurring within 80ms
    # First check deleted score notes vs inserted performance notes within 80ms window
    del_df = part_df[part_df["id"].astype(str).isin(deleted_score_ids)]
    ins_df = ppart_df[ppart_df["id"].astype(str).isin(inserted_perf_ids)]

    # Approximate expected performance time of deleted score notes via beat->time interpolation
    n_wrong_note = 0
    n_wrong_octave = 0
    used_ins: Set[int] = set()
    if len(del_df) > 0 and len(ins_df) > 0:
        ins_times = ins_df["onset_sec"].to_numpy(dtype=np.float64)
        ins_pitches = ins_df["pitch"].to_numpy(dtype=np.int32)
        del_beats = del_df["onset_beat"].to_numpy(dtype=np.float64)
        del_pitches = del_df["pitch"].to_numpy(dtype=np.int32)
        del_est_times = np.interp(del_beats, ub, ut)
        for di in range(len(del_df)):
            dt_arr = np.abs(ins_times - del_est_times[di])
            cand = np.where(dt_arr <= 0.085)[0]
            best_j = None
            for cj in cand:
                if int(cj) in used_ins:
                    continue
                dp = abs(int(ins_pitches[cj]) - int(del_pitches[di]))
                if dp == 12:
                    n_wrong_octave += 1
                    used_ins.add(int(cj))
                    best_j = int(cj)
                    break
                elif 1 <= dp <= 2:
                    n_wrong_note += 1
                    used_ins.add(int(cj))
                    best_j = int(cj)
                    break
            if best_j is not None:
                n_deletions = max(0, n_deletions - 1)
                n_insertions = max(0, n_insertions - 1)

    # Also detect timing slips (onset residual > 3.5*MAD and > 90ms), dynamic slips (|vel - local_med| > 38),
    # and pedal blur (pedal held > 90 across dissonant/non-chord onset shift)
    abs_od = np.abs(perf_onsets - grid_times)
    od_mad = max(float(np.median(abs_od)) * 1.4826, 0.025)
    timing_slip_mask = (abs_od > max(0.095, 3.8 * od_mad))
    n_timing_slip = int(timing_slip_mask.sum())

    if len(perf_vels) >= 9:
        k_med = pd.Series(perf_vels).rolling(9, center=True, min_periods=3).median().to_numpy()
        dyn_slip_mask = np.abs(perf_vels - k_med) > 38.0
        n_dynamic_slip = int(dyn_slip_mask.sum())
    else:
        dyn_slip_mask = np.zeros(len(perf_vels), dtype=bool)
        n_dynamic_slip = 0

    # Pedal blur proxy: sustain > 0.75 held continuously across pitch-class set change (> 2 new pitch classes)
    n_pedal_blur = 0
    if len(pedals) >= 4 and len(score_notes) >= 8:
        # Check beat-to-beat chord changes while pedal stays high (>0.75) without release
        p_t = np.array([p.time for p in pedals], dtype=np.float64)
        p_v = np.array([p.value / 127.0 for p in pedals], dtype=np.float32)
        prev_pc = int(score_notes[0].pitch) % 12
        for k in range(1, len(score_notes)):
            if score_onsets[k] - score_onsets[k - 1] >= 1.0:
                cur_pc = int(score_notes[k].pitch) % 12
                iv = abs(cur_pc - prev_pc) % 12
                if iv in (1, 6, 11) and pedal_lvl[k] > 0.75 and pedal_lvl[k - 1] > 0.75:
                    # Check if pedal never dipped < 0.35 between perf_onsets[k-1] and perf_onsets[k]
                    seg = p_v[(p_t >= perf_onsets[k - 1]) & (p_t <= perf_onsets[k])]
                    if len(seg) == 0 or float(seg.min()) > 0.35:
                        n_pedal_blur += 1
                prev_pc = cur_pc

    # Estimate empirical recovery times after timing/dynamic slips (notes & seconds until residual returns < 1.5*MAD)
    rec_times_sec: List[float] = []
    rec_notes_list: List[int] = []
    err_indices = np.where(timing_slip_mask | dyn_slip_mask)[0]
    for ei in err_indices[:80]:
        r_notes = 1
        for step in range(1, min(12, len(abs_od) - int(ei))):
            if abs_od[int(ei) + step] <= max(0.04, 1.5 * od_mad):
                r_notes = step
                break
            r_notes = step
        rec_notes_list.append(r_notes)
        rec_times_sec.append(float(max(0.05, perf_onsets[min(len(perf_onsets) - 1, int(ei) + r_notes)] - perf_onsets[int(ei)])))

    total_score_notes = max(len(part_df), len(matched_pairs))
    error_counts = {
        "wrong_note": int(n_wrong_note),
        "wrong_octave": int(n_wrong_octave),
        "missed_note": int(n_deletions),
        "extra_note": int(n_insertions),
        "timing_slip": int(n_timing_slip),
        "dynamic_slip": int(n_dynamic_slip),
        "pedal_blur": int(n_pedal_blur),
    }

    return {
        "id": str(row["midi_performance"]),
        "source": "asap",
        "composer": str(row["composer"]),
        "title": str(row["title"]),
        "canonical_piece": canonicalize_asap_piece(str(row["composer"]), str(row["folder"])),
        "performer_id": extract_performer_stem(str(row["midi_performance"])),
        "duration_sec": float(perf_dur_sec),
        "total_score_notes": int(total_score_notes),
        "pitches": np.array([sn.pitch for sn in score_notes], dtype=np.int32),
        "score_onsets": score_onsets.astype(np.float32),
        "score_durs": score_durs.astype(np.float32),
        "score_feats": score_feats,
        "targets": targets,
        "difficulty": difficulty,
        "error_counts": error_counts,
        "recovery_times_sec": rec_times_sec,
        "recovery_notes": rec_notes_list,
        "perf_notes_summary": {
            "n_notes": len(perf_notes_full),
            "n_pedals": len(pedals),
        },
        "midi_performance_path": str(midi_perf_path),
        "xml_score_path": str(asap_root / str(row["xml_score"])),
        "midi_score_path": str(asap_root / str(row["midi_score"])),
    }


def extract_pianocore_aligned_subset(
    parquet_path: Path,
    test_exclusion_keys: List[Dict[str, Any]],
    max_samples: int = 350,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract cleaned, high-quality, note-aligned PianoCoRe-A* training pairs strictly disjoint from ASAP test."""
    pf = pq.ParquetFile(str(parquet_path))
    meta_cols = [
        "id", "composer", "composition", "movement", "tier_a_star", "performance_dataset",
        "quality_label", "is_duplicate", "is_refined", "performance_duration", "performer",
    ]
    meta_df = pf.read(columns=meta_cols).to_pandas()

    # Keep only cleaned tier_a_star high-quality non-duplicate non-ASAP rows with reasonable duration
    mask = (
        (meta_df["tier_a_star"] == True)
        & (meta_df["quality_label"] == "high quality")
        & (meta_df["is_duplicate"] == False)
        & (meta_df["is_refined"] == True)
        & (meta_df["performance_dataset"] != "ASAP")
        & (meta_df["performance_duration"] >= 30.0)
        & (meta_df["performance_duration"] <= 480.0)
    )
    cand_indices = set(meta_df.index[mask].tolist())

    # Filter out any piece matching ASAP test exclusion keys
    safe_indices: List[int] = []
    excluded_overlap = 0
    for idx in sorted(cand_indices):
        r = meta_df.loc[idx]
        title = f"{r['composition']} {r['movement'] if pd.notna(r['movement']) else ''}"
        if matches_test_piece(str(r["composer"]), title, str(r["id"]), test_exclusion_keys):
            excluded_overlap += 1
        else:
            safe_indices.append(int(idx))

    rng = np.random.default_rng(seed)
    # Diversify across unique compositions (at most 2 takes per piece)
    rng.shuffle(safe_indices)
    chosen_indices: Set[int] = set()
    piece_counts: Dict[str, int] = {}
    for idx in safe_indices:
        r = meta_df.loc[idx]
        pk = f"{str(r['composer']).lower()}::{str(r['composition']).lower()}"
        if piece_counts.get(pk, 0) >= 2:
            continue
        piece_counts[pk] = piece_counts.get(pk, 0) + 1
        chosen_indices.add(idx)
        if len(chosen_indices) >= max_samples:
            break

    extracted: List[Dict[str, Any]] = []
    row_offset = 0
    for rg_i in range(pf.num_row_groups):
        rg_len = pf.metadata.row_group(rg_i).num_rows
        rg_range = set(range(row_offset, row_offset + rg_len))
        hit = chosen_indices & rg_range
        if not hit:
            row_offset += rg_len
            continue
        rg_df = pf.read_row_group(
            rg_i,
            columns=[
                "id", "composer", "composition", "movement", "performer", "performance_duration",
                "refined_score_midi_bytes", "refined_performance_midi_bytes", "refined_alignment_bytes",
            ],
        ).to_pandas()
        for global_idx in sorted(hit):
            local_idx = global_idx - row_offset
            r = rg_df.iloc[local_idx]
            if r["refined_score_midi_bytes"] is None or r["refined_performance_midi_bytes"] is None or r["refined_alignment_bytes"] is None:
                continue
            item = _parse_pianocore_row(r)
            if item is not None:
                extracted.append(item)
        row_offset += rg_len

    stats = {
        "shard_total_rows": int(len(meta_df)),
        "shard_total_hours": float(meta_df["performance_duration"].sum() / 3600.0),
        "tier_a_star_clean_candidates": int(len(cand_indices)),
        "excluded_asap_test_overlap": int(excluded_overlap),
        "extracted_clean_aligned_count": int(len(extracted)),
        "extracted_hours": float(sum(x["duration_sec"] for x in extracted) / 3600.0),
    }
    return extracted, stats


def _parse_pianocore_row(r: pd.Series) -> Optional[Dict[str, Any]]:
    """Convert one PianoCoRe-A* refined aligned row into the exact same note-feature/target format as ASAP."""
    try:
        sm = pretty_midi.PrettyMIDI(io.BytesIO(r["refined_score_midi_bytes"]))
        pm = pretty_midi.PrettyMIDI(io.BytesIO(r["refined_performance_midi_bytes"]))
        aln = np.load(io.BytesIO(r["refined_alignment_bytes"]), allow_pickle=True)
        perf_idx = aln["perf_idx"]
    except Exception:
        return None

    s_notes = []
    for inst in sm.instruments:
        if not inst.is_drum:
            s_notes.extend(inst.notes)
    s_notes.sort(key=lambda n: (round(n.start, 5), n.pitch))

    p_notes = []
    pedals: List[PedalEvent] = []
    for inst in pm.instruments:
        if not inst.is_drum:
            p_notes.extend(inst.notes)
            for cc in inst.control_changes:
                if cc.number == 64:
                    pedals.append(PedalEvent(time=float(max(0.0, cc.time)), value=int(np.clip(cc.value, 0, 127))))
    p_notes.sort(key=lambda n: (round(n.start, 5), n.pitch))
    pedals.sort(key=lambda x: x.time)

    if len(s_notes) < 32 or len(p_notes) < 32 or len(perf_idx) != len(s_notes):
        return None

    # Convert score seconds -> pseudo-beats assuming 120 BPM (2 beats/sec) from refined MIDI score
    # (or sm.get_tempo_changes)
    _, tempi = sm.get_tempo_changes()
    bpm = float(tempi[0]) if len(tempi) > 0 and tempi[0] > 20 else 120.0
    bps = bpm / 60.0

    score_notes: List[NoteEvent] = []
    score_onsets = []
    score_durs = []
    perf_onsets = []
    perf_durs = []
    perf_vels = []

    for i, sn in enumerate(s_notes):
        pj = int(perf_idx[i])
        if pj < 0 or pj >= len(p_notes):
            continue
        pn = p_notes[pj]
        if sn.pitch < 21 or sn.pitch > 108:
            continue
        so = float(sn.start * bps)
        sd = float(max(0.05, (sn.end - sn.start) * bps))
        po = float(max(0.0, pn.start))
        pdur = float(max(0.02, pn.end - pn.start))
        pv = float(np.clip(pn.velocity, 1, 127))
        bib = so % 4.0
        score_notes.append(
            NoteEvent(
                pitch=int(sn.pitch),
                onset=so,
                offset=so + sd,
                velocity=80,
                note_id=f"pc{i}",
                staff=1 if sn.pitch >= 60 else 2,
                beat_in_bar=bib,
                is_downbeat=(bib < 0.05 or abs(bib - 4.0) < 0.05),
                ts_num=4.0,
            )
        )
        score_onsets.append(so)
        score_durs.append(sd)
        perf_onsets.append(po)
        perf_durs.append(pdur)
        perf_vels.append(pv)

    if len(score_notes) < 32:
        return None

    score_onsets_a = np.array(score_onsets, dtype=np.float64)
    score_durs_a = np.array(score_durs, dtype=np.float64)
    perf_onsets_a = np.array(perf_onsets, dtype=np.float64)
    perf_durs_a = np.array(perf_durs, dtype=np.float64)
    perf_vels_a = np.array(perf_vels, dtype=np.float32)

    # Local tempo curve
    ub, ut = [], []
    i = 0
    n = len(score_onsets_a)
    while i < n:
        j = i + 1
        while j < n and (score_onsets_a[j] - score_onsets_a[i]) <= 0.03:
            j += 1
        ub.append(float(np.mean(score_onsets_a[i:j])))
        ut.append(float(np.median(perf_onsets_a[i:j])))
        i = j
    if len(ub) < 8:
        return None
    ub_a = np.array(ub, dtype=np.float64)
    ut_a = np.array(ut, dtype=np.float64)
    spb_a = np.zeros(len(ub_a), dtype=np.float64)
    for k in range(len(ub_a)):
        k0 = max(0, k - 2)
        k1 = min(len(ub_a) - 1, k + 2)
        db = ub_a[k1] - ub_a[k0]
        dt = ut_a[k1] - ut_a[k0]
        spb_a[k] = np.clip(dt / db, 0.16, 3.2) if (db > 0.05 and dt > 0.01) else 0.55
    if len(spb_a) >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
        spb_a = np.convolve(np.pad(spb_a, 2, mode="edge"), kernel, mode="valid")

    note_spb = np.interp(score_onsets_a, ub_a, spb_a)
    grid_times = np.interp(score_onsets_a, ub_a, ut_a)
    targets = clip_targets(
        np.stack(
            [
                np.log(np.clip(note_spb, 0.165, 3.3)),
                np.clip(perf_onsets_a - grid_times, -0.25, 0.25),
                np.clip(np.log(np.maximum(perf_durs_a, 0.02) / np.maximum(0.02, score_durs_a * note_spb)), -2.0, 2.0),
                np.clip(perf_vels_a / 127.0, 0.05, 1.0),
                extract_pedal_curve(pedals, perf_onsets_a),
            ],
            axis=1,
        ).astype(np.float32)
    )
    score_feats, difficulty = compute_score_features(score_notes)
    perf_id = str(r["performer"]).strip().lower() if pd.notna(r["performer"]) else "unknown"
    return {
        "id": str(r["id"]),
        "source": "pianocore",
        "composer": str(r["composer"]),
        "title": f"{r['composition']} {r['movement'] if pd.notna(r['movement']) else ''}".strip(),
        "canonical_piece": f"pianocore::{str(r['composer']).lower()}::{str(r['composition']).lower()}",
        "performer_id": perf_id,
        "duration_sec": float(r["performance_duration"]),
        "total_score_notes": len(score_notes),
        "pitches": np.array([sn.pitch for sn in score_notes], dtype=np.int32),
        "score_onsets": score_onsets_a.astype(np.float32),
        "score_durs": score_durs_a.astype(np.float32),
        "score_feats": score_feats,
        "targets": targets,
        "difficulty": difficulty,
    }


class AlignedWindowDataset(Dataset):
    """Fixed-length sliding-window dataset over aligned score-performance sequences."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        window_len: int = 128,
        stride: int = 96,
        normalizer: Any = None,
        quantizer: Any = None,
        performer_vocab: Optional[Dict[str, int]] = None,
        max_windows_per_piece: int = 12,
    ) -> None:
        self.items = items
        self.window_len = window_len
        self.normalizer = normalizer
        self.quantizer = quantizer
        self.performer_vocab = performer_vocab or {}
        self.windows: List[Tuple[int, int, int]] = []

        for idx, item in enumerate(items):
            n = len(item["pitches"])
            if n < 16:
                continue
            starts = list(range(0, max(1, n - window_len // 2), stride))
            if len(starts) > max_windows_per_piece:
                sel = np.linspace(0, len(starts) - 1, max_windows_per_piece).round().astype(int)
                starts = [starts[s] for s in sel]
            for st in starts:
                en = min(n, st + window_len)
                if en - st >= 16:
                    self.windows.append((idx, st, en))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        idx, st, en = self.windows[i]
        item = self.items[idx]
        L = en - st
        pad_len = self.window_len - L

        s_feats = item["score_feats"][st:en]
        pitches = item["pitches"][st:en]
        targets = item["targets"][st:en]
        if self.normalizer is not None:
            targets_norm = self.normalizer.normalize(targets)
        else:
            targets_norm = targets.copy()

        # Pad to window_len
        pad_mask = np.zeros(self.window_len, dtype=bool)
        if pad_len > 0:
            s_feats = np.pad(s_feats, ((0, pad_len), (0, 0)), mode="constant")
            pitches = np.pad(pitches, (0, pad_len), mode="constant", constant_values=60)
            targets_norm = np.pad(targets_norm, ((0, pad_len), (0, 0)), mode="constant")
            targets_raw = np.pad(targets, ((0, pad_len), (0, 0)), mode="constant")
            pad_mask[L:] = True
        else:
            targets_raw = targets

        out: Dict[str, Any] = {
            "score_feats": torch.from_numpy(s_feats.astype(np.float32)),
            "pitches": torch.from_numpy(pitches.astype(np.int64)),
            "targets": torch.from_numpy(targets_norm.astype(np.float32)),
            "targets_raw": torch.from_numpy(targets_raw.astype(np.float32)),
            "pad_mask": torch.from_numpy(pad_mask),
            "item_idx": idx,
            "performer_idx": int(self.performer_vocab.get(item.get("performer_id", "unknown"), 0)),
        }
        if self.quantizer is not None:
            from .models.stage1_baseline import ScoreTokenizer
            out["score_tokens"] = torch.from_numpy(ScoreTokenizer.encode(s_feats, pitches))
            out["target_tokens"] = torch.from_numpy(self.quantizer.encode(targets_raw))
        if "vat" in item:
            out["vat"] = torch.from_numpy(np.asarray(item["vat"], dtype=np.float32))
        if "text_emb" in item:
            out["text_emb"] = torch.from_numpy(np.asarray(item["text_emb"], dtype=np.float32))
        return out
