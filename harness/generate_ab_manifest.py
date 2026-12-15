"""Step 6: One-command Blind A/B Manifest Generator (12 Model-vs-Human + 4 Human-vs-Human Controls).

Usage:
    python harness/generate_ab_manifest.py --checkpoint checkpoints/stage5_self_evolution.pt --out harness/blind_ab_app/pairs_manifest.json

Generates a frozen manifest from ANY trained checkpoint (Stage 1, 2, 3, or 5) containing:
  - 12 model_vs_human pairs drawn from the frozen ASAP test split (harness/asap_split_v1.json)
  - 4 human_control pairs drawn from two distinct human pianists performing the exact same
    ASAP test piece (blinded identically; listeners must score near 50% on controls to validate the test)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from piano_perf.config import DATA_PROCESSED, DEFAULT_SEED, SPLIT_FILE
from piano_perf.midi_io import NoteEvent, parse_midi_performance, targets_to_performance
from piano_perf.models.stage1_baseline import ScoreTokenizer, Stage1BaselineTransformer, TargetQuantizer
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage3_affect import Stage3AffectCFMModel
from piano_perf.models.stage5_lora import inject_lora
import infer


def _excerpt_events_from_notes(notes: List[NoteEvent], max_notes: int = 128) -> List[Dict[str, Any]]:
    if not notes:
        return []
    st = max(0, (len(notes) - max_notes) // 2)
    sub = notes[st : st + max_notes]
    t0 = sub[0].onset
    return [
        {
            "pitch": int(n.pitch),
            "onset": round(float(n.onset - t0), 4),
            "offset": round(float(max(n.onset + 0.03, n.offset) - t0), 4),
            "velocity": int(n.velocity),
        }
        for n in sub
    ]


def _uses_published_renderer(path: Path) -> bool:
    if "errata" in path.name:
        return True
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return "calibration" in checkpoint or checkpoint.get("stage", "").startswith("errata-")


@lru_cache(maxsize=2)
def _published_model(cache_key: str):
    return infer.load_model(Path(cache_key))


def _render_published_excerpt(ckpt_path: Path, item: Dict[str, Any], seed: int, articulation_head: Path | None) -> List[Dict[str, Any]]:
    """Render a short excerpt with the published backbone exactly through the infer.py composition path."""
    model, normalizer, _, ckpt = _published_model(str(ckpt_path))
    n = len(item["pitches"])
    st = max(0, (n - 128) // 2)
    en = min(n, st + 128)
    sf = item["score_feats"][st:en]
    pit = item["pitches"][st:en]
    s_notes = [
        NoteEvent(int(p), float(o), float(o + max(0.05, d)), 80, note_id=f"s{i}")
        for i, (p, o, d) in enumerate(zip(pit, item["score_onsets"][st:en], item["score_durs"][st:en]))
    ]
    vat = np.zeros(3, dtype=np.float32)
    txt = np.zeros(384, dtype=np.float32)
    cfg = float(ckpt.get("selected_cfg_scale", 1.6))
    sigma = float(ckpt.get("selected_sigma_0", 1.0))
    steps = int(ckpt["hyperparams"].get("ode_steps", 12))
    if "calibration" in ckpt:
        if articulation_head is not None:
            raise ValueError("Calibrated checkpoint includes its own articulation head")
        y, _ = infer.predict_calibrated(model, normalizer, s_notes, sf, pit, vat, txt, steps, cfg, sigma, seed, ckpt)
    else:
        y = infer.predict_piece(model, normalizer, sf, pit, vat, txt, steps, cfg, sigma, seed)
        if articulation_head is not None:
            y, _ = infer.apply_articulation_head(y, s_notes, sf, pit, articulation_head)
    pn, _ = infer.reconstruct(s_notes, y)
    return _excerpt_events_from_notes(pn, max_notes=128)


def _render_model_excerpt(ckpt_path: Path, item: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stage = ckpt.get("stage", "")
    n = len(item["pitches"])
    st = max(0, (n - 128) // 2)
    en = min(n, st + 128)
    sf = item["score_feats"][st:en]
    pit = item["pitches"][st:en]
    s_notes = [
        NoteEvent(int(p), float(o), float(o + max(0.05, d)))
        for p, o, d in zip(pit, item["score_onsets"][st:en], item["score_durs"][st:en])
    ]

    if "stage1" in stage:
        hp = ckpt["hyperparams"]
        q = TargetQuantizer.from_state_dict(ckpt["quantizer"])
        m = Stage1BaselineTransformer(
            d_model=hp["d_model"], nhead=hp["nhead"], num_layers=hp["num_layers"],
            dim_feedforward=hp["dim_feedforward"], dropout=hp["dropout"], bin_counts=hp["bins"],
        )
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        toks = torch.from_numpy(ScoreTokenizer.encode(sf, pit)).unsqueeze(0)
        y = m.predict_continuous(toks, q, temperature=0.0)[0]
    elif "stage2" in stage:
        hp = ckpt["hyperparams"]
        norm = TargetNormalizer.from_state_dict(ckpt["normalizer"])
        m = Stage2CFMModel(
            d_model=hp["d_model"], nhead=hp["nhead"], num_layers=hp["num_layers"],
            dim_ff=hp["dim_ff"], dropout=hp["dropout"],
            use_emotion_vec=ckpt.get("use_emotion_vec", True),
            use_text_emb=ckpt.get("use_text_emb", True),
        )
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        v_t = torch.zeros((1, 3), dtype=torch.float32)
        t_t = torch.zeros((1, 384), dtype=torch.float32)
        z = m.sample(
            torch.from_numpy(sf).unsqueeze(0),
            torch.from_numpy(pit.astype(np.int64)).unsqueeze(0),
            vat=v_t, text_emb=t_t, num_steps=16, cfg_scale=1.0, seed=seed,
        )[0].cpu().numpy()
        y = norm.denormalize(z)
    else:
        s2_hp = ckpt["s2_hyperparams"]
        s3_hp = ckpt.get("s3_hyperparams", ckpt["hyperparams"])
        norm = TargetNormalizer.from_state_dict(ckpt["normalizer"])
        pvocab = ckpt["performer_vocab"]
        aff_ret = bool(ckpt.get("affect_retained", True))
        cfm = Stage2CFMModel(
            d_model=s2_hp["d_model"], nhead=s2_hp["nhead"], num_layers=s2_hp["num_layers"],
            dim_ff=s2_hp["dim_ff"], dropout=s2_hp["dropout"],
            use_emotion_vec=True, use_text_emb=True,
        )
        if "stage5" in stage:
            inject_lora(cfm, r=ckpt["hyperparams"]["lora_r"], alpha=ckpt["hyperparams"]["lora_alpha"], dropout=ckpt["hyperparams"]["lora_dropout"])
        m = Stage3AffectCFMModel(cfm, len(pvocab), affect_dim=s3_hp["affect_dim"], phrase_len=s3_hp["phrase_len"])
        m.load_state_dict(ckpt.get("base_model_state", ckpt.get("model_state")))
        m.eval()
        pid = int(pvocab.get(item.get("performer_id", "unknown"), 0))
        v_t = torch.zeros((1, 3), dtype=torch.float32)
        t_t = torch.zeros((1, 384), dtype=torch.float32)
        z, _, _ = m.sample(
            torch.from_numpy(sf).unsqueeze(0),
            torch.from_numpy(pit.astype(np.int64)).unsqueeze(0),
            v_t, t_t, torch.tensor([pid], dtype=torch.long),
            disable_affect=not aff_ret, num_steps=16, cfg_scale=1.0, seed=seed,
        )
        y = norm.denormalize(z[0].cpu().numpy())

    pn, _ = targets_to_performance(s_notes, y)
    return _excerpt_events_from_notes(pn, max_notes=128)


def generate_manifest(
    checkpoint_path: Path,
    out_path: Path,
    articulation_head_path: Path | None = None,
    n_model_pairs: int = 12,
    n_control_pairs: int = 4,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    bundle_path = DATA_PROCESSED / "aligned_bundle.pkl"
    if not bundle_path.exists():
        bundle_path = DATA_PROCESSED / "scaleup_asap_bundle.pkl"
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    test_items = bundle["asap_test"]
    for item in test_items:
        if "targets" not in item and "targets_v2" in item:
            item["targets"] = item["targets_v2"]

    # Group frozen ASAP test performances by canonical piece
    by_piece: Dict[str, List[Dict[str, Any]]] = {}
    for it in test_items:
        by_piece.setdefault(it["canonical_piece"], []).append(it)

    multi_pieces = sorted([cp for cp, grp in by_piece.items() if len(grp) >= 2])
    all_pieces = sorted(by_piece.keys())
    assert len(all_pieces) >= n_model_pairs, f"Need >= {n_model_pairs} distinct test pieces"
    assert len(multi_pieces) >= n_control_pairs, f"Need >= {n_control_pairs} multi-take test pieces for human controls"

    pairs: List[Dict[str, Any]] = []
    published = n_model_pairs > 0 and _uses_published_renderer(checkpoint_path)
    checkpoint_label = str(checkpoint_path.relative_to(ROOT) if checkpoint_path.is_relative_to(ROOT) else checkpoint_path)

    # 1. 12 Model-vs-Human pairs from distinct frozen ASAP test pieces
    for idx, cp in enumerate(all_pieces[:n_model_pairs]):
        item = by_piece[cp][0]
        n = len(item["pitches"])
        st = max(0, (n - 128) // 2)
        en = min(n, st + 128)
        s_notes = [
            NoteEvent(int(p), float(o), float(o + max(0.05, d)))
            for p, o, d in zip(item["pitches"][st:en], item["score_onsets"][st:en], item["score_durs"][st:en])
        ]
        human_notes, _ = infer.reconstruct(s_notes, item["targets"][st:en])
        model_events = (
            _render_published_excerpt(checkpoint_path, item, seed=seed + idx, articulation_head=articulation_head_path)
            if published
            else _render_model_excerpt(checkpoint_path, item, seed=seed + idx)
        )
        human_events = _excerpt_events_from_notes(human_notes, max_notes=128)

        pairs.append(
            {
                "pair_id": f"mvh_{idx+1:02d}",
                "pair_type": "model_vs_human",
                "piece_label": f"{item['composer']} — {item['title']}",
                "canonical_piece": cp,
                "checkpoint": checkpoint_label,
                "model_events": model_events,
                "human_events": human_events,
            }
        )

    # 2. 4 Human-vs-Human control pairs (two distinct human pianists on the exact same frozen test piece!)
    for c_idx, cp in enumerate(multi_pieces[:n_control_pairs]):
        item_a, item_b = by_piece[cp][0], by_piece[cp][1]
        na, _, _ = parse_midi_performance(item_a["midi_performance_path"])
        nb, _, _ = parse_midi_performance(item_b["midi_performance_path"])
        # Align excerpts around the midpoint of each human take (128 notes)
        events_a = _excerpt_events_from_notes(na, max_notes=128)
        events_b = _excerpt_events_from_notes(nb, max_notes=128)
        pairs.append(
            {
                "pair_id": f"ctrl_{c_idx+1:02d}",
                "pair_type": "human_control",
                "piece_label": f"{item_a['composer']} — {item_a['title']}",
                "canonical_piece": cp,
                "performer_a": item_a.get("performer_id", item_a["id"]),
                "performer_b": item_b.get("performer_id", item_b["id"]),
                # Stored under identical schema keys so blind frontend sees zero structural difference
                "model_events": events_a,
                "human_events": events_b,
            }
        )

    split_sha = json.loads(SPLIT_FILE.read_text())["sha256"]
    manifest = {
        "protocol": "forced_choice_blind_ab_v2",
        "min_listeners": 30,
        "asap_split_sha256": split_sha,
        "checkpoint": checkpoint_label,
        "articulation_head": str(articulation_head_path.relative_to(ROOT) if articulation_head_path and articulation_head_path.is_absolute() else articulation_head_path),
        "n_model_vs_human_pairs": n_model_pairs,
        "n_human_control_pairs": n_control_pairs,
        "total_pairs": len(pairs),
        "pairs": pairs,
    }
    raw = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")
    manifest["sha256"] = hashlib.sha256(raw).hexdigest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen Blind A/B manifest (12 model-vs-human + 4 human-control pairs)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--out", type=Path, default=ROOT / "harness" / "blind_ab_app" / "pairs_manifest.json")
    parser.add_argument("--articulation-head", type=Path, default=None)
    parser.add_argument("--n-model", type=int, default=12)
    parser.add_argument("--n-control", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    m = generate_manifest(args.checkpoint, args.out, args.articulation_head, args.n_model, args.n_control, args.seed)
    print(f"Manifest written to {args.out}: {m['n_model_vs_human_pairs']} model-vs-human + {m['n_human_control_pairs']} human-control pairs (SHA256={m['sha256'][:16]})")


if __name__ == "__main__":
    main()
