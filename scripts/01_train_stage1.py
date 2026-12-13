"""Stage 1 Baseline: Discrete Score-to-Performance Transformer (no emotion, no error channel).

Trains on ASAP train + cleaned non-test PianoCoRe-A* aligned pairs, selects best checkpoint
on ASAP val, evaluates on the frozen ASAP test split, saves checkpoint & metrics, and
records the baseline floor in Qualia canonical tables + live training history table.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, STAGE1_BINS, ensure_dirs, seed_everything
from piano_perf.datasets import AlignedWindowDataset
from piano_perf.evaluation import evaluate_predictions_on_split, predict_full_piece_windows
from piano_perf.models.stage1_baseline import ScoreTokenizer, Stage1BaselineTransformer, TargetQuantizer


HYPERPARAMS = {
    "stage": "stage1_baseline",
    "seed": DEFAULT_SEED,
    "d_model": 160,
    "nhead": 4,
    "num_layers": 3,
    "dim_feedforward": 384,
    "dropout": 0.1,
    "window_len": 128,
    "stride": 96,
    "batch_size": 48,
    "epochs": 14,
    "lr": 8e-4,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "bins": STAGE1_BINS,
    "decode_temperature": 0.0,
}


async def main() -> None:
    t0 = time.time()
    seed_everything(HYPERPARAMS["seed"])
    ensure_dirs()
    torch.set_num_threads(4)

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    train_items = bundle["asap_train"] + bundle["pianocore_train"]
    val_items = bundle["asap_val"]
    test_items = bundle["asap_test"]

    quantizer = TargetQuantizer(bin_counts=HYPERPARAMS["bins"])

    train_ds = AlignedWindowDataset(
        train_items, window_len=HYPERPARAMS["window_len"], stride=HYPERPARAMS["stride"],
        quantizer=quantizer, max_windows_per_piece=10,
    )
    val_ds = AlignedWindowDataset(
        val_items, window_len=HYPERPARAMS["window_len"], stride=HYPERPARAMS["stride"],
        quantizer=quantizer, max_windows_per_piece=8,
    )
    print(f"Stage 1 datasets: train_windows={len(train_ds)}, val_windows={len(val_ds)}, test_perfs={len(test_items)}")

    train_loader = DataLoader(train_ds, batch_size=HYPERPARAMS["batch_size"], shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=HYPERPARAMS["batch_size"], shuffle=False)

    model = Stage1BaselineTransformer(
        d_model=HYPERPARAMS["d_model"],
        nhead=HYPERPARAMS["nhead"],
        num_layers=HYPERPARAMS["num_layers"],
        dim_feedforward=HYPERPARAMS["dim_feedforward"],
        dropout=HYPERPARAMS["dropout"],
        bin_counts=HYPERPARAMS["bins"],
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Stage 1 Baseline Transformer parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=HYPERPARAMS["lr"], weight_decay=HYPERPARAMS["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HYPERPARAMS["epochs"])

    history_tbl = qualia.table("training-history", title="Training and validation loss curves across stages")
    best_val = float("inf")
    best_state = None
    history = []

    for epoch in range(1, HYPERPARAMS["epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum, tr_batches = 0.0, 0
        for batch in tqdm(train_loader, desc=f"S1 ep {epoch}/{HYPERPARAMS['epochs']}", leave=False):
            opt.zero_grad()
            loss, _ = model.compute_loss(batch["score_tokens"], batch["target_tokens"], batch["pad_mask"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), HYPERPARAMS["grad_clip"])
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_batches += 1
        sched.step()

        model.eval()
        va_loss_sum, va_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, _ = model.compute_loss(batch["score_tokens"], batch["target_tokens"], batch["pad_mask"])
                va_loss_sum += float(loss.item())
                va_batches += 1

        tr_loss = tr_loss_sum / max(tr_batches, 1)
        va_loss = va_loss_sum / max(va_batches, 1)
        ep_sec = time.time() - ep_t0
        print(f"[Stage 1] epoch {epoch:02d}/{HYPERPARAMS['epochs']} | train_ce={tr_loss:.4f} | val_ce={va_loss:.4f} | {ep_sec:.1f}s")
        rec = {
            "stage": "stage1_baseline",
            "epoch": int(epoch),
            "train_loss": float(tr_loss),
            "val_loss": float(va_loss),
            "lr": float(opt.param_groups[0]["lr"]),
            "elapsed_sec": float(time.time() - t0),
        }
        history.append(rec)
        await history_tbl.write([rec])

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    await history_tbl.flush()
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Evaluate on frozen ASAP test split
    print("=== Evaluating Stage 1 Baseline on frozen ASAP test split ===")

    def predict_window(s_feats: np.ndarray, pitches: np.ndarray, st: int, en: int) -> np.ndarray:
        toks = torch.from_numpy(ScoreTokenizer.encode(s_feats, pitches)).unsqueeze(0)
        return model.predict_continuous(toks, quantizer, temperature=HYPERPARAMS["decode_temperature"])[0]

    preds_test = [
        predict_full_piece_windows(item, predict_window, window_len=HYPERPARAMS["window_len"], stride=HYPERPARAMS["stride"])
        for item in tqdm(test_items, desc="S1 test eval")
    ]
    test_metrics = evaluate_predictions_on_split(test_items, preds_test)

    # Also compute human-to-human inter-performer agreement ceiling on ASAP test pieces with >=2 takes!
    wall_clock = time.time() - t0
    ckpt_path = CHECKPOINTS_DIR / "stage1_baseline.pt"
    torch.save(
        {
            "stage": "stage1_baseline",
            "model_state": best_state,
            "quantizer": quantizer.state_dict(),
            "hyperparams": HYPERPARAMS,
            "n_params": n_params,
            "best_val_ce": best_val,
            "wall_clock_sec": wall_clock,
            "gpu_hours": 0.0,
        },
        ckpt_path,
    )

    out_summary = {
        "stage": "stage1_baseline",
        "checkpoint": str(ckpt_path.relative_to(Path(__file__).resolve().parents[1])),
        "n_params": n_params,
        "hyperparams": HYPERPARAMS,
        "best_val_ce": round(best_val, 4),
        "wall_clock_sec": round(wall_clock, 2),
        "gpu_hours": 0.0,
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "per_piece"},
        "history": history,
    }
    (OUTPUTS_DIR / "stage1_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    # Initialize canonical stage comparison table with explicit nullable schema
    comp_tbl = qualia.table("stage-comparison", title="ASAP test metrics across stages and ablations")
    row = {
        "stage": "stage1_baseline",
        "note_f1": float(test_metrics["note_f1"]),
        "raw_note_f1": float(test_metrics["raw_note_f1"]),
        "score_fidelity_f1": float(test_metrics["score_fidelity_f1"]),
        "vel_mae": float(test_metrics["vel_mae"]),
        "jsd_velocity": float(test_metrics["jsd_velocity"]),
        "jsd_duration": float(test_metrics["jsd_duration"]),
        "jsd_ioi": float(test_metrics["jsd_ioi"]),
        "jsd_pedal": float(test_metrics["jsd_pedal"]),
        "mean_jsd": float(test_metrics["mean_jsd"]),
        "pooled_mean_jsd": float(test_metrics["pooled_mean_jsd"]),
        "emotion_quad_acc": -1.0,
        "emotion_oct_acc": -1.0,
        "emopia_quad_acc": -1.0,
        "wall_clock_sec": float(wall_clock),
        "gpu_hours": 0.0,
        "seed": int(HYPERPARAMS["seed"]),
    }
    receipt = await comp_tbl.write([row], row_ids=["stage1_baseline"])
    await comp_tbl.flush()
    print("Stage 1 ASAP test results:", json.dumps(out_summary["test_metrics"], indent=2))
    print("Qualia table receipt:", receipt)
    print(f"=== Stage 1 complete in {wall_clock:.1f}s ===")


if __name__ == "__main__":
    asyncio.run(main())
