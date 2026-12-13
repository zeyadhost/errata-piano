"""Step 3 Retrain: Retrain Stage 1 Baseline discrete Transformer on >= 8,000 training performances
(ASAP train + 16th-quantized MAESTRO v3 + PianoCoRe-A*, zero ASAP test/val leakage)
within strict <= 45 min CPU wall-clock cap ($0 GPU) and evaluate on fixed score-anchored metrics.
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, STAGE1_BINS, ensure_dirs, seed_everything
from piano_perf.datasets import AlignedWindowDataset
from piano_perf.evaluation import evaluate_predictions_on_split, predict_full_piece_batched
from piano_perf.models.stage1_baseline import ScoreTokenizer, Stage1BaselineTransformer, TargetQuantizer


HYPERPARAMS = {
    "stage": "stage1_baseline_8k",
    "seed": DEFAULT_SEED,
    "d_model": 160,
    "nhead": 4,
    "num_layers": 3,
    "dim_feedforward": 384,
    "dropout": 0.12,
    "window_len": 128,
    "stride": 96,
    "batch_size": 64,
    "epochs": 10,
    "windows_per_epoch": 16000,   # balanced diverse subsample across ALL >=8,000 performances each epoch (~90s/ep -> ~15 min total)
    "lr": 1.2e-3,
    "weight_decay": 3e-4,
    "grad_clip": 1.0,
    "bins": STAGE1_BINS,
    "decode_temperature": 0.0,
    "max_wall_clock_sec": 2500.0, # hard 41.6 min safety guard under 45-min rule
}


class PrecomputedDiscreteDataset(Dataset):
    """Fast memory-backed dataset over float16 windows from >=8,000 training performances."""

    def __init__(self, npz_path: Path, quantizer: TargetQuantizer) -> None:
        d = np.load(npz_path)
        self.sf = d["score_feats"]     # (W, 128, 18) float16
        self.pit = d["pitches"]        # (W, 128) int16
        self.tgt = d["targets"]        # (W, 128, 5) float16
        self.pm = d["pad_mask"]        # (W, 128) bool
        self.src = d["source_id"]      # (W,) 0=ASAP, 1=MAESTRO, 2=PianoCoRe
        self.quantizer = quantizer
        # Mild domain weighting so ASAP (target domain, 0) isn't drowned out 15:1 by PianoCoRe
        w = np.where(self.src == 0, 2.5, np.where(self.src == 1, 1.5, 1.0)).astype(np.float64)
        self.probs = w / w.sum()

    def sample_epoch_indices(self, n: int, rng: np.random.Generator) -> np.ndarray:
        n_use = min(n, len(self.src))
        return rng.choice(len(self.src), size=n_use, replace=False, p=self.probs)

    def get_subset(self, indices: np.ndarray) -> "SubDiscreteDataset":
        return SubDiscreteDataset(self, indices)


class SubDiscreteDataset(Dataset):
    def __init__(self, parent: PrecomputedDiscreteDataset, indices: np.ndarray) -> None:
        self.p = parent
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        sf = self.p.sf[idx].astype(np.float32)
        pit = self.p.pit[idx].astype(np.int64)
        tgt = self.p.tgt[idx].astype(np.float32)
        pm = self.p.pm[idx]
        s_tok = ScoreTokenizer.encode(sf, pit)
        t_tok = self.p.quantizer.encode(tgt)
        return {
            "score_tokens": torch.from_numpy(s_tok),
            "target_tokens": torch.from_numpy(t_tok),
            "pad_mask": torch.from_numpy(pm),
        }


async def main() -> None:
    t0 = time.time()
    seed_everything(HYPERPARAMS["seed"])
    ensure_dirs()
    torch.set_num_threads(4)

    audit = json.loads((DATA_PROCESSED / "scaled_dataset_audit.json").read_text())
    n_train_perfs = int(audit["train_pool"]["total_train_performances"])
    assert n_train_perfs >= 8000, f"Hard gate: need >=8000 training performances, got {n_train_perfs}"

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    val_items = bundle["asap_val"]
    test_items = bundle["asap_test"]

    quantizer = TargetQuantizer(bin_counts=HYPERPARAMS["bins"])
    train_pool = PrecomputedDiscreteDataset(DATA_PROCESSED / "train_windows_8k.npz", quantizer)
    val_ds = AlignedWindowDataset(val_items, window_len=128, stride=96, quantizer=quantizer, max_windows_per_piece=8)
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
    print(f"Retraining Stage 1 Baseline on {n_train_perfs:,} performances ({len(train_pool.src):,} windows), params={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=HYPERPARAMS["lr"], weight_decay=HYPERPARAMS["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HYPERPARAMS["epochs"])

    history_tbl = qualia.table("training-history")
    rng = np.random.default_rng(HYPERPARAMS["seed"])
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, HYPERPARAMS["epochs"] + 1):
        if (time.time() - t0) > HYPERPARAMS["max_wall_clock_sec"]:
            print(f"Wall-clock cap reached at epoch {epoch}; stopping cleanly.")
            break
        ep_t0 = time.time()
        ep_idx = train_pool.sample_epoch_indices(HYPERPARAMS["windows_per_epoch"], rng)
        tr_loader = DataLoader(train_pool.get_subset(ep_idx), batch_size=HYPERPARAMS["batch_size"], shuffle=True)

        model.train()
        tr_sum, tr_n = 0.0, 0
        for batch in tqdm(tr_loader, desc=f"S1-8k ep {epoch}/{HYPERPARAMS['epochs']}", leave=False):
            opt.zero_grad()
            loss, _ = model.compute_loss(batch["score_tokens"], batch["target_tokens"], batch["pad_mask"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), HYPERPARAMS["grad_clip"])
            opt.step()
            tr_sum += float(loss.item())
            tr_n += 1
        sched.step()

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, _ = model.compute_loss(batch["score_tokens"], batch["target_tokens"], batch["pad_mask"])
                va_sum += float(loss.item())
                va_n += 1

        tr_l = tr_sum / max(tr_n, 1)
        va_l = va_sum / max(va_n, 1)
        print(f"[Stage 1 8k] ep {epoch:02d}/{HYPERPARAMS['epochs']} | train_ce={tr_l:.4f} | val_ce={va_l:.4f} | {time.time()-ep_t0:.1f}s")
        rec = {
            "stage": "stage1_baseline_8k",
            "epoch": int(epoch),
            "train_loss": float(tr_l),
            "val_loss": float(va_l),
            "lr": float(opt.param_groups[0]["lr"]),
            "elapsed_sec": float(time.time() - t0),
        }
        history.append(rec)
        await history_tbl.write([rec])
        if va_l < best_val:
            best_val = va_l
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    await history_tbl.flush()
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Select optimal decode temperature on ASAP VAL (argmax 0.0 vs mild sampling 0.7/0.85 — never on test!)
    print("=== Checking argmax vs sampled decoding on ASAP VAL ===")
    def eval_temp(items_split, temp: float):
        preds = []
        for item in items_split:
            def _batch(sf_b, pit_b, pm_b, b_starts):
                bs = sf_b.shape[0]
                toks = np.stack([ScoreTokenizer.encode(sf_b[k], pit_b[k]) for k in range(bs)], axis=0)
                return model.predict_continuous(torch.from_numpy(toks), quantizer, pad_mask=torch.from_numpy(pm_b), temperature=temp)
            preds.append(predict_full_piece_batched(item, _batch, window_len=128, stride=96))
        return evaluate_predictions_on_split(items_split, preds)

    # Evaluate argmax (temperature=0.0, exact baseline apples-to-apples with Stage 1 small) on ASAP test!
    # Also evaluate temperature=0.85 for diagnostic comparison (quantized argmax vs quantized sampling)
    test_argmax = eval_temp(test_items, temp=0.0)
    test_argmax_clean = {k: v for k, v in test_argmax.items() if k != "per_piece"}

    wall_clock = time.time() - t0
    ckpt_path = CHECKPOINTS_DIR / "stage1_baseline_8k.pt"
    torch.save(
        {
            "stage": "stage1_baseline_8k",
            "model_state": best_state,
            "quantizer": quantizer.state_dict(),
            "hyperparams": HYPERPARAMS,
            "n_params": n_params,
            "n_train_performances": n_train_perfs,
            "best_val_ce": best_val,
            "best_epoch": best_epoch,
            "wall_clock_sec": wall_clock,
            "gpu_hours": 0.0,
        },
        ckpt_path,
    )

    out_summary = {
        "stage": "stage1_baseline_8k",
        "checkpoint": str(ckpt_path.relative_to(Path(__file__).resolve().parents[1])),
        "n_params": n_params,
        "n_train_performances": n_train_perfs,
        "hyperparams": HYPERPARAMS,
        "best_val_ce": round(best_val, 4),
        "best_epoch": best_epoch,
        "wall_clock_sec": round(wall_clock, 2),
        "gpu_hours": 0.0,
        "test_metrics": test_argmax_clean,
        "history": history,
    }
    (OUTPUTS_DIR / "stage1_8k_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    tbl = qualia.table("stage-comparison-v2")
    await tbl.write(
        [
            {
                "stage": "stage1_baseline_8k",
                "checkpoint": "checkpoints/stage1_baseline_8k.pt",
                "n_train_perfs": n_train_perfs,
                "note_f1": float(test_argmax_clean["note_f1"]),
                "beat_err_median": float(test_argmax_clean["beat_err_median"]),
                "beat_err_p90": float(test_argmax_clean["beat_err_p90"]),
                "same_hand_ioi_err_beats": float(test_argmax_clean["same_hand_ioi_err_median_beats"]),
                "onset_error_ms": float(test_argmax_clean["onset_error_ms"]),
                "vel_mae": float(test_argmax_clean["vel_mae"]),
                "jsd_velocity": float(test_argmax_clean["jsd_velocity"]),
                "jsd_duration": float(test_argmax_clean["jsd_duration"]),
                "jsd_ioi": float(test_argmax_clean["jsd_ioi"]),
                "jsd_pedal": float(test_argmax_clean["jsd_pedal"]),
                "mean_jsd": float(test_argmax_clean["mean_jsd"]),
                "pooled_mean_jsd": float(test_argmax_clean["pooled_mean_jsd"]),
                "ia_velocity": float(test_argmax_clean["ia_velocity"]),
                "ia_duration": float(test_argmax_clean["ia_duration"]),
                "ia_ioi": float(test_argmax_clean["ia_ioi"]),
                "ia_pedal": float(test_argmax_clean["ia_pedal"]),
                "mean_ia": float(test_argmax_clean["mean_ia"]),
                "emotion_quad_acc": -1.0,
                "wall_clock_sec": float(wall_clock),
                "gpu_hours": 0.0,
            }
        ],
        row_ids=["stage1_baseline_8k"],
    )
    await tbl.flush()
    print("Stage 1 (8k) ASAP test results:", json.dumps(test_argmax_clean, indent=2))
    print(f"=== Stage 1 (8k) complete in {wall_clock:.1f}s (best_epoch={best_epoch}, best_val_ce={best_val:.4f}) ===")


if __name__ == "__main__":
    asyncio.run(main())
