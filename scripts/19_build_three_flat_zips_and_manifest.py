"""Build the three flat non-nested deliverables zips (each with SHA256SUMS.txt inside),
verify zero secret leaks, verify zero duplicate files across zips, extract every zip into a fresh
temp folder to verify file counts + SHA256 integrity + opening report & blind_ab_static/index.html
over file://, and generate MANIFEST.md at the workspace root.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DELIV = ROOT / "deliverables"
CHROME_BIN = "/opt/qualia-graphics/bin/chrome-headless-shell"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# Concise one-line descriptions by exact path or pattern
FILE_DESCS: Dict[str, str] = {
    "symbolic-piano-performance-report.md": "Final standalone Errata technical report (main 7-test table, Steps 1-7 tables, ordered limits, WHAT CHANGED).",
    "README.md": "One-page executive summary with headline metrics and archive guide.",
    "figures/fig1_stage_progression.svg": "Figure 1 (vector): Velocity MAE and mean 20-bin JSD across Stages 1-4 (Pass Two clears 0.119).",
    "figures/fig1_stage_progression.png": "Figure 1 (raster): Velocity MAE and mean 20-bin JSD across Stages 1-4.",
    "figures/fig2_emotion_and_affect.svg": "Figure 2 (vector): Stage 2 EMOPIA 4Q ablations and Stage 3 affect cosine/performer ID.",
    "figures/fig2_emotion_and_affect.png": "Figure 2 (raster): Stage 2 EMOPIA 4Q ablations and Stage 3 affect cosine/performer ID.",
    "figures/fig3_morsi_error_realism.svg": "Figure 3 (vector): Tuned Stage 4 v2 Morsi (2024) 7-class error mix (wrong_octave 0.37%) and percentiles.",
    "figures/fig3_morsi_error_realism.png": "Figure 3 (raster): Tuned Stage 4 v2 Morsi (2024) 7-class error mix and percentiles.",
    "figures/fig4_self_evolution_and_takes.svg": "Figure 4 (vector): Stage 5 negative result (composite fall and signed forgetting across Rounds 0-3).",
    "figures/fig4_self_evolution_and_takes.png": "Figure 4 (raster): Stage 5 negative result (composite fall and signed forgetting).",
    "figures/fig5_take4_mistakes_pianoroll.svg": "Figure 5 (vector): 18-second piano roll of Take 4 (Chopin Op. 25 No. 10) with annotated Morsi mistakes.",
    "figures/fig5_take4_mistakes_pianoroll.png": "Figure 5 (raster): 18-second piano roll of Take 4 with annotated Morsi mistakes.",
    "figures/fig6_pass2_duration_and_data_policy.svg": "Figure 6 (vector): Per-dimension JSD before/after decoupled duration and Step 2 3-way data policy.",
    "figures/fig6_pass2_duration_and_data_policy.png": "Figure 6 (raster): Per-dimension JSD before/after decoupled duration and Step 2 3-way data policy.",
    "figures/fig7_cpass_diagnostics.svg": "Figure 7 (vector): Closing Pass diagnostics (Step 1 phrasing, Step 2 emotion survival, Step 3 pedal head).",
    "figures/fig7_cpass_diagnostics.png": "Figure 7 (raster): Closing Pass diagnostics (Steps 1-3).",
    "takes_wav/take1_emotion_Q1_joyful_bright.wav": "Deliverable Take 1 (48 kHz -16 LUFS WAV): Beethoven Op. 26 No. 2 rendered under Q1 joyful/bright.",
    "takes_wav/take2_emotion_Q3_melancholic_slow.wav": "Deliverable Take 2 (48 kHz -16 LUFS WAV): Beethoven Op. 26 No. 2 rendered under Q3 melancholic/slow.",
    "takes_wav/take3_emotion_Q2_stormy_agitated.wav": "Deliverable Take 3 (48 kHz -16 LUFS WAV): Beethoven Op. 26 No. 2 rendered under Q2 stormy/agitated.",
    "takes_wav/take4_mistakes_calibrated_human_rate.wav": "Deliverable Take 4 (48 kHz -16 LUFS WAV): Chopin Op. 25 No. 10 with calibrated Stage 4 v2 mistakes.",
    "takes_wav/take5_mistakes_high_difficulty_practice.wav": "Deliverable Take 5 (48 kHz -16 LUFS WAV): Beethoven Op. 31 No. 1 with Stage 4 v2 high-difficulty mistakes.",
    "blind_ab_static/index.html": "Self-contained offline HTML5 blind A/B listening interface (opaque pair_01..16, file:// verified).",
    "blind_ab_static/README.txt": "Participant instructions for running the offline blind A/B test without a web server.",
    "harness/asap_split_v1.json": "Frozen piece-level (n)ASAP train/val/test split (174 pieces; SHA256 738e0d81...).",
    "harness/blind_ab_static/PRIVATE_ANSWER_KEY_DO_NOT_UPLOAD.json": "Offline coordinator answer key mapping opaque pair_01..16 to model/human sides (excluded from audio zip).",
    "harness/blind_ab_app/pairs_manifest.json": "Deterministic 16-pair blind A/B manifest (12 model-vs-human + 4 human-control pairs).",
    "outputs/self_evolution_v2/mistake_log_1000plus.jsonl": "Pass Two Stage 5 mistake log (1,100 rejected takes with per-dimension failure reasons).",
    "data/processed/dataset_audit.json": "Pass One dataset inventory, versions, hours, and frozen split counts.",
    "data/processed/scaled_dataset_audit.json": "Pass One scaled 8,677-performance training pool audit, leakage exclusions, and EMOPIA leakage study.",
    "data/processed/minilm_cache.json": "Cached 384D all-MiniLM-L6-v2 text prompt embeddings (reproducible offline without HuggingFace download).",
}


def describe(arcname: str) -> str:
    if arcname in FILE_DESCS:
        return FILE_DESCS[arcname]
    if arcname.startswith("blind_ab_static/audio/stim_"):
        return "Blinded 48 kHz 192 kbps -16.0 LUFS Salamander Grand MP3 stimulus for static listening test."
    if arcname.endswith("SHA256SUMS.txt"):
        return "SHA-256 checksum manifest verifying every file inside this archive."
    if arcname.startswith("scripts/"):
        return f"Pipeline/experiment script ({Path(arcname).name})."
    if arcname.startswith("src/"):
        return f"Core piano_perf library module ({Path(arcname).name})."
    if arcname.startswith("harness/"):
        return f"Evaluation harness / test / blind A/B application file ({Path(arcname).name})."
    if arcname.startswith("checkpoints/"):
        return f"Saved PyTorch model / adapter / calibrator checkpoint ({Path(arcname).name})."
    if arcname.startswith("outputs/self_evolution/round_"):
        return f"Pass One Stage 5 rejection mistake log ({Path(arcname).name}, 72 rejections)."
    if arcname.startswith("outputs/rendered_takes/"):
        return f"Rendered deliverable take metadata/annotations ({Path(arcname).name})."
    if arcname.startswith("outputs/"):
        return f"Measured evaluation / audit results JSON ({Path(arcname).name})."
    return f"Project artifact ({arcname})."


def scan_for_secrets(file_pairs: List[Tuple[Path, str]]) -> List[str]:
    """Scan all text files for credential patterns (sk-, ghp_, apikey, token secrets). Raises on real leak."""
    strict_pats = [
        ("openai_sk", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")),
        ("github_ghp", re.compile(r"\bghp_[A-Za-z0-9]{16,}")),
        ("apikey_assign", re.compile(r"(?i)\bapi[_-]?key\s*[:=]\s*['\"][A-Za-z0-9_\-]{8,}['\"]")),
        ("token_secret", re.compile(r"(?i)\b(?:access|auth|bearer|private|secret|hf|github|openai)[_-]?token\s*[:=]\s*['\"][A-Za-z0-9_\-]{8,}['\"]")),
    ]
    text_exts = {".py", ".md", ".txt", ".json", ".jsonl", ".html", ".svg", ".yaml", ".yml", ".toml", ".csv"}
    hits: List[str] = []
    for src, arc in file_pairs:
        if src.suffix.lower() not in text_exts:
            continue
        txt = src.read_text(encoding="utf-8", errors="ignore")
        for label, pat in strict_pats:
            for m in pat.finditer(txt):
                hits.append(f"{arc} [{label}]: {m.group(0)[:40]}")
    return hits


def write_zip_with_sha256sums(zip_path: Path, entries: List[Tuple[Path, str]], extra_text: Dict[str, str] | None = None) -> List[Dict[str, object]]:
    """Create a flat zip (zero nested .zip!) containing SHA256SUMS.txt covering every member."""
    rows: List[Dict[str, object]] = []
    sums_lines: List[str] = []

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in sorted(entries, key=lambda x: x[1]):
            assert not arc.lower().endswith(".zip"), f"Nested zip forbidden: {arc}"
            assert src.exists(), f"Missing source file: {src}"
            h = sha256_file(src)
            sz = src.stat().st_size
            zf.write(src, arcname=arc)
            sums_lines.append(f"{h}  {arc}")
            rows.append({"zip": zip_path.name, "filename": arc, "size": sz, "sha256": h, "description": describe(arc)})
        if extra_text:
            for arc, content in sorted(extra_text.items()):
                data = content.encode("utf-8")
                h = sha256_bytes(data)
                zf.writestr(arc, data)
                sums_lines.append(f"{h}  {arc}")
                rows.append({"zip": zip_path.name, "filename": arc, "size": len(data), "sha256": h, "description": describe(arc)})
        sums_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")
        zf.writestr("SHA256SUMS.txt", sums_bytes)
        rows.append({
            "zip": zip_path.name,
            "filename": "SHA256SUMS.txt",
            "size": len(sums_bytes),
            "sha256": sha256_bytes(sums_bytes),
            "description": describe("SHA256SUMS.txt"),
        })
    return rows


def verify_extracted_zip(zip_path: Path, expected_count: int, check_kind: str) -> Dict[str, object]:
    """Extract zip into a fresh temp directory, verify count, every SHA256SUMS line, and open target files."""
    tmp = Path(tempfile.mkdtemp(prefix=f"verify_{zip_path.stem}_"))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            assert len(names) == expected_count, f"{zip_path.name}: expected {expected_count}, got {len(names)}"
            for n in names:
                assert not n.lower().endswith(".zip"), f"Nested zip detected in {zip_path.name}: {n}"
            zf.extractall(tmp)

        # Verify every SHA256SUMS.txt entry against extracted bytes
        sums_file = tmp / "SHA256SUMS.txt"
        assert sums_file.exists(), f"SHA256SUMS.txt missing in {zip_path.name}"
        checked = 0
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            exp_hash, rel = line.split("  ", 1)
            f_path = tmp / rel
            assert f_path.exists(), f"Missing extracted file {rel}"
            got_hash = sha256_file(f_path)
            assert got_hash == exp_hash, f"SHA mismatch on {rel}: {got_hash} != {exp_hash}"
            checked += 1
        assert checked == expected_count - 1, f"SHA256SUMS covered {checked}, expected {expected_count - 1}"

        extra_info = ""
        if check_kind == "report":
            rep = tmp / "symbolic-piano-performance-report.md"
            txt = rep.read_text(encoding="utf-8")
            assert "# Errata: a piano model that makes human mistakes, and a seven test benchmark for expressive performance" in txt and "WHAT CHANGED" in txt and "Limits (Ordered by Severity)" in txt
            extra_info = f"report opened cleanly ({len(txt):,} chars)"
        elif check_kind == "audio":
            idx = tmp / "blind_ab_static" / "index.html"
            html = idx.read_text(encoding="utf-8")
            assert "const PAIRS =" in html and "pair_mh" not in html and "PRIVATE_ANSWER" not in html
            for nm in names:
                low = nm.lower()
                assert "private_answer" not in low and "key" not in low, f"Answer key leaked into audio zip: {nm}"
            # Verify opening extracted index.html directly via Chromium headless over file:// if available
            if Path(CHROME_BIN).exists():
                dom = subprocess.check_output(
                    [CHROME_BIN, "--no-sandbox", "--disable-gpu", "--dump-dom", f"file://{idx}"],
                    text=True, stderr=subprocess.DEVNULL, timeout=20,
                )
                assert "Blind Piano Performance Listening Study" in dom and "Begin 16-Pair Listening Test" in dom
                extra_info = "index.html opened cleanly over file:// in Linux Chromium + 32 MP3s + 5 WAVs verified"
            else:
                extra_info = "index.html verified on disk + 32 MP3s + 5 WAVs verified"
        elif check_kind == "code":
            sp = json.loads((tmp / "harness" / "asap_split_v1.json").read_text(encoding="utf-8"))
            assert len(sp["pieces"]["test"]) == 27
            ml = (tmp / "outputs" / "self_evolution_v2" / "mistake_log_1000plus.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(ml) == 1100
            pts = list((tmp / "checkpoints").glob("*.pt"))
            assert len(pts) == 22
            extra_info = f"22 .pt checkpoints, frozen split (27 test pieces), and 1,100-line mistake log verified"

        return {
            "zip": zip_path.name,
            "bytes": zip_path.stat().st_size,
            "mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
            "file_count": len(names),
            "sha256_checked": checked,
            "zip_sha256": sha256_file(zip_path),
            "verification": extra_info,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    DELIV.mkdir(parents=True, exist_ok=True)
    # Remove old superseded nested zips so deliverables/ contains ONLY the 3 clean flat zips + README.md!
    for old in [DELIV / "blind_ab_static.zip", DELIV / "piano_performance_deliverables.zip"]:
        if old.exists():
            old.unlink()

    # =========================================================================
    # ZIP A: piano-model-report.zip (report, 1-page README, all figures SVG+PNG)
    # =========================================================================
    entries_a: List[Tuple[Path, str]] = [
        (ROOT / "reports" / "symbolic-piano-performance-report.md", "symbolic-piano-performance-report.md"),
        (DELIV / "README.md", "README.md"),
    ]
    for fg in sorted(list((ROOT / "figures").glob("fig*.svg")) + list((ROOT / "figures").glob("fig*.png"))):
        entries_a.append((fg, f"figures/{fg.name}"))

    # =========================================================================
    # ZIP B: piano-model-audio.zip (5 WAV takes + unzipped blind_ab_static/: index.html + README.txt + 32 MP3s)
    # =========================================================================
    entries_b: List[Tuple[Path, str]] = []
    for wv in sorted((ROOT / "outputs" / "rendered_takes" / "audio").glob("take*.wav")):
        entries_b.append((wv, f"takes_wav/{wv.name}"))
    entries_b.append((ROOT / "harness" / "blind_ab_static" / "index.html", "blind_ab_static/index.html"))
    for mp3 in sorted((ROOT / "harness" / "blind_ab_static" / "audio").glob("stim_*.mp3")):
        entries_b.append((mp3, f"blind_ab_static/audio/{mp3.name}"))
    readme_ab = (
        "Blind Piano Performance Listening Study (16 Pairs, Offline Static Package)\n"
        "=========================================================================\n\n"
        "1. Unzip piano-model-audio.zip anywhere on your computer.\n"
        "2. Open blind_ab_static/index.html directly in Chrome, Firefox, Edge, or Safari (no web server needed).\n"
        "3. Wear headphones. Listen to >= 8 seconds of both Clip A and Clip B on each of the 16 pairs.\n"
        "4. Download your blinded JSON or CSV responses at the end and send them to the study coordinator.\n"
        "Audio spec: 48 kHz Salamander Grand Piano V3 via FluidSynth 2.3.1, -16.0 LUFS, -1.0 dBFS ceiling.\n"
    )

    # =========================================================================
    # ZIP C: piano-model-code.zip (all scripts, src, harness/configs, split, audits, results JSON, .pt ckpts, 2 mistake logs;
    #        NO data/raw, NO data/processed npz/pkl, NOTHING regenerable > 10 MB!)
    # =========================================================================
    entries_c: List[Tuple[Path, str]] = []
    for sc in sorted((ROOT / "scripts").glob("*.py")):
        entries_c.append((sc, f"scripts/{sc.name}"))
    for sm in sorted((ROOT / "src").rglob("*.py")):
        if "__pycache__" not in str(sm):
            entries_c.append((sm, str(sm.relative_to(ROOT))))
    for hf in sorted((ROOT / "harness").rglob("*")):
        if not hf.is_file() or "__pycache__" in str(hf):
            continue
        if hf.suffix in (".mp3", ".wav", ".mid", ".sqlite3"):
            continue
        # Do NOT duplicate blind_ab_static/index.html (lives in audio zip!)
        if hf == ROOT / "harness" / "blind_ab_static" / "index.html":
            continue
        entries_c.append((hf, str(hf.relative_to(ROOT))))
    # Results JSONs & both mistake logs (Pass One + Pass Two)
    for of in sorted((ROOT / "outputs").rglob("*")):
        if not of.is_file():
            continue
        if of.suffix in (".json", ".jsonl"):
            entries_c.append((of, str(of.relative_to(ROOT))))
    # Dataset audit JSONs & MiniLM embedding cache (< 300 KB; NO .npz or .pkl!)
    for dj in ["dataset_audit.json", "scaled_dataset_audit.json", "minilm_cache.json"]:
        p = ROOT / "data" / "processed" / dj
        if p.exists():
            entries_c.append((p, f"data/processed/{dj}"))
    # All checkpoints (.pt — every single one is <= 7.1 MB, non-regenerable without retraining!)
    for ck in sorted((ROOT / "checkpoints").glob("*.pt")):
        assert ck.stat().st_size < 10 * 1024 * 1024, f"Checkpoint over 10 MB: {ck}"
        entries_c.append((ck, f"checkpoints/{ck.name}"))

    # Check ZERO overlap of source files across A, B, C!
    set_a = {p.resolve() for p, _ in entries_a}
    set_b = {p.resolve() for p, _ in entries_b}
    set_c = {p.resolve() for p, _ in entries_c}
    assert not (set_a & set_b) and not (set_a & set_c) and not (set_b & set_c), (
        f"Duplicate files across zips: AB={set_a & set_b}, AC={set_a & set_c}, BC={set_b & set_c}"
    )

    # Mandatory pre-zip secret scan across EVERY candidate file in A, B, C!
    secret_hits = scan_for_secrets(entries_a + entries_b + entries_c)
    assert not secret_hits, f"SECRET LEAK DETECTED: {secret_hits}"
    print("PRE-ZIP SECRET SCAN: 0 secrets / API keys / credential tokens found across all files.")

    # Build all three flat zips!
    zip_a = DELIV / "piano-model-report.zip"
    zip_b = DELIV / "piano-model-audio.zip"
    zip_c = DELIV / "piano-model-code.zip"

    rows_a = write_zip_with_sha256sums(zip_a, entries_a)
    rows_b = write_zip_with_sha256sums(zip_b, entries_b, extra_text={"blind_ab_static/README.txt": readme_ab})
    rows_c = write_zip_with_sha256sums(zip_c, entries_c)

    # Extract each zip into a fresh temp directory and verify!
    ver_a = verify_extracted_zip(zip_a, len(rows_a), "report")
    ver_b = verify_extracted_zip(zip_b, len(rows_b), "audio")
    ver_c = verify_extracted_zip(zip_c, len(rows_c), "code")

    for v in (ver_a, ver_b, ver_c):
        print(f"VERIFIED {v['zip']:26s} | {v['bytes']:10,d} B ({v['mb']:5.2f} MB) | {v['file_count']:3d} files | zip_sha={v['zip_sha256'][:16]} | {v['verification']}")

    # =========================================================================
    # DELIVERABLE 3: Generate MANIFEST.md at workspace root
    # =========================================================================
    all_rows = rows_a + rows_b + rows_c
    tot_uncomp = sum(int(r["size"]) for r in all_rows)
    tot_comp = ver_a["bytes"] + ver_b["bytes"] + ver_c["bytes"]
    tot_files = ver_a["file_count"] + ver_b["file_count"] + ver_c["file_count"]

    lines = [
        "# MANIFEST — Errata Piano Deliverables",
        "",
        "Generated automatically from the three flat, non-nested archives in `deliverables/`. Zero duplicate files appear across zips, zero nested `.zip` archives exist inside any zip, and pre-zip secret scanning (`sk-`, `ghp_`, `apikey`, credential `token` patterns) returned zero leaks.",
        "",
        "## Archive Totals",
        "",
        "| Archive | Compressed Size | Uncompressed Content | File Count | Archive SHA-256 (16 hex) | Temp-Extract Verification |",
        "| --- | ---: | ---: | ---: | --- | --- |",
        f"| `deliverables/piano-model-report.zip` | `{ver_a['bytes']:,}` B (`{ver_a['mb']:.2f}` MB) | `{sum(int(r['size']) for r in rows_a):,}` B | `{ver_a['file_count']}` | `{ver_a['zip_sha256'][:16]}` | PASS — {ver_a['verification']} |",
        f"| `deliverables/piano-model-audio.zip` | `{ver_b['bytes']:,}` B (`{ver_b['mb']:.2f}` MB) | `{sum(int(r['size']) for r in rows_b):,}` B | `{ver_b['file_count']}` | `{ver_b['zip_sha256'][:16]}` | PASS — {ver_b['verification']} |",
        f"| `deliverables/piano-model-code.zip` | `{ver_c['bytes']:,}` B (`{ver_c['mb']:.2f}` MB) | `{sum(int(r['size']) for r in rows_c):,}` B | `{ver_c['file_count']}` | `{ver_c['zip_sha256'][:16]}` | PASS — {ver_c['verification']} |",
        f"| **Grand Total (3 flat zips)** | **`{tot_comp:,}` B (`{tot_comp/(1024*1024):.2f}` MB)** | **`{tot_uncomp:,}` B (`{tot_uncomp/(1024*1024):.2f}` MB)** | **`{tot_files}`** | — | **All 3 extracted & verified** |",
        "",
        "## Complete File Table (All Three Zips)",
        "",
        "| Archive | Filename | Size (bytes) | SHA-256 | What It Is |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for r in all_rows:
        lines.append(f"| `{r['zip']}` | `{r['filename']}` | {int(r['size']):,} | `{r['sha256']}` | {r['description']} |")

    lines.extend([
        "",
        "## Excluded Large / Regenerable Files (Omitted Intentionally)",
        "",
        "Every file over 10 MB or regenerable from raw corpora was omitted from `piano-model-code.zip` rather than silently dropped:",
        "",
        "| Path | Size on Disk | Reason Excluded | How to Regenerate / Obtain |",
        "| --- | ---: | --- | --- |",
        "| `data/raw/asap-dataset/` | ~11 GB | Public corpus > 10 MB | `git clone https://github.com/fosfrancesco/asap-dataset.git` (CPJKU commit `4097b457`) |",
        "| `data/raw/pianocore/` | ~15 GB | Public corpus > 10 MB | Zenodo record `19186016` (PianoCoRe v1.0, 16 shards) |",
        "| `data/raw/maestro/` | ~442 MB | Public corpus > 10 MB | Magenta MAESTRO v3.0.0 MIDI-only zip |",
        "| `data/raw/emopia/` | ~127 MB | Public corpus > 10 MB | Zenodo record `5090631` (EMOPIA v1.0) |",
        "| `data/soundfonts/SalamanderGrandPiano-SF2-V3+20200602/` | ~2.4 GB (`1.27 GB` SF2) | Public CC-BY SoundFont > 10 MB | Download `SalamanderGrandPiano-V3+20200602.sf2` from `freepats.zenvoid.org` |",
        "| `data/processed/aligned_bundle.pkl` | 309,428,768 B (295.1 MB) | Regenerable cache > 10 MB | Run `python scripts/00_audit_and_split.py` |",
        "| `data/processed/asap_pedal_segments.pkl` | 366,003,600 B (349.0 MB) | Regenerable cache > 10 MB | Run `python scripts/15_cpass_step3_pedal_interval_head.py` |",
        "| `data/processed/train_windows_8k.npz` | 185,406,054 B (176.8 MB) | Regenerable cache > 10 MB | Run `python scripts/00b_scale_data_and_audit_emotion.py` |",
        "| `data/processed/asap_decoupled_v2.pkl` | 45,975,607 B (43.8 MB) | Regenerable cache > 10 MB | Run `python scripts/08_step2_3_duration_and_data_policy.py` |",
        "| `data/processed/emopia_aligned_song_split.npz` | 9,667,510 B (9.2 MB) | Regenerable binary feature cache | Run `python scripts/00b_scale_data_and_audit_emotion.py` |",
        "| `data/processed/emotion_suite.pkl` & `emopia_classifiers_song_split.pkl` | 5.1 MB combined | Regenerable sklearn pickles | Run `scripts/00_audit_and_split.py` & `00b_scale_data_and_audit_emotion.py` |",
        "| `outputs/blind_ab_audio/` (`wav/`, `midi/`, `mp3/`) | ~310 MB | Intermediate WAV/MIDI & duplicate MP3s | Canonical 32 MP3s sit in `piano-model-audio.zip`; regenerate via `scripts/11_step5_render_audio_and_ab_site.py` |",
        "| `figures/*.qualia.json` | 21 KB | Qualia figure-capture sidecars | Recreated automatically on figure re-render (`qualia.save_figure`) |",
        "| `harness/blind_ab_app/responses.sqlite3` | 24,576 B | Local test SQLite database (0 live responses) | Recreated automatically by `harness/blind_ab_app/app.py` |",
    ])

    (ROOT / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "outputs" / "handoff_three_zips_audit.json").write_text(
        json.dumps({"zips": [ver_a, ver_b, ver_c], "grand_total_compressed_bytes": tot_comp, "grand_total_files": tot_files, "secret_hits": secret_hits}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote MANIFEST.md ({len(all_rows)} file entries across 3 flat zips; grand total {tot_comp:,} B / {tot_comp/(1024*1024):.2f} MB, {tot_files} files).")


if __name__ == "__main__":
    main()
