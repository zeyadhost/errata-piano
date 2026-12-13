"""Closing Pass STEP 6: Package `blind_ab_static.zip` & `piano_performance_deliverables.zip`
and verify `blind_ab_static.zip` unzipped into a plain folder over REAL `file:///` URLs on TWO
independent browsers: Linux Chromium 158 (`chrome-headless-shell`) AND Mozilla Firefox 153 ESR!
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import FIGURES_DIR, HARNESS_DIR, OUTPUTS_DIR, REPORTS_DIR, WORKSPACE_ROOT

DELIVERABLES_DIR = WORKSPACE_ROOT / "deliverables"
STATIC_DIR = HARNESS_DIR / "blind_ab_static"
MANIFEST_PATH = HARNESS_DIR / "blind_ab_app" / "pairs_manifest.json"
CHROME_BIN = "/opt/qualia-graphics/bin/chrome-headless-shell"
FIREFOX_BIN = "firefox-esr"


# ---------------------------------------------------------------------------
# Minimal pure-Python RFC6455 WebSocket client (zero external dependencies!)
# Used to drive Chrome CDP and Firefox WebDriver BiDi over localhost!
# ---------------------------------------------------------------------------
class SimpleWS:
    def __init__(self, host: str, port: int, path: str, timeout: float = 20.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake failed")
            resp += chunk
        if b"101" not in resp.split(b"\r\n")[0]:
            raise RuntimeError(f"WebSocket rejected: {resp[:200]!r}")
        self.buf = resp.split(b"\r\n\r\n", 1)[1]

    def _recv_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("WebSocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        header = bytearray([0x81])
        mask_key = os.urandom(4)
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self) -> str:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            data = self._recv_exact(n)
            if mask:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise RuntimeError("WebSocket close frame")
            if opcode == 0x9:  # ping -> pong
                continue
            if opcode in (0x1, 0x2):
                return data.decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def rebuild_hardened_static_site() -> Tuple[str, int, int]:
    """Ensure index.html uses 100% opaque shuffled pair IDs (pair_01..16) with ZERO mh/hc hints,
    mutually exclusive A/B audio playback, and Firefox-safe file:// download links."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    pairs = manifest["pairs"]
    n_mh = sum(1 for p in pairs if p["pair_type"] == "model_vs_human")
    n_hc = sum(1 for p in pairs if p["pair_type"] == "human_control")
    assert n_mh == 12 and n_hc == 4 and len(pairs) == 16, f"Unexpected manifest counts: mh={n_mh}, hc={n_hc}"

    # Deterministic shuffle of the 16 pairs so controls aren't clustered at indices 12..15!
    perm = sorted(range(len(pairs)), key=lambda i: hashlib.sha256(f"opaque_order_v2::{i}".encode()).hexdigest())

    public_pairs = []
    answer_key = {"manifest_sha256": manifest_sha, "pairs_by_opaque_id": {}, "pairs_by_internal_id": {}}
    for slot_idx, orig_idx in enumerate(perm):
        p = pairs[orig_idx]
        opaque_id = f"pair_{slot_idx + 1:02d}"
        # Existing verified audio files are stim_{orig_idx+1:02d}_{x,y}.mp3
        x_rel = f"audio/stim_{orig_idx + 1:02d}_x.mp3"
        y_rel = f"audio/stim_{orig_idx + 1:02d}_y.mp3"
        assert (STATIC_DIR / x_rel).exists() and (STATIC_DIR / y_rel).exists(), f"Missing MP3: {x_rel}/{y_rel}"
        # Load existing durations from step5_audio_audit.json
        public_pairs.append({
            "pair_id": opaque_id,
            "piece_label": p["piece_label"],
            "audio_x": x_rel,
            "audio_y": y_rel,
        })
        # Preserve exact answer mapping from existing private key
        old_key = json.loads((STATIC_DIR / "PRIVATE_ANSWER_KEY_DO_NOT_UPLOAD.json").read_text(encoding="utf-8"))
        old_entry = old_key.get("pairs", old_key.get("pairs_by_internal_id", {}))[p["pair_id"]]
        rec = {
            "opaque_pair_id": opaque_id,
            "internal_pair_id": p["pair_id"],
            "pair_type": p["pair_type"],
            "x_is_model": old_entry["x_is_model"],
            "y_is_model": old_entry["y_is_model"],
            "x_is_side_a_control": old_entry.get("x_is_side_a_control"),
            "audio_x": x_rel,
            "audio_y": y_rel,
        }
        answer_key["pairs_by_opaque_id"][opaque_id] = rec
        answer_key["pairs_by_internal_id"][p["pair_id"]] = rec

    # Keep private key strictly outside the zip!
    (STATIC_DIR / "PRIVATE_ANSWER_KEY_DO_NOT_UPLOAD.json").write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Blind Piano Performance Listening Study (16 Pairs)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 780px; margin: 28px auto; padding: 0 18px; color: #1b2430; background: #f8fafc; line-height: 1.5; }}
  .card {{ background: #ffffff; border: 1px solid #d9e2ec; border-radius: 10px; padding: 22px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  h1 {{ font-size: 1.45rem; margin-top: 0; }}
  .meta {{ color: #486581; font-size: 0.92rem; }}
  .clips {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 16px 0; }}
  .clip-box {{ border: 1px solid #bcccdc; border-radius: 8px; padding: 14px; background: #f0f4f8; }}
  .clip-box h3 {{ margin: 0 0 8px 0; font-size: 1.05rem; }}
  audio {{ width: 100%; }}
  .btn {{ background: #1d4ed8; color: #fff; border: none; border-radius: 6px; padding: 10px 18px; font-size: 0.98rem; cursor: pointer; margin-right: 8px; }}
  .btn:disabled {{ background: #9fb3c8; cursor: not-allowed; }}
  .btn-sec {{ background: #334e68; }}
  .choice-row {{ display: flex; gap: 12px; margin: 14px 0; flex-wrap: wrap; }}
  .choice-btn {{ flex: 1; padding: 12px; font-size: 1rem; border: 2px solid #9fb3c8; border-radius: 8px; background: #fff; cursor: pointer; font-weight: 600; }}
  .choice-btn.selected {{ border-color: #1d4ed8; background: #dbeafe; color: #1e3a8a; }}
  input[type=text], select {{ padding: 8px 10px; border: 1px solid #9fb3c8; border-radius: 6px; font-size: 0.95rem; width: 260px; }}
  .progress {{ height: 8px; background: #d9e2ec; border-radius: 99px; overflow: hidden; margin-bottom: 14px; }}
  .progress > div {{ height: 100%; background: #1d4ed8; transition: width 0.25s; }}
  .status-tag {{ font-size: 0.85rem; color: #334e68; margin-top: 6px; }}
  .done {{ border-left: 4px solid #16a34a; }}
  @media (max-width: 620px) {{ .clips {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="card">
  <h1>Blind Piano Performance Listening Study</h1>
  <p class="meta">48 kHz Salamander Grand Piano renders, loudness-normalized to &minus;16 LUFS and &minus;1 dBFS true-peak limit. Every pair compares two performances of the same score excerpt. Please use headphones.</p>
  <div id="intro">
    <p><strong>Instructions:</strong> For each of the 16 pairs, listen to at least 8 seconds of both Clip A and Clip B, then choose which performance sounds more like a real human pianist. Works offline from a plain folder (no server required).</p>
    <p><label>Participant ID (any anonymous nickname):<br/><input id="pid" type="text" placeholder="e.g. listener_01"/></label></p>
    <p><label>Piano / Musical Background:<br/>
      <select id="bg">
        <option value="pianist_advanced">Pianist (5+ years)</option>
        <option value="musician_other">Musician (other instrument / theory)</option>
        <option value="casual_listener">Casual listener</option>
      </select>
    </label></p>
    <button id="startBtn" class="btn" onclick="startStudy()">Begin 16-Pair Listening Test</button>
  </div>
</div>

<div id="trialCard" class="card" style="display:none;">
  <div class="progress"><div id="progBar" style="width:0%"></div></div>
  <div class="meta" id="trialHeader"></div>
  <div class="clips">
    <div class="clip-box">
      <h3>Performance A</h3>
      <audio id="audioA" controls preload="auto"></audio>
      <div class="status-tag" id="statA">Listened: 0.0 s (need &ge; 8 s)</div>
    </div>
    <div class="clip-box">
      <h3>Performance B</h3>
      <audio id="audioB" controls preload="auto"></audio>
      <div class="status-tag" id="statB">Listened: 0.0 s (need &ge; 8 s)</div>
    </div>
  </div>
  <p><strong>Which performance sounds more like a human pianist?</strong></p>
  <div class="choice-row">
    <button id="btnA" class="choice-btn" onclick="pick('A')" disabled>Performance A sounds more human</button>
    <button id="btnB" class="choice-btn" onclick="pick('B')" disabled>Performance B sounds more human</button>
  </div>
  <p class="meta">Confidence:
    <select id="conf">
      <option value="1">1 — Pure guess</option>
      <option value="2">2 — Slight preference</option>
      <option value="3" selected>3 — Moderately confident</option>
      <option value="4">4 — Confident</option>
      <option value="5">5 — Certain</option>
    </select>
  </p>
  <button id="nextBtn" class="btn" onclick="submitVote()" disabled>Save &amp; Next Pair</button>
</div>

<div id="doneCard" class="card done" style="display:none;">
  <h2>Thank you — all 16 pairs completed!</h2>
  <p>Download your blinded response file below and return it to the study coordinator (the answer key is stored separately so responses remain strictly blinded).</p>
  <button class="btn" onclick="downloadJSON()">Download Responses (.json)</button>
  <button class="btn btn-sec" onclick="downloadCSV()">Download Responses (.csv)</button>
</div>

<script>
const PAIRS = {json.dumps(public_pairs)};
let listenerId = "", background = "", order = [], idx = 0, votes = [];
let curSwap = false, curChoice = null, heardA = 0, heardB = 0, lastTimeA = 0, lastTimeB = 0;

function hashStr(s) {{
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {{ h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }}
  return h >>> 0;
}}

function startStudy() {{
  listenerId = (document.getElementById("pid").value || "").trim() || ("anon_" + Math.floor(Math.random()*1e6));
  background = document.getElementById("bg").value;
  order = PAIRS.map((p, i) => ({{ p, r: hashStr(listenerId + "::" + p.pair_id + "::" + i) }}))
               .sort((a, b) => a.r - b.r).map(x => x.p);
  document.getElementById("intro").style.display = "none";
  document.getElementById("trialCard").style.display = "block";
  loadTrial();
}}

function loadTrial() {{
  const item = order[idx];
  curSwap = (hashStr(listenerId + "::side::" + item.pair_id) % 2) === 1;
  curChoice = null; heardA = 0; heardB = 0; lastTimeA = 0; lastTimeB = 0;
  document.getElementById("progBar").style.width = ((idx / order.length) * 100) + "%";
  document.getElementById("trialHeader").textContent = "Pair " + (idx + 1) + " of " + order.length + " — " + item.piece_label;
  const aEl = document.getElementById("audioA"), bEl = document.getElementById("audioB");
  aEl.pause(); bEl.pause();
  aEl.src = curSwap ? item.audio_y : item.audio_x;
  bEl.src = curSwap ? item.audio_x : item.audio_y;
  aEl.load(); bEl.load();
  document.getElementById("statA").textContent = "Listened: 0.0 s (need >= 8 s)";
  document.getElementById("statB").textContent = "Listened: 0.0 s (need >= 8 s)";
  document.getElementById("btnA").className = "choice-btn";
  document.getElementById("btnB").className = "choice-btn";
  document.getElementById("btnA").disabled = true;
  document.getElementById("btnB").disabled = true;
  document.getElementById("nextBtn").disabled = true;
}}

const aAudio = document.getElementById("audioA");
const bAudio = document.getElementById("audioB");
aAudio.addEventListener("play", () => {{ if (!bAudio.paused) bAudio.pause(); }});
bAudio.addEventListener("play", () => {{ if (!aAudio.paused) aAudio.pause(); }});

aAudio.addEventListener("timeupdate", (e) => {{
  const dt = e.target.currentTime - lastTimeA;
  if (dt > 0 && dt < 1.5) heardA += dt;
  lastTimeA = e.target.currentTime;
  document.getElementById("statA").textContent = "Listened: " + heardA.toFixed(1) + " s" + (heardA >= 8 ? " (ready)" : " (need >= 8 s)");
  checkUnlock();
}});
bAudio.addEventListener("timeupdate", (e) => {{
  const dt = e.target.currentTime - lastTimeB;
  if (dt > 0 && dt < 1.5) heardB += dt;
  lastTimeB = e.target.currentTime;
  document.getElementById("statB").textContent = "Listened: " + heardB.toFixed(1) + " s" + (heardB >= 8 ? " (ready)" : " (need >= 8 s)");
  checkUnlock();
}});

function checkUnlock() {{
  if (heardA >= 8.0 && heardB >= 8.0) {{
    document.getElementById("btnA").disabled = false;
    document.getElementById("btnB").disabled = false;
  }}
}}

function pick(side) {{
  curChoice = side;
  document.getElementById("btnA").className = "choice-btn" + (side === "A" ? " selected" : "");
  document.getElementById("btnB").className = "choice-btn" + (side === "B" ? " selected" : "");
  document.getElementById("nextBtn").disabled = false;
}}

function submitVote() {{
  const item = order[idx];
  const chosenFile = (curChoice === "A") ? (curSwap ? "y" : "x") : (curSwap ? "x" : "y");
  votes.push({{
    listener_id: listenerId,
    background: background,
    pair_id: item.pair_id,
    chosen_display_side: curChoice,
    chosen_opaque_file: chosenFile,
    confidence: Number(document.getElementById("conf").value),
    heard_a_sec: Number(heardA.toFixed(2)),
    heard_b_sec: Number(heardB.toFixed(2)),
    timestamp_utc: new Date().toISOString(),
  }});
  idx++;
  if (idx < order.length) loadTrial();
  else {{
    aAudio.pause(); bAudio.pause();
    document.getElementById("trialCard").style.display = "none";
    document.getElementById("doneCard").style.display = "block";
  }}
}}

function triggerDownload(blob, filename) {{
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.style.display = "none";
  document.body.appendChild(a); a.click();
  setTimeout(() => {{ document.body.removeChild(a); URL.revokeObjectURL(url); }}, 500);
}}

function downloadJSON() {{
  const blob = new Blob([JSON.stringify({{ listener_id: listenerId, background, manifest_sha256: "{manifest_sha}", votes }}, null, 2)], {{ type: "application/json" }});
  triggerDownload(blob, "blind_ab_" + listenerId + ".json");
}}

function downloadCSV() {{
  const cols = ["listener_id","background","pair_id","chosen_display_side","chosen_opaque_file","confidence","heard_a_sec","heard_b_sec","timestamp_utc"];
  const lines = [cols.join(",")].concat(votes.map(v => cols.map(c => JSON.stringify(v[c])).join(",")));
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv" }});
  triggerDownload(blob, "blind_ab_" + listenerId + ".csv");
}}
</script>
</body>
</html>
"""
    (STATIC_DIR / "index.html").write_text(html, encoding="utf-8")
    # Strict single-blind content audit
    for forbidden in ["pair_mh", "pair_hc", "model_vs_human", "human_control", "PRIVATE_ANSWER", "fetch(", "XMLHttpRequest"]:
        assert forbidden not in html, f"Forbidden string {forbidden!r} leaked into index.html!"
    return manifest_sha, n_mh, n_hc


def build_blind_ab_static_zip() -> Tuple[Path, int, int]:
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DELIVERABLES_DIR / "blind_ab_static.zip"
    readme_txt = (
        "Blind Piano Performance Listening Study (16 Pairs, Offline Static Package)\n"
        "=========================================================================\n\n"
        "1. Unzip this folder anywhere on your computer.\n"
        "2. Double-click index.html to open it directly in Chrome, Firefox, Edge, or Safari (no web server needed).\n"
        "3. Wear headphones. Listen to >= 8 seconds of both Clip A and Clip B on each of the 16 pairs.\n"
        "4. At the end, click 'Download Responses (.json)' or '(.csv)' and return the file to the study coordinator.\n\n"
        "Audio specification: 48 kHz stereo Salamander Grand Piano V3 renders via FluidSynth 2.3.1,\n"
        "loudness-normalized to -16.0 LUFS (ITU-R BS.1770-4) with -1.0 dBFS true-peak limit.\n"
    )
    mp3s = sorted((STATIC_DIR / "audio").glob("stim_*.mp3"))
    assert len(mp3s) == 32, f"Expected 32 MP3 files, found {len(mp3s)}"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(STATIC_DIR / "index.html", arcname="blind_ab_static/index.html")
        zf.writestr("blind_ab_static/README.txt", readme_txt)
        for mp3 in mp3s:
            zf.write(mp3, arcname=f"blind_ab_static/audio/{mp3.name}")

    # Strict audit of zip contents: NO answer key anywhere inside!
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    for nm in names:
        low = nm.lower()
        assert "key" not in low and "private" not in low and "answer" not in low and "manifest" not in low, f"Leaked file in zip: {nm}"
    assert len(names) == 34, f"Expected 34 files (index.html + README.txt + 32 MP3s), got {len(names)}"
    return zip_path, zip_path.stat().st_size, len(names)


TEST_JS_ASYNC = r"""
(async () => {
  const errs = [];
  window.addEventListener("error", (e) => errs.push(String(e.message || e)));
  const pairCount = typeof PAIRS !== "undefined" ? PAIRS.length : -1;
  document.getElementById("pid").value = "verify_listener";
  startStudy();
  const waitLoaded = (el) => new Promise((resolve, reject) => {
    const t0 = Date.now();
    const tick = () => {
      if (el.error) return reject("MediaError code=" + el.error.code);
      if (el.readyState >= 2 && Number.isFinite(el.duration) && el.duration > 10.0) return resolve(el.duration);
      if (Date.now() - t0 > 12000) return reject("Timeout readyState=" + el.readyState + " dur=" + el.duration);
      setTimeout(tick, 100);
    };
    tick();
  });
  const aEl = document.getElementById("audioA");
  const bEl = document.getElementById("audioB");
  const durA = await waitLoaded(aEl);
  const durB = await waitLoaded(bEl);
  let playedA = false, ctA = 0, playedB = false, ctB = 0;
  try {
    await aEl.play();
    await new Promise(r => setTimeout(r, 450));
    ctA = aEl.currentTime; playedA = ctA > 0.05; aEl.pause();
  } catch (e) { errs.push("playA:" + String(e)); }
  try {
    await bEl.play();
    await new Promise(r => setTimeout(r, 450));
    ctB = bEl.currentTime; playedB = ctB > 0.05; bEl.pause();
  } catch (e) { errs.push("playB:" + String(e)); }
  return JSON.stringify({
    protocol: window.location.protocol,
    pairCount,
    srcA: aEl.src,
    srcB: bEl.src,
    durA: Number(durA.toFixed(2)),
    durB: Number(durB.toFixed(2)),
    readyA: aEl.readyState,
    readyB: bEl.readyState,
    ctA: Number(ctA.toFixed(3)),
    ctB: Number(ctB.toFixed(3)),
    playedA,
    playedB,
    errA: aEl.error ? aEl.error.code : null,
    errB: bEl.error ? bEl.error.code : null,
    jsErrors: errs,
  });
})()
"""


def verify_chromium_file_url(file_url: str) -> Dict[str, Any]:
    port = free_port()
    udir = tempfile.mkdtemp(prefix="chrome_verify_")
    proc = subprocess.Popen(
        [
            CHROME_BIN,
            "--no-sandbox",
            "--disable-gpu",
            "--autoplay-policy=no-user-gesture-required",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={udir}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        targets = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2) as r:
                    targets = json.loads(r.read().decode())
                if targets:
                    break
            except Exception:
                time.sleep(0.25)
        assert targets, "Chromium CDP did not start"
        page = next(t for t in targets if t.get("type") == "page")
        ws_url = page["webSocketDebuggerUrl"]
        path = "/" + ws_url.split("/", 3)[3]
        ws = SimpleWS("127.0.0.1", port, path, timeout=25.0)
        try:
            def cdp(mid: int, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
                ws.send_text(json.dumps({"id": mid, "method": method, "params": params}))
                while True:
                    msg = json.loads(ws.recv_text())
                    if msg.get("id") == mid:
                        return msg

            cdp(1, "Page.enable", {})
            cdp(2, "Runtime.enable", {})
            cdp(3, "Page.navigate", {"url": file_url})
            time.sleep(1.2)
            ev = cdp(4, "Runtime.evaluate", {"expression": TEST_JS_ASYNC, "awaitPromise": True, "returnByValue": True})
            val = json.loads(ev["result"]["result"]["value"])
            ver = subprocess.check_output([CHROME_BIN, "--version"], text=True).strip()
            val["browser"] = f"Linux {ver}"
            assert val["protocol"] == "file:" and val["pairCount"] == 16 and val["durA"] > 10 and val["durB"] > 10 and val["playedA"] and val["playedB"] and not val["jsErrors"], f"Chromium verification failed: {val}"
            return val
        finally:
            ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(udir, ignore_errors=True)


def verify_firefox_file_url(file_url: str) -> Dict[str, Any]:
    port = free_port()
    pdir = Path(tempfile.mkdtemp(prefix="ff_verify_"))
    # Allow programmatic .play() in headless mode without user click gesture
    (pdir / "user.js").write_text(
        'user_pref("media.autoplay.default", 0);\n'
        'user_pref("media.autoplay.blocking_policy", 0);\n'
        'user_pref("security.fileuri.strict_origin_policy", true);\n',
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [FIREFOX_BIN, "--headless", f"--remote-debugging-port={port}", "--profile", str(pdir), "about:blank"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "MOZ_HEADLESS": "1"},
    )
    try:
        # Wait for Firefox WebDriver BiDi socket to listen
        ready = False
        for _ in range(50):
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                s.close()
                ready = True
                break
            except Exception:
                time.sleep(0.25)
        assert ready, "Firefox BiDi port did not open"
        ws = SimpleWS("127.0.0.1", port, "/session", timeout=30.0)
        try:
            def bidi(mid: int, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
                ws.send_text(json.dumps({"id": mid, "method": method, "params": params}))
                while True:
                    msg = json.loads(ws.recv_text())
                    if msg.get("id") == mid:
                        return msg

            bidi(1, "session.new", {"capabilities": {}})
            tree = bidi(2, "browsingContext.getTree", {})
            ctx = tree["result"]["contexts"][0]["context"]
            bidi(3, "browsingContext.navigate", {"context": ctx, "url": file_url, "wait": "complete"})
            time.sleep(1.0)
            ev = bidi(4, "script.evaluate", {
                "expression": TEST_JS_ASYNC,
                "target": {"context": ctx},
                "awaitPromise": True,
                "resultOwnership": "none",
            })
            val = json.loads(ev["result"]["result"]["value"])
            ver = subprocess.check_output([FIREFOX_BIN, "--version"], text=True).strip()
            val["browser"] = f"Linux {ver}"
            assert val["protocol"] == "file:" and val["pairCount"] == 16 and val["durA"] > 10 and val["durB"] > 10 and val["playedA"] and val["playedB"] and not val["jsErrors"], f"Firefox verification failed: {val}"
            return val
        finally:
            ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(pdir, ignore_errors=True)


def write_one_page_readme(static_bytes: int, static_files: int) -> Path:
    """Crisp one-page README with the exact headline numbers a reader needs first."""
    readme = f"""# Errata: a piano model that makes human mistakes, and a seven test benchmark for expressive performance

## Deliverables Guide

**Compute spent:** `0.00` GPU hours (`$0.00` USD; `$4.00` workspace GPU budget untouched; 100% CPU).
**Frozen evaluation split:** (n)ASAP test split (`harness/asap_split_v1.json`, SHA256 `738e0d81...`, `n = 109` performances across `26` pieces; zero test-piece overlap across all training corpora).

## Headline Numbers at a Glance

| Evaluation Dimension | Best Model (Closing Pass) | Human Ceiling / Floor | Verdict |
| --- | ---: | ---: | --- |
| **Expressive Mean 20-Bin JSD** (`<= 0.119` gate) | **`0.1111`** (`86.0th` human pct; `0.1118` S2 v2) | `0.0499` original equal-pair; corrected matched floor `0.0591` | **PASS** |
| **Velocity / Duration / IOI / Pedal JSD** | `0.0408` / `0.1017` / `0.0966` / `0.2052` | `0.0263` / `0.0320` / `0.0259` / `0.1268` original; matched floors `0.0318` / `0.0400` / `0.0332` / `0.1313` | Dur val `0.073` PASS; test `0.102` & Ped `0.205` MISS |
| **Matched-Note Velocity `r` & Contour Dir.** | `0.2398` (`64.6%`) stoch / **`0.4801`** (`72.8%`) mean ODE | `0.6525` (`69.5%`) | **PASS (`>= 0.15`)**; i.i.d. noise halves `r` |
| **Counterfactual Emotion 4Q Survival** | `0.5192` -> `0.3125` `[.253,.378]` (full: `0.2933` `[.236,.358]`) | `0.2500` chance (`0.560` EMOPIA test) | **Mostly global vel/tempo (`-77%` after norm)** |
| **Dedicated Pedal Interval Head** | **IoU `0.6303`**; Start/End **`1.63 / 1.61` b**; JSD `0.2052` | IoU `0.7525` original (`0.6744` matched); `1.05 / 1.06` b; JSD `0.1268` original (`0.1313` matched) | **IoU PASS (`>= 0.50`)**; JSD MISS (`<= 0.16`) |
| **Stage 3 Performer Affect (Cost vs Benefit)** | Unfrozen: `0.410` ID / `-9.5 pp` F1 / `+0.034` JSD; Frozen: `0.180` ID / `-0.0005` JSD | `0.100` chance | **Not recommended** |
| **Stage 4 Unminimized Morsi (2024) Mistakes** | `wrong_octave 0.37%`, mix JSD **`0.0077`**, `mean_jsd 0.1112`, hard/easy `2.16x` | `wrong_octave 0.44%`; rate `43.1st` / rec `62.3rd` pct | **PASS (all realism tests)** |
| **Stage 5 Rejection-Based Self-Evolution** | `1,100` rejections, pairwise critic `0.694`, early-stop keeps R0 (`+0.38%..+1.05%` fgt) | n/a | **Negative result at this scale** |
| **Data Saturation (ASAP / +MAESTRO / +PC)** | `0.1102` / `0.1118` / `0.1130` mean JSD | n/a | **Saturated; remaining gap is representation** |
| **Blind Listening Study (`blind_ab_static.zip`)** | `37/37` verified 48 kHz Salamander audio (`-16.0 LUFS`, `-1 dBFS`), `0/30` live listeners | `50.22%` control balance | **Verified offline (`file://`) in Chrome + Firefox** |

## Package Contents

- `README.md` — this one-page summary.
- `report/symbolic-piano-performance-report.md` — full technical report (main 7-test table, Step 1 phrasing table, Step 2 counterfactual table, Step 3 pedal section, Step 4 cost-vs-benefit table, severity-ordered Limits, and `WHAT CHANGED`).
- `figures/` — Figures 1–7 in vector `.svg` and raster `.png` formats.
- `takes_wav/` — 5 verified 48 kHz stereo Salamander Grand Piano V3 WAV takes (`-16.0 LUFS`, `-1.0 dBFS` ceiling): 3 emotion renders of held-out Beethoven Op. 26 No. 2 (Q1 joyful, Q3 melancholic, Q2 stormy) + 2 Stage 4 Morsi-mistake renders (Chopin Op. 25 No. 10 & Beethoven Op. 31 No. 1).
- `blind_ab_static.zip` (`{static_bytes:,}` bytes / `{static_bytes / (1024*1024):.2f}` MB, `{static_files}` files) — self-contained static HTML study (`12` model-vs-human + `4` human-control pairs, opaque IDs `pair_01..16`, NO answer key inside). Unzip anywhere and open `index.html` directly over `file://` in any browser.
"""
    p = DELIVERABLES_DIR / "README.md"
    p.write_text(readme, encoding="utf-8")
    return p


def build_deliverables_zip(static_zip: Path, readme_path: Path) -> Tuple[Path, int, int]:
    deliv_zip = DELIVERABLES_DIR / "piano_performance_deliverables.zip"
    report_path = REPORTS_DIR / "symbolic-piano-performance-report.md"
    assert report_path.exists(), "Final report missing!"
    figs = sorted(list(FIGURES_DIR.glob("fig*.svg")) + list(FIGURES_DIR.glob("fig*.png")))
    wavs = sorted((OUTPUTS_DIR / "rendered_takes" / "audio").glob("take*.wav"))
    assert len(wavs) == 5, f"Expected 5 WAV takes, found {len(wavs)}"
    assert len(figs) >= 12, f"Expected >= 12 figure files (svg+png), found {len(figs)}"

    with zipfile.ZipFile(deliv_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(readme_path, arcname="README.md")
        zf.write(report_path, arcname="report/symbolic-piano-performance-report.md")
        for fg in figs:
            zf.write(fg, arcname=f"figures/{fg.name}")
        for wv in wavs:
            zf.write(wv, arcname=f"takes_wav/{wv.name}")
        zf.write(static_zip, arcname="blind_ab_static.zip")

    with zipfile.ZipFile(deliv_zip, "r") as zf:
        names = zf.namelist()
    for nm in names:
        assert "private_answer_key" not in nm.lower(), f"Answer key leaked into deliverables zip: {nm}"
    return deliv_zip, deliv_zip.stat().st_size, len(names)


async def main() -> None:
    t0 = time.time()
    manifest_sha, n_mh, n_hc = rebuild_hardened_static_site()
    static_zip, static_bytes, static_files = build_blind_ab_static_zip()
    print(f"Built {static_zip}: {static_bytes:,} bytes ({static_bytes/(1024*1024):.2f} MB), {static_files} files (0 answer-key files; manifest: {n_mh} model + {n_hc} control).")

    # Unzip blind_ab_static.zip into a completely plain folder with NO server and verify over file:/// on TWO browsers!
    vdir = Path(tempfile.mkdtemp(prefix="blind_ab_file_verify_"))
    try:
        with zipfile.ZipFile(static_zip, "r") as zf:
            zf.extractall(vdir)
        index_file = vdir / "blind_ab_static" / "index.html"
        assert index_file.exists(), "Unzipped index.html missing"
        file_url = f"file://{index_file}"
        print(f"Verifying unzipped static study over plain {file_url} (NO HTTP SERVER)...")

        chrome_res = verify_chromium_file_url(file_url)
        print("  [PASS] Browser 1:", json.dumps(chrome_res))
        firefox_res = verify_firefox_file_url(file_url)
        print("  [PASS] Browser 2:", json.dumps(firefox_res))
    finally:
        shutil.rmtree(vdir, ignore_errors=True)

    readme_path = write_one_page_readme(static_bytes, static_files)
    deliv_zip, deliv_bytes, deliv_files = build_deliverables_zip(static_zip, readme_path)
    print(f"Built {deliv_zip}: {deliv_bytes:,} bytes ({deliv_bytes/(1024*1024):.2f} MB), {deliv_files} files.")

    audit = {
        "wall_clock_sec": round(time.time() - t0, 1),
        "manifest_sha256": manifest_sha,
        "manifest_model_pairs": n_mh,
        "manifest_control_pairs": n_hc,
        "answer_key_excluded_verified": True,
        "blind_ab_static_zip": {
            "path": "deliverables/blind_ab_static.zip",
            "bytes": static_bytes,
            "mb": round(static_bytes / (1024 * 1024), 2),
            "file_count": static_files,
        },
        "deliverables_zip": {
            "path": "deliverables/piano_performance_deliverables.zip",
            "bytes": deliv_bytes,
            "mb": round(deliv_bytes / (1024 * 1024), 2),
            "file_count": deliv_files,
        },
        "browser_verifications": [chrome_res, firefox_res],
    }
    (OUTPUTS_DIR / "cpass_step6_packaging_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    tbl = qualia.table("cpass-step6-packaging", title="Closing Pass Step 6: Deliverables packaging audit and dual-browser file:// audio verification")
    rows = [
        {
            "artifact": "blind_ab_static.zip",
            "path": "deliverables/blind_ab_static.zip",
            "bytes": static_bytes,
            "mb": round(static_bytes / (1024 * 1024), 2),
            "file_count": static_files,
            "answer_key_excluded": True,
            "browser_1_file_url": f"{chrome_res['browser']} PASS (durA={chrome_res['durA']}s, durB={chrome_res['durB']}s)",
            "browser_2_file_url": f"{firefox_res['browser']} PASS (durA={firefox_res['durA']}s, durB={firefox_res['durB']}s)",
        },
        {
            "artifact": "piano_performance_deliverables.zip",
            "path": "deliverables/piano_performance_deliverables.zip",
            "bytes": deliv_bytes,
            "mb": round(deliv_bytes / (1024 * 1024), 2),
            "file_count": deliv_files,
            "answer_key_excluded": True,
            "browser_1_file_url": "contains verified blind_ab_static.zip",
            "browser_2_file_url": "contains report + 7 figs + 5 WAVs + README",
        },
    ]
    rec = await tbl.write(rows, row_ids=["blind_ab_static_zip", "deliverables_zip"])
    print("Recorded table:", rec)


if __name__ == "__main__":
    asyncio.run(main())
