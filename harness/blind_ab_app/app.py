"""Blind Human A/B Forced-Choice Evaluation Web App (Harness Test 3).

Serves paired (Model vs Human) MIDI excerpts with randomized A/B blinding,
in-browser WebAudio piano synthesis from MIDI events (no audio files generated),
SQLite forced-choice response persistence, minimum 30-listener protocol tracking,
and binomial statistical summary endpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from scipy import stats

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "pairs_manifest.json"
DEFAULT_DB = Path(__file__).resolve().parent / "responses.sqlite3"
MIN_LISTENERS = 30


class VoteSubmission(BaseModel):
    listener_id: str = Field(..., min_length=3, max_length=128)
    session_token: str = Field(..., min_length=8, max_length=128)
    pair_id: str = Field(..., min_length=1, max_length=128)
    choice: str = Field(..., pattern="^(A|B)$")
    confidence: int = Field(default=3, ge=1, le=5)
    heard_a_ms: int = Field(default=0, ge=0)
    heard_b_ms: int = Field(default=0, ge=0)
    notes: str = Field(default="", max_length=500)


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_token TEXT PRIMARY KEY,
                listener_id TEXT NOT NULL,
                pair_id TEXT NOT NULL,
                pair_type TEXT NOT NULL DEFAULT 'model_vs_human',
                a_is_model INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS votes (
                vote_id TEXT PRIMARY KEY,
                listener_id TEXT NOT NULL,
                session_token TEXT NOT NULL,
                pair_id TEXT NOT NULL,
                pair_type TEXT NOT NULL DEFAULT 'model_vs_human',
                choice TEXT NOT NULL,
                chose_model INTEGER NOT NULL,
                confidence INTEGER NOT NULL,
                heard_a_ms INTEGER NOT NULL,
                heard_b_ms INTEGER NOT NULL,
                notes TEXT,
                created_at REAL NOT NULL,
                UNIQUE(listener_id, pair_id)
            )
            """
        )
        conn.commit()


def create_app(
    manifest_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> FastAPI:
    m_path = Path(manifest_path or os.environ.get("BLIND_AB_MANIFEST", str(DEFAULT_MANIFEST)))
    d_path = Path(db_path or os.environ.get("BLIND_AB_DB", str(DEFAULT_DB)))
    _init_db(d_path)

    app = FastAPI(
        title="Symbolic Piano Blind A/B Listening Test",
        version="1.0.0",
    )

    def load_pairs() -> List[Dict[str, Any]]:
        if not m_path.exists():
            return []
        with open(m_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("pairs", [])

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "pairs_loaded": len(load_pairs()), "min_listeners": MIN_LISTENERS}

    @app.get("/api/trial")
    def get_trial(listener_id: str, pair_index: int = 0) -> Dict[str, Any]:
        pairs = load_pairs()
        if not pairs:
            raise HTTPException(status_code=404, detail="No blind A/B pairs configured yet.")
        if pair_index < 0 or pair_index >= len(pairs):
            raise HTTPException(status_code=400, detail=f"pair_index out of range [0, {len(pairs)-1}]")
        pair = pairs[pair_index]
        # Deterministic-per-(listener,pair) cryptographically-hashed blinding bit
        h = hashlib.sha256(f"{listener_id}:{pair['pair_id']}:blind-v1".encode("utf-8")).digest()
        a_is_model = int(h[0] & 1)
        token = uuid.uuid4().hex
        pair_type = str(pair.get("pair_type", "model_vs_human"))
        with sqlite3.connect(str(d_path)) as conn:
            conn.execute(
                "INSERT INTO sessions (session_token, listener_id, pair_id, pair_type, a_is_model, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (token, listener_id, pair["pair_id"], pair_type, a_is_model, time.time()),
            )
            conn.commit()
        model_events = pair["model_events"]
        human_events = pair["human_events"]
        return {
            "session_token": token,
            "pair_id": pair["pair_id"],
            "piece_label": pair.get("piece_label", pair["pair_id"]),
            "total_pairs": len(pairs),
            "pair_index": pair_index,
            "option_a": model_events if a_is_model else human_events,
            "option_b": human_events if a_is_model else model_events,
            # Blinding strictly hides which option is model vs human
        }

    @app.post("/api/vote")
    def submit_vote(vote: VoteSubmission) -> Dict[str, Any]:
        with sqlite3.connect(str(d_path)) as conn:
            row = conn.execute(
                "SELECT listener_id, pair_id, pair_type, a_is_model FROM sessions WHERE session_token = ?",
                (vote.session_token,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=400, detail="Invalid session_token.")
            s_listener, s_pair, s_ptype, a_is_model = row
            if s_listener != vote.listener_id or s_pair != vote.pair_id:
                raise HTTPException(status_code=400, detail="Session token mismatch.")
            chose_model = 1 if ((vote.choice == "A" and a_is_model == 1) or (vote.choice == "B" and a_is_model == 0)) else 0
            try:
                conn.execute(
                    """
                    INSERT INTO votes
                    (vote_id, listener_id, session_token, pair_id, pair_type, choice, chose_model, confidence, heard_a_ms, heard_b_ms, notes, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        vote.listener_id,
                        vote.session_token,
                        vote.pair_id,
                        s_ptype,
                        vote.choice,
                        chose_model,
                        vote.confidence,
                        vote.heard_a_ms,
                        vote.heard_b_ms,
                        vote.notes,
                        time.time(),
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError:
                raise HTTPException(status_code=409, detail="Listener already voted on this pair.")
        return {"recorded": True, "pair_id": vote.pair_id}

    @app.get("/api/summary")
    def get_summary() -> Dict[str, Any]:
        return summarize_responses(d_path)

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> str:
        return INDEX_HTML

    return app


def summarize_responses(db_path: Path) -> Dict[str, Any]:
    """Compute rigorous blind forced-choice statistics from SQLite votes."""
    if not db_path.exists():
        return {
            "status": "PENDING_HUMAN_COLLECTION",
            "min_listeners_required": MIN_LISTENERS,
            "unique_listeners": 0,
            "total_votes": 0,
            "model_win_rate": None,
            "wilson_ci_95": None,
            "binomial_p_value_vs_50pct": None,
            "meets_minimum_listeners": False,
        }
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("SELECT listener_id, pair_type, chose_model, confidence FROM votes").fetchall()
    total = len(rows)
    listeners = len({r[0] for r in rows})
    if total == 0:
        return {
            "status": "PENDING_HUMAN_COLLECTION",
            "min_listeners_required": MIN_LISTENERS,
            "unique_listeners": 0,
            "total_votes": 0,
            "model_vs_human_votes": 0,
            "human_control_votes": 0,
            "model_win_rate": None,
            "wilson_ci_95": None,
            "binomial_p_value_vs_50pct": None,
            "human_control_rate": None,
            "human_control_ci_95": None,
            "meets_minimum_listeners": False,
        }

    def _stats(sub_rows):
        n = len(sub_rows)
        if n == 0:
            return None, None, None
        wins = sum(int(r[2]) for r in sub_rows)
        p_hat = wins / n
        z = 1.959963984540054
        denom = 1.0 + z * z / n
        center = (p_hat + z * z / (2 * n)) / denom
        half = z * ((p_hat * (1 - p_hat) + z * z / (4 * n)) / n) ** 0.5 / denom
        pval = float(stats.binomtest(wins, n, p=0.5, alternative="two-sided").pvalue)
        return round(p_hat, 4), [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)], round(pval, 6)

    mvh_rows = [r for r in rows if r[1] == "model_vs_human"]
    ctrl_rows = [r for r in rows if r[1] == "human_control"]
    mvh_rate, mvh_ci, mvh_p = _stats(mvh_rows)
    ctrl_rate, ctrl_ci, ctrl_p = _stats(ctrl_rows)
    meets = listeners >= MIN_LISTENERS
    return {
        "status": "COMPLETE" if meets else "INSUFFICIENT_LISTENERS",
        "min_listeners_required": MIN_LISTENERS,
        "unique_listeners": listeners,
        "total_votes": total,
        "model_vs_human_votes": len(mvh_rows),
        "human_control_votes": len(ctrl_rows),
        "model_win_rate": mvh_rate,
        "wilson_ci_95": mvh_ci,
        "binomial_p_value_vs_50pct": mvh_p,
        "human_control_rate": ctrl_rate,
        "human_control_ci_95": ctrl_ci,
        "human_control_p_value_vs_50pct": ctrl_p,
        "meets_minimum_listeners": meets,
    }


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Blind Piano Performance A/B Test (Forced Choice)</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #1b2430; background: #f8fafc; }
  .card { background: #fff; border: 1px solid #d9e2ec; border-radius: 10px; padding: 1.5rem; margin-bottom: 1.25rem; }
  h1 { font-size: 1.45rem; margin-top: 0; }
  .row { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
  button { padding: 0.65rem 1.2rem; border-radius: 7px; border: 1px solid #334e68; background: #102a43; color: #fff; cursor: pointer; font-weight: 600; }
  button.secondary { background: #fff; color: #102a43; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  input[type=text], select { padding: 0.5rem; border: 1px solid #bcccdc; border-radius: 6px; width: 240px; }
  .status { font-size: 0.92rem; color: #486581; margin-top: 0.5rem; }
  .pill { display: inline-block; background: #e6fffa; color: #234e52; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }
</style>
</head>
<body>
<div class="card">
  <h1>Blind Piano Performance A/B Evaluation</h1>
  <p>Listen to both Performance A and Performance B of the same musical excerpt (rendered client-side directly from MIDI events via WebAudio). Choose which performance sounds more like a human pianist. Order is cryptographically randomized per participant and excerpt. Target sample: minimum 30 unique listeners.</p>
  <div class="row">
    <input id="listenerId" type="text" placeholder="Participant ID (e.g. L-001)" />
    <button onclick="startTest()">Start / Load Pair</button>
    <span id="progress" class="pill">Not started</span>
  </div>
</div>

<div id="trialCard" class="card" style="display:none;">
  <h2 id="pieceTitle">Excerpt</h2>
  <div class="row">
    <button class="secondary" onclick="playOption('A')">Play Performance A</button>
    <button class="secondary" onclick="playOption('B')">Play Performance B</button>
    <button class="secondary" onclick="stopPlayback()">Stop</button>
  </div>
  <div id="playStatus" class="status">Listen to both A and B before submitting your forced choice.</div>
  <hr />
  <div class="row">
    <label><input type="radio" name="choice" value="A" /> Performance A</label>
    <label><input type="radio" name="choice" value="B" /> Performance B</label>
    <label>Confidence (1-5):
      <select id="confidence">
        <option value="1">1 (Guess)</option>
        <option value="2">2</option>
        <option value="3" selected>3</option>
        <option value="4">4</option>
        <option value="5">5 (Certain)</option>
      </select>
    </label>
  </div>
  <div class="row">
    <button id="submitBtn" onclick="submitVote()">Submit Forced Choice</button>
  </div>
  <div id="voteMsg" class="status"></div>
</div>

<script>
let audioCtx = null;
let activeNodes = [];
let currentTrial = null;
let pairIdx = 0;
let heardMs = {A: 0, B: 0};

function midiToFreq(m) { return 440.0 * Math.pow(2, (m - 69) / 12.0); }

function stopPlayback() {
  for (const n of activeNodes) { try { n.stop(); } catch (e) {} }
  activeNodes = [];
}

function playOption(label) {
  if (!currentTrial) return;
  stopPlayback();
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const events = label === 'A' ? currentTrial.option_a : currentTrial.option_b;
  const t0 = audioCtx.currentTime + 0.05;
  let maxEnd = 0;
  for (const ev of events) {
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(midiToFreq(ev.pitch), t0 + ev.onset);
    const amp = Math.max(0.01, (ev.velocity / 127.0) * 0.16);
    const dur = Math.max(0.05, ev.offset - ev.onset);
    gain.gain.setValueAtTime(0.0001, t0 + ev.onset);
    gain.gain.exponentialRampToValueAtTime(amp, t0 + ev.onset + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + ev.onset + dur + 0.08);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(t0 + ev.onset);
    osc.stop(t0 + ev.onset + dur + 0.1);
    activeNodes.push(osc);
    if (ev.offset > maxEnd) maxEnd = ev.offset;
  }
  heardMs[label] += Math.round(maxEnd * 1000);
  document.getElementById('playStatus').textContent = `Playing Performance ${label} (${events.length} MIDI notes, ${maxEnd.toFixed(1)}s)...`;
}

async function loadPair(idx) {
  const lid = document.getElementById('listenerId').value.trim();
  const res = await fetch(`/api/trial?listener_id=${encodeURIComponent(lid)}&pair_index=${idx}`);
  if (!res.ok) {
    document.getElementById('voteMsg').textContent = 'All pairs completed or unavailable.';
    return;
  }
  currentTrial = await res.json();
  heardMs = {A: 0, B: 0};
  document.getElementById('trialCard').style.display = 'block';
  document.getElementById('pieceTitle').textContent = `Excerpt ${currentTrial.pair_index + 1} / ${currentTrial.total_pairs}: ${currentTrial.piece_label}`;
  document.getElementById('progress').textContent = `Pair ${currentTrial.pair_index + 1} of ${currentTrial.total_pairs}`;
  document.getElementById('voteMsg').textContent = '';
  document.querySelectorAll('input[name="choice"]').forEach(el => el.checked = false);
}

function startTest() {
  const lid = document.getElementById('listenerId').value.trim();
  if (lid.length < 3) { alert('Enter a participant ID (>= 3 chars).'); return; }
  pairIdx = 0;
  loadPair(pairIdx);
}

async function submitVote() {
  const checked = document.querySelector('input[name="choice"]:checked');
  if (!checked) { alert('Forced choice required: select A or B.'); return; }
  stopPlayback();
  const lid = document.getElementById('listenerId').value.trim();
  const payload = {
    listener_id: lid,
    session_token: currentTrial.session_token,
    pair_id: currentTrial.pair_id,
    choice: checked.value,
    confidence: parseInt(document.getElementById('confidence').value, 10),
    heard_a_ms: heardMs.A,
    heard_b_ms: heardMs.B,
  };
  const res = await fetch('/api/vote', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    pairIdx += 1;
    if (pairIdx < currentTrial.total_pairs) {
      loadPair(pairIdx);
    } else {
      document.getElementById('voteMsg').textContent = 'Thank you — all blind A/B pairs completed and recorded.';
      document.getElementById('progress').textContent = 'Completed';
    }
  } else {
    const err = await res.json();
    document.getElementById('voteMsg').textContent = `Error: ${err.detail}`;
  }
}
</script>
</body>
</html>
"""

app = create_app()
