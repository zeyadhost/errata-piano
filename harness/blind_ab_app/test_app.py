"""Automated end-to-end tests for Blind Human A/B Forced-Choice web form."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from harness.blind_ab_app.app import MIN_LISTENERS, create_app, summarize_responses


def test_blind_ab_workflow_and_protocol(tmp_path: Path) -> None:
    manifest = tmp_path / "pairs.json"
    db = tmp_path / "votes.sqlite3"
    manifest.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "pair_id": "mvh_01",
                        "pair_type": "model_vs_human",
                        "piece_label": "Test Piece 1",
                        "model_events": [{"pitch": 60, "onset": 0.0, "offset": 0.4, "velocity": 72}],
                        "human_events": [{"pitch": 60, "onset": 0.01, "offset": 0.42, "velocity": 76}],
                    },
                    {
                        "pair_id": "ctrl_01",
                        "pair_type": "human_control",
                        "piece_label": "Control Piece 1",
                        "model_events": [{"pitch": 62, "onset": 0.0, "offset": 0.4, "velocity": 74}],
                        "human_events": [{"pitch": 62, "onset": 0.02, "offset": 0.39, "velocity": 71}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    app = create_app(manifest_path=manifest, db_path=db)
    client = TestClient(app)

    # Initial status with 0 votes must report PENDING_HUMAN_COLLECTION
    s0 = client.get("/api/summary").json()
    assert s0["status"] == "PENDING_HUMAN_COLLECTION"
    assert s0["min_listeners_required"] == MIN_LISTENERS
    assert s0["meets_minimum_listeners"] is False

    # HTML form renders properly
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "Forced Choice" in r_html.text

    # Fetch blinded trial: response must NOT expose a_is_model OR pair_type
    trial = client.get("/api/trial", params={"listener_id": "listener_test_01", "pair_index": 0}).json()
    assert "a_is_model" not in trial
    assert "pair_type" not in trial
    assert "option_a" in trial and "option_b" in trial
    token = trial["session_token"]

    # Submit forced-choice vote on model-vs-human pair
    r_vote = client.post(
        "/api/vote",
        json={
            "listener_id": "listener_test_01",
            "session_token": token,
            "pair_id": "mvh_01",
            "choice": "A",
            "confidence": 4,
            "heard_a_ms": 1500,
            "heard_b_ms": 1600,
        },
    )
    assert r_vote.status_code == 200
    assert r_vote.json()["recorded"] is True

    # Submit forced-choice vote on human-control pair
    trial_c = client.get("/api/trial", params={"listener_id": "listener_test_01", "pair_index": 1}).json()
    assert "pair_type" not in trial_c
    r_vote_c = client.post(
        "/api/vote",
        json={
            "listener_id": "listener_test_01",
            "session_token": trial_c["session_token"],
            "pair_id": "ctrl_01",
            "choice": "B",
            "confidence": 3,
        },
    )
    assert r_vote_c.status_code == 200

    # Duplicate vote by same listener on same pair must be rejected (409)
    r_dup = client.post(
        "/api/vote",
        json={
            "listener_id": "listener_test_01",
            "session_token": token,
            "pair_id": "mvh_01",
            "choice": "B",
            "confidence": 3,
        },
    )
    assert r_dup.status_code == 409

    # Summary tracks model_vs_human and human_control separately, and flags <30 listeners
    s1 = summarize_responses(db)
    assert s1["unique_listeners"] == 1
    assert s1["model_vs_human_votes"] == 1
    assert s1["human_control_votes"] == 1
    assert s1["meets_minimum_listeners"] is False
    assert s1["status"] == "INSUFFICIENT_LISTENERS"
