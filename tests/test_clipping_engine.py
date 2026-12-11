"""Comprehensive verification tests for Clipping Engine."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.database import get_conn, init_db
from app.main import app
from app.media_engine import (
    _build_ass_subtitles,
    cut_clip,
    detect_audio_spikes,
    probe_local_video,
    render_variant,
    resolve_ffmpeg,
)
from app.workbook import sync_workbook
from app.workflows import (
    cancel_row,
    connect_account,
    create_source_row,
    retry_row,
    run_console_pipeline,
    schedule_post,
)


def _make_synthetic_video(out_mp4: Path, duration_sec: int = 8) -> Path:
    """Create a real 1280x720 MP4 with a loud audio burst at second 4 for real FFmpeg tests."""
    ffmpeg = resolve_ffmpeg()
    tmp_wav = out_mp4.with_suffix(".wav")
    sr = 16000
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = bytearray()
        for t in range(duration_sec * sr):
            sec = t / sr
            amp = 22000 if 3.5 <= sec <= 5.0 else 400
            val = int(amp * math.sin(2.0 * math.pi * 440.0 * sec))
            samples.extend(struct.pack("<h", val))
        wf.writeframes(bytes(samples))

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=1280x720:rate=30",
        "-i",
        str(tmp_wav),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tmp_wav.unlink(missing_ok=True)
    assert proc.returncode == 0, proc.stderr
    return out_mp4


def test_db_tokens_isolation_and_cancel_guard(tmp_path: Path):
    db = tmp_path / "test.db"
    init_db(db)

    acc = connect_account(
        platform="youtube",
        channel_name="GTA6 Clips",
        handle="@gta6clips",
        external_id="UC_TEST",
        token_json='{"token":"SECRET_TOKEN_123"}',
        refresh_token="SECRET_REFRESH",
        db_path=db,
    )
    assert "token_json" not in acc
    assert "refresh_token" not in acc

    with get_conn(db) as conn:
        tok = conn.execute("SELECT token_json FROM account_tokens WHERE account_id=?", (acc["account_id"],)).fetchone()
        assert "SECRET_TOKEN_123" in tok["token_json"]

    src = create_source_row("CAMP0001", "https://example.com/vid.mp4", run_probe=False, db_path=db)
    cancel_row("source", src["source_id"], db_path=db)
    with pytest.raises(RuntimeError, match="cancelled"):
        retry_row("source", src["source_id"], allow_cancelled=False, db_path=db)

    resumed = retry_row("source", src["source_id"], allow_cancelled=True, db_path=db)
    assert resumed["status"] == "new"


def test_workbook_nine_tabs_and_winner_formulas(tmp_path: Path):
    db = tmp_path / "wb.db"
    xlsx = tmp_path / "Clipping_Control.xlsx"
    init_db(db)

    # Insert minimal chain to verify Winners formula rows
    with get_conn(db) as conn:
        conn.execute(
            "INSERT INTO sources (source_id, campaign_id, source_url, status, added_at, updated_at) VALUES ('S0001','CAMP0001','https://x','done','2026-11-29T00:00:00Z','2026-11-29T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO clips (clip_id, source_id, campaign_id, start_sec, end_sec, duration_sec, hook, status, created_at, updated_at) VALUES ('C0001','S0001','CAMP0001',0,30,30,'Insane hook','cut','2026-11-29T00:00:00Z','2026-11-29T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO variants (variant_id, clip_id, source_id, recipe_id, status, created_at, updated_at) VALUES ('VAR0001','C0001','S0001','V1','rendered','2026-11-29T00:00:00Z','2026-11-29T00:00:00Z')"
        )
    acc = connect_account("youtube", "Chan", db_path=db)
    schedule_post("VAR0001", acc["account_id"], db_path=db)

    sync_workbook(db_path=db, workbook_path=xlsx)
    wb = load_workbook(str(xlsx), data_only=False)
    assert wb.sheetnames == ["Campaigns", "Sources", "Clips", "Variants", "Posts", "Accounts", "Recipes", "Config", "Winners"]
    winners_ws = wb["Winners"]
    assert winners_ws["A2"].value == "=Posts!A2"
    assert "WINNER" in str(winners_ws["J2"].value)


def test_ass_subtitle_styles_and_real_ffmpeg_pipeline(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.media_engine.SOURCES_DIR", tmp_path / "sources")
    monkeypatch.setattr("app.storage.SOURCES_DIR", tmp_path / "sources")
    monkeypatch.setattr("app.storage.CUTS_DIR", tmp_path / "cuts")
    monkeypatch.setattr("app.storage.VARIANTS_DIR", tmp_path / "variants")
    # Verify ASS builder generates all 5 caption styles cleanly
    words = [
        {"word": "Nobody", "start": 10.0, "end": 10.4},
        {"word": "talks", "start": 10.4, "end": 10.8},
        {"word": "about", "start": 10.8, "end": 11.2},
        {"word": "this", "start": 11.2, "end": 11.6},
        {"word": "secret!", "start": 11.6, "end": 12.2},
    ]
    for style in ("bold", "oneword", "kinetic", "invert", "headline"):
        ass = _build_ass_subtitles(
            words,
            clip_start=10.0,
            clip_duration=6.0,
            recipe={"caption_style": style, "caption_position": "bottom", "text_colour": "white", "top_text": "on"},
            top_text="GTA 6 SECRET FOUND",
        )
        assert "Dialogue:" in ass
        assert "TopHook" in ass

    # Real FFmpeg synthetic video + W1->W4 pipeline with mocked Gemini/Groq API calls
    db = tmp_path / "pipe.db"
    init_db(db)
    synth_mp4 = _make_synthetic_video(tmp_path / "input.mp4", duration_sec=14)
    src = create_source_row("CAMP0001", str(synth_mp4), run_probe=True, db_path=db)

    fake_tx = {
        "provider": "groq",
        "model": "whisper-large-v3-turbo",
        "text": "Nobody talks about this insane GTA 6 secret you must see right now!",
        "duration": 14.0,
        "segments": [
            {"start": 1.0, "end": 12.5, "text": "Nobody talks about this insane GTA 6 secret you must see right now!"}
        ],
        "words": [
            {"word": "Nobody", "start": 1.0, "end": 1.8},
            {"word": "talks", "start": 1.8, "end": 2.6},
            {"word": "about", "start": 2.6, "end": 3.4},
            {"word": "this", "start": 3.4, "end": 4.2},
            {"word": "insane", "start": 4.2, "end": 5.2},
            {"word": "GTA6", "start": 5.2, "end": 6.5},
            {"word": "secret", "start": 6.5, "end": 8.0},
            {"word": "right", "start": 8.0, "end": 10.0},
            {"word": "now!", "start": 10.0, "end": 12.0},
        ],
    }

    def fake_generate_json(prompt: str, **kwargs):
        if "TIMESTAMPED TRANSCRIPT" in prompt:
            return {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "data": [
                    {
                        "start_sec": 1.0,
                        "end_sec": 12.0,
                        "hook": "Nobody talks about this GTA 6 secret",
                        "reason": "Strong hook + audio burst",
                        "score": 92,
                        "category": "emotional_spike",
                    }
                ],
            }
        return {
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "data": [
                {"recipe_id": "V1", "top_text": "GTA 6 SECRET", "caption": "Insane detail!", "hashtags": "#GTA6 #shorts"},
                {"recipe_id": "V2", "top_text": "WATCH THIS", "caption": "Did you catch this?", "hashtags": "#GTA6 #reels"},
                {"recipe_id": "V3", "top_text": "WAIT FOR IT", "caption": "Unreal physics", "hashtags": "#GTA6 #gaming"},
            ],
        }

    with patch("app.workflows.transcribe_audio", return_value=fake_tx), patch("app.workflows.generate_json", side_effect=fake_generate_json):
        res = run_console_pipeline(src["source_id"], db_path=db)

    assert res["status"] == "done"
    assert res["w1"]["clips_found"] == 1
    assert res["w3"]["created"] == 3
    assert res["w4"]["rendered"] == 3

    # Verify all 3 rendered variants are true 1080x1920 vertical MP4s and audio spike detector worked
    with get_conn(db) as conn:
        src_row = conn.execute("SELECT audio_spikes_json FROM sources WHERE source_id=?", (src["source_id"],)).fetchone()
        spikes = json.loads(src_row["audio_spikes_json"])
        assert len(spikes) >= 1
        vars_rows = conn.execute("SELECT local_path, status FROM variants WHERE source_id=?", (src["source_id"],)).fetchall()
        for vr in vars_rows:
            assert vr["status"] == "rendered"
            p = Path(vr["local_path"])
            assert p.exists()
            info = probe_local_video(p)
            assert (info["width"], info["height"]) == (1080, 1920)

    # Also test crop framing explicitly (V5)
    cut_path = Path(res["w2"]["results"][0]["drive_link"].replace("/media/", "data/"))
    with get_conn(db) as conn:
        clip_row = conn.execute("SELECT local_path FROM clips WHERE source_id=?", (src["source_id"],)).fetchone()
        cut_mp4 = Path(clip_row["local_path"])
    crop_out = tmp_path / "v5_crop.mp4"
    render_variant(
        cut_mp4,
        {"framing": "crop", "caption_style": "headline", "caption_position": "top", "text_colour": "white", "top_text": "on"},
        fake_tx["words"],
        clip_start=1.0,
        clip_duration=11.0,
        top_text="CROP TEST",
        out_path=crop_out,
    )
    crop_info = probe_local_video(crop_out)
    assert (crop_info["width"], crop_info["height"]) == (1080, 1920)


def test_fastapi_console_endpoints():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["ffmpeg_ok"] is True

        d = client.get("/api/dashboard")
        assert d.status_code == 200
        assert "counts" in d.json()

        r = client.get("/api/recipes")
        assert r.status_code == 200
        assert len(r.json()) >= 5

        wb = client.get("/api/workbook/download")
        assert wb.status_code == 200
        assert len(wb.content) > 2000

        ui = client.get("/")
        assert ui.status_code == 200
        assert "Clipping Engine" in ui.text
