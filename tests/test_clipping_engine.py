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
    assert res["w3"]["created"] == 4  # V1, V2, V3 + V6 streamer stack
    assert res["w4"]["rendered"] == 4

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


def test_stack_streamer_layout_split_captions_and_ordered_names(tmp_path):
    """V6: streamer facecam on top, gameplay below, two-tone caption on the seam, ordered filenames."""
    from app.storage import slugify, variant_filename

    src = _make_synthetic_video(tmp_path / "stream.mp4", duration_sec=6)
    words = [
        {"word": "Yeah", "start": 0.5, "end": 0.8},
        {"word": "there", "start": 0.8, "end": 1.1},
        {"word": "you", "start": 1.1, "end": 1.3},
        {"word": "go", "start": 1.3, "end": 1.5},
        {"word": "bro", "start": 1.5, "end": 1.9},
    ]
    recipe = {
        "framing": "stack",
        "caption_style": "split",
        "caption_position": "middle",
        "text_colour": "white",
        "top_text": "off",
    }

    ass = _build_ass_subtitles(words, 0.0, 6.0, recipe, "")
    assert "Style: Split,Montserrat ExtraBold" in ass
    assert "\\pos(540,960)" in ass  # caption sits exactly on the streamer/gameplay seam
    # Reference split (2 white + 3 cyan) with the spoken word popping in yellow: one event per word per layer.
    assert ass.count(",Split,,") == 10
    assert "{\\c&H0000E5FF&\\fscx118\\fscy118\\t(0,90,\\fscx100\\fscy100)}YEAH{\\fscx100\\fscy100} {\\c&H00FFFFFF&}THERE {\\c&H00FFE500&}YOU" in ass
    assert "{\\c&H00FFFFFF&}YEAH {\\c&H00FFFFFF&}THERE {\\c&H00FFE500&}YOU {\\c&H00FFE500&}GO {\\c&H0000E5FF&" in ass
    assert "Dialogue: 1,0:00:01.50,0:00:01.90,Split" in ass  # "BRO" highlight starts exactly when it is spoken
    assert "\\blur12" in ass  # glow layer behind the crisp text

    # Webcam crop: head-and-shoulders box with the panel aspect, clamped inside a 1920x1080 frame.
    from app.media_engine import _facecam_box

    box = _facecam_box(1800, 120, 100, 1920, 1080)  # face in the top-right corner
    assert box == (1620, 8, 300, 266)

    # Border snap: a static webcam rectangle over a changing "game" is found and the crop fits inside it.
    import numpy as np

    from app.media_engine import _snap_to_overlay

    rng = np.random.default_rng(0)
    frames = np.stack([np.full((540, 960), rng.uniform(130, 255), dtype=np.float32) for _ in range(8)])
    frames[:, 20:220, 700:900] = 80  # webcam overlay: same pixels every sample
    default = _facecam_box(800, 110, 60, 960, 540)
    assert _snap_to_overlay(frames, 800, 110, 60, default) == (706, 39, 188, 167)  # inside the border, minus its frame
    flat = np.full((8, 540, 960), 100, dtype=np.float32)
    assert _snap_to_overlay(flat, 800, 110, 60, default) == default  # no border -> keep default box

    # Synthetic clip has no face -> stack falls back to the blur layout, still a valid 9:16 file.
    out = tmp_path / "stack_fallback.mp4"
    render_variant(src, recipe, words, 0.0, 6.0, "", out, use_gemini_vision=False)
    info = probe_local_video(out)
    assert (info["width"], info["height"]) == (1080, 1920)

    # With a webcam found, the real stack filter (webcam crop + zoomed gameplay) renders a 1080x1920 file.
    import app.media_engine as me

    with patch.object(me, "detect_facecam", return_value=(860, 0, 420, 373)):
        stacked = tmp_path / "stack_real.mp4"
        render_variant(src, recipe, words, 0.0, 6.0, "", stacked, use_gemini_vision=False)
    assert (probe_local_video(stacked)["width"], probe_local_video(stacked)["height"]) == (1080, 1920)

    assert slugify("Yeah there, you go BRO!!") == "yeah-there-you-go-bro"
    assert variant_filename("S0001", 1, "V6", "stack", "Yeah there you go bro") == "S0001_clip01_V6-stack_yeah-there-you-go-bro.mp4"
    names = sorted(variant_filename("S0001", n, "V6", "stack", "hook") for n in (10, 2, 1))
    assert names == [
        "S0001_clip01_V6-stack_hook.mp4",
        "S0001_clip02_V6-stack_hook.mp4",
        "S0001_clip10_V6-stack_hook.mp4",
    ]


def test_ytdlp_uses_user_cookies_when_configured(monkeypatch):
    """YouTube bot check fix: yt-dlp gets the user's own signed-in session from .env settings."""
    import app.media_engine as me

    monkeypatch.setattr(me, "load_env_dict", lambda: {})
    assert "cookiefile" not in me._ytdlp_base_opts() and "cookiesfrombrowser" not in me._ytdlp_base_opts()
    monkeypatch.setattr(me, "load_env_dict", lambda: {"YTDLP_COOKIES_FROM_BROWSER": " Firefox "})
    assert me._ytdlp_base_opts()["cookiesfrombrowser"] == ("firefox",)
    monkeypatch.setattr(me, "load_env_dict", lambda: {"YTDLP_COOKIES_FILE": "C:/c.txt", "YTDLP_COOKIES_FROM_BROWSER": "firefox"})
    opts = me._ytdlp_base_opts()
    assert opts["cookiefile"] == "C:/c.txt" and "cookiesfrombrowser" not in opts  # file wins


def test_milestone1_tracking_smooth_pan_and_vision_layout(tmp_path):
    """Milestone 1: cut-aware pan, pan crop expr, Gemini layout classifier, and podcast full-frame render."""
    import numpy as np
    import app.vision_tracker as vt

    # Cut-aware smoother: snaps immediately on cut index (2), holds inside deadband (1), glides (3)
    smoothed = vt.smooth_camera_path([0.20, 0.22, 0.80, 0.50], cuts=[2], deadband=0.05, alpha=0.5)
    assert smoothed[0] == 0.20 and smoothed[1] == 0.20
    assert smoothed[2] == 0.80  # instant snap on hard cut
    assert abs(smoothed[3] - 0.65) < 1e-6  # smooth glide

    expr = vt.build_pan_crop_expr([(0.0, 0.2), (2.0, 0.8), (4.0, 0.8)], crop_w=608, src_w=1920)
    assert expr.startswith("if(lt(t,") and "0.0" not in expr[:5] or "lt(t,2.00)" in expr

    # Mock Gemini Vision returning podcast_two_shot -> classify_clip_layout selects podcast_two_shot
    src = _make_synthetic_video(tmp_path / "pod.mp4", duration_sec=4)
    with patch("app.vision_tracker.get_api_keys", return_value={"gemini_api_key": "test-key", "groq_api_key": ""}), patch(
        "app.vision_tracker.call_gemini_vision_json",
        return_value=({"layout_type": "podcast_two_shot", "webcam_box": None, "exclude_zones": []}, "gemini-test"),
    ):
        layout = vt.classify_clip_layout(src, use_gemini=True)
    assert layout["layout_type"] == "podcast_two_shot"
    assert layout["webcam_box"] is None

    # Render stack recipe when layout is podcast_two_shot -> routes to full-frame 1080x1920 tracked crop
    out = tmp_path / "podcast_auto.mp4"
    with patch("app.media_engine.classify_clip_layout", return_value=layout):
        render_variant(
            src,
            {"framing": "stack", "caption_style": "split", "caption_position": "middle", "text_colour": "white", "top_text": "off"},
            [{"word": "Podcast", "start": 0.3, "end": 0.9}, {"word": "clip", "start": 1.0, "end": 1.6}],
            clip_start=0.0,
            clip_duration=4.0,
            top_text="",
            out_path=out,
        )
    info = probe_local_video(out)
    assert (info["width"], info["height"]) == (1080, 1920)

    # Confirm detect_yolo_objects runs cleanly with exclude_box filter when model is loaded
    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    assert isinstance(vt.detect_yolo_objects(dummy, exclude_box=(0, 0, 100, 100)), list)


def test_milestone2_pro_polish_dead_air_spikes_and_branding(tmp_path):
    """Milestone 2: bundled Montserrat font, safe zones, dead-air jump cuts, spike zoom, accent & logo."""
    from app.media_engine import (
        FONT_FILE,
        PRO_FONT_NAME,
        _hex_to_ass,
        build_spike_zoom_expr,
        compute_speech_segments,
        remap_timestamp,
        tighten_dead_air,
    )

    assert FONT_FILE.exists()
    assert _hex_to_ass("#FF3366") == "&H006633FF"

    words = [
        {"word": "First", "start": 0.2, "end": 0.6},
        {"word": "part.", "start": 0.6, "end": 1.0},
        {"word": "Second", "start": 3.0, "end": 3.5},
        {"word": "part.", "start": 3.5, "end": 4.0},
    ]
    segs, remapped, saved = compute_speech_segments(words, clip_start=0.0, clip_duration=5.0)
    assert len(segs) == 2 and saved >= 1.5
    assert remap_timestamp(3.2, segs) < 1.5

    ass = _build_ass_subtitles(
        words,
        0.0,
        5.0,
        {"caption_style": "split", "caption_position": "bottom", "text_colour": "white", "top_text": "on"},
        "HOOK",
        accent_colour="#FF3366",
    )
    assert PRO_FONT_NAME in ass
    assert "&H006633FF" in ass
    assert ",80,140,420,1" in ass  # safe zone margins

    z_expr = build_spike_zoom_expr([1.2, 6.0])
    assert "between(t," in z_expr

    # Create a tiny valid PNG logo and render with dead-air cut + spike zoom + logo overlay
    import cv2
    import numpy as np

    logo = tmp_path / "brand.png"
    cv2.imwrite(str(logo), np.full((64, 64, 4), 255, dtype=np.uint8))

    src = _make_synthetic_video(tmp_path / "polish_src.mp4", duration_sec=5)
    tight = tmp_path / "tight.mp4"
    tighten_dead_air(src, segs, tight)
    assert probe_local_video(tight)["duration_sec"] < 3.5

    out = tmp_path / "polished.mp4"
    render_variant(
        src,
        {"framing": "blur", "caption_style": "split", "caption_position": "bottom", "text_colour": "white", "top_text": "on"},
        words,
        clip_start=0.0,
        clip_duration=5.0,
        top_text="PRO CLIP",
        out_path=out,
        campaign={"accent_colour": "#FF3366", "logo_path": str(logo)},
        audio_spikes=[0.5, 3.3],
        remove_dead_air=True,
        use_gemini_vision=False,
    )
    info = probe_local_video(out)
    assert (info["width"], info["height"]) == (1080, 1920)
    assert info["duration_sec"] < 4.2  # dead air actually removed


def test_milestone3_chunked_w1_brain_and_sentence_snap():
    """Milestone 3: overlapping transcript chunks (>28k chars), sentence snapping, weighted score & dedupe."""
    from app.workflows import _chunk_transcript_segments, _score_and_dedupe_clips, _snap_to_words

    # Build a 50,000+ char multi-hour synthetic transcript
    long_segs = [
        {"start": i * 10.0, "end": i * 10.0 + 9.0, "text": f"Segment {i}: " + ("word " * 30)}
        for i in range(320)
    ]
    chunks = _chunk_transcript_segments(long_segs, max_chars=18000, overlap_sec=90.0)
    assert len(chunks) >= 3
    assert chunks[0][0]["start"] == 0.0
    assert chunks[-1][-1]["end"] == long_segs[-1]["end"]
    # Verify overlap between chunk 0 end and chunk 1 start
    assert chunks[1][0]["start"] <= chunks[0][-1]["end"] - 70.0

    # Sentence-boundary snapping
    words = [
        {"word": "Intro", "start": 0.0, "end": 0.5},
        {"word": "done.", "start": 0.5, "end": 1.0},
        {"word": "Here", "start": 1.2, "end": 1.6},
        {"word": "is", "start": 1.6, "end": 1.9},
        {"word": "hook.", "start": 1.9, "end": 2.4},
        {"word": "Middle", "start": 2.5, "end": 8.0},
        {"word": "payoff.", "start": 8.0, "end": 16.0},
    ]
    s, e = _snap_to_words(1.5, 15.5, words, max_dur=20.0)
    assert s == 1.2  # snapped cleanly to "Here" (after "done.")
    assert e == 16.0  # snapped cleanly to "payoff."

    raw = [
        {"start_sec": 1.2, "end_sec": 16.0, "hook": "Best", "hook_score": 95, "retention_score": 90, "payoff_score": 90},
        {"start_sec": 1.2, "end_sec": 15.8, "hook": "Dup", "hook_score": 60, "retention_score": 60, "payoff_score": 60},
        {"start_sec": 30.0, "end_sec": 45.0, "hook": "Second", "hook_score": 85, "retention_score": 80, "payoff_score": 80},
    ]
    words_2 = words + [
        {"word": "Second.", "start": 30.0, "end": 31.0},
        {"word": "End.", "start": 44.0, "end": 45.0},
    ]
    picked = _score_and_dedupe_clips(raw, words_2, max_dur=60.0, min_sec=12.0, max_sec=60.0, max_clips=10)
    assert len(picked) == 2
    assert picked[0]["hook"] == "Best"
    assert picked[0]["score"] == round(0.40 * 95 + 0.30 * 90 + 0.30 * 90)
