"""All 12 Clipping Engine Workflows (W1-W6, Engine Job, Console Pipeline/Cancel/Config/Account/API)."""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent_sourcing import analyze_source_clippability, scan_transcript_hooks
from .ai_providers import generate_json, transcribe_audio
from .config import DB_PATH, DEFAULT_CLIP_FINDER_PROMPT, load_env_dict
from .database import get_config_map, get_conn, list_winners, log_event, next_id, rows_to_dicts, utc_now
from .media_engine import _ytdlp_base_opts, cut_clip, detect_audio_spikes, download_and_extract_audio, render_variant, resolve_ffmpeg
from .storage import cut_output_path, publish_artifact, variant_output_path
from .workbook import sync_workbook

_JOB_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# CE Engine Job (idempotent job registry keyed by workflow:row_id)
# ---------------------------------------------------------------------------
def record_engine_job(
    workflow: str,
    row_id: str,
    row_type: str,
    status: str,
    payload: Optional[Dict[str, Any]] = None,
    result: Optional[Dict[str, Any]] = None,
    error_details: str = "",
    db_path: Path = DB_PATH,
) -> str:
    job_id = f"{workflow}:{row_id}"
    now = utc_now()
    with get_conn(db_path) as conn:
        existing = conn.execute("SELECT attempts, started_at FROM engine_jobs WHERE job_id = ?", (job_id,)).fetchone()
        attempts = (existing["attempts"] if existing else 0) + (1 if status == "running" else 0)
        started_at = existing["started_at"] if (existing and existing["started_at"]) else (now if status == "running" else "")
        finished_at = now if status in ("done", "error", "cancelled") else ""
        conn.execute(
            """
            INSERT INTO engine_jobs (job_id, row_id, row_type, workflow, status, attempts, payload_json, result_json, error_details, started_at, finished_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status=excluded.status,
                attempts=?,
                payload_json=CASE WHEN excluded.payload_json='{}' THEN engine_jobs.payload_json ELSE excluded.payload_json END,
                result_json=excluded.result_json,
                error_details=excluded.error_details,
                started_at=CASE WHEN engine_jobs.started_at='' THEN excluded.started_at ELSE engine_jobs.started_at END,
                finished_at=excluded.finished_at,
                updated_at=excluded.updated_at
            """,
            (
                job_id,
                row_id,
                row_type,
                workflow,
                status,
                attempts,
                json.dumps(payload or {}),
                json.dumps(result or {}),
                error_details,
                started_at,
                finished_at,
                now,
                attempts,
            ),
        )
    return job_id


def get_engine_job(job_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM engine_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def _is_cancelled(table: str, id_col: str, row_id: str, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        row = conn.execute(f"SELECT status FROM {table} WHERE {id_col} = ?", (row_id,)).fetchone()
        return bool(row and row["status"] == "cancelled")


# ---------------------------------------------------------------------------
# CE W1: Intake and Clip Finder
# ---------------------------------------------------------------------------
def _snap_to_words(start_sec: float, end_sec: float, words: List[Dict[str, Any]], max_dur: float) -> tuple[float, float]:
    if not words:
        s = max(0.0, round(start_sec, 2))
        e = max(s + 5.0, round(end_sec, 2))
        return s, e

    # Prefer snapping start_sec to a clean sentence start (word right after ., !, ?) within +-2.5s
    sent_starts = [
        words[i]
        for i in range(len(words))
        if (i == 0 or str(words[i - 1].get("word", "")).strip().endswith((".", "!", "?")))
        and abs(float(words[i]["start"]) - start_sec) <= 2.5
    ]
    best_s = min(sent_starts, key=lambda w: abs(float(w["start"]) - start_sec)) if sent_starts else min(
        words, key=lambda w: abs(float(w["start"]) - start_sec)
    )

    # Prefer snapping end_sec to a sentence end (word ending with ., !, ?) within +-2.5s
    sent_ends = [
        w
        for w in words
        if str(w.get("word", "")).strip().endswith((".", "!", "?"))
        and abs(float(w["end"]) - end_sec) <= 2.5
    ]
    best_e = min(sent_ends, key=lambda w: abs(float(w["end"]) - end_sec)) if sent_ends else min(
        words, key=lambda w: abs(float(w["end"]) - end_sec)
    )

    s = max(0.0, float(best_s["start"]))
    e = float(best_e["end"])
    if e <= s + 5.0:
        e = min(max_dur or (s + 45.0), s + 35.0)
    return round(s, 2), round(e, 2)


def _chunk_transcript_segments(
    segments: List[Dict[str, Any]],
    max_chars: int = 18000,
    overlap_sec: float = 90.0,
) -> List[List[Dict[str, Any]]]:
    """Split long transcripts into overlapping chunks so 2h+ sources are analyzed end-to-end."""
    valid = [seg for seg in segments if str(seg.get("text", "")).strip()]
    if not valid:
        return []
    chunks: List[List[Dict[str, Any]]] = []
    idx = 0
    while idx < len(valid):
        chunk: List[Dict[str, Any]] = []
        chars = 0
        j = idx
        while j < len(valid):
            line_len = len(str(valid[j].get("text", ""))) + 28
            if chunk and chars + line_len > max_chars:
                break
            chunk.append(valid[j])
            chars += line_len
            j += 1
        chunks.append(chunk)
        if j >= len(valid):
            break
        chunk_end = float(chunk[-1].get("end", 0))
        next_idx = j
        while next_idx > idx + 1 and float(valid[next_idx - 1].get("start", 0)) >= chunk_end - overlap_sec:
            next_idx -= 1
        idx = max(idx + 1, next_idx)
    return chunks


def _score_and_dedupe_clips(
    raw_clips: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    max_dur: float,
    min_sec: float,
    max_sec: float,
    max_clips: int,
) -> List[Dict[str, Any]]:
    """Snap to sentences, compute weighted hook/retention/payoff score, and remove heavy overlaps."""
    lo_dur = max(10.0, float(min_sec) - 5.0)
    if max_dur > 0 and max_dur < min_sec:
        lo_dur = min(lo_dur, max(5.0, max_dur * 0.6))
    hi_dur = min(180.0, float(max_sec) + 15.0)
    scored: List[Dict[str, Any]] = []
    for item in raw_clips:
        if not isinstance(item, dict):
            continue
        try:
            raw_s = float(item.get("start_sec", 0))
            raw_e = float(item.get("end_sec", 0))
        except (TypeError, ValueError):
            continue
        if raw_e <= raw_s:
            continue
        s_sec, e_sec = _snap_to_words(raw_s, raw_e, words, max_dur)
        dur = round(e_sec - s_sec, 2)
        if dur < lo_dur or dur > hi_dur:
            continue

        has_sub = all(k in item for k in ("hook_score", "retention_score", "payoff_score"))
        if has_sub:
            try:
                final_score = round(
                    0.40 * float(item["hook_score"])
                    + 0.30 * float(item["retention_score"])
                    + 0.30 * float(item["payoff_score"])
                )
            except (TypeError, ValueError):
                final_score = int(item.get("score") or 75)
        else:
            try:
                final_score = int(item.get("score") or 75)
            except (TypeError, ValueError):
                final_score = 75

        scored.append({
            "start_sec": s_sec,
            "end_sec": e_sec,
            "duration_sec": dur,
            "hook": str(item.get("hook") or "High-Retention Moment")[:140],
            "reason": str(item.get("reason") or ""),
            "category": str(item.get("category") or "micro_story"),
            "score": max(1, min(100, int(final_score))),
        })

    scored.sort(key=lambda c: c["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in scored:
        overlapped = False
        for prev in kept:
            inter = max(0.0, min(cand["end_sec"], prev["end_sec"]) - max(cand["start_sec"], prev["start_sec"]))
            min_len = min(cand["duration_sec"], prev["duration_sec"])
            if min_len > 0 and (inter / min_len) >= 0.45:
                overlapped = True
                break
        if not overlapped:
            kept.append(cand)
        if len(kept) >= max_clips:
            break
    kept.sort(key=lambda c: c["start_sec"])
    return kept


def _format_transcript_for_llm(segments: List[Dict[str, Any]], spikes: List[Dict[str, Any]], max_chars: int = 28000) -> str:
    spike_map = {sp["sec"]: sp for sp in spikes}
    lines: List[str] = []
    total_len = 0
    for seg in segments:
        s = float(seg.get("start", 0))
        e = float(seg.get("end", 0))
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        # Check if any audio spike falls inside or near this segment
        nearby_spikes = [sp for sec, sp in spike_map.items() if s - 1.5 <= sec <= e + 1.5]
        marker = ""
        if nearby_spikes:
            top_sp = max(nearby_spikes, key=lambda x: x["delta_db"])
            marker = f" [AUDIO_SPIKE +{top_sp['delta_db']}dB {top_sp['kind']}]"
        line = f"[{s:.1f}s - {e:.1f}s]{marker} {txt}"
        total_len += len(line) + 1
        if total_len > max_chars:
            lines.append("... [transcript truncated to stay within context budget]")
            break
        lines.append(line)
    return "\n".join(lines)


def create_source_row(
    campaign_id: str,
    source_url: str,
    run_probe: bool = True,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    now = utc_now()
    with get_conn(db_path) as conn:
        camp = conn.execute("SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)).fetchone()
        if not camp:
            raise ValueError(f"Unknown campaign_id: {campaign_id}")
        source_id = next_id(conn, "sources", "source_id", "S")
        probe_info: Dict[str, Any] = {}
        if run_probe:
            try:
                probe_info = analyze_source_clippability(source_url, camp["rules"], use_ai=False)
            except Exception as exc:
                probe_info = {"clippability_notes": f"Pre-flight probe note: {exc}"}

        conn.execute(
            """
            INSERT INTO sources
            (source_id, campaign_id, campaign_url, source_url, title, platform, duration_sec, resolution, fps,
             clippability_score, clippability_notes, status, added_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)
            """,
            (
                source_id,
                camp["campaign_id"],
                camp["campaign_url"],
                source_url,
                probe_info.get("title") or "Pending Intake",
                probe_info.get("platform") or "web",
                float(probe_info.get("duration_sec") or 0),
                probe_info.get("resolution") or "",
                float(probe_info.get("fps") or 0),
                int(probe_info.get("clippability_score") or 0),
                probe_info.get("clippability_notes") or "",
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM sources WHERE source_id = ?", (source_id,)).fetchone()
    sync_workbook(db_path=db_path)
    log_event("W1", f"Created source {source_id} for campaign {campaign_id}", row_id=source_id, db_path=db_path)
    return dict(row)


def run_w1_intake_and_clip_finder(source_id: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """W1: Download, extract audio, transcribe (Groq->Gemini), detect audio spikes, find clips."""
    if _is_cancelled("sources", "source_id", source_id, db_path):
        return {"source_id": source_id, "status": "cancelled"}

    record_engine_job("W1", source_id, "source", "running", payload={"source_id": source_id}, db_path=db_path)
    with get_conn(db_path) as conn:
        src = conn.execute("SELECT * FROM sources WHERE source_id = ?", (source_id,)).fetchone()
        if not src:
            raise ValueError(f"Source not found: {source_id}")
        camp = conn.execute("SELECT * FROM campaigns WHERE campaign_id = ?", (src["campaign_id"],)).fetchone()
        if not camp:
            raise ValueError(f"Campaign not found for source {source_id}")
        conn.execute("UPDATE sources SET status='working', error_details='', updated_at=? WHERE source_id=?", (utc_now(), source_id))

    try:
        # 1. Download & extract 16kHz mono audio
        dl = download_and_extract_audio(src["source_url"], source_id)
        video_path = Path(dl["video_path"])
        audio_path = Path(dl["audio_path"])
        meta = dl["meta"]
        pub_src = publish_artifact(video_path, f"sources/{source_id}/{video_path.name}")

        if _is_cancelled("sources", "source_id", source_id, db_path):
            record_engine_job("W1", source_id, "source", "cancelled", db_path=db_path)
            return {"source_id": source_id, "status": "cancelled"}

        # 2. Audio spike detection (Factor 1: High Emotional & Audio Spikes)
        spikes = detect_audio_spikes(audio_path)

        # 3. Transcribe (Groq Whisper large-v3-turbo -> Gemini multimodal fallback)
        cfg = get_config_map(db_path)
        ffmpeg_bin = resolve_ffmpeg()
        transcript = transcribe_audio(
            audio_path=audio_path,
            ffmpeg_bin=ffmpeg_bin,
            groq_whisper_model=cfg.get("groq_whisper_model", "whisper-large-v3-turbo"),
            gemini_model=cfg.get("gemini_model", "gemini-2.5-flash"),
        )
        segments = transcript.get("segments") or []
        words = transcript.get("words") or []
        hook_hits = scan_transcript_hooks(transcript.get("text", ""))

        if not segments:
            raise RuntimeError("Transcription returned no spoken segments to clip from.")

        # 4. Build Clip Finder Prompt across overlapping transcript chunks (no 28k truncation)
        min_sec = float(cfg.get("min_clip_sec", "20") or 20)
        max_sec = float(cfg.get("max_clip_sec", "90") or 90)
        max_clips = int(cfg.get("max_clips_per_source", "10") or 10)
        tmpl = cfg.get("clip_finder_prompt") or DEFAULT_CLIP_FINDER_PROMPT
        prompt_head = (
            tmpl.replace("{{min_clip_sec}}", str(int(min_sec)))
            .replace("{{max_clip_sec}}", str(int(max_sec)))
            .replace("{{rules}}", camp["rules"] or "No extra campaign rules.")
        )

        chunks = _chunk_transcript_segments(segments, max_chars=18000, overlap_sec=90.0)
        raw_clips: List[Dict[str, Any]] = []
        llm_res: Dict[str, Any] = {"provider": "none"}
        for c_idx, chunk_segs in enumerate(chunks, start=1):
            c_start = float(chunk_segs[0].get("start", 0))
            c_end = float(chunk_segs[-1].get("end", 0))
            c_spikes = [sp for sp in spikes if c_start - 2.0 <= sp["sec"] <= c_end + 2.0]
            formatted_tx = _format_transcript_for_llm(chunk_segs, c_spikes, max_chars=24000)
            full_prompt = (
                f"{prompt_head}\n\n"
                f"Source Title: {meta.get('title', '')} (Part {c_idx}/{len(chunks)}: {c_start:.0f}s - {c_end:.0f}s)\n"
                f"Detected Hook Trigger Words: {[h['keyword'] for h in hook_hits]}\n"
                f"Top Audio Spike Seconds: {[s['sec'] for s in c_spikes[:12]]}\n\n"
                f"TIMESTAMPED TRANSCRIPT:\n{formatted_tx}"
            )
            llm_res = generate_json(
                full_prompt,
                provider=cfg.get("ai_provider", "auto"),
                gemini_model=cfg.get("gemini_model", "gemini-2.5-flash"),
                groq_model=cfg.get("groq_model", "llama-3.3-70b-versatile"),
                temperature=0.25,
            )
            part_clips = llm_res["data"]
            if isinstance(part_clips, dict):
                part_clips = part_clips.get("clips") or part_clips.get("moments") or []
            if isinstance(part_clips, list):
                raw_clips.extend(part_clips)

        # 5. Snap timestamps to sentence/word boundaries, score & dedupe, store Clips rows
        created_clips: List[Dict[str, Any]] = []
        max_dur = float(meta.get("duration_sec") or transcript.get("duration") or 0)
        final_clips = _score_and_dedupe_clips(raw_clips, words, max_dur, min_sec, max_sec, max_clips)
        with get_conn(db_path) as conn:
            for item in final_clips:
                s_sec, e_sec, dur = item["start_sec"], item["end_sec"], item["duration_sec"]
                clip_words = [w for w in words if float(w["end"]) >= s_sec and float(w["start"]) <= e_sec]
                excerpt = " ".join(
                    seg["text"] for seg in segments if float(seg["end"]) >= s_sec and float(seg["start"]) <= e_sec
                ).strip()
                clip_id = next_id(conn, "clips", "clip_id", "C")
                hook_text = item["hook"]
                now = utc_now()
                conn.execute(
                    """
                    INSERT INTO clips
                    (clip_id, source_id, campaign_id, start_sec, end_sec, duration_sec, hook, reason, category,
                     energy_score, transcript_excerpt, words_json, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)
                    """,
                    (
                        clip_id,
                        source_id,
                        camp["campaign_id"],
                        s_sec,
                        e_sec,
                        dur,
                        hook_text,
                        item["reason"],
                        item["category"],
                        item["score"],
                        excerpt,
                        json.dumps(clip_words),
                        now,
                        now,
                    ),
                )
                created_clips.append({"clip_id": clip_id, "start_sec": s_sec, "end_sec": e_sec, "hook": hook_text})

            res_str = f"{meta.get('width', 0)}x{meta.get('height', 0)}" if meta.get("width") else ""
            conn.execute(
                """
                UPDATE sources SET
                    title=?, platform=?, duration_sec=?, resolution=?, fps=?,
                    transcript_json=?, audio_spikes_json=?,
                    local_video_path=?, local_audio_path=?,
                    drive_link=?, s3_key=?,
                    clips_found=?, status='done', error_details='', updated_at=?
                WHERE source_id=?
                """,
                (
                    meta.get("title") or src["title"],
                    meta.get("platform") or src["platform"],
                    max_dur,
                    res_str or src["resolution"],
                    float(meta.get("fps") or src["fps"] or 0),
                    json.dumps(transcript),
                    json.dumps(spikes),
                    str(video_path),
                    str(audio_path),
                    pub_src["drive_link"],
                    pub_src["s3_key"],
                    len(created_clips),
                    utc_now(),
                    source_id,
                ),
            )

        sync_workbook(db_path=db_path)
        result = {
            "source_id": source_id,
            "status": "done",
            "clips_found": len(created_clips),
            "clips": created_clips,
            "transcription_provider": transcript["provider"],
            "llm_provider": llm_res["provider"],
        }
        record_engine_job("W1", source_id, "source", "done", result=result, db_path=db_path)
        log_event("W1", f"Found {len(created_clips)} clips via {llm_res['provider']} ({transcript['provider']} ASR)", row_id=source_id, db_path=db_path)
        return result
    except Exception as exc:
        err = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", str(exc))
        with get_conn(db_path) as conn:
            conn.execute(
                "UPDATE sources SET status='error', error_details=?, updated_at=? WHERE source_id=?",
                (err, utc_now(), source_id),
            )
        record_engine_job("W1", source_id, "source", "error", error_details=err, db_path=db_path)
        log_event("W1", f"Failed: {err}", row_id=source_id, level="ERROR", db_path=db_path)
        sync_workbook(db_path=db_path)
        raise


# ---------------------------------------------------------------------------
# CE W2: Cutter
# ---------------------------------------------------------------------------
def run_w2_cutter(clip_ids: Optional[List[str]] = None, limit: Optional[int] = None, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Claim pending 'new' clips (up to batch limit) and cut via FFmpeg."""
    cfg = get_config_map(db_path)
    batch_limit = limit or int(cfg.get("max_cut_batch", "5") or 5)

    claimed: List[Dict[str, Any]] = []
    with _JOB_LOCK:
        with get_conn(db_path) as conn:
            if clip_ids:
                placeholders = ",".join("?" for _ in clip_ids)
                rows = conn.execute(
                    f"SELECT * FROM clips WHERE clip_id IN ({placeholders}) AND status IN ('new', 'error')",
                    tuple(clip_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM clips WHERE status = 'new' ORDER BY created_at ASC LIMIT ?",
                    (batch_limit,),
                ).fetchall()

            for r in rows:
                conn.execute(
                    "UPDATE clips SET status='working', error_details='', updated_at=? WHERE clip_id=?",
                    (utc_now(), r["clip_id"]),
                )
                claimed.append(dict(r))

    results = []
    for clip in claimed:
        cid = clip["clip_id"]
        sid = clip["source_id"]
        record_engine_job("W2", cid, "clip", "running", payload={"clip_id": cid}, db_path=db_path)
        try:
            with get_conn(db_path) as conn:
                src = conn.execute("SELECT local_video_path FROM sources WHERE source_id=?", (sid,)).fetchone()
            if not src or not src["local_video_path"] or not Path(src["local_video_path"]).exists():
                raise FileNotFoundError(f"Source video file missing for {sid}")

            out_path = cut_output_path(sid, cid)
            cut_clip(Path(src["local_video_path"]), float(clip["start_sec"]), float(clip["end_sec"]), out_path)
            pub = publish_artifact(out_path, f"sources/{sid}/cuts/{cid}.mp4")

            with get_conn(db_path) as conn:
                conn.execute(
                    """
                    UPDATE clips SET local_path=?, drive_link=?, s3_key=?, status='cut', error_details='', updated_at=?
                    WHERE clip_id=?
                    """,
                    (pub["local_path"], pub["drive_link"], pub["s3_key"], utc_now(), cid),
                )
            record_engine_job("W2", cid, "clip", "done", result=pub, db_path=db_path)
            log_event("W2", f"Cut clip {cid} ({clip['duration_sec']}s)", row_id=cid, db_path=db_path)
            results.append({"clip_id": cid, "status": "cut", "drive_link": pub["drive_link"]})
        except Exception as exc:
            err = str(exc)
            with get_conn(db_path) as conn:
                conn.execute(
                    "UPDATE clips SET status='error', error_details=?, updated_at=? WHERE clip_id=?",
                    (err, utc_now(), cid),
                )
            record_engine_job("W2", cid, "clip", "error", error_details=err, db_path=db_path)
            log_event("W2", f"Cut failed for {cid}: {err}", row_id=cid, level="ERROR", db_path=db_path)
            results.append({"clip_id": cid, "status": "error", "error": err})

    sync_workbook(db_path=db_path)
    return {"processed": len(results), "results": results}


# ---------------------------------------------------------------------------
# CE W3: Variant Planner
# ---------------------------------------------------------------------------
def run_w3_variant_planner(clip_ids: Optional[List[str]] = None, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Generate one Variant row per active Recipe using Gemini/Groq for copy & hashtags."""
    cfg = get_config_map(db_path)
    with get_conn(db_path) as conn:
        recipes = rows_to_dicts(
            conn.execute("SELECT * FROM recipes WHERE LOWER(active) = 'yes' ORDER BY recipe_id").fetchall()
        )
        if not recipes:
            raise RuntimeError("No active recipes found in Recipes sheet.")

        if clip_ids:
            placeholders = ",".join("?" for _ in clip_ids)
            clips = rows_to_dicts(
                conn.execute(f"SELECT * FROM clips WHERE clip_id IN ({placeholders}) AND status='cut'", tuple(clip_ids)).fetchall()
            )
        else:
            clips = rows_to_dicts(
                conn.execute(
                    """
                    SELECT c.* FROM clips c
                    WHERE c.status = 'cut'
                      AND NOT EXISTS (SELECT 1 FROM variants v WHERE v.clip_id = c.clip_id)
                    ORDER BY c.created_at ASC
                    """
                ).fetchall()
            )

    created_variants: List[Dict[str, Any]] = []
    for clip in clips:
        cid = clip["clip_id"]
        sid = clip["source_id"]
        record_engine_job("W3", cid, "clip", "running", db_path=db_path)
        with get_conn(db_path) as conn:
            camp = conn.execute("SELECT * FROM campaigns WHERE campaign_id=?", (clip["campaign_id"],)).fetchone()
        rules = camp["rules"] if camp else ""

        recipe_list = [{"recipe_id": r["recipe_id"], "caption_style": r["caption_style"], "top_text_enabled": r["top_text"]} for r in recipes]
        prompt = f"""You are a viral short-form copywriter for YouTube Shorts, Instagram Reels, and TikTok.
Create tailored variant copy for this clip across each active recipe style.

Clip Hook: {clip['hook']}
Transcript Excerpt: {clip['transcript_excerpt'][:1200]}
Campaign Rules: {rules or 'None'}
Active Recipes: {json.dumps(recipe_list)}

Return ONLY valid JSON: an array of objects, one per recipe_id, with:
"recipe_id" (string),
"top_text" (punchy 4-8 word uppercase banner hook for top of video, or "" if top_text_enabled is "off"),
"caption" (engaging 1-2 sentence social post caption obeying campaign rules),
"hashtags" (string of 4-6 relevant hashtags e.g. "#shorts #viral #gaming")."""

        plan_map: Dict[str, Dict[str, str]] = {}
        try:
            ai_res = generate_json(
                prompt,
                provider=cfg.get("ai_provider", "auto"),
                gemini_model=cfg.get("gemini_model", "gemini-2.5-flash"),
                groq_model=cfg.get("groq_model", "llama-3.3-70b-versatile"),
                temperature=0.45,
            )
            items = ai_res["data"]
            if isinstance(items, dict):
                items = items.get("variants") or []
            for it in items or []:
                if isinstance(it, dict) and it.get("recipe_id"):
                    plan_map[str(it["recipe_id"])] = {
                        "top_text": str(it.get("top_text") or clip["hook"])[:90],
                        "caption": str(it.get("caption") or clip["hook"]),
                        "hashtags": str(it.get("hashtags") or "#shorts #viral #clips"),
                    }
        except Exception as exc:
            log_event("W3", f"AI fallback copy for {cid}: {exc}", row_id=cid, level="WARN", db_path=db_path)

        with get_conn(db_path) as conn:
            for r in recipes:
                rid = r["recipe_id"]
                exists = conn.execute(
                    "SELECT variant_id FROM variants WHERE clip_id=? AND recipe_id=?",
                    (cid, rid),
                ).fetchone()
                if exists:
                    continue
                vid = next_id(conn, "variants", "variant_id", "VAR")
                copy = plan_map.get(rid) or {
                    "top_text": (clip["hook"][:60].upper() if r["top_text"] == "on" else ""),
                    "caption": clip["hook"],
                    "hashtags": "#shorts #reels #clips",
                }
                now = utc_now()
                conn.execute(
                    """
                    INSERT INTO variants
                    (variant_id, clip_id, source_id, recipe_id, top_text, caption, hashtags, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)
                    """,
                    (
                        vid,
                        cid,
                        sid,
                        rid,
                        copy["top_text"] if r["top_text"] == "on" else "",
                        copy["caption"],
                        copy["hashtags"],
                        now,
                        now,
                    ),
                )
                created_variants.append({"variant_id": vid, "clip_id": cid, "recipe_id": rid})

        record_engine_job("W3", cid, "clip", "done", result={"variants": len(recipes)}, db_path=db_path)
        log_event("W3", f"Planned {len(recipes)} variants for {cid}", row_id=cid, db_path=db_path)

    sync_workbook(db_path=db_path)
    return {"created": len(created_variants), "variants": created_variants}


# ---------------------------------------------------------------------------
# CE W4: Renderer (1080x1920 9:16 + burned captions + optional top_text)
# ---------------------------------------------------------------------------
def run_w4_renderer(variant_ids: Optional[List[str]] = None, limit: int = 10, db_path: Path = DB_PATH) -> Dict[str, Any]:
    claimed: List[Dict[str, Any]] = []
    with _JOB_LOCK:
        with get_conn(db_path) as conn:
            if variant_ids:
                placeholders = ",".join("?" for _ in variant_ids)
                rows = conn.execute(
                    f"SELECT * FROM variants WHERE variant_id IN ({placeholders}) AND status IN ('new', 'error')",
                    tuple(variant_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM variants WHERE status = 'new' ORDER BY created_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            for r in rows:
                conn.execute(
                    "UPDATE variants SET status='working', error_details='', updated_at=? WHERE variant_id=?",
                    (utc_now(), r["variant_id"]),
                )
                claimed.append(dict(r))

    results = []
    for var in claimed:
        vid = var["variant_id"]
        cid = var["clip_id"]
        sid = var["source_id"]
        rid = var["recipe_id"]
        record_engine_job("W4", vid, "variant", "running", db_path=db_path)
        try:
            with get_conn(db_path) as conn:
                clip = conn.execute("SELECT * FROM clips WHERE clip_id=?", (cid,)).fetchone()
                recipe = conn.execute("SELECT * FROM recipes WHERE recipe_id=?", (rid,)).fetchone()
                camp = conn.execute("SELECT * FROM campaigns WHERE campaign_id=?", (clip["campaign_id"],)).fetchone() if clip else None
                src_row = conn.execute("SELECT audio_spikes_json FROM sources WHERE source_id=?", (sid,)).fetchone()
            if not clip or not clip["local_path"] or not Path(clip["local_path"]).exists():
                raise FileNotFoundError(f"Cut clip missing for {cid}")
            if not recipe:
                raise ValueError(f"Recipe not found: {rid}")

            words = json.loads(clip["words_json"] or "[]")
            clip_s, clip_e = float(clip["start_sec"]), float(clip["end_sec"])
            raw_spikes = json.loads((src_row["audio_spikes_json"] if src_row else "[]") or "[]")
            clip_spikes = [
                round(float(sp["sec"]) - clip_s, 2)
                for sp in raw_spikes
                if clip_s + 0.3 <= float(sp.get("sec", -1)) <= clip_e - 0.3
            ]
            cfg = get_config_map(db_path)
            remove_dead_air = (cfg.get("remove_dead_air", "yes") or "yes").lower().strip() == "yes"

            with get_conn(db_path) as conn:
                clip_order = conn.execute(
                    "SELECT COUNT(*) FROM clips WHERE source_id=? AND (start_sec < ? OR (start_sec = ? AND clip_id < ?))",
                    (sid, clip_s, clip_s, cid),
                ).fetchone()[0] + 1
            out_path = variant_output_path(
                sid,
                cid,
                vid,
                rid,
                clip_order=clip_order,
                framing=str(recipe["framing"] or ""),
                hook=str(clip["hook"] or var.get("top_text") or ""),
            )
            render_variant(
                cut_path=Path(clip["local_path"]),
                recipe=dict(recipe),
                words=words,
                clip_start=clip_s,
                clip_duration=float(clip["duration_sec"]),
                top_text=var["top_text"],
                out_path=out_path,
                campaign=dict(camp) if camp else None,
                audio_spikes=clip_spikes,
                remove_dead_air=remove_dead_air,
                use_gemini_vision=True,
            )
            pub = publish_artifact(out_path, f"sources/{sid}/variants/{out_path.name}")

            with get_conn(db_path) as conn:
                conn.execute(
                    """
                    UPDATE variants SET local_path=?, drive_link=?, s3_key=?, status='rendered', error_details='', updated_at=?
                    WHERE variant_id=?
                    """,
                    (pub["local_path"], pub["drive_link"], pub["s3_key"], utc_now(), vid),
                )
            record_engine_job("W4", vid, "variant", "done", result=pub, db_path=db_path)
            log_event("W4", f"Rendered 9:16 variant {vid} ({rid})", row_id=vid, db_path=db_path)
            results.append({"variant_id": vid, "recipe_id": rid, "status": "rendered", "drive_link": pub["drive_link"]})
        except Exception as exc:
            err = str(exc)
            with get_conn(db_path) as conn:
                conn.execute(
                    "UPDATE variants SET status='error', error_details=?, updated_at=? WHERE variant_id=?",
                    (err, utc_now(), vid),
                )
            record_engine_job("W4", vid, "variant", "error", error_details=err, db_path=db_path)
            log_event("W4", f"Render failed for {vid}: {err}", row_id=vid, level="ERROR", db_path=db_path)
            results.append({"variant_id": vid, "status": "error", "error": err})

    sync_workbook(db_path=db_path)
    return {"rendered": len(results), "results": results}


# ---------------------------------------------------------------------------
# CE W5: Publisher (YouTube + Instagram automated; TikTok manual)
# ---------------------------------------------------------------------------
def _publish_youtube_short(local_path: Path, title: str, description: str, token_json_str: str) -> Dict[str, str]:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    info = json.loads(token_json_str)
    creds = Credentials.from_authorized_user_info(info, ["https://www.googleapis.com/auth/youtube.upload"])
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    body = {
        "snippet": {
            "title": (title or "Shorts Clip")[:95],
            "description": description,
            "categoryId": "20",
        },
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(local_path), chunksize=-1, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = req.execute()
    vid_id = resp["id"]
    return {
        "external_post_id": vid_id,
        "post_url": f"https://www.youtube.com/shorts/{vid_id}",
        "refreshed_token_json": creds.to_json(),
    }


def _publish_instagram_reel(video_public_url: str, caption: str, ig_user_id: str, access_token: str) -> Dict[str, str]:
    import httpx

    env = load_env_dict()
    ver = env.get("INSTAGRAM_GRAPH_VERSION", "v22.0")
    if not video_public_url.startswith("https://"):
        raise RuntimeError("Instagram Reels Graph API requires a public HTTPS video URL (configure S3 or public drive URL).")

    with httpx.Client(timeout=60.0) as client:
        c_resp = client.post(
            f"https://graph.facebook.com/{ver}/{ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": video_public_url,
                "caption": caption,
                "access_token": access_token,
            },
        )
        c_data = c_resp.json()
        if "id" not in c_data:
            raise RuntimeError(f"Instagram container error: {c_data}")
        creation_id = c_data["id"]

        # Poll container readiness briefly
        for _ in range(15):
            st = client.get(
                f"https://graph.facebook.com/{ver}/{creation_id}",
                params={"fields": "status_code", "access_token": access_token},
            ).json()
            if st.get("status_code") == "FINISHED":
                break
            if st.get("status_code") == "ERROR":
                raise RuntimeError(f"Instagram processing error: {st}")
            time.sleep(3)

        p_resp = client.post(
            f"https://graph.facebook.com/{ver}/{ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": access_token},
        )
        p_data = p_resp.json()
        if "id" not in p_data:
            raise RuntimeError(f"Instagram publish error: {p_data}")
        media_id = p_data["id"]
        perm = client.get(
            f"https://graph.facebook.com/{ver}/{media_id}",
            params={"fields": "permalink", "access_token": access_token},
        ).json()
        return {"external_post_id": media_id, "post_url": perm.get("permalink", "")}


def schedule_post(
    variant_id: str,
    account_id: str,
    scheduled_at: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    with get_conn(db_path) as conn:
        var = conn.execute("SELECT * FROM variants WHERE variant_id=?", (variant_id,)).fetchone()
        acc = conn.execute("SELECT * FROM accounts WHERE account_id=?", (account_id,)).fetchone()
        if not var:
            raise ValueError(f"Variant not found: {variant_id}")
        if not acc:
            raise ValueError(f"Account not found: {account_id}")
        pid = next_id(conn, "posts", "post_id", "P")
        now = utc_now()
        sched = scheduled_at or now
        status = "manual_ready" if acc["platform"].lower() == "tiktok" else "scheduled"
        conn.execute(
            """
            INSERT INTO posts (post_id, variant_id, account_id, platform, scheduled_at, status, submitted, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'no', ?, ?)
            """,
            (pid, variant_id, account_id, acc["platform"], sched, status, now, now),
        )
        row = conn.execute("SELECT * FROM posts WHERE post_id=?", (pid,)).fetchone()
    sync_workbook(db_path=db_path)
    return dict(row)


def run_w5_publisher(post_ids: Optional[List[str]] = None, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Claim due scheduled posts and publish to YouTube / Instagram (TikTok stays manual)."""
    now = utc_now()
    claimed: List[Dict[str, Any]] = []
    with _JOB_LOCK:
        with get_conn(db_path) as conn:
            if post_ids:
                placeholders = ",".join("?" for _ in post_ids)
                rows = conn.execute(
                    f"SELECT * FROM posts WHERE post_id IN ({placeholders}) AND status IN ('scheduled', 'error')",
                    tuple(post_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM posts WHERE status = 'scheduled' AND scheduled_at <= ? ORDER BY scheduled_at ASC LIMIT 10",
                    (now,),
                ).fetchall()
            for r in rows:
                conn.execute("UPDATE posts SET status='working', error_details='', updated_at=? WHERE post_id=?", (now, r["post_id"]))
                claimed.append(dict(r))

    results = []
    for post in claimed:
        pid = post["post_id"]
        plat = post["platform"].lower()
        record_engine_job("W5", pid, "post", "running", db_path=db_path)
        try:
            if plat == "tiktok":
                with get_conn(db_path) as conn:
                    conn.execute(
                        "UPDATE posts SET status='manual_ready', updated_at=? WHERE post_id=?",
                        (utc_now(), pid),
                    )
                results.append({"post_id": pid, "status": "manual_ready", "note": "TikTok uploads are manual."})
                record_engine_job("W5", pid, "post", "done", db_path=db_path)
                continue

            with get_conn(db_path) as conn:
                var = conn.execute("SELECT * FROM variants WHERE variant_id=?", (post["variant_id"],)).fetchone()
                tok = conn.execute("SELECT * FROM account_tokens WHERE account_id=?", (post["account_id"],)).fetchone()
            if not var or not var["local_path"] or not Path(var["local_path"]).exists():
                raise FileNotFoundError(f"Rendered variant MP4 missing for {post['variant_id']}")
            if not tok:
                raise RuntimeError(f"No token stored in account_tokens for {post['account_id']}. Connect account first.")

            full_caption = f"{var['caption']}\n\n{var['hashtags']}".strip()
            if plat == "youtube":
                pub_res = _publish_youtube_short(Path(var["local_path"]), var["top_text"] or var["caption"], full_caption, tok["token_json"])
                if pub_res.get("refreshed_token_json"):
                    with get_conn(db_path) as conn:
                        conn.execute(
                            "UPDATE account_tokens SET token_json=?, updated_at=? WHERE account_id=?",
                            (pub_res["refreshed_token_json"], utc_now(), post["account_id"]),
                        )
            elif plat == "instagram":
                tok_data = json.loads(tok["token_json"] or "{}")
                pub_res = _publish_instagram_reel(
                    var["s3_key"] if str(var["s3_key"]).startswith("https://") else var["drive_link"],
                    full_caption,
                    tok["external_id"] or tok_data.get("ig_user_id", ""),
                    tok_data.get("access_token", ""),
                )
            else:
                raise ValueError(f"Unsupported automated platform: {plat}")

            ts = utc_now()
            with get_conn(db_path) as conn:
                conn.execute(
                    """
                    UPDATE posts SET status='posted', posted_at=?, post_url=?, external_post_id=?, submitted='yes', error_details='', updated_at=?
                    WHERE post_id=?
                    """,
                    (ts, pub_res["post_url"], pub_res["external_post_id"], ts, pid),
                )
                conn.execute("UPDATE accounts SET last_published_at=?, updated_at=? WHERE account_id=?", (ts, ts, post["account_id"]))
                conn.execute("UPDATE variants SET status='posted', updated_at=? WHERE variant_id=?", (ts, post["variant_id"]))

            record_engine_job("W5", pid, "post", "done", result=pub_res, db_path=db_path)
            log_event("W5", f"Published {pid} to {plat}: {pub_res['post_url']}", row_id=pid, db_path=db_path)
            results.append({"post_id": pid, "status": "posted", "post_url": pub_res["post_url"]})
        except Exception as exc:
            err = str(exc)
            with get_conn(db_path) as conn:
                conn.execute("UPDATE posts SET status='error', error_details=?, updated_at=? WHERE post_id=?", (err, utc_now(), pid))
            record_engine_job("W5", pid, "post", "error", error_details=err, db_path=db_path)
            log_event("W5", f"Publish failed for {pid}: {err}", row_id=pid, level="ERROR", db_path=db_path)
            results.append({"post_id": pid, "status": "error", "error": err})

    sync_workbook(db_path=db_path)
    return {"processed": len(results), "results": results}


# ---------------------------------------------------------------------------
# CE W6: Views Fetcher
# ---------------------------------------------------------------------------
def _fetch_ytdlp_views(post_url: str) -> Optional[int]:
    import yt_dlp

    with yt_dlp.YoutubeDL({**_ytdlp_base_opts(), "skip_download": True}) as ydl:
        info = ydl.extract_info(post_url, download=False)
        vc = info.get("view_count")
        return int(vc) if vc is not None else None


def run_w6_views_fetcher(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Refresh view counts for tracked posts within track_days and update Winners."""
    cfg = get_config_map(db_path)
    track_days = int(cfg.get("track_days", "30") or 30)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=track_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    with get_conn(db_path) as conn:
        posts = rows_to_dicts(
            conn.execute(
                "SELECT * FROM posts WHERE status = 'posted' AND post_url != '' AND (posted_at = '' OR posted_at >= ?)",
                (cutoff,),
            ).fetchall()
        )

    updated = 0
    failed = []
    for p in posts:
        pid = p["post_id"]
        url = p["post_url"]
        try:
            views = None
            if "youtube.com" in url or "youtu.be" in url:
                views = _fetch_ytdlp_views(url)
            if views is not None:
                with get_conn(db_path) as conn:
                    conn.execute(
                        "UPDATE posts SET views=?, views_checked_at=?, updated_at=? WHERE post_id=?",
                        (views, utc_now(), utc_now(), pid),
                    )
                updated += 1
        except Exception as exc:
            failed.append({"post_id": pid, "error": str(exc)})
            log_event("W6", f"Views fetch failed for {pid}: {exc}", row_id=pid, level="WARN", db_path=db_path)

    sync_workbook(db_path=db_path)
    winners = list_winners(db_path)
    return {"checked": len(posts), "updated": updated, "failed": failed, "winners_count": sum(1 for w in winners if w["winner"] == "YES")}


# ---------------------------------------------------------------------------
# CE Console Pipeline, Cancel, Account Connected & Watchdog
# ---------------------------------------------------------------------------
def run_console_pipeline(source_id: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Run full W1 -> W2 -> W3 -> W4 automated pipeline for a source."""
    log_event("Pipeline", f"Starting full W1->W4 pipeline for {source_id}", row_id=source_id, db_path=db_path)
    w1 = run_w1_intake_and_clip_finder(source_id, db_path=db_path)
    if w1.get("status") == "cancelled":
        return {"source_id": source_id, "status": "cancelled"}

    clip_ids = [c["clip_id"] for c in w1.get("clips", [])]
    if not clip_ids:
        return {"source_id": source_id, "status": "done", "w1": w1, "w2": {}, "w3": {}, "w4": {}}

    w2 = run_w2_cutter(clip_ids=clip_ids, limit=len(clip_ids), db_path=db_path)
    cut_ids = [r["clip_id"] for r in w2.get("results", []) if r.get("status") == "cut"]

    w3 = run_w3_variant_planner(clip_ids=cut_ids, db_path=db_path) if cut_ids else {"created": 0, "variants": []}
    var_ids = [v["variant_id"] for v in w3.get("variants", [])]

    w4 = run_w4_renderer(variant_ids=var_ids, limit=len(var_ids) + 5, db_path=db_path) if var_ids else {"rendered": 0, "results": []}
    log_event("Pipeline", f"Completed pipeline for {source_id}: {len(cut_ids)} cuts, {w4.get('rendered', 0)} variants", row_id=source_id, db_path=db_path)
    return {"source_id": source_id, "status": "done", "w1": w1, "w2": w2, "w3": w3, "w4": w4}


def cancel_row(row_type: str, row_id: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    table_map = {
        "source": ("sources", "source_id"),
        "clip": ("clips", "clip_id"),
        "variant": ("variants", "variant_id"),
        "post": ("posts", "post_id"),
    }
    if row_type not in table_map:
        raise ValueError(f"Unsupported row_type: {row_type}")
    table, id_col = table_map[row_type]
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE {table} SET status='cancelled', updated_at=? WHERE {id_col}=?", (utc_now(), row_id))
    record_engine_job("CE_Cancel", row_id, row_type, "cancelled", db_path=db_path)
    log_event("CE_Cancel", f"Cancelled {row_type} {row_id}", row_id=row_id, db_path=db_path)
    sync_workbook(db_path=db_path)
    return {"row_type": row_type, "row_id": row_id, "status": "cancelled"}


def retry_row(row_type: str, row_id: str, allow_cancelled: bool = False, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Reliability rule: never blindly reset a cancelled row unless explicitly confirmed."""
    table_map = {
        "source": ("sources", "source_id"),
        "clip": ("clips", "clip_id"),
        "variant": ("variants", "variant_id"),
        "post": ("posts", "post_id"),
    }
    if row_type not in table_map:
        raise ValueError(f"Unsupported row_type: {row_type}")
    table, id_col = table_map[row_type]
    with get_conn(db_path) as conn:
        row = conn.execute(f"SELECT status FROM {table} WHERE {id_col}=?", (row_id,)).fetchone()
        if not row:
            raise ValueError(f"{row_type} {row_id} not found")
        if row["status"] == "cancelled" and not allow_cancelled:
            raise RuntimeError(f"Refusing to blindly reset cancelled {row_type} {row_id}. Inspect first or pass allow_cancelled=True.")
        new_status = "scheduled" if row_type == "post" else "new"
        conn.execute(f"UPDATE {table} SET status=?, error_details='', updated_at=? WHERE {id_col}=?", (new_status, utc_now(), row_id))
    sync_workbook(db_path=db_path)
    log_event("Retry", f"Reset {row_type} {row_id} to {new_status}", row_id=row_id, db_path=db_path)
    return {"row_type": row_type, "row_id": row_id, "status": new_status}


def connect_account(
    platform: str,
    channel_name: str,
    handle: str = "",
    external_id: str = "",
    token_json: str = "{}",
    refresh_token: str = "",
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """CE Account Connected: store public identity in accounts, secrets strictly in account_tokens."""
    now = utc_now()
    with get_conn(db_path) as conn:
        aid = next_id(conn, "accounts", "account_id", "ACC")
        conn.execute(
            """
            INSERT INTO accounts (account_id, platform, channel_name, handle, external_id, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'connected', ?, ?)
            """,
            (aid, platform.lower().strip(), channel_name, handle, external_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO account_tokens (account_id, external_id, platform, token_json, refresh_token, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (aid, external_id, platform.lower().strip(), token_json or "{}", refresh_token or "", now),
        )
        acc = conn.execute("SELECT * FROM accounts WHERE account_id=?", (aid,)).fetchone()
    sync_workbook(db_path=db_path)
    log_event("CE_Account", f"Connected {platform} account {channel_name}", row_id=aid, db_path=db_path)
    return dict(acc)


def check_stuck_rows(threshold_minutes: int = 60, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Watchdog: identify rows stuck in 'new' or 'working' beyond expected window."""
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=threshold_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    stuck: List[Dict[str, Any]] = []
    with get_conn(db_path) as conn:
        for table, id_col, ts_col in (
            ("sources", "source_id", "updated_at"),
            ("clips", "clip_id", "updated_at"),
            ("variants", "variant_id", "updated_at"),
            ("posts", "post_id", "updated_at"),
        ):
            rows = conn.execute(
                f"SELECT {id_col} AS row_id, status, {ts_col} AS updated_at FROM {table} WHERE status IN ('new', 'working') AND {ts_col} < ?",
                (cutoff,),
            ).fetchall()
            for r in rows:
                stuck.append({"table": table, "row_id": r["row_id"], "status": r["status"], "updated_at": r["updated_at"]})
    return stuck
