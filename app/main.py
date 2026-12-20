"""FastAPI backend, APScheduler automation loops, and Clip Console API."""

from __future__ import annotations

import io
import json
import shutil
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent_sourcing import SOURCING_PLAYBOOK, analyze_source_clippability
from .ai_providers import test_ai_keys
from .config import (
    BASE_DIR,
    DATA_DIR,
    DB_PATH,
    EXPORTS_DIR,
    SOURCES_DIR,
    WORKBOOK_PATH,
    get_api_keys,
    load_env_dict,
    save_env_updates,
)
from .database import (
    get_config_map,
    get_conn,
    init_db,
    list_winners,
    log_event,
    next_id,
    rows_to_dicts,
    set_config_value,
    utc_now,
)
from .media_engine import resolve_ffmpeg, resolve_video_encoder
from .workbook import sync_google_sheets, sync_workbook
from .workflows import (
    cancel_row,
    check_stuck_rows,
    connect_account,
    create_source_row,
    get_engine_job,
    retry_row,
    run_console_pipeline,
    run_w1_intake_and_clip_finder,
    run_w2_cutter,
    run_w3_variant_planner,
    run_w4_renderer,
    run_w5_publisher,
    run_w6_views_fetcher,
    schedule_post,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SCHEDULER: Optional[BackgroundScheduler] = None


def _run_background_pipeline(source_id: str) -> None:
    try:
        run_console_pipeline(source_id)
    except Exception as exc:
        log_event("Pipeline", f"Background pipeline error for {source_id}: {exc}", row_id=source_id, level="ERROR")


def _watchdog_tick() -> None:
    stuck = check_stuck_rows(threshold_minutes=60)
    if stuck:
        log_event("Watchdog", f"{len(stuck)} rows stuck >60m in new/working: {[s['row_id'] for s in stuck]}", level="WARN")


def _silence_windows_connection_reset() -> None:
    """Ignore harmless WinError 10054 when the browser aborts a video range request mid-stream."""
    import asyncio
    import sys

    if sys.platform != "win32":
        return
    loop = asyncio.get_running_loop()
    default_handler = loop.get_exception_handler()

    def _handler(lp: asyncio.AbstractEventLoop, context: Dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError)):
            return
        if default_handler is not None:
            default_handler(lp, context)
        else:
            lp.default_exception_handler(context)

    loop.set_exception_handler(_handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _SCHEDULER
    _silence_windows_connection_reset()
    init_db()
    sync_workbook()
    cfg = get_config_map()
    views_hours = max(1, int(cfg.get("views_every_hours", "6") or 6))

    sched = BackgroundScheduler(daemon=True)
    sched.add_job(run_w2_cutter, "interval", minutes=5, id="ce_w2_cutter", max_instances=1)
    sched.add_job(run_w5_publisher, "interval", minutes=1, id="ce_w5_publisher", max_instances=1)
    sched.add_job(run_w6_views_fetcher, "interval", hours=views_hours, id="ce_w6_views", max_instances=1)
    sched.add_job(_watchdog_tick, "interval", minutes=15, id="ce_watchdog", max_instances=1)
    sched.start()
    _SCHEDULER = sched
    log_event("System", "Clipping Engine backend & workflow scheduler started.")
    try:
        yield
    finally:
        if _SCHEDULER:
            _SCHEDULER.shutdown(wait=False)
            _SCHEDULER = None


app = FastAPI(title="Clipping Engine — Agentic Clipping System", version="1.0.0", lifespan=lifespan)
app.mount("/media", StaticFiles(directory=str(DATA_DIR)), name="media")


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class CampaignCreate(BaseModel):
    name: str
    campaign_url: str
    min_views: int = 10000
    rules: str = ""
    niche: str = "general"
    accent_colour: str = "#00E5FF"
    logo_path: str = ""


class CampaignUpdate(BaseModel):
    name: Optional[str] = None
    rules: Optional[str] = None
    accent_colour: Optional[str] = None
    min_views: Optional[int] = None
    niche: Optional[str] = None


class ProbeRequest(BaseModel):
    source_url: str
    campaign_id: Optional[str] = None
    use_ai: bool = True


class SourceSubmit(BaseModel):
    campaign_id: str
    source_url: str
    auto_run: bool = True


class RecipeUpdate(BaseModel):
    active: Optional[str] = None
    framing: Optional[str] = None
    caption_style: Optional[str] = None
    caption_position: Optional[str] = None
    text_colour: Optional[str] = None
    top_text: Optional[str] = None
    notes: Optional[str] = None


class RecipeCreate(BaseModel):
    recipe_id: str
    active: str = "yes"
    framing: str = "blur"
    caption_style: str = "bold"
    caption_position: str = "bottom"
    text_colour: str = "white"
    top_text: str = "on"
    notes: str = ""


class ConfigUpdate(BaseModel):
    updates: Dict[str, str]


class KeysUpdate(BaseModel):
    gemini_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    ai_provider: Optional[str] = None
    gemini_model: Optional[str] = None
    groq_model: Optional[str] = None
    groq_whisper_model: Optional[str] = None
    s3_bucket: Optional[str] = None
    s3_region: Optional[str] = None
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    google_service_account_json: Optional[str] = None
    google_sheets_spreadsheet_id: Optional[str] = None
    google_drive_folder_id: Optional[str] = None


class AccountConnect(BaseModel):
    platform: str
    channel_name: str
    handle: str = ""
    external_id: str = ""
    token_json: str = "{}"
    refresh_token: str = ""


class SchedulePostReq(BaseModel):
    variant_id: str
    account_id: str
    scheduled_at: Optional[str] = None


class BatchIdsReq(BaseModel):
    ids: Optional[List[str]] = None


class RetryReq(BaseModel):
    allow_cancelled: bool = False


# ---------------------------------------------------------------------------
# Health & Dashboard
# ---------------------------------------------------------------------------
@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    keys = get_api_keys()
    ffmpeg_ok = False
    encoder = "unknown"
    try:
        ffmpeg_bin = resolve_ffmpeg()
        ffmpeg_ok = bool(ffmpeg_bin)
        encoder = resolve_video_encoder()
    except Exception:
        pass
    return {
        "status": "ok",
        "ffmpeg_ok": ffmpeg_ok,
        "encoder": encoder,
        "gemini_configured": bool(keys["gemini_api_key"]),
        "groq_configured": bool(keys["groq_api_key"]),
        "scheduler_running": bool(_SCHEDULER and _SCHEDULER.running),
        "workbook_path": str(WORKBOOK_PATH),
    }


@app.get("/api/dashboard")
def api_dashboard() -> Dict[str, Any]:
    with get_conn() as conn:
        counts = {
            "campaigns": conn.execute("SELECT COUNT(*) FROM campaigns").fetchone()[0],
            "sources": conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0],
            "clips": conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0],
            "variants": conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0],
            "posts": conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0],
            "errors": (
                conn.execute("SELECT COUNT(*) FROM sources WHERE status='error'").fetchone()[0]
                + conn.execute("SELECT COUNT(*) FROM clips WHERE status='error'").fetchone()[0]
                + conn.execute("SELECT COUNT(*) FROM variants WHERE status='error'").fetchone()[0]
                + conn.execute("SELECT COUNT(*) FROM posts WHERE status='error'").fetchone()[0]
            ),
        }
        logs = rows_to_dicts(conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 40").fetchall())
    winners = list_winners()
    stuck = check_stuck_rows(60)
    return {
        "counts": counts,
        "winners_count": sum(1 for w in winners if w["winner"] == "YES"),
        "total_views": sum(int(w["views"] or 0) for w in winners),
        "stuck_rows": stuck,
        "logs": logs,
        "keys": {
            "gemini_configured": bool(get_api_keys()["gemini_api_key"]),
            "groq_configured": bool(get_api_keys()["groq_api_key"]),
        },
    }


# ---------------------------------------------------------------------------
# Campaigns & Sourcing Strategist
# ---------------------------------------------------------------------------
@app.get("/api/campaigns")
def api_list_campaigns() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(conn.execute("SELECT * FROM campaigns ORDER BY created_at DESC").fetchall())


@app.post("/api/campaigns")
def api_create_campaign(body: CampaignCreate) -> Dict[str, Any]:
    now = utc_now()
    with get_conn() as conn:
        cid = next_id(conn, "campaigns", "campaign_id", "CAMP")
        conn.execute(
            """
            INSERT INTO campaigns (campaign_id, name, campaign_url, min_views, rules, niche, accent_colour, logo_path, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                cid,
                body.name.strip(),
                body.campaign_url.strip(),
                body.min_views,
                body.rules.strip(),
                body.niche.strip(),
                (body.accent_colour or "#00E5FF").strip(),
                body.logo_path.strip(),
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM campaigns WHERE campaign_id=?", (cid,)).fetchone()
    sync_workbook()
    return dict(row)


@app.put("/api/campaigns/{campaign_id}")
def api_update_campaign(campaign_id: str, body: CampaignUpdate) -> Dict[str, Any]:
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(400, "No fields to update")
    fields["updated_at"] = utc_now()
    with get_conn() as conn:
        sets = ", ".join(f"{k}=?" for k in fields)
        conn.execute(f"UPDATE campaigns SET {sets} WHERE campaign_id=?", (*fields.values(), campaign_id))
        row = conn.execute("SELECT * FROM campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"Campaign not found: {campaign_id}")
    sync_workbook()
    return dict(row)


@app.post("/api/campaigns/{campaign_id}/logo")
async def api_upload_campaign_logo(campaign_id: str, file: UploadFile = File(...)) -> Dict[str, Any]:
    ext = Path(file.filename or "logo.png").suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        raise HTTPException(400, f"Unsupported logo extension: {ext}")
    logo_dir = DATA_DIR / "logos"
    logo_dir.mkdir(parents=True, exist_ok=True)
    dest = logo_dir / f"{campaign_id}{ext}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    with get_conn() as conn:
        conn.execute(
            "UPDATE campaigns SET logo_path=?, updated_at=? WHERE campaign_id=?",
            (str(dest), utc_now(), campaign_id),
        )
        row = conn.execute("SELECT * FROM campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(404, f"Campaign not found: {campaign_id}")
    sync_workbook()
    return dict(row)


@app.delete("/api/campaigns/{campaign_id}")
def api_delete_campaign(campaign_id: str) -> Dict[str, str]:
    with get_conn() as conn:
        used = conn.execute("SELECT COUNT(*) FROM sources WHERE campaign_id=?", (campaign_id,)).fetchone()[0]
        if used:
            raise HTTPException(400, "Campaign has linked sources; archive instead or remove sources first.")
        conn.execute("DELETE FROM campaigns WHERE campaign_id=?", (campaign_id,))
    sync_workbook()
    return {"deleted": campaign_id}


@app.get("/api/sourcing/playbook")
def api_sourcing_playbook() -> Dict[str, Any]:
    return SOURCING_PLAYBOOK


@app.post("/api/sourcing/probe")
def api_sourcing_probe(body: ProbeRequest) -> Dict[str, Any]:
    rules = ""
    if body.campaign_id:
        with get_conn() as conn:
            camp = conn.execute("SELECT rules FROM campaigns WHERE campaign_id=?", (body.campaign_id,)).fetchone()
            if camp:
                rules = camp["rules"]
    try:
        return analyze_source_clippability(body.source_url.strip(), campaign_rules=rules, use_ai=body.use_ai)
    except Exception as exc:
        raise HTTPException(400, f"Probe failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Sources & Pipeline Intake (CE W1 + CE Console Pipeline)
# ---------------------------------------------------------------------------
@app.get("/api/sources")
def api_list_sources() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT source_id, campaign_id, campaign_url, source_url, title, platform, duration_sec,
                       resolution, fps, clippability_score, clippability_notes, drive_link, s3_key,
                       clips_found, status, error_details, added_at, updated_at
                FROM sources ORDER BY added_at DESC
                """
            ).fetchall()
        )


@app.get("/api/sources/{source_id}")
def api_get_source(source_id: str) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Source not found")
        data = dict(row)
        data["transcript"] = json.loads(data.pop("transcript_json") or "{}")
        data["audio_spikes"] = json.loads(data.pop("audio_spikes_json") or "[]")
        data["clips"] = rows_to_dicts(conn.execute("SELECT * FROM clips WHERE source_id=? ORDER BY start_sec", (source_id,)).fetchall())
        data["variants"] = rows_to_dicts(conn.execute("SELECT * FROM variants WHERE source_id=? ORDER BY created_at DESC", (source_id,)).fetchall())
        return data


@app.post("/api/sources")
def api_submit_source(body: SourceSubmit, bg: BackgroundTasks) -> Dict[str, Any]:
    try:
        row = create_source_row(body.campaign_id, body.source_url.strip(), run_probe=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if body.auto_run:
        t = threading.Thread(target=_run_background_pipeline, args=(row["source_id"],), daemon=True)
        t.start()
    return row


@app.post("/api/sources/upload")
async def api_upload_source(
    campaign_id: str = Form(...),
    auto_run: bool = Form(True),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    upload_dir = SOURCES_DIR / "_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "upload.mp4").name
    dest = upload_dir / f"{utc_now().replace(':', '-')}_{safe_name}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        row = create_source_row(campaign_id, str(dest), run_probe=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if auto_run:
        t = threading.Thread(target=_run_background_pipeline, args=(row["source_id"],), daemon=True)
        t.start()
    return row


@app.post("/api/workflows/w1/{source_id}")
def api_trigger_w1(source_id: str) -> Dict[str, Any]:
    t = threading.Thread(target=run_w1_intake_and_clip_finder, args=(source_id,), daemon=True)
    t.start()
    return {"started": "W1", "source_id": source_id}


@app.post("/api/workflows/pipeline/{source_id}")
def api_trigger_pipeline(source_id: str) -> Dict[str, Any]:
    t = threading.Thread(target=_run_background_pipeline, args=(source_id,), daemon=True)
    t.start()
    return {"started": "CE_Console_Pipeline", "source_id": source_id}


@app.post("/api/workflows/w2")
def api_trigger_w2(body: Optional[BatchIdsReq] = None) -> Dict[str, Any]:
    return run_w2_cutter(clip_ids=body.ids if body else None)


@app.post("/api/workflows/w3")
def api_trigger_w3(body: Optional[BatchIdsReq] = None) -> Dict[str, Any]:
    return run_w3_variant_planner(clip_ids=body.ids if body else None)


@app.post("/api/workflows/w4")
def api_trigger_w4(body: Optional[BatchIdsReq] = None) -> Dict[str, Any]:
    return run_w4_renderer(variant_ids=body.ids if body else None)


@app.post("/api/workflows/w5")
def api_trigger_w5(body: Optional[BatchIdsReq] = None) -> Dict[str, Any]:
    return run_w5_publisher(post_ids=body.ids if body else None)


@app.post("/api/workflows/w6")
def api_trigger_w6() -> Dict[str, Any]:
    return run_w6_views_fetcher()


# ---------------------------------------------------------------------------
# Clips, Variants & Downloads
# ---------------------------------------------------------------------------
@app.get("/api/clips")
def api_list_clips() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT clip_id, source_id, campaign_id, start_sec, end_sec, duration_sec, hook, reason,
                       category, energy_score, transcript_excerpt, drive_link, s3_key, local_path,
                       status, error_details, created_at, updated_at
                FROM clips ORDER BY created_at DESC
                """
            ).fetchall()
        )


@app.get("/api/clips/{clip_id}/download")
def api_download_clip(clip_id: str):
    with get_conn() as conn:
        row = conn.execute("SELECT local_path FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
    if not row or not row["local_path"] or not Path(row["local_path"]).exists():
        raise HTTPException(404, "Cut clip file not found")
    return FileResponse(row["local_path"], media_type="video/mp4", filename=f"{clip_id}.mp4")


@app.get("/api/variants")
def api_list_variants() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT v.*, r.framing, r.caption_style, r.caption_position, r.text_colour, r.top_text AS recipe_top_text,
                       c.hook, c.duration_sec
                FROM variants v
                JOIN recipes r ON v.recipe_id = r.recipe_id
                JOIN clips c ON v.clip_id = c.clip_id
                ORDER BY v.created_at DESC
                """
            ).fetchall()
        )


@app.get("/api/variants/{variant_id}/download")
def api_download_variant(variant_id: str):
    with get_conn() as conn:
        row = conn.execute("SELECT local_path, recipe_id FROM variants WHERE variant_id=?", (variant_id,)).fetchone()
    if not row or not row["local_path"] or not Path(row["local_path"]).exists():
        raise HTTPException(404, "Rendered variant file not found")
    return FileResponse(row["local_path"], media_type="video/mp4", filename=f"{variant_id}_{row['recipe_id']}.mp4")


@app.get("/api/sources/{source_id}/bundle.zip")
def api_download_source_bundle(source_id: str):
    with get_conn() as conn:
        src = conn.execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
        if not src:
            raise HTTPException(404, "Source not found")
        clips = rows_to_dicts(conn.execute("SELECT * FROM clips WHERE source_id=?", (source_id,)).fetchall())
        variants = rows_to_dicts(conn.execute("SELECT * FROM variants WHERE source_id=?", (source_id,)).fetchall())

    zip_path = EXPORTS_DIR / f"{source_id}_clipping_bundle.zip"
    tmp_zip = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as zf:
        manifest = {"source_id": source_id, "title": src["title"], "clips": [], "variants": []}
        for c in clips:
            lp = Path(c.get("local_path") or "")
            if lp.exists():
                zf.write(lp, arcname=f"cuts/{c['clip_id']}.mp4")
            manifest["clips"].append(
                {k: c[k] for k in ("clip_id", "start_sec", "end_sec", "duration_sec", "hook", "category", "energy_score")}
            )
        for v in variants:
            lp = Path(v.get("local_path") or "")
            if lp.exists():
                zf.write(lp, arcname=f"variants/{v['variant_id']}_{v['recipe_id']}.mp4")
            manifest["variants"].append(
                {k: v[k] for k in ("variant_id", "clip_id", "recipe_id", "top_text", "caption", "hashtags", "status")}
            )
        zf.writestr("manifest_captions.json", json.dumps(manifest, indent=2))
    tmp_zip.replace(zip_path)
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{source_id}_clipping_bundle.zip",
    )


# ---------------------------------------------------------------------------
# Posts, Accounts, Winners (CE W5, CE W6, CE Account Connected)
# ---------------------------------------------------------------------------
@app.get("/api/posts")
def api_list_posts() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(
            conn.execute(
                """
                SELECT p.*, v.recipe_id, v.top_text, v.caption, v.hashtags, v.drive_link AS variant_drive_link,
                       a.channel_name, a.handle
                FROM posts p
                LEFT JOIN variants v ON p.variant_id = v.variant_id
                LEFT JOIN accounts a ON p.account_id = a.account_id
                ORDER BY p.created_at DESC
                """
            ).fetchall()
        )


@app.post("/api/posts/schedule")
def api_schedule_post(body: SchedulePostReq) -> Dict[str, Any]:
    try:
        return schedule_post(body.variant_id, body.account_id, body.scheduled_at)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/winners")
def api_list_winners() -> List[Dict[str, Any]]:
    return list_winners()


@app.get("/api/accounts")
def api_list_accounts() -> List[Dict[str, Any]]:
    # Never leaks account_tokens secrets
    with get_conn() as conn:
        return rows_to_dicts(conn.execute("SELECT * FROM accounts ORDER BY account_id").fetchall())


@app.post("/api/accounts")
def api_connect_account(body: AccountConnect) -> Dict[str, Any]:
    return connect_account(
        platform=body.platform,
        channel_name=body.channel_name,
        handle=body.handle,
        external_id=body.external_id,
        token_json=body.token_json,
        refresh_token=body.refresh_token,
    )


# ---------------------------------------------------------------------------
# Recipes, Config, Keys, Jobs, Cancel/Retry, Workbook
# ---------------------------------------------------------------------------
@app.get("/api/recipes")
def api_list_recipes() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(conn.execute("SELECT * FROM recipes ORDER BY recipe_id").fetchall())


@app.post("/api/recipes")
def api_create_recipe(body: RecipeCreate) -> Dict[str, Any]:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO recipes (recipe_id, active, framing, caption_style, caption_position, text_colour, top_text, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (body.recipe_id, body.active, body.framing, body.caption_style, body.caption_position, body.text_colour, body.top_text, body.notes),
        )
        row = conn.execute("SELECT * FROM recipes WHERE recipe_id=?", (body.recipe_id,)).fetchone()
    sync_workbook()
    return dict(row)


@app.put("/api/recipes/{recipe_id}")
def api_update_recipe(recipe_id: str, body: RecipeUpdate) -> Dict[str, Any]:
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(400, "No fields to update")
    with get_conn() as conn:
        sets = ", ".join(f"{k}=?" for k in fields)
        conn.execute(f"UPDATE recipes SET {sets} WHERE recipe_id=?", (*fields.values(), recipe_id))
        row = conn.execute("SELECT * FROM recipes WHERE recipe_id=?", (recipe_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Recipe not found")
    sync_workbook()
    return dict(row)


@app.get("/api/config")
def api_get_config() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(conn.execute("SELECT * FROM config ORDER BY key").fetchall())


@app.put("/api/config")
def api_update_config(body: ConfigUpdate) -> Dict[str, str]:
    for k, v in body.updates.items():
        set_config_value(k, str(v))
    sync_workbook()
    return {"status": "updated"}


def _mask(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return secret[:4] + "..." + secret[-4:]


@app.get("/api/settings/keys")
def api_get_keys() -> Dict[str, Any]:
    env = load_env_dict()
    keys = get_api_keys()
    cfg = get_config_map()
    return {
        "gemini_configured": bool(keys["gemini_api_key"]),
        "gemini_masked": _mask(keys["gemini_api_key"]),
        "groq_configured": bool(keys["groq_api_key"]),
        "groq_masked": _mask(keys["groq_api_key"]),
        "ai_provider": cfg.get("ai_provider", "auto"),
        "gemini_model": cfg.get("gemini_model", "gemini-3.8-flash"),
        "groq_model": cfg.get("groq_model", "openai/gpt-oss-120b"),
        "groq_whisper_model": cfg.get("groq_whisper_model", "whisper-large-v3-turbo"),
        "s3_bucket": env.get("S3_BUCKET", ""),
        "s3_region": env.get("S3_REGION", "us-east-1"),
        "google_sheets_spreadsheet_id": env.get("GOOGLE_SHEETS_SPREADSHEET_ID", ""),
        "google_drive_folder_id": env.get("GOOGLE_DRIVE_FOLDER_ID", ""),
    }


@app.put("/api/settings/keys")
def api_save_keys(body: KeysUpdate) -> Dict[str, Any]:
    env_updates: Dict[str, str] = {}
    if body.gemini_api_key is not None and body.gemini_api_key != "":
        env_updates["GEMINI_API_KEY"] = body.gemini_api_key
    if body.groq_api_key is not None and body.groq_api_key != "":
        env_updates["GROQ_API_KEY"] = body.groq_api_key
    if body.s3_bucket is not None:
        env_updates["S3_BUCKET"] = body.s3_bucket
    if body.s3_region is not None:
        env_updates["S3_REGION"] = body.s3_region
    if body.aws_access_key_id is not None and body.aws_access_key_id != "":
        env_updates["AWS_ACCESS_KEY_ID"] = body.aws_access_key_id
    if body.aws_secret_access_key is not None and body.aws_secret_access_key != "":
        env_updates["AWS_SECRET_ACCESS_KEY"] = body.aws_secret_access_key
    if body.google_service_account_json is not None and body.google_service_account_json != "":
        env_updates["GOOGLE_SERVICE_ACCOUNT_JSON"] = body.google_service_account_json
    if body.google_sheets_spreadsheet_id is not None:
        env_updates["GOOGLE_SHEETS_SPREADSHEET_ID"] = body.google_sheets_spreadsheet_id
    if body.google_drive_folder_id is not None:
        env_updates["GOOGLE_DRIVE_FOLDER_ID"] = body.google_drive_folder_id

    if env_updates:
        save_env_updates(env_updates)

    for cfg_key, val in (
        ("ai_provider", body.ai_provider),
        ("gemini_model", body.gemini_model),
        ("groq_model", body.groq_model),
        ("groq_whisper_model", body.groq_whisper_model),
    ):
        if val is not None and val != "":
            set_config_value(cfg_key, val)
    sync_workbook()
    return api_get_keys()


@app.post("/api/settings/test-keys")
def api_test_keys() -> Dict[str, Any]:
    cfg = get_config_map()
    return test_ai_keys(
        gemini_model=cfg.get("gemini_model", "gemini-3.8-flash"),
        groq_model=cfg.get("groq_model", "openai/gpt-oss-120b"),
    )


@app.get("/api/jobs")
def api_list_jobs() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(conn.execute("SELECT * FROM engine_jobs ORDER BY updated_at DESC LIMIT 100").fetchall())


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> Dict[str, Any]:
    job = get_engine_job(job_id)
    if not job:
        raise HTTPException(404, "Engine job not found")
    return job


@app.post("/api/cancel/{row_type}/{row_id}")
def api_cancel_row(row_type: str, row_id: str) -> Dict[str, Any]:
    try:
        return cancel_row(row_type, row_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/retry/{row_type}/{row_id}")
def api_retry_row(row_type: str, row_id: str, body: Optional[RetryReq] = None) -> Dict[str, Any]:
    try:
        return retry_row(row_type, row_id, allow_cancelled=bool(body and body.allow_cancelled))
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/workbook/download")
def api_download_workbook():
    path = sync_workbook()
    return FileResponse(
        path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="Clipping_Control.xlsx",
    )


@app.post("/api/workbook/sync-sheets")
def api_sync_google_sheets() -> Dict[str, Any]:
    try:
        return sync_google_sheets()
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/logs")
def api_list_logs() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        return rows_to_dicts(conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 100").fetchall())


# Mount Clip Console UI last so /api routes always take precedence
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
