"""Central configuration management for Clipping Engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

from dotenv import dotenv_values, set_key

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SOURCES_DIR = DATA_DIR / "sources"
CUTS_DIR = DATA_DIR / "cuts"
VARIANTS_DIR = DATA_DIR / "variants"
DOWNLOADS_DIR = DATA_DIR / "downloads"
EXPORTS_DIR = DATA_DIR / "exports"
DB_PATH = DATA_DIR / "clipping_engine.db"
WORKBOOK_PATH = BASE_DIR / "Clipping_Control.xlsx"
ENV_PATH = BASE_DIR / ".env"

for _d in (DATA_DIR, SOURCES_DIR, CUTS_DIR, VARIANTS_DIR, DOWNLOADS_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_CLIP_FINDER_PROMPT = """You are a short-form video editor and viral clipping strategist. Read this timestamped transcript (plus audio energy spike markers) and find the moments that could stand alone as {{min_clip_sec}} to {{max_clip_sec}} second clips.

A moment qualifies when it has at least one of:
- a strong hook in its first line: a bold claim, contrarian take, shocking stat, or irresistible curiosity gap
- an emotional peak: anger, laughter, shock, rage, gasp, dead-silence contrast, or vulnerability
- heat: a disagreement, a call-out, rising stakes, debate tension, or fast chat/banter spike
- a payoff: a self-contained micro-story that lands, a sharp lesson, a clutch gaming moment, or a punchline

Clippability rules:
- Be generous. When unsure, include the moment. Aim for up to 10 high-value candidates per 30 minutes of source.
- Overlapping clips are fine when each cut has a distinct hook or angle.
- Start each clip on the hook line itself, NOT the slow lead-up.
- End cleanly right after the payoff/punchline.
- Use ONLY timestamps that appear in the transcript (snapped cleanly to spoken sentences).
- Score each clip 1-100 based on viral retention potential and audio/emotional energy.

Campaign rules, to be strictly followed when present:
{{rules}}

Return ONLY valid JSON: an array of objects with keys:
"start_sec" (number), "end_sec" (number), "hook" (string, catchy <=100 chars), "reason" (string), "score" (integer 1-100), "hook_score" (integer 1-100), "retention_score" (integer 1-100), "payoff_score" (integer 1-100), "category" ("emotional_spike"|"micro_story"|"hot_take"|"tutorial"|"gaming_clutch")."""

DEFAULT_CONFIG_ROWS = {
    "views_every_hours": ("6", "How often W6 Views Fetcher polls tracked posts (hours)"),
    "track_days": ("30", "How many days after publishing W6 keeps tracking post views"),
    "ai_provider": ("auto", "Primary LLM provider: auto | gemini | groq"),
    "gemini_model": ("gemini-3.8-flash", "Gemini model for clip finding & variant copy"),
    "groq_model": ("openai/gpt-oss-120b", "Groq LLM model for clip finding & variant copy"),
    "groq_whisper_model": ("whisper-large-v3-turbo", "Groq Whisper model for speech-to-text"),
    "min_clip_sec": ("20", "Minimum candidate clip length in seconds"),
    "max_clip_sec": ("90", "Maximum candidate clip length in seconds"),
    "max_cut_batch": ("5", "Maximum clips W2 Cutter claims per cycle"),
    "max_clips_per_source": ("10", "Maximum top-scored clips saved per source video"),
    "remove_dead_air": ("yes", "Tighten silent pauses > 0.5s during 9:16 variant rendering (yes|no)"),
    "post_spacing_minutes": ("180", "Default minutes between scheduled posts per account"),
    "min_source_height": ("1080", "Recommended minimum video height for crisp 9:16 crop"),
    "clip_finder_prompt": (DEFAULT_CLIP_FINDER_PROMPT, "Prompt template used by W1 Clip Finder"),
}


def ensure_env_file() -> None:
    if not ENV_PATH.exists():
        example = BASE_DIR / ".env.example"
        if example.exists():
            ENV_PATH.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            ENV_PATH.write_text("", encoding="utf-8")


def load_env_dict() -> Dict[str, str]:
    ensure_env_file()
    vals = dotenv_values(ENV_PATH)
    merged: Dict[str, str] = {}
    for k, v in vals.items():
        if v is not None:
            merged[k] = v
    for k in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GOOGLE_API_KEY",
        "AI_PROVIDER",
        "GEMINI_MODEL",
        "GROQ_MODEL",
        "GROQ_WHISPER_MODEL",
        "FFMPEG_ENCODER",
        "S3_BUCKET",
        "S3_REGION",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "GOOGLE_SERVICE_ACCOUNT_JSON",
        "GOOGLE_SHEETS_SPREADSHEET_ID",
        "GOOGLE_DRIVE_FOLDER_ID",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
        "YOUTUBE_CLIENT_SECRETS_FILE",
        "INSTAGRAM_GRAPH_VERSION",
    ):
        env_val = os.environ.get(k)
        if env_val:
            merged[k] = env_val
    return merged


def get_api_keys() -> Dict[str, str]:
    env = load_env_dict()
    gemini_key = (env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or "").strip()
    groq_key = (env.get("GROQ_API_KEY") or "").strip()
    return {
        "gemini_api_key": gemini_key,
        "groq_api_key": groq_key,
    }


def save_env_updates(updates: Dict[str, str]) -> None:
    ensure_env_file()
    for key, val in updates.items():
        clean_val = "" if val is None else str(val).strip()
        set_key(str(ENV_PATH), key, clean_val)
        if clean_val:
            os.environ[key] = clean_val
        elif key in os.environ:
            del os.environ[key]
