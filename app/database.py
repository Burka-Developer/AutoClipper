"""SQLite control plane & isolated token vault mirroring Clipping Control + Supabase."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import DB_PATH, DEFAULT_CONFIG_ROWS


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def get_conn(db_path: Path = DB_PATH):
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS campaigns (
                campaign_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                campaign_url TEXT NOT NULL,
                min_views INTEGER NOT NULL DEFAULT 10000,
                rules TEXT NOT NULL DEFAULT '',
                niche TEXT NOT NULL DEFAULT 'general',
                accent_colour TEXT NOT NULL DEFAULT '#00E5FF',
                logo_path TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                source_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                campaign_url TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                platform TEXT NOT NULL DEFAULT 'youtube',
                duration_sec REAL DEFAULT 0,
                resolution TEXT DEFAULT '',
                fps REAL DEFAULT 0,
                clippability_score INTEGER DEFAULT 0,
                clippability_notes TEXT DEFAULT '',
                transcript_json TEXT DEFAULT '',
                audio_spikes_json TEXT DEFAULT '',
                s3_key TEXT DEFAULT '',
                drive_link TEXT DEFAULT '',
                local_video_path TEXT DEFAULT '',
                local_audio_path TEXT DEFAULT '',
                clips_found INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'new',
                error_details TEXT DEFAULT '',
                added_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id)
            );

            CREATE TABLE IF NOT EXISTS clips (
                clip_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                campaign_id TEXT NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                hook TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'micro_story',
                energy_score INTEGER NOT NULL DEFAULT 50,
                transcript_excerpt TEXT NOT NULL DEFAULT '',
                words_json TEXT NOT NULL DEFAULT '[]',
                drive_link TEXT DEFAULT '',
                s3_key TEXT DEFAULT '',
                local_path TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'new',
                error_details TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES sources(source_id),
                FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id)
            );

            CREATE TABLE IF NOT EXISTS recipes (
                recipe_id TEXT PRIMARY KEY,
                active TEXT NOT NULL DEFAULT 'yes',
                framing TEXT NOT NULL DEFAULT 'blur',
                caption_style TEXT NOT NULL DEFAULT 'bold',
                caption_position TEXT NOT NULL DEFAULT 'bottom',
                text_colour TEXT NOT NULL DEFAULT 'white',
                top_text TEXT NOT NULL DEFAULT 'on',
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS variants (
                variant_id TEXT PRIMARY KEY,
                clip_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                recipe_id TEXT NOT NULL,
                top_text TEXT NOT NULL DEFAULT '',
                caption TEXT NOT NULL DEFAULT '',
                hashtags TEXT NOT NULL DEFAULT '',
                drive_link TEXT DEFAULT '',
                s3_key TEXT DEFAULT '',
                local_path TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'new',
                error_details TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (clip_id) REFERENCES clips(clip_id),
                FOREIGN KEY (source_id) REFERENCES sources(source_id),
                FOREIGN KEY (recipe_id) REFERENCES recipes(recipe_id)
            );

            CREATE TABLE IF NOT EXISTS accounts (
                account_id TEXT PRIMARY KEY,
                platform TEXT NOT NULL,
                channel_name TEXT NOT NULL,
                handle TEXT NOT NULL DEFAULT '',
                external_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'connected',
                last_published_at TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            -- Strictly isolated token storage (equivalent to Supabase account_tokens with RLS)
            CREATE TABLE IF NOT EXISTS account_tokens (
                account_id TEXT PRIMARY KEY,
                external_id TEXT NOT NULL DEFAULT '',
                platform TEXT NOT NULL,
                token_json TEXT NOT NULL DEFAULT '{}',
                refresh_token TEXT NOT NULL DEFAULT '',
                expires_at TEXT DEFAULT '',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (account_id) REFERENCES accounts(account_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS posts (
                post_id TEXT PRIMARY KEY,
                variant_id TEXT NOT NULL,
                account_id TEXT NOT NULL,
                platform TEXT NOT NULL,
                scheduled_at TEXT NOT NULL,
                posted_at TEXT DEFAULT '',
                post_url TEXT DEFAULT '',
                external_post_id TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'scheduled',
                views INTEGER NOT NULL DEFAULT 0,
                views_checked_at TEXT DEFAULT '',
                submitted TEXT NOT NULL DEFAULT 'no',
                error_details TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (variant_id) REFERENCES variants(variant_id),
                FOREIGN KEY (account_id) REFERENCES accounts(account_id)
            );

            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                description TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS engine_jobs (
                job_id TEXT PRIMARY KEY,
                row_id TEXT NOT NULL,
                row_type TEXT NOT NULL,
                workflow TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                attempts INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL DEFAULT '{}',
                result_json TEXT NOT NULL DEFAULT '{}',
                error_details TEXT DEFAULT '',
                started_at TEXT DEFAULT '',
                finished_at TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow TEXT NOT NULL,
                row_id TEXT DEFAULT '',
                level TEXT NOT NULL DEFAULT 'INFO',
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Migrate older databases: add branding columns on campaigns
        camp_cols = {row[1] for row in conn.execute("PRAGMA table_info(campaigns)").fetchall()}
        if "accent_colour" not in camp_cols:
            conn.execute("ALTER TABLE campaigns ADD COLUMN accent_colour TEXT NOT NULL DEFAULT '#00E5FF'")
        if "logo_path" not in camp_cols:
            conn.execute("ALTER TABLE campaigns ADD COLUMN logo_path TEXT NOT NULL DEFAULT ''")

        # Seed Recipes V1-V6 from the specification
        seed_recipes = [
            ("V1", "yes", "blur", "bold", "bottom", "white", "on", "Blurred 9:16 fill + heavy 2-3 word bold captions + top hook"),
            ("V2", "yes", "black", "oneword", "middle", "white", "on", "Black letterbox + centered single-word pop captions + top hook"),
            ("V3", "yes", "white", "kinetic", "bottom", "black", "on", "Clean white frame + kinetic karaoke highlight + black text + top hook"),
            ("V4", "no", "blur", "invert", "bottom", "white", "off", "Blurred fill + inverted solid-box captions (disabled by default)"),
            ("V5", "no", "crop", "headline", "top", "white", "on", "Full 9:16 center crop + top headline subtitle banner"),
            ("V6", "yes", "stack", "split", "middle", "white", "off", "Streamer webcam (auto-detected) on top + gameplay below + white/cyan caption on the seam"),
        ]
        for r in seed_recipes:
            conn.execute(
                """
                INSERT OR IGNORE INTO recipes
                (recipe_id, active, framing, caption_style, caption_position, text_colour, top_text, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                r,
            )

        now = utc_now()
        for key, (val, desc) in DEFAULT_CONFIG_ROWS.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO config (key, value, description, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, val, desc, now),
            )
        # Migrate deprecated model defaults automatically
        conn.execute(
            "UPDATE config SET value='gemini-3.8-flash', updated_at=? WHERE key='gemini_model' AND value='gemini-2.5-flash'",
            (now,),
        )
        conn.execute(
            "UPDATE config SET value='openai/gpt-oss-120b', updated_at=? WHERE key='groq_model' AND value='llama-3.3-70b-versatile'",
            (now,),
        )

        # Seed starter campaigns so the operator can immediately test and customize
        starter_campaigns = [
            (
                "CAMP0001",
                "GTA 6 Launch & RP Viral Clips",
                "https://whop.com/content-rewards/gta6-demo",
                25000,
                "1080p 60fps minimum. Streamer Mode audio (no copyrighted radio music). Must include #GTA6 in caption. Keep hook within first 2 seconds. No hate speech or TOS violations.",
                "gaming",
                "active",
                now,
                now,
            ),
            (
                "CAMP0002",
                "Podcast & Founder Micro-Stories",
                "https://clipping.io/campaigns/founder-podcasts",
                10000,
                "Self-contained 25-75s stories or contrarian takes. Start right on the hook line. Burn clean legible captions. Credit speaker handle in description.",
                "podcast",
                "active",
                now,
                now,
            ),
            (
                "CAMP0003",
                "Tech & AI Devlogs Breakdown",
                "https://youtube.com/playlist?list=PL_TECH_DEVLOGS",
                5000,
                "Focus on secrets, mistakes, benchmarks, or surprising demos. Keep 9:16 framing clear of subtitles/UI.",
                "tech",
                "active",
                now,
                now,
            ),
        ]
        for c in starter_campaigns:
            conn.execute(
                """
                INSERT OR IGNORE INTO campaigns
                (campaign_id, name, campaign_url, min_views, rules, niche, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                c,
            )


def next_id(conn: sqlite3.Connection, table: str, id_col: str, prefix: str, width: int = 4) -> str:
    rows = conn.execute(f"SELECT {id_col} FROM {table}").fetchall()
    max_num = 0
    for r in rows:
        val = str(r[0] or "")
        if val.startswith(prefix):
            suffix = val[len(prefix) :]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    return f"{prefix}{max_num + 1:0{width}d}"


def log_event(workflow: str, message: str, row_id: str = "", level: str = "INFO", db_path: Path = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_logs (workflow, row_id, level, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (workflow, row_id, level, message, utc_now()),
        )


def get_config_map(db_path: Path = DB_PATH) -> Dict[str, str]:
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM config").fetchall()
        return {r["key"]: r["value"] for r in rows}


def set_config_value(key: str, value: str, description: Optional[str] = None, db_path: Path = DB_PATH) -> None:
    now = utc_now()
    with get_conn(db_path) as conn:
        existing = conn.execute("SELECT description FROM config WHERE key = ?", (key,)).fetchone()
        desc = description if description is not None else (existing["description"] if existing else "")
        conn.execute(
            """
            INSERT INTO config (key, value, description, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, description=excluded.description, updated_at=excluded.updated_at
            """,
            (key, value, desc, now),
        )


def list_winners(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Formula-equivalent view of Posts joined with Campaigns, Variants, Clips, Accounts."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.post_id,
                p.variant_id,
                p.account_id,
                a.channel_name,
                p.platform,
                p.post_url,
                p.status,
                p.views,
                p.views_checked_at,
                p.posted_at,
                p.submitted,
                v.recipe_id,
                v.top_text,
                c.clip_id,
                c.hook,
                c.source_id,
                camp.campaign_id,
                camp.name AS campaign_name,
                camp.campaign_url,
                camp.min_views,
                CASE WHEN p.views >= camp.min_views THEN 'YES' ELSE 'NO' END AS winner,
                ROUND(CASE WHEN camp.min_views > 0 THEN (CAST(p.views AS REAL) / camp.min_views) * 100.0 ELSE 0 END, 1) AS goal_pct
            FROM posts p
            JOIN variants v ON p.variant_id = v.variant_id
            JOIN clips c ON v.clip_id = c.clip_id
            JOIN campaigns camp ON c.campaign_id = camp.campaign_id
            LEFT JOIN accounts a ON p.account_id = a.account_id
            ORDER BY p.views DESC, p.created_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def rows_to_dicts(rows: Iterable[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]
