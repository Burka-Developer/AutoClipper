"""Clipping Control workbook generator (Excel .xlsx) + optional Google Sheets sync."""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .config import DB_PATH, WORKBOOK_PATH, load_env_dict
from .database import get_conn

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HEADER_FONT = Font(color="F8FAFC", bold=True, size=10)
CELL_FONT = Font(size=10)
_ILLEGAL_XL_RE = re.compile(r"(\x1b\[[0-9;]*[A-Za-z]|[\x00-\x08\x0b-\x0c\x0e-\x1f])")
_WB_LOCK = threading.Lock()


def _clean_cell(val: Any) -> Any:
    if isinstance(val, str):
        return _ILLEGAL_XL_RE.sub("", val)
    return val


def _write_sheet(ws, headers: List[str], rows: List[List[Any]]) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.freeze_panes = "A2"

    for row in rows:
        ws.append([_clean_cell(v) for v in row])
    for r_idx in range(2, len(rows) + 2):
        for c_idx in range(1, len(headers) + 1):
            ws.cell(row=r_idx, column=c_idx).font = CELL_FONT

    for col_idx, header in enumerate(headers, start=1):
        max_len = len(str(header))
        for row in rows[:200]:
            val = str(row[col_idx - 1] or "")
            max_len = max(max_len, min(len(val), 48))
        ws.column_dimensions[get_column_letter(col_idx)].width = max(max_len + 4, 12)


def sync_workbook(db_path: Path = DB_PATH, workbook_path: Path = WORKBOOK_PATH) -> Path:
    """Export all 9 Clipping Control tabs to Clipping_Control.xlsx with formula-driven Winners."""
    with _WB_LOCK:
        return _sync_workbook_locked(db_path=db_path, workbook_path=workbook_path)


def _sync_workbook_locked(db_path: Path = DB_PATH, workbook_path: Path = WORKBOOK_PATH) -> Path:
    wb = Workbook()
    # remove default sheet
    default_ws = wb.active

    with get_conn(db_path) as conn:
        campaigns = conn.execute(
            "SELECT campaign_id, name, campaign_url, min_views, rules, niche, accent_colour, logo_path, status, updated_at FROM campaigns ORDER BY campaign_id"
        ).fetchall()
        sources = conn.execute(
            "SELECT source_id, campaign_id, campaign_url, source_url, title, platform, duration_sec, resolution, fps, clippability_score, clips_found, drive_link, status, error_details, added_at FROM sources ORDER BY added_at DESC"
        ).fetchall()
        clips = conn.execute(
            "SELECT clip_id, source_id, campaign_id, start_sec, end_sec, duration_sec, hook, category, energy_score, drive_link, status, error_details, updated_at FROM clips ORDER BY created_at DESC"
        ).fetchall()
        variants = conn.execute(
            "SELECT variant_id, clip_id, source_id, recipe_id, top_text, caption, hashtags, drive_link, status, error_details, updated_at FROM variants ORDER BY created_at DESC"
        ).fetchall()
        posts = conn.execute(
            "SELECT post_id, variant_id, account_id, platform, scheduled_at, posted_at, post_url, status, views, views_checked_at, submitted FROM posts ORDER BY created_at DESC"
        ).fetchall()
        accounts = conn.execute(
            "SELECT account_id, platform, channel_name, handle, external_id, status, last_published_at FROM accounts ORDER BY account_id"
        ).fetchall()
        recipes = conn.execute(
            "SELECT recipe_id, active, framing, caption_style, caption_position, text_colour, top_text, notes FROM recipes ORDER BY recipe_id"
        ).fetchall()
        config = conn.execute(
            "SELECT key, value, description, updated_at FROM config ORDER BY key"
        ).fetchall()

    _write_sheet(
        wb.create_sheet("Campaigns"),
        ["campaign_id", "name", "campaign_url", "min_views", "rules", "niche", "accent_colour", "logo_path", "status", "updated_at"],
        [list(r) for r in campaigns],
    )
    _write_sheet(
        wb.create_sheet("Sources"),
        ["source_id", "campaign_id", "campaign_url", "source_url", "title", "platform", "duration_sec", "resolution", "fps", "clippability_score", "clips_found", "drive_link", "status", "error_details", "added_at"],
        [list(r) for r in sources],
    )
    _write_sheet(
        wb.create_sheet("Clips"),
        ["clip_id", "source_id", "campaign_id", "start_sec", "end_sec", "duration_sec", "hook", "category", "energy_score", "drive_link", "status", "error_details", "updated_at"],
        [list(r) for r in clips],
    )
    _write_sheet(
        wb.create_sheet("Variants"),
        ["variant_id", "clip_id", "source_id", "recipe_id", "top_text", "caption", "hashtags", "drive_link", "status", "error_details", "updated_at"],
        [list(r) for r in variants],
    )
    _write_sheet(
        wb.create_sheet("Posts"),
        ["post_id", "variant_id", "account_id", "platform", "scheduled_at", "posted_at", "post_url", "status", "views", "views_checked_at", "submitted"],
        [list(r) for r in posts],
    )
    _write_sheet(
        wb.create_sheet("Accounts"),
        ["account_id", "platform", "channel_name", "handle", "external_id", "status", "last_published_at"],
        [list(r) for r in accounts],
    )
    _write_sheet(
        wb.create_sheet("Recipes"),
        ["recipe_id", "active", "framing", "caption_style", "caption_position", "text_colour", "top_text", "notes"],
        [list(r) for r in recipes],
    )
    _write_sheet(
        wb.create_sheet("Config"),
        ["key", "value", "description", "updated_at"],
        [list(r) for r in config],
    )

    # Winners tab: formula-driven view referencing Posts, Variants, Clips, Campaigns (no manual typing)
    winners_rows: List[List[Any]] = []
    for idx in range(2, len(posts) + 2):
        # Posts columns: A=post_id, B=variant_id, C=account_id, D=platform, G=post_url, H=status, I=views, J=views_checked_at
        # Variants columns: A=variant_id, B=clip_id, D=recipe_id
        # Clips columns: A=clip_id, C=campaign_id, G=hook
        # Campaigns columns: A=campaign_id, B=name, D=min_views
        clip_lookup = f'INDEX(Variants!$B:$B,MATCH(B{idx},Variants!$A:$A,0))'
        camp_lookup = f'INDEX(Clips!$C:$C,MATCH({clip_lookup},Clips!$A:$A,0))'
        min_views_expr = f'IFERROR(INDEX(Campaigns!$D:$D,MATCH({camp_lookup},Campaigns!$A:$A,0)),0)'
        winners_rows.append(
            [
                f"=Posts!A{idx}",
                f"=Posts!B{idx}",
                f"=IFERROR(INDEX(Variants!$D:$D,MATCH(B{idx},Variants!$A:$A,0)),\"\")",
                f"=IFERROR(INDEX(Clips!$G:$G,MATCH({clip_lookup},Clips!$A:$A,0)),\"\")",
                f"=IFERROR(INDEX(Campaigns!$B:$B,MATCH({camp_lookup},Campaigns!$A:$A,0)),\"\")",
                f"=Posts!D{idx}",
                f"=Posts!G{idx}",
                f"=Posts!I{idx}",
                f"={min_views_expr}",
                f'=IF(H{idx}>=I{idx},"WINNER","TRACKING")',
                f"=Posts!J{idx}",
            ]
        )

    _write_sheet(
        wb.create_sheet("Winners"),
        ["post_id", "variant_id", "recipe_id", "hook", "campaign_name", "platform", "post_url", "views", "min_views", "winner_status", "views_checked_at"],
        winners_rows,
    )

    wb.remove(default_ws)
    workbook_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = workbook_path.with_name(f".{workbook_path.stem}.{uuid.uuid4().hex[:8]}.tmp.xlsx")
    wb.save(str(tmp_path))
    try:
        tmp_path.replace(workbook_path)
    except PermissionError:
        # e.g., user currently has Clipping_Control.xlsx open in Excel; don't crash workflow
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
    return workbook_path


def sync_google_sheets(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Optional one-way push to Google Sheets Clipping Control workbook if configured."""
    env = load_env_dict()
    sa_raw = (env.get("GOOGLE_SERVICE_ACCOUNT_JSON") or "").strip()
    sheet_id = (env.get("GOOGLE_SHEETS_SPREADSHEET_ID") or "").strip()
    if not sa_raw or not sheet_id:
        return {"synced": False, "reason": "Google Sheets credentials not configured"}

    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    if sa_raw.startswith("{"):
        creds = service_account.Credentials.from_service_account_info(json.loads(sa_raw), scopes=scopes)
    else:
        creds = service_account.Credentials.from_service_account_file(sa_raw, scopes=scopes)
    sheets = build("sheets", "v4", credentials=creds, cache_discovery=False)

    sync_workbook(db_path=db_path)
    from openpyxl import load_workbook

    wb = load_workbook(str(WORKBOOK_PATH), data_only=False)
    for title in wb.sheetnames:
        ws = wb[title]
        values = [[("" if cell is None else str(cell)) for cell in row] for row in ws.iter_rows(values_only=True)]
        sheets.spreadsheets().values().update(
            spreadsheetId=sheet_id,
            range=f"{title}!A1",
            valueInputOption="USER_ENTERED",
            body={"values": values},
        ).execute()
    return {"synced": True, "spreadsheet_id": sheet_id, "tabs": wb.sheetnames}
