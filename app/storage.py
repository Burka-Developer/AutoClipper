"""Local media storage + optional S3 and Google Drive uploaders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Optional

from .config import BASE_DIR, CUTS_DIR, SOURCES_DIR, VARIANTS_DIR, load_env_dict


def local_media_url(path: Path) -> str:
    """Return a Clip Console relative URL for a media file under data/."""
    try:
        rel = path.resolve().relative_to((BASE_DIR / "data").resolve())
        return "/media/" + rel.as_posix()
    except ValueError:
        return str(path)


def upload_to_s3(local_path: Path, s3_key: str) -> Optional[str]:
    env = load_env_dict()
    bucket = (env.get("S3_BUCKET") or "").strip()
    if not bucket:
        return None
    try:
        import boto3

        client = boto3.client(
            "s3",
            region_name=(env.get("S3_REGION") or "us-east-1").strip(),
            aws_access_key_id=(env.get("AWS_ACCESS_KEY_ID") or None),
            aws_secret_access_key=(env.get("AWS_SECRET_ACCESS_KEY") or None),
        )
        client.upload_file(str(local_path), bucket, s3_key)
        return f"s3://{bucket}/{s3_key}"
    except Exception as exc:
        raise RuntimeError(f"S3 upload failed: {exc}") from exc


def upload_to_google_drive(local_path: Path, filename: Optional[str] = None) -> Optional[str]:
    env = load_env_dict()
    sa_raw = (env.get("GOOGLE_SERVICE_ACCOUNT_JSON") or "").strip()
    folder_id = (env.get("GOOGLE_DRIVE_FOLDER_ID") or "").strip()
    if not sa_raw or not folder_id:
        return None
    try:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload

        scopes = ["https://www.googleapis.com/auth/drive.file"]
        if sa_raw.startswith("{"):
            creds = service_account.Credentials.from_service_account_info(json.loads(sa_raw), scopes=scopes)
        else:
            creds = service_account.Credentials.from_service_account_file(sa_raw, scopes=scopes)
        drive = build("drive", "v3", credentials=creds, cache_discovery=False)
        metadata = {"name": filename or local_path.name, "parents": [folder_id]}
        media = MediaFileUpload(str(local_path), resumable=True)
        created = (
            drive.files()
            .create(body=metadata, media_body=media, fields="id, webViewLink")
            .execute()
        )
        return created.get("webViewLink") or f"https://drive.google.com/file/d/{created['id']}/view"
    except Exception as exc:
        raise RuntimeError(f"Google Drive upload failed: {exc}") from exc


def publish_artifact(local_path: Path, s3_key: str) -> Dict[str, str]:
    """Store artifact locally and mirror to S3 / Google Drive when configured."""
    result: Dict[str, str] = {
        "local_path": str(local_path),
        "drive_link": local_media_url(local_path),
        "s3_key": "",
        "cloud_errors": "",
    }
    errors = []
    try:
        s3_uri = upload_to_s3(local_path, s3_key)
        if s3_uri:
            result["s3_key"] = s3_uri
    except Exception as exc:
        errors.append(str(exc))

    try:
        drive_url = upload_to_google_drive(local_path)
        if drive_url:
            result["drive_link"] = drive_url
    except Exception as exc:
        errors.append(str(exc))

    if errors:
        result["cloud_errors"] = "; ".join(errors)
    return result


def ensure_source_copy(src_file: Path, source_id: str) -> Path:
    dest_dir = SOURCES_DIR / source_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src_file.name
    if src_file.resolve() != dest.resolve():
        shutil.copy2(src_file, dest)
    return dest


def cut_output_path(source_id: str, clip_id: str) -> Path:
    d = CUTS_DIR / source_id
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{clip_id}.mp4"


def slugify(text: str, max_len: int = 40) -> str:
    """Lowercase ASCII slug safe for Windows/Linux filenames."""
    import re

    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    slug = slug[:max_len].rstrip("-")
    return slug or "clip"


def variant_filename(
    source_id: str,
    clip_order: int,
    recipe_id: str,
    framing: str = "",
    hook: str = "",
) -> str:
    """Ordered, human-readable name, e.g. S0001_clip01_V6-stack_yeah-there-you-go-bro.mp4."""
    style = f"{recipe_id}-{framing}" if framing else recipe_id
    return f"{source_id}_clip{max(1, int(clip_order)):02d}_{style}_{slugify(hook)}.mp4"


def variant_output_path(
    source_id: str,
    clip_id: str,
    variant_id: str,
    recipe_id: str,
    clip_order: Optional[int] = None,
    framing: str = "",
    hook: str = "",
) -> Path:
    """One flat folder per source so rendered clips sort in playback order."""
    if clip_order is None:
        d = VARIANTS_DIR / source_id / clip_id
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{variant_id}_{recipe_id}.mp4"
    d = VARIANTS_DIR / source_id
    d.mkdir(parents=True, exist_ok=True)
    return d / variant_filename(source_id, clip_order, recipe_id, framing, hook)
