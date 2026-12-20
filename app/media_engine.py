"""Media Engine: yt-dlp probing/downloading, audio energy spike detection, FFmpeg cutting & 9:16 ASS rendering."""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DATA_DIR, SOURCES_DIR, load_env_dict
from .vision_tracker import (
    PANEL_ASPECT,
    YUNET_MODEL,
    _facecam_box,
    _snap_to_overlay,
    build_pan_crop_expr,
    classify_clip_layout,
    detect_facecam as _vt_detect_facecam,
    track_subject_path,
)

detect_facecam = _vt_detect_facecam  # re-exported for callers/tests

FONT_FILE = Path(__file__).resolve().parent / "assets" / "fonts" / "Montserrat-ExtraBold.ttf"
PRO_FONT_NAME = "Montserrat ExtraBold"

HOOK_TRIGGER_WORDS = (
    "secret",
    "mistake",
    "nobody talks about",
    "insane",
    "here's why",
    "heres why",
    "truth",
    "lost $",
    "never do",
    "stop doing",
    "crazy",
    "wait until",
    "actually",
)

_ENCODER_CACHE: Optional[str] = None


def resolve_ffmpeg() -> str:
    bin_dir = DATA_DIR / "bin"
    bin_exe = bin_dir / "ffmpeg.exe"
    found = shutil.which("ffmpeg")
    if found:
        return found
    if bin_exe.exists():
        if str(bin_dir) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        return str(bin_exe)
    try:
        import imageio_ffmpeg

        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        bin_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, bin_exe)
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        return str(bin_exe)
    except Exception as exc:
        raise RuntimeError(f"FFmpeg binary not found in PATH or imageio-ffmpeg: {exc}") from exc


def _ytdlp_base_opts() -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "remote_components": ["ejs:github"],
    }
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    # YouTube's "Sign in to confirm you're not a bot" wants a signed-in session: use the user's own cookies.
    env = load_env_dict()
    cookie_file = (env.get("YTDLP_COOKIES_FILE") or "").strip()
    browser = (env.get("YTDLP_COOKIES_FROM_BROWSER") or "").strip().lower()
    if cookie_file:
        opts["cookiefile"] = cookie_file
    elif browser:
        opts["cookiesfrombrowser"] = (browser,)
    return opts


def resolve_ffprobe() -> Optional[str]:
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg_bin = Path(resolve_ffmpeg())
    candidate = ffmpeg_bin.with_name("ffprobe.exe" if ffmpeg_bin.suffix == ".exe" else "ffprobe")
    return str(candidate) if candidate.exists() else None


def resolve_video_encoder() -> str:
    global _ENCODER_CACHE
    if _ENCODER_CACHE:
        return _ENCODER_CACHE
    pref = (load_env_dict().get("FFMPEG_ENCODER") or "auto").lower().strip()
    if pref == "x264":
        _ENCODER_CACHE = "libx264"
        return _ENCODER_CACHE
    ffmpeg_bin = resolve_ffmpeg()
    if pref in ("auto", "nvenc"):
        try:
            probe = subprocess.run(
                [ffmpeg_bin, "-y", "-f", "lavfi", "-i", "color=black:s=64x64:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                capture_output=True,
                timeout=10,
            )
            if probe.returncode == 0:
                _ENCODER_CACHE = "h264_nvenc"
                return _ENCODER_CACHE
        except Exception:
            pass
    _ENCODER_CACHE = "libx264"
    return _ENCODER_CACHE


def _encoder_args(preset: str = "fast", crf: int = 20) -> List[str]:
    enc = resolve_video_encoder()
    if enc == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf + 6), "-b:v", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]


def probe_local_video(video_path: Path) -> Dict[str, Any]:
    ffprobe = resolve_ffprobe()
    info = {"width": 1920, "height": 1080, "fps": 30.0, "duration_sec": 0.0}
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            import json

            parsed = json.loads(proc.stdout or "{}")
            streams = parsed.get("streams") or [{}]
            s0 = streams[0]
            info["width"] = int(s0.get("width") or 1920)
            info["height"] = int(s0.get("height") or 1080)
            rfr = str(s0.get("r_frame_rate") or "30/1")
            if "/" in rfr:
                num, den = rfr.split("/", 1)
                info["fps"] = round(float(num) / max(float(den), 1.0), 2)
            fmt = parsed.get("format") or {}
            info["duration_sec"] = round(float(fmt.get("duration") or 0.0), 2)
            return info

    # Fallback parse from ffmpeg -i stderr
    ffmpeg_bin = resolve_ffmpeg()
    proc = subprocess.run([ffmpeg_bin, "-i", str(video_path)], capture_output=True, text=True)
    import re

    m_dim = re.search(r"(\d{3,4})x(\d{3,4})", proc.stderr or "")
    if m_dim:
        info["width"] = int(m_dim.group(1))
        info["height"] = int(m_dim.group(2))
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if m_dur:
        info["duration_sec"] = round(int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3)), 2)
    return info


def probe_source(source_url: str) -> Dict[str, Any]:
    """Pre-flight metadata & clippability probe (no video download)."""
    p = Path(source_url)
    if p.exists() and p.is_file():
        lv = probe_local_video(p)
        res = f"{lv['width']}x{lv['height']}"
        notes = []
        if lv["height"] < 1080:
            notes.append(f"Warning: {lv['height']}p is below 1080p recommended for crisp 9:16 crop.")
        else:
            notes.append(f"Resolution {res} @ {lv['fps']}fps passes 1080p quality gate.")
        return {
            "source_url": str(p),
            "title": p.stem,
            "platform": "local",
            "duration_sec": lv["duration_sec"],
            "width": lv["width"],
            "height": lv["height"],
            "resolution": res,
            "fps": lv["fps"],
            "chapters": [],
            "heatmap_peaks": [],
            "hook_hits": [],
            "quality_ok": lv["height"] >= 1080,
            "clippability_notes": " ".join(notes),
        }

    import yt_dlp

    ydl_opts = {
        **_ytdlp_base_opts(),
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(source_url, download=False)

    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    fps = float(info.get("fps") or 0)
    if not height:
        for fmt in reversed(info.get("formats") or []):
            if fmt.get("vcodec") != "none" and fmt.get("height"):
                width = int(fmt.get("width") or width)
                height = int(fmt.get("height") or height)
                fps = float(fmt.get("fps") or fps)
                break

    chapters = [
        {"title": ch.get("title", ""), "start": ch.get("start_time", 0), "end": ch.get("end_time", 0)}
        for ch in (info.get("chapters") or [])
    ]
    heatmap = info.get("heatmap") or []
    heatmap_peaks = sorted(
        [
            {"start": round(h.get("start_time", 0), 1), "end": round(h.get("end_time", 0), 1), "value": round(h.get("value", 0), 3)}
            for h in heatmap
            if float(h.get("value", 0)) >= 0.72
        ],
        key=lambda x: x["value"],
        reverse=True,
    )[:8]

    hook_hits = []
    search_blob = (info.get("title") or "") + " " + (info.get("description") or "") + " " + " ".join(c["title"] for c in chapters)
    low_blob = search_blob.lower()
    for word in HOOK_TRIGGER_WORDS:
        if word in low_blob:
            hook_hits.append(word)

    notes = []
    if height and height < 1080:
        notes.append(f"Below 1080p ({height}p): 9:16 zoom may look soft.")
    elif height:
        notes.append(f"Crisp {width}x{height} @ {fps or 30}fps source.")
    if heatmap_peaks:
        notes.append(f"{len(heatmap_peaks)} YouTube Most-Replayed peaks detected.")
    if chapters:
        notes.append(f"{len(chapters)} chapters found.")
    if hook_hits:
        notes.append(f"Hook trigger words found: {', '.join(hook_hits[:5])}.")

    return {
        "source_url": source_url,
        "title": info.get("title") or "Untitled Video",
        "platform": (info.get("extractor_key") or "web").lower(),
        "duration_sec": float(info.get("duration") or 0),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if width and height else "unknown",
        "fps": fps,
        "chapters": chapters,
        "heatmap_peaks": heatmap_peaks,
        "hook_hits": hook_hits,
        "quality_ok": height >= 1080 if height else True,
        "clippability_notes": " ".join(notes) or "Ready for intake.",
    }


def download_and_extract_audio(source_url: str, source_id: str) -> Dict[str, Any]:
    """Download public video (or copy local video) and extract 16kHz mono WAV."""
    ffmpeg_bin = resolve_ffmpeg()
    src_dir = SOURCES_DIR / source_id
    src_dir.mkdir(parents=True, exist_ok=True)

    p = Path(source_url)
    cached_mp4 = src_dir / "source.mp4"
    if cached_mp4.exists() and cached_mp4.stat().st_size > 100_000:
        video_path = cached_mp4
        lv = probe_local_video(video_path)
        meta = {
            "title": "",
            "platform": "youtube" if "youtu" in source_url.lower() else "web",
            "duration_sec": float(lv["duration_sec"] or 0),
            "width": int(lv["width"]),
            "height": int(lv["height"]),
            "fps": float(lv["fps"]),
            "chapters": [],
            "heatmap": [],
        }
    elif p.exists() and p.is_file():
        video_path = src_dir / f"source{p.suffix or '.mp4'}"
        if p.resolve() != video_path.resolve():
            shutil.copy2(p, video_path)
        meta = probe_local_video(video_path)
        meta.update({"title": p.stem, "platform": "local"})
    else:
        import yt_dlp

        # Probe first so long VODs (>30 min) extract top heatmap/spread windows instead of downloading 20+ GB
        resolve_ffmpeg()
        probe_opts = {**_ytdlp_base_opts(), "skip_download": True}
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            probe_info = ydl.extract_info(source_url, download=False)

        full_dur = float(probe_info.get("duration") or 0)
        heatmap = probe_info.get("heatmap") or []
        video_path = src_dir / "source.mp4"

        if full_dur > 1800:
            # Select top 2 non-overlapping 120s windows (~4 min total) around heatmap peaks or spread points
            win_sec = 120.0
            windows: List[Tuple[float, float]] = []
            if heatmap:
                ranked = sorted(heatmap, key=lambda h: float(h.get("value", 0)), reverse=True)
                for h in ranked:
                    mid = (float(h.get("start_time", 0)) + float(h.get("end_time", 0))) / 2.0
                    ws = max(0.0, round(mid - win_sec / 2.0, 1))
                    we = min(full_dur, round(ws + win_sec, 1))
                    if all(abs(ws - ex_s) >= win_sec + 30 for ex_s, _ in windows):
                        windows.append((ws, we))
                    if len(windows) >= 2:
                        break
            if not windows:
                windows = [
                    (round(full_dur * 0.25, 1), round(full_dur * 0.25 + win_sec, 1)),
                    (round(full_dur * 0.65, 1), round(full_dur * 0.65 + win_sec, 1)),
                ]
            windows.sort(key=lambda x: x[0])

            part_files: List[Path] = []
            for idx, (ws, we) in enumerate(windows):
                part_path = src_dir / f"win_{idx}.mp4"
                dl_opts = {
                    **_ytdlp_base_opts(),
                    "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
                    "merge_output_format": "mp4",
                    "outtmpl": str(src_dir / f"win_{idx}.%(ext)s"),
                    "download_ranges": yt_dlp.utils.download_range_func(None, [(ws, we)]),
                }
                with yt_dlp.YoutubeDL(dl_opts) as ydl:
                    ydl.download([source_url])
                if part_path.exists():
                    part_files.append(part_path)

            if not part_files:
                raise FileNotFoundError("Smart Long-VOD window download produced no MP4 files.")
            if len(part_files) == 1:
                part_files[0].replace(video_path)
            else:
                concat_txt = src_dir / "concat.txt"
                concat_txt.write_text(
                    "\n".join(f"file '{p.name}'" for p in part_files),
                    encoding="utf-8",
                )
                c_proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_txt),
                        "-fflags",
                        "+genpts",
                        "-c",
                        "copy",
                        str(video_path),
                    ],
                    cwd=str(src_dir),
                    capture_output=True,
                    text=True,
                )
                if c_proc.returncode != 0:
                    # Re-encode fallback if codecs differ
                    c_proc2 = subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-f",
                            "concat",
                            "-safe",
                            "0",
                            "-i",
                            str(concat_txt),
                            *_encoder_args(preset="veryfast", crf=20),
                            "-c:a",
                            "aac",
                            str(video_path),
                        ],
                        cwd=str(src_dir),
                        capture_output=True,
                        text=True,
                    )
                    if c_proc2.returncode != 0:
                        raise RuntimeError(f"FFmpeg window concat failed: {c_proc2.stderr[-400:]}")
                concat_txt.unlink(missing_ok=True)
                for pf in part_files:
                    pf.unlink(missing_ok=True)
            info = probe_info
        else:
            out_tmpl = str(src_dir / "source.%(ext)s")
            ydl_opts = {
                **_ytdlp_base_opts(),
                "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
                "merge_output_format": "mp4",
                "outtmpl": out_tmpl,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(source_url, download=True)
                downloaded = Path(ydl.prepare_filename(info))
                if not downloaded.exists():
                    mp4_cand = src_dir / "source.mp4"
                    if mp4_cand.exists():
                        downloaded = mp4_cand
                    else:
                        cands = [f for f in src_dir.glob("source.*") if f.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")]
                        if not cands:
                            raise FileNotFoundError("yt-dlp finished but downloaded video file was not found")
                        downloaded = cands[0]
            video_path = downloaded

        lv = probe_local_video(video_path)
        meta = {
            "title": info.get("title") or video_path.stem,
            "platform": (info.get("extractor_key") or "web").lower(),
            "duration_sec": float(lv["duration_sec"] or info.get("duration") or 0),
            "width": int(lv["width"] or info.get("width") or 1920),
            "height": int(lv["height"] or info.get("height") or 1080),
            "fps": float(lv["fps"] or info.get("fps") or 30),
            "chapters": info.get("chapters") or [],
            "heatmap": heatmap,
        }

    audio_wav = src_dir / "audio_16k.wav"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {proc.stderr[-500:]}")

    return {
        "video_path": str(video_path),
        "audio_path": str(audio_wav),
        "meta": meta,
    }


def detect_audio_spikes(audio_wav_path: Path, top_k: int = 20) -> List[Dict[str, Any]]:
    """Detect high vocal energy & silence-to-burst spikes from 16kHz mono WAV."""
    if not audio_wav_path.exists():
        return []
    db_per_sec: List[float] = []
    with wave.open(str(audio_wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            return []
        chunk_frames = sr
        while True:
            frames = wf.readframes(chunk_frames)
            if not frames:
                break
            count = len(frames) // 2
            if count == 0:
                break
            samples = struct.unpack(f"<{count}h", frames)
            if n_channels > 1:
                samples = samples[::n_channels]
            sq = sum(s * s for s in samples) / max(len(samples), 1)
            rms = math.sqrt(sq) / 32768.0
            db = 20.0 * math.log10(max(rms, 1e-6))
            db_per_sec.append(db)

    if len(db_per_sec) < 5:
        return []

    spikes: List[Dict[str, Any]] = []
    for t in range(len(db_per_sec)):
        w_start = max(0, t - 6)
        w_end = min(len(db_per_sec), t + 7)
        window = sorted(db_per_sec[w_start:w_end])
        median_db = window[len(window) // 2]
        delta = db_per_sec[t] - median_db
        prev_quiet = t >= 2 and db_per_sec[t - 1] < median_db - 6.0
        if delta >= 6.5 or (delta >= 4.5 and prev_quiet):
            spikes.append(
                {
                    "sec": t,
                    "db": round(db_per_sec[t], 1),
                    "delta_db": round(delta, 1),
                    "kind": "silence_burst" if prev_quiet else "energy_spike",
                }
            )

    # Deduplicate spikes within 8 seconds, keeping strongest
    spikes.sort(key=lambda x: x["delta_db"], reverse=True)
    picked: List[Dict[str, Any]] = []
    for sp in spikes:
        if all(abs(sp["sec"] - p["sec"]) >= 8 for p in picked):
            picked.append(sp)
        if len(picked) >= top_k:
            break
    picked.sort(key=lambda x: x["sec"])
    return picked


def cut_clip(video_path: Path, start_sec: float, end_sec: float, out_path: Path) -> Path:
    """Cut clip with -14 LUFS loudness normalization and metadata scrub."""
    ffmpeg_bin = resolve_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(end_sec) - float(start_sec))
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{max(0.0, float(start_sec)):.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        *_encoder_args(preset="fast", crf=19),
        "-af",
        "loudnorm=I=-14:LRA=11:TP=-1.5",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-map_metadata:s:v",
        "-1",
        "-map_metadata:s:a",
        "-1",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Fallback without loudnorm if audio stream missing
        cmd_no_audio = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, float(start_sec)):.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{dur:.3f}",
            *_encoder_args(preset="fast", crf=19),
            "-an",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc2 = subprocess.run(cmd_no_audio, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(f"FFmpeg cut failed: {proc.stderr[-500:]}")
    return out_path


def _ass_time(sec: float) -> str:
    s = max(0.0, float(sec))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    rem = s % 60
    cs = int(round((rem - int(rem)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{int(rem):02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _color_pair(text_colour: str) -> Tuple[str, str]:
    # ASS colors are &HAABBGGRR
    if (text_colour or "white").lower() == "black":
        return "&H00111111", "&H00FFFFFF"
    return "&H00FFFFFF", "&H00000000"


# Two-tone "streamer split" caption colours (ASS &HAABBGGRR): white lead words + accent punch words
SPLIT_LEAD_COLOUR = "&H00FFFFFF"
SPLIT_ACCENT_COLOUR = "&H00FFE500"  # RGB(0, 229, 255) cyan
HIGHLIGHT_COLOUR = "&H0000E5FF"  # RGB(255, 229, 0) yellow: the word being spoken right now


def _hex_to_ass(hex_color: str, fallback: str = SPLIT_ACCENT_COLOUR) -> str:
    """Convert #RRGGBB to ASS &H00BBGGRR format."""
    c = (hex_color or "").strip().lstrip("#")
    if len(c) != 6:
        return fallback
    try:
        r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    except ValueError:
        return fallback
    return f"&H00{b:02X}{g:02X}{r:02X}"


def compute_speech_segments(
    words: List[Dict[str, Any]],
    clip_start: float,
    clip_duration: float,
    max_gap: float = 0.50,
    pad: float = 0.12,
) -> Tuple[List[Tuple[float, float]], List[Dict[str, Any]], float]:
    """Identify spoken intervals to keep (dropping silences > max_gap) and remap word timestamps."""
    rel: List[Dict[str, Any]] = []
    for w in words:
        ws = float(w.get("start", 0)) - clip_start
        we = float(w.get("end", 0)) - clip_start
        if we > 0 and ws < clip_duration:
            rel.append({
                "word": str(w.get("word", "")),
                "start": max(0.0, ws),
                "end": min(clip_duration, max(ws + 0.06, we)),
            })
    if not rel or clip_duration <= 1.0:
        return [(0.0, clip_duration)], words, 0.0

    intervals: List[List[float]] = []
    for w in rel:
        s = max(0.0, w["start"] - pad)
        e = min(clip_duration, w["end"] + pad)
        if intervals and (s - intervals[-1][1]) <= max_gap:
            intervals[-1][1] = max(intervals[-1][1], e)
        else:
            intervals.append([s, e])

    keep = [(round(s, 3), round(e, 3)) for s, e in intervals if e - s >= 0.15]
    if not keep:
        return [(0.0, clip_duration)], words, 0.0

    kept_dur = sum(e - s for s, e in keep)
    saved_sec = round(max(0.0, clip_duration - kept_dur), 3)

    # Remap original absolute word timestamps onto tightened timeline (with clip_start=0)
    remapped: List[Dict[str, Any]] = []
    for w in rel:
        new_s = remap_timestamp(w["start"], keep)
        new_e = max(new_s + 0.06, remap_timestamp(w["end"], keep))
        remapped.append({"word": w["word"], "start": round(new_s, 3), "end": round(new_e, 3)})
    return keep, remapped, saved_sec


def remap_timestamp(t: float, keep_segments: List[Tuple[float, float]]) -> float:
    """Map a timestamp from original clip time to tightened timeline after dead-air cuts."""
    acc = 0.0
    for s, e in keep_segments:
        if t < s:
            return round(acc, 3)
        if t <= e:
            return round(acc + (t - s), 3)
        acc += e - s
    return round(acc, 3)


def tighten_dead_air(cut_path: Path, keep_segments: List[Tuple[float, float]], out_path: Path) -> Path:
    """Concatenate kept speech segments via FFmpeg trim/atrim to drop dead air."""
    ffmpeg_bin = resolve_ffmpeg()
    parts: List[str] = []
    v_labels: List[str] = []
    a_labels: List[str] = []
    for idx, (s, e) in enumerate(keep_segments):
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}];")
        parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{idx}];")
        v_labels.append(f"[v{idx}]")
        a_labels.append(f"[a{idx}]")
    n = len(keep_segments)
    fc = "".join(parts) + "".join(f"{v_labels[i]}{a_labels[i]}" for i in range(n)) + f"concat=n={n}:v=1:a=1[outv][outa]"
    cmd = [
        ffmpeg_bin, "-y", "-i", str(cut_path),
        "-filter_complex", fc,
        "-map", "[outv]", "-map", "[outa]",
        *_encoder_args(preset="veryfast", crf=19),
        "-c:a", "aac", "-b:a", "128k",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Video-only fallback if source cut has no audio stream
        v_only = "".join(
            f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}];"
            for i, (s, e) in enumerate(keep_segments)
        ) + "".join(v_labels) + f"concat=n={n}:v=1:a=0[outv]"
        cmd2 = [
            ffmpeg_bin, "-y", "-i", str(cut_path),
            "-filter_complex", v_only,
            "-map", "[outv]",
            *_encoder_args(preset="veryfast", crf=19), "-an",
            str(out_path),
        ]
        proc2 = subprocess.run(cmd2, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(f"Dead-air jump-cut failed: {proc.stderr[-400:]}")
    return out_path


def build_spike_zoom_expr(spike_times: List[float], zoom_peak: float = 1.08, duration: float = 0.55) -> str:
    """Build an FFmpeg zoom factor expression pulsing to zoom_peak on up to 4 audio spikes."""
    picked: List[float] = []
    for t in sorted(float(x) for x in spike_times):
        if t < 0.2:
            continue
        if all(abs(t - p) >= 4.0 for p in picked):
            picked.append(round(t, 2))
        if len(picked) >= 4:
            break
    if not picked:
        return "1"
    half = duration / 2.0
    delta = zoom_peak - 1.0
    terms = [
        f"if(between(t,{max(0.0, t - 0.1):.2f},{t + duration:.2f}),{delta:.3f}*(1-abs(t-{t + half:.2f})/{half:.2f}),0)"
        for t in picked
    ]
    return f"max(1,1+{'+'.join(terms)})"


def _split_caption_events(
    rel_words: List[Dict[str, Any]],
    pos: str,
    accent_ass: str = SPLIT_ACCENT_COLOUR,
) -> List[str]:
    """One short line at a time (white first half, accent second half); spoken word pops in yellow."""
    if pos == "middle":
        placement = "\\an5\\pos(540,960)"
    elif pos == "top":
        placement = "\\an8\\pos(540,340)"
    else:
        placement = "\\an2\\pos(540,1500)"

    groups: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for w in rel_words:
        line_len = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
        if cur and (len(cur) >= 5 or line_len > 22 or (w["start"] - cur[-1]["end"]) >= 0.5):
            groups.append(cur)
            cur = []
        cur.append(w)
        if w["word"].endswith((".", "!", "?")) and len(cur) >= 2:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    events: List[str] = []
    pop_word = "\\fscx118\\fscy118\\t(0,90,\\fscx100\\fscy100)"
    for grp in groups:
        items = [(_escape_ass(w["word"].upper().strip(".,!?")), w["start"], w["end"]) for w in grp]
        items = [it for it in items if it[0]]
        if not items:
            continue
        lead_n = max(1, len(items) // 2)
        for j, (_, w_start, _) in enumerate(items):
            w_end = items[j + 1][1] if j + 1 < len(items) else items[-1][2]
            glow, crisp = [], []
            for n, (tok, _, _) in enumerate(items):
                if n == j:
                    glow.append(f"{{\\3c{HIGHLIGHT_COLOUR}&{pop_word}}}{tok}{{\\fscx100\\fscy100}}")
                    crisp.append(f"{{\\c{HIGHLIGHT_COLOUR}&{pop_word}}}{tok}{{\\fscx100\\fscy100}}")
                else:
                    lead = n < lead_n
                    glow.append(f"{{\\3c{'&H000000' if lead else accent_ass}&}}{tok}")
                    crisp.append(f"{{\\c{SPLIT_LEAD_COLOUR if lead else accent_ass}&}}{tok}")
            line_pop = "\\fscx108\\fscy108\\t(0,100,\\fscx100\\fscy100)" if j == 0 else ""
            start, end = _ass_time(w_start), _ass_time(w_end)
            events.append(f"Dialogue: 0,{start},{end},Split,,0,0,0,,{{{placement}{line_pop}\\1a&HFF&\\bord14\\blur12\\shad0}}{' '.join(glow)}")
            events.append(f"Dialogue: 1,{start},{end},Split,,0,0,0,,{{{placement}{line_pop}}}{' '.join(crisp)}")
    return events


def _build_ass_subtitles(
    words: List[Dict[str, Any]],
    clip_start: float,
    clip_duration: float,
    recipe: Dict[str, Any],
    top_text: str,
    accent_colour: str = "#00E5FF",
    font_name: Optional[str] = None,
) -> str:
    style_name = (recipe.get("caption_style") or "bold").lower().strip()
    pos = (recipe.get("caption_position") or "bottom").lower().strip()
    text_colour = (recipe.get("text_colour") or "white").lower().strip()
    top_enabled = (recipe.get("top_text") or "on").lower().strip() == "on"

    primary, outline = _color_pair(text_colour)
    accent_ass = _hex_to_ass(accent_colour, SPLIT_ACCENT_COLOUR)
    resolved_font = font_name or (PRO_FONT_NAME if FONT_FILE.exists() else "Arial")

    # Respect Reels/Shorts/TikTok UI safe zones (bottom 22%, right 13%)
    if pos == "top":
        align, margin_v = 8, 340
    elif pos == "middle":
        align, margin_v = 5, 0
    else:
        align, margin_v = 2, 420

    border_style = 3 if style_name == "invert" else 1
    outline_sz = 12 if style_name == "invert" else 5
    shadow_sz = 0 if style_name == "invert" else 2
    back_col = outline if style_name == "invert" else "&H80000000"
    font_size = 76 if style_name == "oneword" else (62 if style_name == "headline" else 68)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{resolved_font},{font_size},{primary},{accent_ass},{outline},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline_sz},{shadow_sz},{align},80,140,{margin_v},1
Style: TopHook,{resolved_font},56,{primary},{accent_ass},{outline},&HA0000000,-1,0,0,0,100,100,0,0,3,16,0,8,80,140,190,1
Style: Split,{resolved_font},82,&H00FFFFFF,{accent_ass},&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,4,3,5,70,70,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []

    if top_enabled and top_text.strip():
        wrapped = "\\N".join(textwrap.wrap(top_text.strip(), width=26)[:2])
        events.append(f"Dialogue: 1,0:00:00.00,{_ass_time(clip_duration)},TopHook,,0,0,0,,{_escape_ass(wrapped)}")

    rel_words = []
    for w in words:
        ws = float(w.get("start", 0)) - clip_start
        we = float(w.get("end", 0)) - clip_start
        if we > 0 and ws < clip_duration:
            rel_words.append(
                {
                    "word": str(w.get("word", "")).strip(),
                    "start": max(0.0, ws),
                    "end": min(clip_duration, max(ws + 0.08, we)),
                }
            )

    if not rel_words:
        return header + "\n".join(events) + "\n"

    if style_name == "split":
        events.extend(_split_caption_events(rel_words, pos, accent_ass=accent_ass))
    elif style_name == "oneword":
        for w in rel_words:
            txt = _escape_ass(w["word"].upper())
            events.append(
                f"Dialogue: 0,{_ass_time(w['start'])},{_ass_time(w['end'])},Cap,,0,0,0,,{{\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)}}{txt}"
            )
    elif style_name == "kinetic":
        group_size = 3
        for i in range(0, len(rel_words), group_size):
            grp = rel_words[i : i + group_size]
            g_start = grp[0]["start"]
            g_end = grp[-1]["end"]
            parts = []
            for w in grp:
                dur_cs = max(8, int(round((w["end"] - w["start"]) * 100)))
                parts.append(f"{{\\k{dur_cs}}}{_escape_ass(w['word'].upper())}")
            events.append(f"Dialogue: 0,{_ass_time(g_start)},{_ass_time(g_end)},Cap,,0,0,0,,{' '.join(parts)}")
    else:
        max_w = 5 if style_name == "headline" else 3
        groups: List[List[Dict[str, Any]]] = []
        cur: List[Dict[str, Any]] = []
        for w in rel_words:
            if cur and (len(cur) >= max_w or (w["start"] - cur[-1]["end"]) >= 0.45):
                groups.append(cur)
                cur = []
            cur.append(w)
            if w["word"].endswith((".", "!", "?", ",")) and len(cur) >= 2:
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        for grp in groups:
            txt = " ".join(w["word"] for w in grp)
            if style_name in ("bold", "invert"):
                txt = txt.upper()
            events.append(
                f"Dialogue: 0,{_ass_time(grp[0]['start'])},{_ass_time(grp[-1]['end'])},Cap,,0,0,0,,{_escape_ass(txt)}"
            )

    return header + "\n".join(events) + "\n"


def _resolve_layout_for_render(
    video_path: Path,
    framing: str,
    use_gemini_vision: bool,
) -> Dict[str, Any]:
    """Use Vision classifier, honoring monkeypatched detect_facecam in tests."""
    if framing not in ("stack", "auto"):
        return {"layout_type": "fixed", "webcam_box": None, "exclude_zones": []}
    if detect_facecam is not _vt_detect_facecam:
        cam = detect_facecam(video_path)
        return {
            "layout_type": "streamer_gameplay" if cam else "gameplay_only",
            "webcam_box": cam,
            "exclude_zones": [],
        }
    return classify_clip_layout(video_path, use_gemini=use_gemini_vision)


def render_variant(
    cut_path: Path,
    recipe: Dict[str, Any],
    words: List[Dict[str, Any]],
    clip_start: float,
    clip_duration: float,
    top_text: str,
    out_path: Path,
    campaign: Optional[Dict[str, Any]] = None,
    audio_spikes: Optional[List[float]] = None,
    remove_dead_air: bool = False,
    use_gemini_vision: bool = True,
) -> Path:
    """Render 1080x1920 vertical MP4 with smart layout tracking, dead-air cuts, spike zooms, and branding."""
    ffmpeg_bin = resolve_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    framing = (recipe.get("framing") or "blur").lower().strip()

    tmp_dir = Path(tempfile.mkdtemp(prefix="ce_ass_"))
    working_video = cut_path
    eff_words = words
    eff_start = clip_start
    eff_dur = clip_duration
    eff_spikes = [
        float(x["sec"]) if isinstance(x, dict) else float(x)
        for x in (audio_spikes or [])
        if not isinstance(x, dict) or "sec" in x
    ]

    try:
        # Milestone 2: Optional dead-air jump cuts (strip silences > 0.5s)
        if remove_dead_air and words:
            keep_segs, remapped_words, saved_sec = compute_speech_segments(words, clip_start, clip_duration)
            if len(keep_segs) >= 2 and saved_sec >= 0.8:
                tight_mp4 = tmp_dir / "tightened.mp4"
                working_video = tighten_dead_air(cut_path, keep_segs, tight_mp4)
                eff_words = remapped_words
                eff_start = 0.0
                eff_dur = sum(e - s for s, e in keep_segs)
                eff_spikes = [remap_timestamp(t, keep_segs) for t in eff_spikes]

        layout = _resolve_layout_for_render(working_video, framing, use_gemini_vision)
        ltype = layout.get("layout_type", "fixed")
        cam_box = layout.get("webcam_box")

        # Adjust caption position automatically if a stack/auto clip routed to full-frame speaker mode
        eff_recipe = dict(recipe)
        if framing in ("stack", "auto") and ltype in ("podcast_two_shot", "talking_head", "irl"):
            if (eff_recipe.get("caption_position") or "").lower() == "middle":
                eff_recipe["caption_position"] = "bottom"

        # Copy bundled display font into tmp_dir so libass finds it reliably with fontsdir=.
        ass_filter = "ass=captions.ass"
        if FONT_FILE.exists():
            shutil.copy2(FONT_FILE, tmp_dir / FONT_FILE.name)
            ass_filter = "ass=captions.ass:fontsdir=."

        accent_colour = str((campaign or {}).get("accent_colour") or "#00E5FF")
        ass_file = tmp_dir / "captions.ass"
        ass_file.write_text(
            _build_ass_subtitles(eff_words, eff_start, eff_dur, eff_recipe, top_text, accent_colour=accent_colour),
            encoding="utf-8",
        )

        lv = probe_local_video(working_video)
        src_w, src_h = max(2, int(lv["width"])), max(2, int(lv["height"]))
        zoom_expr = build_spike_zoom_expr(eff_spikes)

        if framing in ("stack", "auto") and ltype == "streamer_gameplay" and cam_box:
            cx, cy, cw, ch = cam_box
            # Bottom half: YOLO-tracked gameplay crop zoomed onto character/car
            g_crop_h = max(2, int(round(src_h * 0.82)) & ~1)
            g_crop_w = min(src_w, max(2, int(round(g_crop_h * PANEL_ASPECT)) & ~1))
            g_y = max(0, min(src_h - g_crop_h, int(round((src_h - g_crop_h) * 0.72))))
            keyframes = track_subject_path(working_video, layout)
            x_min, x_max = 0, max(0, src_w - g_crop_w)
            if cy + ch > g_y and cy < g_y + g_crop_h:
                if cx + cw / 2 < src_w * 0.35 and (src_w - (cx + cw)) >= g_crop_w:
                    x_min = min(x_max, cx + cw)
                elif cx + cw / 2 > src_w * 0.65 and cx >= g_crop_w:
                    x_max = max(x_min, cx - g_crop_w)
            pan_expr = build_pan_crop_expr(keyframes, g_crop_w, src_w, min_x=x_min, max_x_override=x_max)

            cam_chain = f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,setsar=1"
            if zoom_expr != "1":
                cam_chain += f",scale=w='trunc(1080*({zoom_expr})/2)*2':h='trunc(960*({zoom_expr})/2)*2':eval=frame,crop=1080:960:(iw-1080)/2:(ih-960)/2"
            cam_chain += "[cam];"

            filter_complex = (
                f"[0:v]split=2[cam_src][game_src];"
                f"{cam_chain.replace('[0:v]', '[cam_src]')}"
                f"[game_src]crop=w={g_crop_w}:h={g_crop_h}:x='{pan_expr}':y={g_y},scale=1080:960,setsar=1[game];"
                f"[cam][game]vstack=inputs=2,{ass_filter}[v_sub]"
            )
        elif (framing in ("stack", "auto") and ltype in ("podcast_two_shot", "talking_head", "irl")) or framing == "crop":
            # Full-frame 9:16 active-speaker / face-tracked pan
            crop_h = src_h
            crop_w = min(src_w, max(2, int(round(crop_h * 9 / 16)) & ~1))
            track_layout = layout if ltype in ("podcast_two_shot", "talking_head", "irl") else {"layout_type": "irl"}
            keyframes = track_subject_path(working_video, track_layout)
            pan_expr = build_pan_crop_expr(keyframes, crop_w, src_w)
            chain = f"[0:v]crop={crop_w}:{crop_h}:x='{pan_expr}':y=0,scale=1080:1920,setsar=1"
            if zoom_expr != "1":
                chain += f",scale=w='trunc(1080*({zoom_expr})/2)*2':h='trunc(1920*({zoom_expr})/2)*2':eval=frame,crop=1080:1920:(iw-1080)/2:(ih-1920)/2"
            filter_complex = f"{chain},{ass_filter}[v_sub]"
        elif framing == "black":
            filter_complex = (
                "color=c=black:s=1080x1920:r=30[bg];"
                "[0:v]scale=1080:-2,setsar=1[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1,{ass_filter}[v_sub]"
            )
        elif framing == "white":
            filter_complex = (
                "color=c=white:s=1080x1920:r=30[bg];"
                "[0:v]scale=1080:-2,setsar=1[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1,{ass_filter}[v_sub]"
            )
        else:
            filter_complex = (
                "[0:v]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale=1080:1920[bg];"
                "[0:v]scale=1080:-2,setsar=1[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,{ass_filter}[v_sub]"
            )

        logo_raw = str((campaign or {}).get("logo_path") or "").strip()
        logo_file = Path(logo_raw) if logo_raw else None
        has_logo = bool(logo_file and logo_file.is_file())
        extra_inputs: List[str] = []
        if has_logo and logo_file is not None:
            extra_inputs = ["-i", str(logo_file.resolve())]
            filter_complex += ";[1:v]scale=110:-1,format=rgba,colorchannelmixer=aa=0.85[logo];[v_sub][logo]overlay=48:120[v]"
        else:
            filter_complex = filter_complex.replace("[v_sub]", "[v]")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(working_video.resolve()),
            *extra_inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "0:a?",
            *_encoder_args(preset="veryfast", crf=21),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(out_path.resolve()),
        ]
        proc = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg variant render failed ({framing}/{ltype}): {proc.stderr[-600:]}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_path
