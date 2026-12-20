"""Unified Gemini + Groq AI providers (speech-to-text & structured JSON generation).

Replaces AWS Bedrock / Claude entirely with Google Gemini and Groq APIs.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from .config import get_api_keys

GEMINI_FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite")
GROQ_FALLBACK_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")
_MODEL_COOLDOWN: Dict[str, float] = {}


def _is_cooling(model_name: str) -> bool:
    return time.time() < _MODEL_COOLDOWN.get(model_name, 0.0)


def _cool_model(model_name: str, seconds: float = 300.0) -> None:
    _MODEL_COOLDOWN[model_name] = time.time() + seconds


def _extract_json_block(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from AI provider")
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        arr_start = text.find("[")
        obj_start = text.find("{")
        candidates = [i for i in (arr_start, obj_start) if i != -1]
        if candidates:
            start = min(candidates)
            end_char = "]" if text[start] == "[" else "}"
            end = text.rfind(end_char)
            if end > start:
                return json.loads(text[start : end + 1])
        raise


def _dedup_models(primary: str, fallbacks: tuple[str, ...]) -> List[str]:
    out = []
    for m in (primary, *fallbacks):
        m = (m or "").strip()
        if m and m not in out:
            out.append(m)
    return out


def _call_gemini_json(
    prompt: str,
    api_key: str,
    model: str = "gemini-3.8-flash",
    temperature: float = 0.25,
) -> tuple[Any, str]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=45000))
    last_exc: Exception | None = None
    for cand_model in _dedup_models(model, GEMINI_FALLBACK_MODELS):
        if _is_cooling(cand_model):
            continue
        try:
            resp = client.models.generate_content(
                model=cand_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )
            text = getattr(resp, "text", None) or ""
            if not text and getattr(resp, "candidates", None):
                parts = resp.candidates[0].content.parts
                text = "".join(getattr(p, "text", "") or "" for p in parts)
            return _extract_json_block(text), cand_model
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if any(tok in msg for tok in ("404", "NOT_FOUND", "no longer available", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "timed out", "Timeout")):
                _cool_model(cand_model, 300.0)
                continue
            raise
    raise last_exc or RuntimeError("Gemini call failed")


def call_gemini_vision_json(
    prompt: str,
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    model: str = "gemini-2.5-flash",
    temperature: float = 0.1,
) -> tuple[Any, str]:
    """Single multimodal Gemini Vision call returning parsed JSON (used for 1-call layout analysis)."""
    api_key = get_api_keys()["gemini_api_key"]
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not configured")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=20000))
    part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    last_exc: Exception | None = None
    for cand_model in _dedup_models(model, GEMINI_FALLBACK_MODELS):
        if _is_cooling(cand_model):
            continue
        try:
            resp = client.models.generate_content(
                model=cand_model,
                contents=[prompt, part],
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )
            text = getattr(resp, "text", None) or ""
            if not text and getattr(resp, "candidates", None):
                text = "".join(getattr(p, "text", "") or "" for p in resp.candidates[0].content.parts)
            return _extract_json_block(text), cand_model
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if any(tok in msg for tok in ("404", "NOT_FOUND", "no longer available", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "timed out", "Timeout")):
                _cool_model(cand_model, 300.0)
                continue
            raise
    raise last_exc or RuntimeError("Gemini Vision call failed")


def _call_groq_json(
    prompt: str,
    api_key: str,
    model: str = "openai/gpt-oss-120b",
    temperature: float = 0.25,
) -> tuple[Any, str]:
    from groq import Groq

    client = Groq(api_key=api_key, timeout=45.0)
    last_exc: Exception | None = None
    for cand_model in _dedup_models(model, GROQ_FALLBACK_MODELS):
        try:
            resp = client.chat.completions.create(
                model=cand_model,
                messages=[
                    {"role": "system", "content": "You are a precise JSON API. Respond with valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=4096,
            )
            content = resp.choices[0].message.content or ""
            return _extract_json_block(content), cand_model
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if "404" in msg or "model_not_found" in msg or "does not exist" in msg:
                continue
            raise
    raise last_exc or RuntimeError("Groq call failed")


def generate_json(
    prompt: str,
    provider: str = "auto",
    gemini_model: str = "gemini-3.8-flash",
    groq_model: str = "openai/gpt-oss-120b",
    temperature: float = 0.25,
) -> Dict[str, Any]:
    """Generate structured JSON using Gemini and/or Groq with automatic failover."""
    keys = get_api_keys()
    gemini_key = keys["gemini_api_key"]
    groq_key = keys["groq_api_key"]

    if not gemini_key and not groq_key:
        raise RuntimeError("No AI API key configured. Add GEMINI_API_KEY or GROQ_API_KEY in Settings or .env.")

    order: List[str] = []
    pref = (provider or "auto").lower().strip()
    if pref == "gemini":
        if gemini_key:
            order.append("gemini")
        if groq_key:
            order.append("groq")
    elif pref == "groq":
        if groq_key:
            order.append("groq")
        if gemini_key:
            order.append("gemini")
    else:
        if gemini_key:
            order.append("gemini")
        if groq_key:
            order.append("groq")

    errors: List[str] = []
    for prov in order:
        for attempt in range(2):
            try:
                if prov == "gemini":
                    data, used_model = _call_gemini_json(prompt, gemini_key, model=gemini_model, temperature=temperature)
                    return {"provider": "gemini", "model": used_model, "data": data}
                else:
                    data, used_model = _call_groq_json(prompt, groq_key, model=groq_model, temperature=temperature)
                    return {"provider": "groq", "model": used_model, "data": data}
            except Exception as exc:
                errors.append(f"{prov} (attempt {attempt + 1}): {exc}")
                time.sleep(1.0 * (attempt + 1))

    raise RuntimeError("All configured AI providers failed: " + " | ".join(errors))


def _chunk_audio_for_whisper(audio_path: Path, ffmpeg_bin: str, chunk_seconds: int = 600) -> List[Dict[str, Any]]:
    """Split audio into 16kHz mono MP3 chunks (<24 MB each) for reliable API upload."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="ce_asr_"))
    pattern = tmp_dir / "chunk_%03d.mp3"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        str(pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio chunking failed: {proc.stderr[-500:]}")
    chunks = sorted(tmp_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("No audio chunks produced during transcription preparation")
    return [{"path": p, "offset_sec": idx * chunk_seconds, "tmp_dir": tmp_dir} for idx, p in enumerate(chunks)]


def _transcribe_with_groq(audio_path: Path, ffmpeg_bin: str, api_key: str, model: str) -> Dict[str, Any]:
    from groq import Groq

    client = Groq(api_key=api_key)
    chunks = _chunk_audio_for_whisper(audio_path, ffmpeg_bin, chunk_seconds=600)

    merged_text: List[str] = []
    merged_segments: List[Dict[str, Any]] = []
    merged_words: List[Dict[str, Any]] = []
    total_duration = 0.0

    try:
        for chunk in chunks:
            offset = float(chunk["offset_sec"])
            with open(chunk["path"], "rb") as fh:
                resp = client.audio.transcriptions.create(
                    file=(chunk["path"].name, fh.read()),
                    model=model,
                    response_format="verbose_json",
                    timestamp_granularities=["word", "segment"],
                )
            data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            txt = (data.get("text") or "").strip()
            if txt:
                merged_text.append(txt)

            dur = float(data.get("duration") or 0.0)
            total_duration = max(total_duration, offset + dur)

            for seg in data.get("segments") or []:
                merged_segments.append(
                    {
                        "start": round(float(seg.get("start", 0)) + offset, 3),
                        "end": round(float(seg.get("end", 0)) + offset, 3),
                        "text": (seg.get("text") or "").strip(),
                    }
                )
            for w in data.get("words") or []:
                merged_words.append(
                    {
                        "word": (w.get("word") or "").strip(),
                        "start": round(float(w.get("start", 0)) + offset, 3),
                        "end": round(float(w.get("end", 0)) + offset, 3),
                    }
                )
    finally:
        for chunk in chunks:
            try:
                chunk["path"].unlink(missing_ok=True)
            except Exception:
                pass
        try:
            chunks[0]["tmp_dir"].rmdir()
        except Exception:
            pass

    return {
        "provider": "groq",
        "model": model,
        "text": " ".join(merged_text).strip(),
        "duration": round(total_duration, 2),
        "segments": merged_segments,
        "words": merged_words,
    }


def _synthesize_words_from_segments(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    words: List[Dict[str, Any]] = []
    for seg in segments:
        tokens = [t for t in str(seg.get("text", "")).split() if t]
        if not tokens:
            continue
        start = float(seg["start"])
        end = max(start + 0.1, float(seg["end"]))
        step = (end - start) / len(tokens)
        for i, tok in enumerate(tokens):
            words.append(
                {
                    "word": tok,
                    "start": round(start + i * step, 3),
                    "end": round(start + (i + 1) * step, 3),
                }
            )
    return words


def _transcribe_with_gemini(audio_path: Path, ffmpeg_bin: str, api_key: str, model: str) -> Dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90000))
    chunks = _chunk_audio_for_whisper(audio_path, ffmpeg_bin, chunk_seconds=480)
    merged_text: List[str] = []
    merged_segments: List[Dict[str, Any]] = []
    total_duration = 0.0

    prompt = (
        "Transcribe this audio accurately into timestamped segments relative to the start of this audio file (0.0 seconds). "
        "Return ONLY valid JSON: {\"duration_sec\": number, \"segments\": [{\"start\": number, \"end\": number, \"text\": string}]}. "
        "Keep each segment 2-8 seconds so timestamps stay tight."
    )

    try:
        for chunk in chunks:
            offset = float(chunk["offset_sec"])
            audio_bytes = chunk["path"].read_bytes()
            parsed = None
            last_exc: Exception | None = None
            for cand_model in _dedup_models(model, GEMINI_FALLBACK_MODELS):
                try:
                    resp = client.models.generate_content(
                        model=cand_model,
                        contents=[
                            types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            response_mime_type="application/json",
                        ),
                    )
                    parsed = _extract_json_block(resp.text or "{}")
                    model = cand_model
                    break
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    if any(tok in msg for tok in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                        continue
                    raise
            if parsed is None:
                raise last_exc or RuntimeError("Gemini transcription failed")

            segs = parsed.get("segments") if isinstance(parsed, dict) else parsed
            dur = float(parsed.get("duration_sec", 0) if isinstance(parsed, dict) else 0)
            for seg in segs or []:
                s = round(float(seg.get("start", 0)) + offset, 3)
                e = round(float(seg.get("end", 0)) + offset, 3)
                txt = str(seg.get("text", "")).strip()
                if txt and e > s:
                    merged_segments.append({"start": s, "end": e, "text": txt})
                    merged_text.append(txt)
                    total_duration = max(total_duration, e)
            total_duration = max(total_duration, offset + dur)
    finally:
        for chunk in chunks:
            try:
                chunk["path"].unlink(missing_ok=True)
            except Exception:
                pass
        try:
            chunks[0]["tmp_dir"].rmdir()
        except Exception:
            pass

    return {
        "provider": "gemini",
        "model": model,
        "text": " ".join(merged_text).strip(),
        "duration": round(total_duration, 2),
        "segments": merged_segments,
        "words": _synthesize_words_from_segments(merged_segments),
    }


def transcribe_audio(
    audio_path: Path,
    ffmpeg_bin: str,
    groq_whisper_model: str = "whisper-large-v3-turbo",
    gemini_model: str = "gemini-3.8-flash",
) -> Dict[str, Any]:
    """Transcribe audio preferring Groq whisper-large-v3-turbo, falling back to Gemini audio."""
    keys = get_api_keys()
    groq_key = keys["groq_api_key"]
    gemini_key = keys["gemini_api_key"]

    if not groq_key and not gemini_key:
        raise RuntimeError("Transcription requires GROQ_API_KEY or GEMINI_API_KEY.")

    errors: List[str] = []
    if groq_key:
        try:
            return _transcribe_with_groq(audio_path, ffmpeg_bin, groq_key, groq_whisper_model)
        except Exception as exc:
            errors.append(f"Groq Whisper failed: {exc}")

    if gemini_key:
        try:
            return _transcribe_with_gemini(audio_path, ffmpeg_bin, gemini_key, gemini_model)
        except Exception as exc:
            errors.append(f"Gemini audio transcription failed: {exc}")

    raise RuntimeError(" | ".join(errors))


def test_ai_keys(gemini_model: str = "gemini-3.8-flash", groq_model: str = "openai/gpt-oss-120b") -> Dict[str, Any]:
    keys = get_api_keys()
    out: Dict[str, Any] = {
        "gemini": {"configured": bool(keys["gemini_api_key"]), "ok": False, "detail": "Not configured"},
        "groq": {"configured": bool(keys["groq_api_key"]), "ok": False, "detail": "Not configured"},
    }
    if keys["gemini_api_key"]:
        try:
            res, used = _call_gemini_json('Return {"status": "ok"}', keys["gemini_api_key"], model=gemini_model)
            out["gemini"] = {"configured": True, "ok": True, "detail": f"Connected ({used}): {res}"}
        except Exception as exc:
            out["gemini"] = {"configured": True, "ok": False, "detail": str(exc)}
    if keys["groq_api_key"]:
        try:
            res, used = _call_groq_json('Return {"status": "ok"}', keys["groq_api_key"], model=groq_model)
            out["groq"] = {"configured": True, "ok": True, "detail": f"Connected ({used}): {res}"}
        except Exception as exc:
            out["groq"] = {"configured": True, "ok": False, "detail": str(exc)}
    return out
