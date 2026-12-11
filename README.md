# Clipping Engine — Agentic Automated Clipping System (Gemini / Groq)

A complete, self-contained automated clipping system installed in `C:\Users\API\Desktop\Clipping Engine`.
All **12 Clipping Engine workflows**, **Clip Console web app**, **9-tab `Clipping_Control.xlsx` workbook**, **isolated `account_tokens` vault**, **FFmpeg 9:16 variant renderer**, and **Gemini / Groq AI pipelines** (no AWS Bedrock or Claude required) run directly on your machine.

## Quick Start

1. Double-click **`START_HERE.bat`** (or run `.\start.ps1` in PowerShell).
2. Your browser opens **`http://127.0.0.1:8787`** (**Clip Console**).
3. Go to **5. API Keys & Config**, paste your **`GEMINI_API_KEY`** and/or **`GROQ_API_KEY`**, click **Save API Keys & Models**, then click **Test Live Connection**.
4. Go to **1. Intake & Sourcing**:
   - Select a Campaign (e.g., `CAMP0001` GTA 6 Launch or `CAMP0002` Podcasts, or create your own).
   - Paste a public video URL (YouTube, Twitch, Kick, Drive, direct MP4) or upload a local video file.
   - Click **Pre-Flight Probe & Score** to verify 1080p/60fps quality, heatmap peaks, and hook words, or click **Submit & Run Full Pipeline**.
5. Inspect & download cut clips, 9:16 variants (`V1 blur/bold`, `V2 black/oneword`, `V3 white/kinetic`, `V4 invert`, `V5 crop/headline`), or the complete **ZIP bundle** in **2. Clips & 9:16 Variants**.

## Implemented Workflows (Zero Bedrock / Zero Claude)

- **CE W1 Intake & Clip Finder**: `yt-dlp` / local intake -> 16 kHz mono WAV -> audio RMS spike detection -> Groq `whisper-large-v3-turbo` transcription (with Gemini audio fallback) -> Gemini / Groq Clip Finder returning transcript-snapped 20–90s hooks.
- **CE W2 Cutter**: Claims `new` clips in batches (`max_cut_batch=5`), cuts with `-14 LUFS` loudness normalization + metadata scrub, uploads to local/S3/Drive.
- **CE W3 Variant Planner**: Applies active `Recipes` (`V1`–`V5`) and generates `top_text`, `caption`, and `hashtags` via Gemini/Groq.
- **CE W4 Renderer**: Renders `1080x1920` 9:16 vertical MP4s (`blur`, `black`, `white`, `crop` framing + `bold`, `oneword`, `kinetic`, `invert`, `headline` ASS captions + optional top hook banner).
- **CE W5 Publisher**: Publishes due posts to YouTube Shorts (Data API v3) and Instagram Reels (Graph API); flags TikTok posts as `manual_ready` with one-click download + copy caption.
- **CE W6 Views Fetcher**: Polls views every `views_every_hours` (default `6`) within `track_days` (`30`) and updates the formula-driven `Winners` view.
- **CE Engine Job / Console Pipeline / Console Cancel / Config / Account Connected / Console API**: Idempotent row-keyed job tracking (`workflow:row_id`), safe cancellation, stuck-row watchdog (`>60m`), and live workbook export (`Clipping_Control.xlsx`).
- **n8n Exports**: Importable JSON definitions for all 12 workflows in `n8n_workflows/`.
