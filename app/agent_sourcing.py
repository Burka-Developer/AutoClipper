"""Agentic Sourcing & Clippability Strategist (Gemini / Groq)."""

from __future__ import annotations

from typing import Any, Dict, List

from .ai_providers import generate_json
from .database import get_config_map
from .media_engine import HOOK_TRIGGER_WORDS, probe_source

SOURCING_PLAYBOOK = {
    "core_factors": [
        {
            "name": "High Emotional & Audio Spikes",
            "detail": "Sudden laughs, yells, rages, gasps, or dead silence bursts — AI + human retention lock onto sudden vocal energy shifts.",
        },
        {
            "name": "Self-Contained Micro-Stories (30-60s)",
            "detail": "Punchy standalone anecdotes, hot takes, or quick tutorials rather than 10-minute meandering context.",
        },
        {
            "name": "Clean Visual Separation",
            "detail": "Facecam must not cover vital UI/subtitles; avoid sources drowned out by copyright-claimed background music.",
        },
        {
            "name": "Clear Usage Rights / Whitelisting",
            "detail": "Explicitly cleared via Whop/Clipping.io/Content Rewards/Creator Discord or Creative Commons / fair-use commentary.",
        },
    ],
    "platforms": [
        {
            "source_type": "Live Streams (Gaming & IRL)",
            "platforms": "Twitch, Kick, YouTube Live",
            "tactic": "Check Top Clips (24h/7d) & chat velocity spikes, then pull surrounding 2 minutes for a higher-retention edit.",
        },
        {
            "source_type": "Video Podcasts",
            "platforms": "YouTube, Spotify (Video), X",
            "tactic": "Use YouTube Most-Replayed heatmap peaks and story-driven Chapter titles.",
        },
        {
            "source_type": "Long-Form YouTube",
            "platforms": "YouTube Essays, Docs, Devlogs",
            "tactic": "Scan transcripts for hook trigger words: 'secret', 'mistake', 'nobody talks about', 'insane', 'here's why'.",
        },
    ],
    "gta6_strategy": [
        "Paid CPM Marketplaces: Whop, Clipping.io, Content Rewards (pre-approved Drive/YouTube/Twitch/Kick links).",
        "Creator Discords: #clip-submissions / #clipping-program channels for handle/watermark/payout rules.",
        "Official Rockstar Newswire & 4K trailers: frame-by-frame Easter eggs & GTA 5 comparisons.",
        "Streamer Mode check: prefer creators with copyrighted in-game radio muted so Shorts/Reels/TikTok aren't muted.",
        "Quality Gate: always verify >=1080p 60fps before vertical 9:16 zoom.",
    ],
}


def scan_transcript_hooks(transcript_text: str) -> List[Dict[str, Any]]:
    """Fast local Ctrl+F scanner for viral hook trigger words."""
    low = (transcript_text or "").lower()
    hits = []
    for kw in HOOK_TRIGGER_WORDS:
        idx = low.find(kw)
        if idx != -1:
            start = max(0, idx - 40)
            end = min(len(transcript_text), idx + 120)
            hits.append({"keyword": kw, "snippet": transcript_text[start:end].strip()})
    return hits


def analyze_source_clippability(
    source_url: str,
    campaign_rules: str = "",
    use_ai: bool = True,
) -> Dict[str, Any]:
    """Run pre-flight probe + optional Gemini/Groq agentic clippability evaluation."""
    probe = probe_source(source_url)
    score = 65 if probe["quality_ok"] else 40
    if probe["heatmap_peaks"]:
        score += 12
    if probe["hook_hits"]:
        score += min(15, len(probe["hook_hits"]) * 4)
    if probe["duration_sec"] and 120 <= probe["duration_sec"] <= 7200:
        score += 8
    score = max(0, min(100, score))

    ai_brief = None
    if use_ai:
        try:
            cfg = get_config_map()
            prompt = f"""Evaluate this video source for short-form clipping potential against the 4 Clippability Factors (Emotional/Audio Spikes, Self-Contained 30-60s Micro-Stories, Clean Visual Separation, Usage Rights/Campaign Rules).

Source Metadata:
- Title: {probe['title']}
- Platform: {probe['platform']}
- Duration: {probe['duration_sec']}s
- Resolution: {probe['resolution']} @ {probe['fps']}fps
- Heatmap Peaks: {probe['heatmap_peaks'][:5]}
- Chapters: {probe['chapters'][:10]}
- Hook Words Detected: {probe['hook_hits']}
- Campaign Rules: {campaign_rules or 'None specified'}

Return JSON:
{{
  "clippability_score": integer 0-100,
  "verdict": "HIGH_POTENTIAL" | "MODERATE" | "LOW_QUALITY_RISK",
  "recommended_angles": [string, ...],
  "risks": [string, ...],
  "suggested_recipe": "V1" | "V2" | "V3"
}}"""
            res = generate_json(
                prompt,
                provider=cfg.get("ai_provider", "auto"),
                gemini_model=cfg.get("gemini_model", "gemini-2.5-flash"),
                groq_model=cfg.get("groq_model", "llama-3.3-70b-versatile"),
            )
            ai_brief = res["data"]
            if isinstance(ai_brief, dict) and isinstance(ai_brief.get("clippability_score"), (int, float)):
                score = int(ai_brief["clippability_score"])
        except Exception as exc:
            ai_brief = {"note": f"Heuristic score used (AI skipped: {exc})"}

    probe["clippability_score"] = score
    probe["ai_brief"] = ai_brief
    return probe
