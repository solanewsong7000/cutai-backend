"""
CutAI Backend — cutai-backend.py
=================================
FastAPI server that handles:
  1. YouTube video download (via yt-dlp)
  2. Video clipping (via FFmpeg)
  3. Aspect ratio resizing (9:16, 1:1, 16:9)
  4. Caption burning (optional)

SETUP:
  pip install fastapi uvicorn yt-dlp python-multipart anthropic aiofiles

SYSTEM REQUIREMENTS:
  - FFmpeg installed: https://ffmpeg.org/download.html
    macOS:   brew install ffmpeg
    Ubuntu:  sudo apt install ffmpeg
    Windows: download from ffmpeg.org and add to PATH

DEPLOY TO RAILWAY (free):
  1. Create a new project at railway.app
  2. Connect your GitHub repo with this file
  3. Railway auto-detects Python and deploys
  4. Set environment vars: ANTHROPIC_API_KEY
  5. Copy your Railway URL → paste into cutai-app.html as BACKEND_URL

RUN LOCALLY:
  uvicorn cutai-backend:app --reload --port 8000
  Then in cutai-app.html set: const BACKEND_URL = 'http://localhost:8000'
"""

import os
import uuid
import subprocess
import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import anthropic

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DOWNLOAD_DIR = Path("./downloads")
OUTPUT_DIR   = Path("./outputs")
DOWNLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ─── APP ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="CutAI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production, set to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve output clips as static files
app.mount("/clips", StaticFiles(directory=str(OUTPUT_DIR)), name="clips")

# ─── MODELS ───────────────────────────────────────────────────────────────────
class DownloadRequest(BaseModel):
    url: str                            # YouTube URL

class ClipRequest(BaseModel):
    video_path: str                     # path returned from /api/download
    clips: list[dict]                   # [{start, end, title, type}]
    aspect_ratio: str = "9:16"          # "9:16" | "1:1" | "16:9"
    format: str = "mp4"                 # "mp4" | "webm" | "mov"
    burn_captions: bool = False
    captions: Optional[list[dict]] = None  # [{start, end, text}]

class AnalyzeRequest(BaseModel):
    video_path: str
    clip_mode: str = "short"            # "short" (15-90s) | "long" (60-300s)
    aspect_ratio: str = "9:16"

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def run_ffmpeg(cmd: list[str]) -> tuple[bool, str]:
    """Run an ffmpeg command. Returns (success, error_message)."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-y"] + cmd,
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            return False, result.stderr[-500:]
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "FFmpeg timed out (video may be too long)"
    except FileNotFoundError:
        return False, "FFmpeg not found — install it: brew install ffmpeg"


def get_video_duration(path: str) -> float:
    """Get video duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", path],
            capture_output=True, text=True
        )
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])
    except Exception:
        return 0.0


def build_scale_filter(aspect_ratio: str) -> str:
    """Return an FFmpeg vf filter string for the given aspect ratio."""
    filters = {
        "9:16":  "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black",
        "1:1":   "scale=1080:1080:force_original_aspect_ratio=decrease,pad=1080:1080:(ow-iw)/2:(oh-ih)/2:black",
        "16:9":  "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black",
    }
    return filters.get(aspect_ratio, filters["16:9"])


def captions_to_srt(captions: list[dict]) -> str:
    """Convert caption list to SRT subtitle format."""
    def ts(s: float) -> str:
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        sec = int(s % 60)
        ms = int((s - int(s)) * 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

    lines = []
    for i, cap in enumerate(captions):
        lines.append(str(i + 1))
        lines.append(f"{ts(cap['start'])} --> {ts(cap['end'])}")
        lines.append(cap["text"])
        lines.append("")
    return "\n".join(lines)

# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "CutAI backend running", "version": "1.0.0"}


@app.get("/health")
async def health():
    # Check ffmpeg
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        ffmpeg_ok = True
    except Exception:
        ffmpeg_ok = False

    # Check yt-dlp
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
        ytdlp_ok = True
    except Exception:
        ytdlp_ok = False

    return {
        "status": "ok",
        "ffmpeg": ffmpeg_ok,
        "yt_dlp": ytdlp_ok,
        "anthropic_key": bool(ANTHROPIC_API_KEY),
    }


@app.post("/api/download")
async def download_video(req: DownloadRequest):
    """
    Download a YouTube video using yt-dlp.
    Returns the local path and video metadata.
    """
    video_id = str(uuid.uuid4())[:8]
    out_path = DOWNLOAD_DIR / f"{video_id}.%(ext)s"

    # yt-dlp command: download best quality up to 1080p as mp4
    cmd = [
        "yt-dlp",
        "--format", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "--merge-output-format", "mp4",
        "--output", str(out_path),
        "--print-json",               # print metadata to stdout
        "--no-playlist",
        req.url
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Download timed out")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="yt-dlp not installed")

    if result.returncode != 0:
        raise HTTPException(status_code=400, detail=f"Download failed: {result.stderr[-300:]}")

    # Parse metadata from yt-dlp JSON output (last non-empty line)
    meta = {}
    for line in reversed(result.stdout.strip().split("\n")):
        if line.strip():
            try:
                meta = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    # Find the downloaded file
    downloaded = list(DOWNLOAD_DIR.glob(f"{video_id}.*"))
    if not downloaded:
        raise HTTPException(status_code=500, detail="Downloaded file not found")

    file_path = str(downloaded[0])
    duration = get_video_duration(file_path)
    thumbnail = meta.get("thumbnail", "")

    return {
        "video_path": file_path,
        "title": meta.get("title", f"Video {video_id}"),
        "duration": duration,
        "thumbnail": thumbnail,
        "uploader": meta.get("uploader", ""),
        "view_count": meta.get("view_count", 0),
        # In production you'd stream this; for demo return a local serve URL:
        "stream_url": f"/video/{video_id}",
    }


@app.get("/video/{video_id}")
async def serve_video(video_id: str):
    """Serve a downloaded video file for playback in the browser."""
    matches = list(DOWNLOAD_DIR.glob(f"{video_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(str(matches[0]), media_type="video/mp4")


@app.post("/api/analyze")
async def analyze_video(req: AnalyzeRequest):
    """
    Use Claude AI to analyze a video and detect engaging moments + generate captions.
    In production you'd also do actual audio transcription here (e.g. Whisper).
    """
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set")

    duration = get_video_duration(req.video_path)
    if duration == 0:
        raise HTTPException(status_code=400, detail="Could not read video duration")

    min_len = 15 if req.clip_mode == "short" else 60
    max_len = 90 if req.clip_mode == "short" else 300
    n_clips = "5-8" if req.clip_mode == "short" else "3-5"

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    prompt = f"""You are an AI video editor analyzing a video that is {duration:.0f} seconds long.
Clip mode: "{req.clip_mode}" (each clip must be {min_len}–{max_len}s). Output aspect ratio: {req.aspect_ratio}.

Generate engaging moment detection and captions. Return ONLY valid JSON:
{{
  "moments": [
    {{
      "id": 1,
      "type": "hook",
      "start": 5,
      "end": 52,
      "title": "Powerful Opening",
      "description": "Speaker delivers a pattern-interrupt opening that stops the scroll",
      "score": 0.94,
      "viral_reason": "Strong hook in first 3 seconds drives completion rate"
    }}
  ],
  "captions": [
    {{"start": 0, "end": 3, "text": "So here's the thing nobody tells you"}}
  ]
}}

Rules:
- Generate {n_clips} moments, spread across {duration:.0f}s
- Types: hook (0.80–0.97), highlight (0.75–0.95), emotion (0.65–0.90), insight (0.70–0.88)
- Generate 20–30 captions covering the full duration (max 8 words each)
- Return ONLY the JSON object, no markdown"""

    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = message.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)
        return result
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"AI response parse error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI analysis failed: {e}")


@app.post("/api/export")
async def export_clips(req: ClipRequest, background_tasks: BackgroundTasks):
    """
    Cut video into clips using FFmpeg.
    Applies aspect ratio scaling and optionally burns captions.
    Returns download URLs for each clip.
    """
    if not Path(req.video_path).exists():
        raise HTTPException(status_code=404, detail="Video file not found on server")

    scale_filter = build_scale_filter(req.aspect_ratio)
    ext = req.format if req.format in ["mp4", "webm", "mov"] else "mp4"
    results = []

    for clip in req.clips:
        clip_id = str(uuid.uuid4())[:8]
        out_file = OUTPUT_DIR / f"clip_{clip_id}.{ext}"
        start = float(clip.get("start", 0))
        end   = float(clip.get("end", start + 30))
        duration = end - start

        if duration <= 0:
            results.append({"title": clip.get("title"), "error": "Invalid time range"})
            continue

        # Build FFmpeg command
        if req.burn_captions and req.captions:
            # Filter captions for this clip's time range, offset to clip start
            clip_captions = [
                {**c, "start": c["start"] - start, "end": c["end"] - start}
                for c in req.captions
                if c["start"] >= start and c["end"] <= end
            ]
            if clip_captions:
                srt_path = OUTPUT_DIR / f"clip_{clip_id}.srt"
                srt_path.write_text(captions_to_srt(clip_captions))
                vf = f"{scale_filter},subtitles={srt_path}:force_style='FontSize=18,PrimaryColour=&Hffffff,Bold=1'"
            else:
                vf = scale_filter
        else:
            vf = scale_filter

        cmd = [
            "-ss", str(start),
            "-i", req.video_path,
            "-t", str(duration),
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(out_file)
        ]

        success, error = run_ffmpeg(cmd)

        if success:
            results.append({
                "title": clip.get("title", f"Clip {clip_id}"),
                "type": clip.get("type", "highlight"),
                "start": start,
                "end": end,
                "duration": duration,
                "aspect_ratio": req.aspect_ratio,
                "format": ext,
                "download_url": f"/clips/clip_{clip_id}.{ext}",
                "file_size_mb": round(out_file.stat().st_size / 1048576, 2) if out_file.exists() else 0,
            })
        else:
            results.append({
                "title": clip.get("title"),
                "error": error
            })

        # Schedule file cleanup after 1 hour (optional)
        # background_tasks.add_task(cleanup_file, str(out_file), delay=3600)

    return {
        "status": "complete",
        "clips_processed": len(results),
        "results": results
    }


@app.delete("/api/cleanup")
async def cleanup_downloads():
    """Remove all downloaded source videos to free disk space."""
    removed = 0
    for f in DOWNLOAD_DIR.iterdir():
        if f.is_file():
            f.unlink()
            removed += 1
    return {"removed": removed}


# ─── RUN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("  CutAI Backend")
    print("=" * 50)
    print("  Local:   http://localhost:8000")
    print("  Health:  http://localhost:8000/health")
    print("  API docs: http://localhost:8000/docs")
    print()
    print("  Make sure ANTHROPIC_API_KEY is set:")
    print("  export ANTHROPIC_API_KEY=sk-ant-...")
    print("=" * 50)
    uvicorn.run("cutai-backend:app", host="0.0.0.0", port=8000, reload=True)
