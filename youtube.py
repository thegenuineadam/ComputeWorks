"""Download a YouTube video (picture only, no sound) using yt-dlp.

We ask for a video-only stream because the AI does not need sound, and it means
we don't need ffmpeg installed to join sound and picture together.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import yt_dlp

# Prefer H.264 ("avc1") up to 720p: OpenCV can always read it.
FORMAT = ("bestvideo[height<=720][vcodec^=avc1]/bestvideo[height<=720][ext=mp4]"
          "/best[height<=720][ext=mp4]/best[height<=720]/best")


def download(url: str, dest_dir: Path,
             progress: Optional[Callable[[float, str], None]] = None) -> tuple[Path, str]:
    """Download `url` into dest_dir. Returns (file path, video title)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    def hook(d):
        if not progress:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            frac = done / total if total else 0.0
            progress(frac, f"Downloading… {done / 1e6:.1f} MB" + (f" of {total / 1e6:.1f} MB" if total else ""))
        elif d.get("status") == "finished":
            progress(1.0, "Download finished")

    opts = {
        "format": FORMAT,
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "progress_hooks": [hook],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(f"YouTube download failed: {e}") from e
    if not path.exists():
        raise RuntimeError("The download finished but the file could not be found.")
    return path, info.get("title") or path.stem
