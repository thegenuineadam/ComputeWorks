"""The Pay Per Pixel engine (originally "Foveated Vision").

It decides, for each moment of a video, how much of the picture an AI vision
model needs to see:

  FULL   - the whole frame at full detail (first look, scene cut, camera moving)
  FOCUS  - a blurry low-res glance at the whole scene, plus sharp crops of only
           the areas that moved (or moved recently and then stopped)
  GLANCE - just the blurry glance, sent now and then as a safety heartbeat
  SKIP   - nothing has changed, so the AI is not called at all

It writes two videos so a person can compare them:
  original.mp4  - the source video (trimmed to the length processed)
  ai_view.mp4   - what the AI actually received, with a status bar on top
and a meta.json file with per-frame details and the cost summary.

No GUI code lives here, so it can be tested on its own.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

# Bump this whenever detection or costing changes, so the app can tell that a saved
# result was made by an older version and should be analysed again.
ENGINE_VERSION = 8

# --------------------------------------------------------------------------
# Cost model: how many tokens an image costs.
# Claude's published rule: tokens = ceil(width/28) * ceil(height/28), after the
# image has been shrunk to fit the model's limits (long edge and token cap).
# --------------------------------------------------------------------------
TOKEN_TIERS = {
    "Claude, current models (max 2576 px / 4784 tokens)": (2576, 4784),
    "Claude, older models (max 1568 px / 1568 tokens)": (1568, 1568),
}
DEFAULT_TIER = next(iter(TOKEN_TIERS))


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """The size Claude shrinks an image to before counting tokens."""

    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)

    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width  # lo always fits; hi never fits
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def image_tokens(width: int, height: int, tier: str = DEFAULT_TIER) -> int:
    max_edge, max_tokens = TOKEN_TIERS[tier]
    w, h = resized_size(int(width), int(height), max_edge, max_tokens)
    return math.ceil(w / 28) * math.ceil(h / 28)


# Gemini (3.x and 4.x) charges a fixed number of tokens per image, set by the
# "media resolution" level, whatever the image's pixel size (Google AI Studio docs,
# checked 10 Dec 2026). Video frames sent as video cost 70 tokens each (280 at high).
GEMINI_LEVELS = {"low": 280, "medium": 560, "high": 1120, "ultra_high": 2240}
GEMINI_VIDEO_FRAME_TOKENS = 70
# Gemini's own video input (aistudio.google.com/docs/video-understanding, checked 12 Dec 2026):
# 66 tokens a frame at low detail (the default), 258 at higher detail, 1 frame a second by
# default (adjustable up to 24), plus 32 tokens a second of audio.
GEMINI_VIDEO_TOKENS_PER_FRAME = {"low": 66, "high": 258}
GEMINI_VIDEO_AUDIO_TOKENS_PER_S = 32

# Models to compare: (token rule, list price in $ per million input tokens).
# Prices checked 10 Dec 2026 (Anthropic and Google pricing pages).
MODELS = {
    "Claude Opus 5.5": ("claude", 4.00),
    "Claude Sonnet 5.5": ("claude", 2.00),
    "Claude Haiku 5.5": ("claude", 0.10),
    "Gemini 3.8 Flash": ("gemini", 0.75),
    "Gemini 3.1 Flash-Lite": ("gemini", 0.25),
    "Gemini 3.1 Pro (preview)": ("gemini", 2.00),
}
DEFAULT_MODEL = "Claude Haiku 5.5"  # a realistic, cheap choice for always-on cameras


def gemini_tokens_for(pixels: int, full_pixels: int, baseline_level: str = "high") -> int:
    """Gemini cost of one image holding `pixels` pixels, choosing the lowest detail level
    that keeps it as sharp as the full frame would be at the baseline level."""
    full_tokens = GEMINI_LEVELS[baseline_level]
    needed = full_tokens * pixels / max(1, full_pixels)
    for tokens in sorted(GEMINI_LEVELS.values()):
        if tokens >= needed:
            return min(tokens, full_tokens) if needed <= full_tokens else tokens
    return max(GEMINI_LEVELS.values())


def pack_mosaic(images, gap: int = 4):
    """Pack several images into one picture, like photos on a contact sheet. Providers
    that charge per image (Gemini) then see one image instead of many."""
    if len(images) == 1:
        return images[0]
    total = sum(i.shape[0] * i.shape[1] for i in images)
    width = max(max(i.shape[1] for i in images), int(math.sqrt(total) * 1.3))
    x = y = row_h = 0
    places = []
    for k in sorted(range(len(images)), key=lambda k: -images[k].shape[0]):
        h, w = images[k].shape[:2]
        if x and x + w > width:
            x, y, row_h = 0, y + row_h + gap, 0
        places.append((k, x, y))
        x += w + gap
        row_h = max(row_h, h)
    canvas = np.zeros((y + row_h, width, 3), np.uint8)
    for k, x0, y0 in places:
        h, w = images[k].shape[:2]
        canvas[y0:y0 + h, x0:x0 + w] = images[k]
    return canvas


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
SENSITIVITY = {
    # name: (smallest region as a fraction of the frame, background-model threshold)
    "Low": (0.004, 40),
    "Medium": (0.0015, 25),
    "High": (0.0005, 16),
}


CONTENT_TYPES = ["Camera (fixed or hand-held)", "Screen recording (UI tests, demos)"]

# How motion is found and grouped. "Small" looks at twice the detail, joins far less,
# and allows more crops: right for drone and distant footage, noisier on grainy video.
TARGET_SIZES = {
    "Normal (people, nearby cars)": dict(det_width=320, area=1.0, dilate=(5, 2), margin=0.04, pad=0.15, max_regions=6),
    # Small also keeps MOG2 "shadow" pixels and halves the threshold, so grey cars on grey
    # tarmac are found (tested on a dusk roundabout: 3.2 -> 8.0 areas per look, still 91% saved).
    "Small (drone, distant, top-down)": dict(det_width=640, area=0.15, dilate=(3, 1), margin=0.006, pad=0.12,
                                             max_regions=16, keep_shadows=True, var_scale=0.5),
}
DEFAULT_TARGET = next(iter(TARGET_SIZES))

# Ready-made settings for the use cases we demo. Each maps to Settings fields.
PRESETS = {
    "CCTV / care home camera": dict(content_type=CONTENT_TYPES[0], looks_per_second=1.0,
                                    heartbeat_seconds=10.0, max_seconds=120, routine_filter=True,
                                    target_size=DEFAULT_TARGET, count_frame_seconds=0.0),
    "Drone / top-down (small targets)": dict(content_type=CONTENT_TYPES[0], looks_per_second=1.0,
                                             heartbeat_seconds=10.0, max_seconds=120, routine_filter=True,
                                             target_size="Small (drone, distant, top-down)", count_frame_seconds=0.0),
    "Wildlife camera trap (census)": dict(content_type=CONTENT_TYPES[0], looks_per_second=1.0,
                                          heartbeat_seconds=30.0, max_seconds=180, routine_filter=True,
                                          target_size="Small (drone, distant, top-down)", count_frame_seconds=5.0),
    "Search long footage (police, security)": dict(content_type=CONTENT_TYPES[0], looks_per_second=1.0,
                                                   heartbeat_seconds=30.0, max_seconds=3600, routine_filter=True,
                                                   target_size=DEFAULT_TARGET, count_frame_seconds=0.0),
    "UI test recording (Cypress, Playwright)": dict(content_type=CONTENT_TYPES[1], looks_per_second=2.0,
                                                    heartbeat_seconds=60.0, max_seconds=600, routine_filter=True,
                                                    target_size=DEFAULT_TARGET, count_frame_seconds=0.0),
}


@dataclass
class Settings:
    looks_per_second: float = 2.0   # how often the AI "looks" at the video
    max_seconds: float = 60.0       # only process the first N seconds
    hold_seconds: float = 3.0       # stillness memory: keep watching things that stopped
    heartbeat_seconds: float = 10.0  # send a blurry glance at least this often
    sensitivity: str = "Medium"
    context_width: int = 224        # width in pixels of the blurry whole-scene glance
    token_tier: str = DEFAULT_TIER
    price_per_million: float = MODELS[DEFAULT_MODEL][1]  # $ per million input tokens for `model`
    save_payload: bool = True       # save the exact images the AI would receive
    content_type: str = CONTENT_TYPES[0]
    routine_filter: bool = True     # ignore areas that move all the time (fans, trees, flicker)
    routine_seconds: float = 3.0    # how long an area must keep moving to count as routine
    pins: list = field(default_factory=list)  # [{"frame": int, "box": [x, y, w, h]}, ...]
    target_size: str = DEFAULT_TARGET
    model: str = DEFAULT_MODEL      # which model's token rule and price drive the main figures
    gemini_level: str = "high"      # Gemini baseline: full frames at this media resolution
    # Counting mode: motion-based crops miss animals that are standing still, so for a census
    # we also send one sharp full frame when a visit starts and then every N seconds during it.
    count_frame_seconds: float = 0.0  # 0 = off
    # Every real AI call also sends a short text instruction ("Describe any vehicles...").
    # Count it on both sides: a skipped look saves it, a focused look still pays it.
    prompt_tokens_per_call: int = 100


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------
# Small box helpers. A box is (x, y, w, h) in original-frame pixels.
# --------------------------------------------------------------------------
def _overlap(a, b, margin=0) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw + margin < bx or bx + bw + margin < ax
                or ay + ah + margin < by or by + bh + margin < ay)


def _union(a, b):
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def _merge_boxes(boxes, margin):
    boxes = list(boxes)
    merged = True
    while merged:
        merged = False
        out = []
        while boxes:
            cur = boxes.pop()
            i = 0
            while i < len(boxes):
                if _overlap(cur, boxes[i], margin):
                    cur = _union(cur, boxes.pop(i))
                    merged = True
                else:
                    i += 1
            out.append(cur)
        boxes = out
    return boxes


def _pad_clamp(box, pad_frac, W, H):
    x, y, w, h = box
    px, py = int(w * pad_frac) + 4, int(h * pad_frac) + 4
    x1, y1 = max(0, x - px), max(0, y - py)
    x2, y2 = min(W, x + w + px), min(H, y + h + py)
    return (x1, y1, x2 - x1, y2 - y1)


def _cap_boxes(boxes, limit):
    """Merge the pair of boxes that wastes least extra area until at most `limit` remain."""
    boxes = list(boxes)
    while len(boxes) > limit:
        best = None
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                u = _union(boxes[i], boxes[j])
                waste = u[2] * u[3] - boxes[i][2] * boxes[i][3] - boxes[j][2] * boxes[j][3]
                if best is None or waste < best[0]:
                    best = (waste, i, j, u)
        _, i, j, u = best
        boxes = [b for k, b in enumerate(boxes) if k not in (i, j)] + [u]
    return boxes


def _is_fragment(small_box, big_box) -> bool:
    """True if small_box is mostly inside big_box and much smaller than it."""
    ix = max(0, min(small_box[0] + small_box[2], big_box[0] + big_box[2]) - max(small_box[0], big_box[0]))
    iy = max(0, min(small_box[1] + small_box[3], big_box[1] + big_box[3]) - max(small_box[1], big_box[1]))
    small_area = small_box[2] * small_box[3]
    return small_area > 0 and ix * iy / small_area > 0.7 and small_area < 0.5 * big_box[2] * big_box[3]


def _overlap_share(a, b) -> float:
    """What share of box a lies inside box b."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, a[2] * a[3])


@dataclass
class Region:
    box: tuple
    last_moved: float  # time (s) this area last showed movement
    last_seen: float = -1.0  # time a small fragment of movement was last seen inside it




# --------------------------------------------------------------------------
# Routine-motion filter
# --------------------------------------------------------------------------
class RoutineFilter:
    """Learns which parts of the picture move nearly all the time (a ceiling fan, trees
    in the wind, a TV, a flickering light, a loading spinner) and stops them triggering
    paid looks. Once the AI has seen a steady rhythm, it learns nothing new from it; only
    a change matters. So an area stays ignored unless it suddenly gets much busier than
    usual for that spot.

    Idea borrowed from motion-amplification software (Steve Mould's "Amplifying Invisible
    Motion"), which separates steady periodic motion from everything else. We use a
    simpler signal than a frequency analysis: how much of the recent past each grid cell
    spent moving.
    """
    GRID = (16, 9)          # cells across, cells down
    BUSY_SHARE = 0.6        # moving in more than 60% of recent frames = routine
    EDGE_SHARE = 0.2        # next to a routine cell, more than 20% is enough
    ACTIVE_FRAC = 0.05      # a cell is "moving" if more than 5% of its pixels changed
    UNUSUAL = 2.5           # ...unless it's 2.5x busier than its usual level

    def __init__(self, w: int, h: int, fps: float, window_s: float):
        self.w, self.h = w, h
        self.gx, self.gy = self.GRID
        self.alpha = 1.0 / max(1.0, window_s * fps)
        self.reset()

    def reset(self):
        self.busy = np.zeros((self.gy, self.gx), np.float32)   # running share of time moving
        self.level = np.zeros((self.gy, self.gx), np.float32)  # running amount of motion
        self.ignored = None

    def cell_box(self, cy, cx):
        x0, x1 = int(cx * self.w / self.gx), int((cx + 1) * self.w / self.gx)
        y0, y1 = int(cy * self.h / self.gy), int((cy + 1) * self.h / self.gy)
        return x0, y0, x1, y1

    def apply(self, mask):
        """Return (mask with routine areas removed, list of suppressed cells)."""
        frac = cv2.resize(mask.astype(np.float32) / 255.0, (self.gx, self.gy), interpolation=cv2.INTER_AREA)
        routine = self.busy > self.BUSY_SHARE
        # A fan or tree rarely fits neatly in grid cells: its edges are only touched part of
        # the time. So neighbours of a routine cell count too if they are often busy.
        near = cv2.dilate(routine.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        routine = routine | (near & (self.busy > self.EDGE_SHARE))
        unusual = frac > np.maximum(0.25, self.UNUSUAL * self.level)
        suppress = routine & ~unusual
        # learn after deciding, so a brand-new movement is never hidden by itself
        self.busy += self.alpha * ((frac > self.ACTIVE_FRAC).astype(np.float32) - self.busy)
        self.level += self.alpha * (frac - self.level)
        cells = [tuple(c) for c in np.argwhere(suppress)]
        self.ignored = np.zeros(mask.shape, np.uint8)  # 1 where we are ignoring routine motion
        if cells:
            mask = mask.copy()
            for cy, cx in cells:
                x0, y0, x1, y1 = self.cell_box(cy, cx)
                mask[y0:y1, x0:x1] = 0
                self.ignored[y0:y1, x0:x1] = 1
        return mask, cells

    def ignored_share(self, x0, y0, x1, y1) -> float:
        """How much of this (detection-resolution) area is being ignored as routine."""
        part = getattr(self, "ignored", None)
        if part is None or x1 <= x0 or y1 <= y0:
            return 0.0
        return float(part[y0:y1, x0:x1].mean())


# --------------------------------------------------------------------------
# Pinned objects: the user draws a box, and we follow that object for the rest
# of the clip so it is always sent in sharp focus.
# --------------------------------------------------------------------------
class PinTracker:
    TRACK_WIDTH = 640  # track on a smaller copy for speed

    def __init__(self, pins, W, H):
        self.W, self.H = W, H
        self.s = min(1.0, self.TRACK_WIDTH / W)
        self.pending = sorted((dict(p) for p in pins), key=lambda p: p["frame"])
        self.active = []

    def _small(self, frame):
        return cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) if self.s < 1 else frame

    def update(self, frame_idx, frame):
        """Returns a list of (box, lost) for every pin that has started."""
        if not self.pending and not self.active:
            return []
        small = self._small(frame)
        started_now = set()
        while self.pending and self.pending[0]["frame"] <= frame_idx:
            p = self.pending.pop(0)
            x, y, w, h = (int(v) for v in p["box"])
            tracker = cv2.TrackerCSRT_create()
            tracker.init(small, (int(x * self.s), int(y * self.s), max(4, int(w * self.s)), max(4, int(h * self.s))))
            self.active.append({"tracker": tracker, "box": (x, y, w, h), "size": (w, h), "lost": False})
            started_now.add(len(self.active) - 1)
        for i, a in enumerate(self.active):
            if a["lost"] or i in started_now:
                continue
            ok, b = a["tracker"].update(small)
            if not ok:
                a["lost"] = True
                continue
            # Follow the tracker's centre but keep the size the user drew: the tracker's own
            # size estimate tends to drift (boxes slowly shrink).
            x, y, w, h = (v / self.s for v in b)
            cx, cy = x + w / 2, y + h / 2
            w0, h0 = a["size"]
            x0, y0 = max(0, int(cx - w0 / 2)), max(0, int(cy - h0 / 2))
            x1, y1 = min(self.W, int(cx + w0 / 2)), min(self.H, int(cy + h0 / 2))
            at_edge = (cx < 0.3 * w0 or cx > self.W - 0.3 * w0 or cy < 0.3 * h0 or cy > self.H - 0.3 * h0)
            if x1 - x0 < 4 or y1 - y0 < 4 or at_edge:
                a["lost"] = True  # its centre reached the edge: it has left the frame
            else:
                a["box"] = (x0, y0, x1 - x0, y1 - y0)
        return [(a["box"], a["lost"]) for a in self.active]

    def scene_changed(self):
        """A scene cut means the pinned object is no longer the same thing: stop following it."""
        for a in self.active:
            a["lost"] = True


# --------------------------------------------------------------------------
# The main processing function
# --------------------------------------------------------------------------
DET_WIDTH = 320          # camera mode: motion detection runs on a small, less noisy copy
SCREEN_DET_WIDTH = 800   # screen mode: keep more detail, small text changes matter
SCREEN_DIFF = 20         # screen mode: a pixel changed if it differs by more than this (0-255)
CUT_CORRELATION = 0.6    # colour-histogram similarity below this = scene cut
GLOBAL_MOTION_FRAC = 0.5  # more than half the picture changing = camera moving / new page
FULL_IF_CROPS_OVER = 0.6  # if crops would cover >60% of the frame, just send the frame
MAX_REGIONS = 6           # merge into at most this many sharp crops
MAX_DRIFT_FRAC = 0.15     # camera has drifted this far from where the scene started = new scene
PRESENT_DIFF = 25         # a pixel differs from the empty scene by more than this (0-255)...
PRESENT_FRAC = 0.10       # ...in more than 10% of an area = something is still there
REF_LEARN = 0.005         # how fast the "empty scene" picture absorbs changes (per frame)
EVENT_GAP_S = 2.0         # activity separated by less than this counts as one event
SETTLE_S = 1.0            # while the whole picture keeps changing (a fade, a camera move), send at
                          # most one full frame per this many seconds, then one when it settles

COLOUR_MOVING = (0, 165, 255)   # orange (OpenCV uses BLUE, GREEN, RED order)
COLOUR_STILL = (255, 170, 60)   # blue
COLOUR_PINNED = (220, 80, 220)  # purple
COLOUR_LOST = (60, 60, 230)     # red
COLOUR_ROUTINE = (120, 120, 120)  # grey
STATE_COLOURS = {0: COLOUR_STILL, 1: COLOUR_MOVING, 2: COLOUR_PINNED, 3: COLOUR_LOST}
MODE_COLOURS = {"FULL": (80, 200, 80), "FOCUS": (0, 165, 255),
                "GLANCE": (200, 200, 200), "SKIP": (90, 90, 90)}


def find_events(looks, look_interval_s):
    """Group looks with real activity into events: (start, end) stretches of time."""
    events, cur = [], None
    for lk in looks:
        if lk["reason"] in ("scene cut", "camera moved to a new view", "new page", "picture settled"):
            cur = None  # a new scene is always a new event (e.g. the next clip in a trail-cam compilation)
        active = lk.get("n_moving", 0) > 0 or (lk["mode"] == "FULL" and lk["reason"] != "first look")
        if not active:
            continue
        if cur and lk["t"] - cur["end_t"] <= EVENT_GAP_S:
            cur["end_t"] = lk["t"]
            cur["looks"] += 1
        else:
            cur = {"start_t": lk["t"], "end_t": lk["t"], "start_frame": lk["frame"], "looks": 1,
                   "reason": lk["reason"]}
            events.append(cur)
    for e in events:
        e["end_t"] = round(e["end_t"] + look_interval_s, 3)
    return events


def write_visit_log(out_dir: Path, video_path: Path, looks, events, frames_meta, fps) -> list:
    """Write visits.csv plus one picture per visit (an event: something arrived, stayed, left).
    The picture is the visit's first full frame if there is one (a count frame), otherwise
    its busiest moment, with the detected areas drawn on. This is the raw material for a
    wildlife census or for reviewing long footage."""
    vdir = out_dir / "visits"
    vdir.mkdir(exist_ok=True)
    for old in vdir.glob("*.jpg"):
        old.unlink()
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    for i, e in enumerate(events, 1):
        inside = [lk for lk in looks if e["start_t"] <= lk["t"] < e["end_t"]]
        if not inside:
            continue
        fulls = [lk for lk in inside if lk["mode"] == "FULL"]
        best = fulls[0] if fulls else max(inside, key=lambda lk: lk.get("n_motion", 0))
        image = ""
        cap.set(cv2.CAP_PROP_POS_FRAMES, best["frame"])
        ok, frame = cap.read()
        if ok:
            thick = max(2, frame.shape[1] // 400)
            for x, y, w, h, st in frames_meta[best["frame"]]["r"]:
                cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), STATE_COLOURS.get(st, COLOUR_MOVING), thick)
            image = f"visits/visit_{i:03d}.jpg"
            cv2.imwrite(str(out_dir / image), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append({"visit": i, "start_s": round(e["start_t"], 1), "end_s": round(e["end_t"], 1),
                     "duration_s": round(e["end_t"] - e["start_t"], 1), "looks": len(inside),
                     "most_areas_at_once": max(lk.get("n_motion", 0) for lk in inside),
                     "count_frames": sum(1 for lk in inside if lk["reason"].startswith("count frame")),
                     "picture": image, "frame": best["frame"]})
    cap.release()
    with open(out_dir / "visits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["visit", "start_s", "end_s", "duration_s", "looks",
                                          "most_areas_at_once", "count_frames", "picture", "frame"])
        w.writeheader()
        w.writerows(rows)
    return rows


def make_storyboard(result: dict, per_sheet: int = 6, max_sheets: int = 8) -> dict:
    """Turn an analysed video into a few picture sheets for chatbots that can't watch video
    (Claude.ai takes images, ChatGPT samples frames). One tile per visit, labelled with its
    time, plus a prompt explaining what the sheets are. Returns paths and the token cost."""
    out_dir = Path(result["out_dir"])
    sdir = out_dir / "storyboard"
    sdir.mkdir(exist_ok=True)
    for old in sdir.glob("*"):
        old.unlink()
    tiles = []
    cap = cv2.VideoCapture(result["original_path"])
    for v in result.get("visits", []):
        label = f"visit {v['visit']}  {_mmss(v['start_s'])}-{_mmss(v['end_s'])}"
        img = None
        if "frame" in v:  # a clean frame (no boxes): the chatbot should see the scene itself
            cap.set(cv2.CAP_PROP_POS_FRAMES, v["frame"])
            ok, img = cap.read()
            img = img if ok else None
        if img is None and v.get("picture") and (out_dir / v["picture"]).exists():
            img = cv2.imread(str(out_dir / v["picture"]))
        if img is not None:
            tiles.append((img, label))
    cap.release()
    if not tiles:  # nothing happened: one frame from the start, middle and end
        cap = cv2.VideoCapture(result["original_path"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = result["summary"]["fps"]
        for f in (0, n // 2, max(0, n - 2)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if ok:
                tiles.append((img, _mmss(f / fps)))
        cap.release()
    tiles = tiles[:per_sheet * max_sheets]
    sheets, tokens = [], 0
    tw, th, cols = 640, 360, 3
    for k in range(0, len(tiles), per_sheet):
        group = tiles[k:k + per_sheet]
        rows = (len(group) + cols - 1) // cols
        sheet = np.full((rows * th, cols * tw, 3), 20, np.uint8)
        for j, (img, label) in enumerate(group):
            r, c = divmod(j, cols)
            tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (tw, 34), (0, 0, 0), -1)
            cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        path = sdir / f"storyboard_{len(sheets) + 1:02d}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        sheets.append(path)
        tokens += image_tokens(sheet.shape[1], sheet.shape[0])
    s = result["summary"]
    prompt = (f"The attached {len(sheets)} image(s) are a storyboard of a {_mmss(s['duration_s'])} video, made by "
              f"Pay Per Pixel. Each tile is one moment when something happened (a 'visit'), labelled with its "
              f"start and end time. Quiet stretches with nothing happening "
              f"were left out. Please describe what happens in each visit, list what you can identify (people, "
              f"vehicles, animals and so on) with how many of each, and say if anything looks unusual.\n")
    (sdir / "prompt.txt").write_text(prompt)
    every_frame = s.get("claude_full_frame_tokens", s["full_frame_tokens"]) * s["looks"]
    return {"folder": str(sdir), "sheets": [str(x) for x in sheets], "tiles": len(tiles),
            "claude_tokens": tokens, "every_frame_claude_tokens": every_frame}


def _mmss(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def process_video(src: Path, out_dir: Path, settings: Settings,
                  progress: Optional[Callable[[float, str], None]] = None,
                  should_cancel: Optional[Callable[[], bool]] = None,
                  title: Optional[str] = None) -> dict:
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload_dir = out_dir / "payload"
    if settings.save_payload:
        payload_dir.mkdir(exist_ok=True)
        for old in payload_dir.glob("*.jpg"):
            old.unlink()

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open the video file: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(settings.max_seconds * fps)
    if total > 0:
        max_frames = min(max_frames, total)

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("The video has no readable frames (the codec may not be supported).")
    H, W = frame.shape[:2]
    screen = settings.content_type == CONTENT_TYPES[1]

    # Output videos. The AI view has a status bar above the picture.
    bar_h = max(30, H // 14)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    orig_path, ai_path = out_dir / "original.mp4", out_dir / "ai_view.mp4"
    orig_writer = cv2.VideoWriter(str(orig_path), fourcc, fps, (W, H))
    ai_writer = cv2.VideoWriter(str(ai_path), fourcc, fps, (W, H + bar_h))
    if not orig_writer.isOpened() or not ai_writer.isOpened():
        raise RuntimeError("Could not create the output video files.")

    # Motion detection setup
    ts = TARGET_SIZES.get(settings.target_size, TARGET_SIZES[DEFAULT_TARGET])
    max_regions = ts["max_regions"]
    det_w = min(W, SCREEN_DET_WIDTH) if screen else min(W, ts["det_width"])
    det_h = max(1, round(H * det_w / W))
    scale = W / det_w
    min_frac, var_threshold = SENSITIVITY.get(settings.sensitivity, SENSITIVITY["Medium"])
    if screen:
        min_frac *= 0.2  # on screens a few changed characters matter
    else:
        min_frac *= ts["area"]
    dilate_k = np.ones((ts["dilate"][0],) * 2, np.uint8)
    min_area_small = min_frac * det_w * det_h
    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)

    var_threshold = var_threshold * ts.get("var_scale", 1.0)
    blur_k = ts.get("blur", 5)
    # MOG2 marks "darker but same colour" pixels as shadow (value 127). A grey car on grey
    # tarmac looks exactly like that, so small-target mode can keep them (from above, a
    # car's shadow is attached to the car anyway).
    fg_threshold = 100 if ts.get("keep_shadows") else 200
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if ts.get("clahe") else None

    def prepare(img):
        """Small copy used for detection: optional contrast boost (helps dusk and low-contrast
        footage) and blur (less noise)."""
        if clahe is not None:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return cv2.GaussianBlur(img, (blur_k, blur_k), 0) if blur_k > 1 else img

    def new_background_model():
        return cv2.createBackgroundSubtractorMOG2(
            history=int(fps * 5), varThreshold=var_threshold, detectShadows=True)

    # Camera mode: "ref" is our picture of the empty scene (in steadied coordinates), used to
    # measure camera wobble and to tell "something stopped here" from "something left".
    # Screen mode: "known" is the picture the AI has already seen; we only send what differs.
    state = {"bg": None, "ref": None, "ref_grey": None, "known": None}
    drift = np.zeros(2)
    hann = cv2.createHanningWindow((det_w, det_h), cv2.CV_32F)
    prev_hist = None
    regions: list[Region] = []
    routine = RoutineFilter(det_w, det_h, fps, settings.routine_seconds) if settings.routine_filter else None
    pins = PinTracker(settings.pins, W, H)

    def reset_scene(small_img, keep_routine=False):
        state["bg"] = new_background_model()
        state["bg"].apply(small_img, learningRate=1.0)  # learn this frame as the "still" scene
        state["ref"] = small_img.astype(np.float32)
        state["ref_grey"] = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        drift[:] = 0
        regions.clear()
        if routine and not keep_routine:
            routine.reset()

    def to_det(box):
        x, y, w, h = box
        return (max(0, int(x / scale)), max(0, int(y / scale)),
                min(det_w, int((x + w) / scale) + 1), min(det_h, int((y + h) / scale) + 1))

    def boxes_from_mask(mask, pad, merge_margin, shift=(0.0, 0.0)):
        out = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) >= min_area_small:
                x, y, w, h = cv2.boundingRect(c)
                x, y = x + shift[0], y + shift[1]
                out.append(_pad_clamp((int(x * scale), int(y * scale), int(w * scale), int(h * scale)), pad, W, H))
        out = [b for b in out if b[2] > 2 and b[3] > 2]
        return _cap_boxes(_merge_boxes(out, margin=merge_margin), max_regions)

    def still_there(box, steady_img):
        """For an area that stopped moving: is something still there (compared with the
        empty scene)? If so, return a box fitted tightly around it; if not, None."""
        x, y, w, h = box
        x0, y0 = int(x / scale - drift[0]), int(y / scale - drift[1])
        x1, y1 = int((x + w) / scale - drift[0]), int((y + h) / scale - drift[1])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(det_w, x1), min(det_h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        diff = cv2.absdiff(steady_img[y0:y1, x0:x1].astype(np.float32), state["ref"][y0:y1, x0:x1])
        present = ((diff.max(axis=2) > PRESENT_DIFF) * 255).astype(np.uint8)
        present = cv2.morphologyEx(present, cv2.MORPH_OPEN, kernel3)
        if cv2.countNonZero(present) / present.size <= PRESENT_FRAC:
            return None
        px, py, pw, ph = cv2.boundingRect(present)
        big = (int((x0 + px + drift[0]) * scale), int((y0 + py + drift[1]) * scale),
               int(pw * scale), int(ph * scale))
        fx, fy, fw, fh = _pad_clamp(big, 0.1, W, H)
        # never let the box grow: keep it inside the old one
        nx0, ny0 = max(fx, x), max(fy, y)
        nx1, ny1 = min(fx + fw, x + w), min(fy + fh, y + h)
        return (nx0, ny0, nx1 - nx0, ny1 - ny0) if nx1 - nx0 > 2 and ny1 - ny0 > 2 else None

    # Context (blurry glance) size and costs
    ctx_w = min(settings.context_width, max(56, W // 3))
    ctx_h = max(1, round(H * ctx_w / W))
    tier = settings.token_tier
    family = MODELS.get(settings.model, MODELS[DEFAULT_MODEL])[0]
    claude_full = image_tokens(W, H, tier)
    gemini_full = GEMINI_LEVELS.get(settings.gemini_level, GEMINI_LEVELS["high"])
    full_tokens = claude_full if family == "claude" else gemini_full
    ctx_tokens = image_tokens(ctx_w, ctx_h, tier)
    totals = {"claude": [0, 0], "gemini": [0, 0]}  # [every-frame baseline, foveated]

    looks_per_second = min(settings.looks_per_second, fps)  # can't look more often than there are frames
    look_interval = fps / max(looks_per_second, 0.01)  # in frames
    next_look = 0.0
    pending_full, full_reason = True, "first look"
    prev_look_motion = False   # did the previous look have anything moving or present?
    settle_pending = False     # we held back full frames during a fade or camera move
    last_full_t = -1e9         # when the AI last received a full frame
    last_sent_t = -1e9
    shown_view = np.zeros((H, W, 3), np.uint8)
    shown_mode, shown_info = "SKIP", "waiting"

    frames_meta, looks = [], []
    baseline_total = fovea_total = 0
    pixels_sent = pixels_baseline = 0
    counts = {"FULL": 0, "FOCUS": 0, "GLANCE": 0, "SKIP": 0}

    frame_idx = 0
    while ok and frame_idx < max_frames:
        if should_cancel and should_cancel():
            break
        t = frame_idx / fps

        # ---- 1. Find what changed ----
        small = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
        if not screen:
            small = prepare(small)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        is_cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_CORRELATION
        prev_hist = hist
        routine_cells = []

        if screen:
            # Compare with what the AI has already seen. Changed areas stay "changed" until
            # the AI is sent them, so nothing is missed between looks.
            boxes = []
            if is_cut:
                pending_full, full_reason = True, "new page"
            if state["known"] is not None and not pending_full:
                diff = cv2.absdiff(small, state["known"]).max(axis=2)
                mask = ((diff > SCREEN_DIFF) * 255).astype(np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop compression specks
                mask = cv2.dilate(mask, kernel5, iterations=3)  # join letters into words and lines
                if routine:
                    mask, routine_cells = routine.apply(mask)
                if cv2.countNonZero(mask) / mask.size > GLOBAL_MOTION_FRAC:
                    pending_full, full_reason = True, "most of the screen changed"
                else:
                    boxes = boxes_from_mask(mask, 0.05, int(0.01 * W))
            regions = [Region(box=b, last_moved=t) for b in boxes]
        else:
            boxes = []
            if frame_idx == 0 or is_cut:
                reset_scene(small)
                steady = small
                if is_cut:
                    pending_full, full_reason = True, "scene cut"
            else:
                # Shake compensation: measure how far the picture has shifted compared with the
                # empty scene (phase correlation), and shift it back so wobble isn't movement.
                grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
                (sx, sy), response = cv2.phaseCorrelate(state["ref_grey"], grey, hann)
                if response > 0.05:
                    drift[:] = (sx, sy)
                steady = cv2.warpAffine(small, np.float32([[1, 0, -drift[0]], [0, 1, -drift[1]]]),
                                        (det_w, det_h), borderMode=cv2.BORDER_REPLICATE)
                if abs(drift[0]) > MAX_DRIFT_FRAC * det_w or abs(drift[1]) > MAX_DRIFT_FRAC * det_h:
                    reset_scene(small)
                    steady = small
                    pending_full, full_reason = True, "camera moved to a new view"
                else:
                    mask = state["bg"].apply(steady)
                    bx, by = int(abs(drift[0])) + 2, int(abs(drift[1])) + 2  # edge strip filled by the shift
                    mask[:by, :] = 0
                    mask[-by:, :] = 0
                    mask[:, :bx] = 0
                    mask[:, -bx:] = 0
                    _, mask = cv2.threshold(mask, fg_threshold, 255, cv2.THRESH_BINARY)  # drop (or keep) shadows
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3)       # remove speckles
                    mask = cv2.dilate(mask, dilate_k, iterations=ts["dilate"][1])  # join nearby bits
                    # Leave out routine motion (running water, leaves) before deciding whether the
                    # whole picture is changing, so a stream doesn't look like a moving camera.
                    raw_mask = mask
                    if routine:
                        mask, routine_cells = routine.apply(raw_mask)
                    if cv2.countNonZero(mask) / mask.size > GLOBAL_MOTION_FRAC:
                        # Most of the picture is changing (camera panning, zooming, lights). Keep
                        # what the routine filter has learnt: only a real scene cut resets it.
                        reset_scene(small, keep_routine=True)
                        steady = small
                        routine_cells = []
                        pending_full, full_reason = True, "camera moving"
                    else:
                        # slowly update the "empty scene" picture, but only where nothing moves
                        cv2.accumulateWeighted(steady.astype(np.float32), state["ref"], REF_LEARN,
                                               mask=cv2.bitwise_not(raw_mask))
                        boxes = boxes_from_mask(mask, ts["pad"], int(ts["margin"] * W), shift=(drift[0], drift[1]))

            # ---- 2. Stillness memory ----
            # A moving area replaces any remembered area it touches (same object, new place),
            # but a small fragment inside a bigger remembered area keeps the bigger area.
            for b in boxes:
                touching = [r for r in regions if _overlap(r.box, b)]
                parent = next((r for r in touching if _is_fragment(b, r.box)), None)
                if parent:
                    parent.last_seen = t  # show it as active, but don't reset its timer
                    continue
                for r in touching:
                    regions.remove(r)
                regions.append(Region(box=b, last_moved=t))
            # Areas that stopped moving are kept only while something is still there (a person
            # who sat down or fell) and for at most hold_seconds.
            kept = []
            for r in regions:
                if r.last_moved == t:
                    kept.append(r)
                elif t - r.last_moved <= settings.hold_seconds:
                    if routine and routine.ignored_share(*to_det(r.box)) > 0.5:
                        continue  # it's sitting in an area we ignore as routine (e.g. the fan)
                    fitted = still_there(r.box, steady)
                    if fitted:
                        r.box = fitted
                        kept.append(r)
            regions = [r for r in kept if not any(o is not r and _is_fragment(r.box, o.box) for o in kept)]
            if len(regions) > max_regions:
                capped = _cap_boxes([r.box for r in regions], max_regions)
                regions = [Region(box=b, last_moved=max((r.last_moved for r in regions if _overlap(r.box, b)),
                                                        default=t)) for b in capped]

        # ---- 3. Pinned objects (always in focus, followed by the tracker) ----
        if is_cut:
            pins.scene_changed()
        pin_states = pins.update(frame_idx, frame)
        live_pins = [_pad_clamp(b, 0.08, W, H) for b, lost in pin_states if not lost]
        if live_pins:  # motion inside a pinned object is already covered by its crop
            regions = [r for r in regions if not any(_overlap_share(r.box, p) > 0.5 for p in live_pins)]
        frame_regions = [[*r.box, 1 if t in (r.last_moved, r.last_seen) else 0] for r in regions]
        frame_regions += [[*b, 3 if lost else 2] for b, lost in pin_states]
        routine_boxes = []
        if routine_cells:
            cell_boxes = []
            for cy, cx in routine_cells:
                x0, y0, x1, y1 = routine.cell_box(cy, cx)
                cell_boxes.append((int(x0 * scale), int(y0 * scale), int((x1 - x0) * scale), int((y1 - y0) * scale)))
            routine_boxes = [list(b) for b in _merge_boxes(cell_boxes, margin=1)]

        # ---- 4. Is it time for the AI to look? If so, decide what to send ----
        look_info = None
        if frame_idx >= next_look:
            next_look += look_interval
            send_boxes = [r.box for r in regions] + live_pins
            crop_area = sum(b[2] * b[3] for b in send_boxes)
            n_motion = len(regions)
            n_moving = sum(1 for r in frame_regions[:n_motion] if r[4] == 1)
            count_reason = None
            if settings.count_frame_seconds > 0 and not screen and n_moving > 0:
                if not prev_look_motion:
                    count_reason = "count frame: a visit starts"
                elif t - last_full_t >= settings.count_frame_seconds:
                    count_reason = "count frame"
            changing = (pending_full and full_reason in ("camera moving", "most of the frame changing")) or \
                       (bool(send_boxes) and crop_area > FULL_IF_CROPS_OVER * W * H)
            if changing and not screen and t - last_full_t < SETTLE_S:
                # The whole picture is still changing (a fade between clips, a camera move): a
                # blurry overview is enough until it settles, then the AI gets one sharp frame.
                mode, reason = "GLANCE", "picture still changing"
                settle_pending = True
            elif pending_full:
                mode, reason = "FULL", full_reason
            elif count_reason:
                mode, reason = "FULL", count_reason
            elif send_boxes and crop_area > FULL_IF_CROPS_OVER * W * H:
                mode, reason = "FULL", "most of the frame changing"
            elif settle_pending:
                mode, reason = "FULL", "picture settled"
            elif send_boxes:
                mode = "FOCUS"
                parts = []
                if n_motion:
                    parts.append(f"{n_motion} changed area(s)" if screen
                                 else f"{n_motion} area(s): {n_moving} moving, {n_motion - n_moving} still")
                if live_pins:
                    parts.append(f"{len(live_pins)} pinned")
                reason = ", ".join(parts)
            elif not screen and t - last_sent_t >= settings.heartbeat_seconds:
                mode, reason = "GLANCE", "heartbeat check"
            else:
                mode, reason = "SKIP", "nothing changed"
            pending_full = False
            prev_look_motion = n_motion > 0
            if mode == "FULL":
                last_full_t = t
                settle_pending = False

            images = []  # (name, image) pairs that would be sent to the AI
            ctx = cv2.resize(frame, (ctx_w, ctx_h), interpolation=cv2.INTER_AREA)
            if mode == "FULL":
                images.append(("full", frame))
            elif mode == "FOCUS":
                images.append(("context", ctx))
                for i, (x, y, w, h) in enumerate(send_boxes):
                    images.append((f"crop{i}", frame[y:y + h, x:x + w]))
            elif mode == "GLANCE":
                images.append(("context", ctx))

            # Screen mode: remember what the AI has now seen
            if screen:
                if mode == "FULL":
                    state["known"] = small.copy()
                elif mode == "FOCUS" and state["known"] is not None:
                    for b in send_boxes:
                        x0, y0, x1, y1 = to_det(b)
                        state["known"][y0:y1, x0:x1] = small[y0:y1, x0:x1]

            # Claude charges by image size, so crops are sent as separate images. Gemini
            # charges per image, so everything for one look is packed into one picture.
            claude_tokens = sum(image_tokens(img.shape[1], img.shape[0], tier) for _, img in images)
            mosaic = None
            if mode == "FULL":
                gemini_tokens = gemini_full
            elif images:
                mosaic = pack_mosaic([img for _, img in images])
                gemini_tokens = gemini_tokens_for(mosaic.shape[0] * mosaic.shape[1], W * H, settings.gemini_level)
            else:
                gemini_tokens = 0
            overhead = settings.prompt_tokens_per_call
            if mode != "SKIP":  # a call is made, so its text instruction is paid for too
                claude_tokens += overhead
                gemini_tokens += overhead
            totals["claude"][0] += claude_full + overhead
            totals["claude"][1] += claude_tokens
            totals["gemini"][0] += gemini_full + overhead
            totals["gemini"][1] += gemini_tokens
            tokens = claude_tokens if family == "claude" else gemini_tokens
            baseline_total += full_tokens + overhead
            fovea_total += tokens
            pixels_baseline += W * H
            pixels_sent += sum(img.shape[0] * img.shape[1] for _, img in images)
            counts[mode] += 1
            if mode != "SKIP":
                last_sent_t = t
            if settings.save_payload:
                for name, img in images:
                    cv2.imwrite(str(payload_dir / f"look{len(looks):04d}_{name}.jpg"), img,
                                [cv2.IMWRITE_JPEG_QUALITY, 88])
                if mosaic is not None and len(images) > 1:
                    cv2.imwrite(str(payload_dir / f"look{len(looks):04d}_gemini_packed.jpg"), mosaic,
                                [cv2.IMWRITE_JPEG_QUALITY, 88])

            # Build the picture of "what the AI received"
            thick = max(2, W // 400)
            if mode == "FULL":
                shown_view = frame.copy()
            elif mode in ("FOCUS", "GLANCE"):
                blurry = cv2.resize(ctx, (W, H), interpolation=cv2.INTER_LINEAR)
                shown_view = (blurry * 0.45).astype(np.uint8)
                if mode == "FOCUS":
                    for b, fr in zip(send_boxes, frame_regions[:n_motion] + [[*p, 2] for p in live_pins]):
                        x, y, w, h = b
                        shown_view[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
                        cv2.rectangle(shown_view, (x, y), (x + w - 1, y + h - 1), STATE_COLOURS[fr[4]], thick)
                for x, y, w, h in routine_boxes:  # show what we are deliberately ignoring
                    cv2.rectangle(shown_view, (x, y), (x + w - 1, y + h - 1), COLOUR_ROUTINE, 1)
            else:  # SKIP: the AI keeps its last picture; we grey it out
                shown_view = (shown_view * 0.6).astype(np.uint8)
            shown_mode = mode
            shown_info = f"{tokens:,} tokens (full frame: {full_tokens:,})" if mode != "SKIP" else "AI not called"

            look_info = {"look": len(looks), "frame": frame_idx, "t": round(t, 3), "mode": mode,
                         "reason": reason, "tokens": tokens, "claude_tokens": claude_tokens,
                         "gemini_tokens": gemini_tokens, "images": [n for n, _ in images],
                         "n_motion": n_motion, "n_moving": n_moving, "n_pins": len(live_pins)}
            looks.append(look_info)

        frames_meta.append({"r": frame_regions, "q": routine_boxes,
                            "look": look_info["look"] if look_info else None})

        # ---- 5. Write both videos ----
        orig_writer.write(frame)
        saved = 100 * (1 - fovea_total / baseline_total) if baseline_total else 0
        bar = np.zeros((bar_h, W, 3), np.uint8)
        thick = 1 if bar_h < 45 else 2
        cv2.rectangle(bar, (0, 0), (int(bar_h * 0.35), bar_h), MODE_COLOURS[shown_mode], -1)
        text = f"{shown_mode}  |  {shown_info}  |  saved so far: {saved:.0f}%"
        font_scale = bar_h / 50  # shrink the text until it fits the width
        while font_scale > 0.25 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)[0][0] > W - bar_h:
            font_scale *= 0.9
        cv2.putText(bar, text, (int(bar_h * 0.5), int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thick, cv2.LINE_AA)
        ai_writer.write(np.vstack([bar, shown_view]))

        frame_idx += 1
        if progress and frame_idx % 10 == 0:
            progress(frame_idx / max(max_frames, 1), f"Analysing frame {frame_idx:,} of {max_frames:,}")
        ok, frame = cap.read()

    cap.release()
    orig_writer.release()
    ai_writer.release()
    if should_cancel and should_cancel():
        raise Cancelled()

    duration = frame_idx / fps
    per_day = 86400 / duration if duration else 0
    price = settings.price_per_million / 1e6
    model_costs = []
    for name, (fam, list_price) in MODELS.items():
        pr = (settings.price_per_million if name == settings.model else list_price) / 1e6
        base, fov = totals[fam]
        model_costs.append({"model": name, "family": fam, "price_per_million": pr * 1e6,
                            "baseline_tokens": base, "foveated_tokens": fov,
                            "baseline_cost_per_day": base * pr * per_day,
                            "foveated_cost_per_day": fov * pr * per_day,
                            "saved_pct": round(100 * (1 - fov / base), 1) if base else 0.0})
    gemini_video_tokens = GEMINI_VIDEO_FRAME_TOKENS * len(looks)
    events = find_events(looks, look_interval / fps)
    active_s = sum(e["end_t"] - e["start_t"] for e in events)
    visits = write_visit_log(out_dir, orig_path, looks, events, frames_meta, fps)
    summary = {
        "frames": frame_idx, "fps": round(fps, 3), "duration_s": round(duration, 2),
        "width": W, "height": H, "looks": len(looks), "modes": counts,
        "full_frame_tokens": full_tokens, "context_tokens": ctx_tokens,
        "baseline_tokens": baseline_total, "foveated_tokens": fovea_total,
        "saved_pct": round(100 * (1 - fovea_total / baseline_total), 1) if baseline_total else 0.0,
        "pixels_sent_pct": round(100 * pixels_sent / pixels_baseline, 1) if pixels_baseline else 0.0,
        "baseline_cost": baseline_total * price, "foveated_cost": fovea_total * price,
        "baseline_cost_per_day": baseline_total * price * per_day,
        "foveated_cost_per_day": fovea_total * price * per_day,
        "model": settings.model, "family": family, "looks_per_second": looks_per_second,
        "claude_full_frame_tokens": claude_full, "gemini_full_frame_tokens": gemini_full,
        "provider_totals": totals, "model_costs": model_costs,
        "gemini_native_video_tokens": gemini_video_tokens,
        "events": len(events), "active_seconds": round(active_s, 1), "visits_csv": "visits.csv",
        "active_pct": round(100 * active_s / duration, 1) if duration else 0.0,
        "settings": asdict(settings),
    }
    meta = {"engine_version": ENGINE_VERSION, "source": str(src), "title": title or src.stem, "original": orig_path.name,
            "ai_view": ai_path.name, "bar_height": bar_h, "summary": summary, "looks": looks,
            "events": events, "visits": visits, "frames": frames_meta}
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta))
    return load_result(meta_path)


def load_result(meta_path: Path) -> dict:
    """Read a finished result back (also used to reopen old results in the app)."""
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text())
    out_dir = meta_path.parent
    meta["out_dir"] = str(out_dir)
    meta["original_path"] = str(out_dir / meta["original"])
    meta["ai_view_path"] = str(out_dir / meta["ai_view"])
    meta.setdefault("events", [])
    meta.setdefault("engine_version", 0)
    meta["is_outdated"] = meta["engine_version"] < ENGINE_VERSION
    meta.setdefault("title", Path(meta["source"]).stem)
    return meta
