"""The foveated-vision engine.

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

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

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


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
SENSITIVITY = {
    # name: (smallest region as a fraction of the frame, background-model threshold)
    "Low": (0.004, 40),
    "Medium": (0.0015, 25),
    "High": (0.0005, 16),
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
    price_per_million: float = 4.0  # $ per million input tokens (Claude Opus 5.5 list price)
    save_payload: bool = True       # save the exact images the AI would receive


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


@dataclass
class Region:
    box: tuple
    last_moved: float  # time (s) this area last showed movement
    last_seen: float = -1.0  # time a small fragment of movement was last seen inside it


# --------------------------------------------------------------------------
# The main processing function
# --------------------------------------------------------------------------
DET_WIDTH = 320          # motion detection runs on a small copy: fast and less noisy
CUT_CORRELATION = 0.6    # colour-histogram similarity below this = scene cut
GLOBAL_MOTION_FRAC = 0.5  # more than half the picture changing = camera moving
FULL_IF_CROPS_OVER = 0.6  # if crops would cover >60% of the frame, just send the frame
MAX_REGIONS = 6           # merge into at most this many sharp crops
MAX_DRIFT_FRAC = 0.15     # camera has drifted this far from where the scene started = new scene
PRESENT_DIFF = 25         # a pixel differs from the empty scene by more than this (0-255)...
PRESENT_FRAC = 0.10       # ...in more than 10% of an area = something is still there
REF_LEARN = 0.005         # how fast the "empty scene" picture absorbs changes (per frame)

COLOUR_MOVING = (0, 165, 255)   # orange (OpenCV uses BLUE, GREEN, RED order)
COLOUR_STILL = (255, 170, 60)   # blue
MODE_COLOURS = {"FULL": (80, 200, 80), "FOCUS": (0, 165, 255),
                "GLANCE": (200, 200, 200), "SKIP": (90, 90, 90)}


def process_video(src: Path, out_dir: Path, settings: Settings,
                  progress: Optional[Callable[[float, str], None]] = None,
                  should_cancel: Optional[Callable[[], bool]] = None) -> dict:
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

    # Output videos. The AI view has a status bar above the picture.
    bar_h = max(30, H // 14)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    orig_path, ai_path = out_dir / "original.mp4", out_dir / "ai_view.mp4"
    orig_writer = cv2.VideoWriter(str(orig_path), fourcc, fps, (W, H))
    ai_writer = cv2.VideoWriter(str(ai_path), fourcc, fps, (W, H + bar_h))
    if not orig_writer.isOpened() or not ai_writer.isOpened():
        raise RuntimeError("Could not create the output video files.")

    # Motion detection setup
    det_h = max(1, round(H * DET_WIDTH / W))
    scale = W / DET_WIDTH
    min_frac, var_threshold = SENSITIVITY.get(settings.sensitivity, SENSITIVITY["Medium"])
    min_area_small = min_frac * DET_WIDTH * det_h
    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)

    def new_background_model():
        return cv2.createBackgroundSubtractorMOG2(
            history=int(fps * 5), varThreshold=var_threshold, detectShadows=True)

    # "ref" is our picture of the empty scene (in steadied coordinates). It is used to
    # measure camera wobble and to tell "something stopped here" from "something left".
    state = {"bg": None, "ref": None, "ref_grey": None}
    drift = np.zeros(2)  # how far the camera has shifted from where this scene started
    hann = cv2.createHanningWindow((DET_WIDTH, det_h), cv2.CV_32F)
    prev_hist = None
    regions: list[Region] = []

    def reset_scene(small_img):
        state["bg"] = new_background_model()
        state["bg"].apply(small_img, learningRate=1.0)  # learn this frame as the "still" scene
        state["ref"] = small_img.astype(np.float32)
        state["ref_grey"] = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        drift[:] = 0
        regions.clear()

    def still_there(box, steady_img):
        """For an area that stopped moving: is something still there (compared with the
        empty scene)? If so, return a box fitted tightly around it; if not, None."""
        x, y, w, h = box
        x0, y0 = int(x / scale - drift[0]), int(y / scale - drift[1])
        x1, y1 = int((x + w) / scale - drift[0]), int((y + h) / scale - drift[1])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(DET_WIDTH, x1), min(det_h, y1)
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
    full_tokens = image_tokens(W, H, tier)
    ctx_tokens = image_tokens(ctx_w, ctx_h, tier)

    look_interval = fps / max(settings.looks_per_second, 0.01)  # in frames
    next_look = 0.0
    pending_full, full_reason = True, "first look"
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

        # ---- 1. Find what changed (on a small, slightly blurred copy) ----
        small = cv2.resize(frame, (DET_WIDTH, det_h), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        is_cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_CORRELATION
        prev_hist = hist

        boxes = []
        if frame_idx == 0 or is_cut:
            reset_scene(small)
            steady = small
            if is_cut:
                pending_full, full_reason = True, "scene cut"
        else:
            # Shake compensation: measure how far the picture has shifted compared with
            # the empty scene, and shift it back so camera wobble isn't counted as movement.
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            (sx, sy), response = cv2.phaseCorrelate(state["ref_grey"], grey, hann)
            if response > 0.05:
                drift[:] = (sx, sy)
            steady = cv2.warpAffine(small, np.float32([[1, 0, -drift[0]], [0, 1, -drift[1]]]),
                                    (DET_WIDTH, det_h), borderMode=cv2.BORDER_REPLICATE)
            if abs(drift[0]) > MAX_DRIFT_FRAC * DET_WIDTH or abs(drift[1]) > MAX_DRIFT_FRAC * det_h:
                reset_scene(small)
                steady = small
                pending_full, full_reason = True, "camera moved to a new view"
            else:
                mask = state["bg"].apply(steady)
                # ignore the strip at the edge that the shift-back filled in
                bx, by = int(abs(drift[0])) + 2, int(abs(drift[1])) + 2
                mask[:by, :] = 0
                mask[-by:, :] = 0
                mask[:, :bx] = 0
                mask[:, -bx:] = 0
                _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # drop shadows
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3)       # remove speckles
                mask = cv2.dilate(mask, kernel5, iterations=2)               # join nearby bits
                if cv2.countNonZero(mask) / mask.size > GLOBAL_MOTION_FRAC:
                    # Most of the picture is changing (camera panning, zooming, lights): no saving possible.
                    reset_scene(small)
                    steady = small
                    pending_full, full_reason = True, "camera moving"
                else:
                    # slowly update the "empty scene" picture, but only where nothing is moving
                    cv2.accumulateWeighted(steady.astype(np.float32), state["ref"], REF_LEARN,
                                           mask=cv2.bitwise_not(mask))
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in contours:
                        if cv2.contourArea(c) >= min_area_small:
                            x, y, w, h = cv2.boundingRect(c)
                            x, y = x + drift[0], y + drift[1]  # back to where it is in the real frame
                            big = (int(x * scale), int(y * scale), int(w * scale), int(h * scale))
                            boxes.append(_pad_clamp(big, 0.15, W, H))
                    boxes = [b for b in boxes if b[2] > 2 and b[3] > 2]
                    boxes = _cap_boxes(_merge_boxes(boxes, margin=int(0.04 * W)), MAX_REGIONS)

        # ---- 2. Stillness memory ----
        # A moving area replaces any remembered area it touches (same object, new place).
        # But a small fragment inside a bigger remembered area (part of something that is
        # slowing down or standing still) keeps the bigger area.
        for b in boxes:
            touching = [r for r in regions if _overlap(r.box, b)]
            parent = next((r for r in touching if _is_fragment(b, r.box)), None)
            if parent:
                parent.last_seen = t  # show it as active, but don't reset its timer
                continue
            for r in touching:
                regions.remove(r)
            regions.append(Region(box=b, last_moved=t))
        # Areas that stopped moving are kept only while something is still there
        # (a person who sat down or fell) and for at most hold_seconds. If the area
        # looks like the empty scene again, the thing left, so we stop watching.
        kept = []
        for r in regions:
            if r.last_moved == t:
                kept.append(r)
            elif t - r.last_moved <= settings.hold_seconds:
                fitted = still_there(r.box, steady)
                if fitted:
                    r.box = fitted
                    kept.append(r)
        regions = kept
        # Drop areas that sit almost entirely inside a bigger one. (We don't join
        # overlapping areas together: that made boxes grow until they filled the frame.)
        regions = [r for r in regions
                   if not any(o is not r and _is_fragment(r.box, o.box) for o in regions)]
        if len(regions) > MAX_REGIONS:
            capped = _cap_boxes([r.box for r in regions], MAX_REGIONS)
            regions = [Region(box=b, last_moved=max((r.last_moved for r in regions if _overlap(r.box, b)), default=t))
                       for b in capped]

        frame_regions = [[*r.box, 1 if t in (r.last_moved, r.last_seen) else 0] for r in regions]

        # ---- 3. Is it time for the AI to look? If so, decide what to send ----
        look_info = None
        if frame_idx >= next_look:
            next_look += look_interval
            crop_area = sum(r.box[2] * r.box[3] for r in regions)
            if pending_full:
                mode, reason = "FULL", full_reason
            elif regions and crop_area > FULL_IF_CROPS_OVER * W * H:
                mode, reason = "FULL", "most of the frame changing"
            elif regions:
                mode = "FOCUS"
                n_moving = sum(1 for r in frame_regions if r[4])
                reason = f"{len(regions)} area(s): {n_moving} moving, {len(regions) - n_moving} still"
            elif t - last_sent_t >= settings.heartbeat_seconds:
                mode, reason = "GLANCE", "heartbeat check"
            else:
                mode, reason = "SKIP", "nothing changed"
            pending_full = False

            images = []  # (name, image) pairs that would be sent to the AI
            ctx = cv2.resize(frame, (ctx_w, ctx_h), interpolation=cv2.INTER_AREA)
            if mode == "FULL":
                images.append(("full", frame))
            elif mode == "FOCUS":
                images.append(("context", ctx))
                for i, r in enumerate(regions):
                    x, y, w, h = r.box
                    images.append((f"crop{i}", frame[y:y + h, x:x + w]))
            elif mode == "GLANCE":
                images.append(("context", ctx))

            tokens = sum(image_tokens(img.shape[1], img.shape[0], tier) for _, img in images)
            baseline_total += full_tokens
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

            # Build the picture of "what the AI received"
            if mode == "FULL":
                shown_view = frame.copy()
            elif mode in ("FOCUS", "GLANCE"):
                blurry = cv2.resize(ctx, (W, H), interpolation=cv2.INTER_LINEAR)
                shown_view = (blurry * 0.45).astype(np.uint8)
                if mode == "FOCUS":
                    for r, fr in zip(regions, frame_regions):
                        x, y, w, h = r.box
                        shown_view[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
                        cv2.rectangle(shown_view, (x, y), (x + w - 1, y + h - 1),
                                      COLOUR_MOVING if fr[4] else COLOUR_STILL, max(2, W // 400))
            else:  # SKIP: the AI keeps its last picture; we grey it out
                shown_view = (shown_view * 0.6).astype(np.uint8)
            shown_mode = mode
            shown_info = f"{tokens:,} tokens (full frame: {full_tokens:,})" if mode != "SKIP" else "AI not called"

            look_info = {"look": len(looks), "frame": frame_idx, "t": round(t, 3), "mode": mode,
                         "reason": reason, "tokens": tokens, "images": [n for n, _ in images]}
            looks.append(look_info)

        frames_meta.append({"r": frame_regions, "look": look_info["look"] if look_info else None})

        # ---- 4. Write both videos ----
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
        "settings": asdict(settings),
    }
    meta = {"source": str(src), "original": orig_path.name, "ai_view": ai_path.name,
            "bar_height": bar_h, "summary": summary, "looks": looks, "frames": frames_meta}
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
    return meta
