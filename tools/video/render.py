"""Render the 60-second Pay Per Pixel video. Every frame is a pure function of time.

Usage: python render.py OUT.mp4 [--stills t1,t2,...] [--fps 30]
"""
import json
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]          # the project folder
WORK = Path(__file__).resolve().parent
W, H, FPS, DUR = 1920, 1080, 30, 60.0
INK, PAPER, ORANGE, DIM = (20, 20, 20), (243, 239, 231), (255, 122, 26), (139, 132, 120)
FONT = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"
MUSIC = Path.home() / "workplace/brag-tool/brag/skills/brag/assets/music/happy-beats-business-moves-vol-10-by-ende-dot-app.mp3"
CUES = MUSIC.parent / "cues/happy-beats-business-moves-vol-10-by-ende-dot-app.music-cues.json"

BEATS = [b["time"] if isinstance(b, dict) else b for b in json.load(open(CUES))["beats"]]


def snap(t):
    return min(BEATS, key=lambda b: abs(b - t))


# scene boundaries, each on a beat
CUTS = [0.0] + [snap(x) for x in (6.5, 13.1, 17.5, 30.5, 37.0, 45.5, 50.4, 55.6)] + [DUR]


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def prog(t, a, d):
    return ease((t - a) / d) if d > 0 else float(t >= a)


@lru_cache(maxsize=64)
def font(size, weight=700):
    f = ImageFont.truetype(FONT, size)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    return f


@lru_cache(maxsize=512)
def text_img(txt, size, weight=700, colour=INK, width=None, spacing=1.12):
    """Text as an RGBA image, wrapped to `width` pixels if given."""
    f = font(size, weight)
    lines = []
    for para in txt.split("\n"):
        words, cur = para.split(" "), ""
        for wd in words:
            test = (cur + " " + wd).strip()
            if width and f.getlength(test) > width and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = test
        lines.append(cur)
    lh = int(size * spacing)
    wmax = int(max(f.getlength(l) for l in lines)) + 8
    img = Image.new("RGBA", (wmax, lh * len(lines) + int(size * 0.3)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        d.text((0, i * lh), l, font=f, fill=colour + (255,))
    return img


def put(canvas, img, x, y, alpha=1.0, dy=0.0):
    if alpha <= 0:
        return
    if alpha < 1:
        img = img.copy()
        img.putalpha(img.getchannel("A").point(lambda v: int(v * alpha)))
    canvas.alpha_composite(img, (int(x), int(y + dy)))


def reveal(canvas, txt, size, x, y, t, start, weight=700, colour=INK, width=None, dur=0.55):
    """Text that rises into place from `start`."""
    p = prog(t, start, dur)
    put(canvas, text_img(txt, size, weight, colour, width), x, y, alpha=p, dy=(1 - p) * 26)


def rounded(img, r=22):
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, img.size[0] - 1, img.size[1] - 1), r, fill=255)
    out = img.convert("RGBA")
    out.putalpha(m)
    return out


def shadow(canvas, box, r=22, blur=30, alpha=110):
    x0, y0, x1, y1 = box
    sh = Image.new("RGBA", (x1 - x0 + blur * 4, y1 - y0 + blur * 4), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((blur * 2, blur * 2 + 16, blur * 2 + x1 - x0, blur * 2 + y1 - y0 + 16), r, fill=(0, 0, 0, alpha))
    canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(blur)), (x0 - blur * 2, y0 - blur * 2))


def pill(txt, size=38, dark=False):
    t = text_img(txt, size, 600, (255, 255, 255) if dark else INK)
    w, h = t.size[0] + 56, int(size * 1.9)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w - 1, h - 1), h // 2, fill=INK + (255,) if dark else (255, 255, 255, 255),
                                         outline=None if dark else (220, 212, 199, 255), width=2)
    img.alpha_composite(t, (28, int(h / 2 - size * 0.62)))
    return img


# ---------------------------------------------------------------- material
def load_material():
    m = {}
    meta = json.load(open(ROOT / "outputs/demo_crossroads/meta.json"))
    box = json.load(open(WORK / "assets/p_boxes.json"))
    look = min(meta["looks"], key=lambda l: abs(l["t"] - box["t"]))   # a moment where every box is really moving
    cap = cv2.VideoCapture(str(WORK / "src/crossroads1080.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, look["frame"])
    ok, fr = cap.read()
    fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
    drone = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    m["drone"] = drone
    dark = drone.filter(ImageFilter.GaussianBlur(14))
    m["drone_blur"] = Image.blend(dark, Image.new("RGBA", (W, H), (0, 0, 0, 255)), 0.58)
    grad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for x in range(0, 1150, 4):
        gd.rectangle((x, 0, x + 4, H), fill=(0, 0, 0, int(200 * (1 - x / 1150) ** 1.4)))
    m["grad"] = grad
    sx = W / box["W"]
    m["boxes"] = [tuple(int(v * sx) for v in b) for b in box["boxes"]]
    m["app"] = sorted((WORK / "app").glob("a*.jpg"))
    n_tiles = len(json.load(open(WORK / "assets/w_tiles.json")))
    m["tiles"] = [Image.open(WORK / f"assets/w_tile{i}.jpg").convert("RGBA") for i in range(n_tiles)]
    times = json.load(open(WORK / "assets/w_tiles.json"))
    sheet = Image.new("RGBA", (1920, 720), (20, 20, 20, 255))
    for j, i in enumerate((0, 1, 2, 4, 5, 6)):
        tile = Image.open(WORK / f"assets/w_tile{i}.jpg").convert("RGBA").resize((640, 360))
        d = ImageDraw.Draw(tile)
        d.rectangle((0, 0, 640, 34), fill=(0, 0, 0, 255))
        s_ = int(round(times[i]["start"])); e_ = int(round(times[i]["end"]))
        d.text((10, 6), f"visit {j + 1}  {s_ // 60}:{s_ % 60:02d}-{e_ // 60}:{e_ % 60:02d}", font=font(22, 700), fill=(255, 255, 255, 255))
        sheet.alpha_composite(tile, ((j % 3) * 640, (j // 3) * 360))
    m["storyboard"] = sheet
    return m


M = None


def crops_scene(canvas, t, t_blur, t_crops):
    """Sharp drone frame that blurs, then the moving cars pop back in sharp."""
    canvas.alpha_composite(M["drone"])
    b = prog(t, t_blur, 0.9)
    if b > 0:
        canvas.alpha_composite(Image.blend(M["drone"], M["drone_blur"], b))
    for k, (x, y, w, h) in enumerate(M["boxes"]):
        p = prog(t, t_crops + k * 0.11, 0.45)
        if p <= 0:
            continue
        crop = M["drone"].crop((x, y, x + w, y + h))
        s = 0.6 + 0.4 * p
        cw, ch = max(2, int(w * s)), max(2, int(h * s))
        crop = crop.resize((cw, ch))
        cx, cy = x + (w - cw) // 2, y + (h - ch) // 2
        put(canvas, crop, cx, cy, alpha=p)
        d = ImageDraw.Draw(canvas)
        d.rectangle((cx - 3, cy - 3, cx + cw + 2, cy + ch + 2), outline=ORANGE + (int(255 * p),), width=4)
        ping = ((t - t_crops - k * 0.11 - 0.5) % 2.4) / 2.4
        if t > t_crops + k * 0.11 + 0.5 and ping < 0.7:
            g = int(6 + ping * 40)
            d.rectangle((cx - g, cy - g, cx + cw + g, cy + ch + g), outline=ORANGE + (int(200 * (1 - ping / 0.7)),), width=2)


# ---------------------------------------------------------------- scenes
def s1(c, t):  # hook
    crops_scene(c, t, 2.6, 3.0)
    c.alpha_composite(M["grad"])
    a1 = prog(t, 0.3, 0.55) * (1 - prog(t, 2.6, 0.35))
    put(c, text_img("Your AI is paying to watch empty roads.", 72, 700, (255, 255, 255), 700), 110, 380,
        alpha=a1, dy=(1 - prog(t, 0.3, 0.55)) * 26)
    reveal(c, "Pay Per Pixel only pays for what moves.", 72, 110, 380, t, 3.3, colour=(255, 255, 255), width=700)
    reveal(c, "Everything else is a cheap, blurry glance.", 38, 112, 660, t, 3.9, weight=500, colour=(255, 214, 186), width=640)


def s2(c, t):  # the waste
    c.paste(PAPER + (255,), (0, 0, W, H))
    reveal(c, "THE WASTE", 26, 140, 120, t, 0.1, colour=ORANGE)
    n = int(86400 * prog(t, 0.35, 1.6))
    reveal(c, f"{n:,}", 230, 128, 170, t, 0.25)
    reveal(c, "pictures a day, from one camera an AI checks once a second", 42, 140, 470, t, 0.6, weight=500, colour=(74, 70, 63), width=1000)
    reveal(c, "Most show nothing new. You pay for every one anyway.", 40, 140, 640, t, 2.2, weight=600, width=1100)
    # grid of little pictures, a few orange (the ones with anything new)
    d = ImageDraw.Draw(c)
    hot = {9, 10, 33, 34, 35, 61, 80, 81, 102}
    for k in range(120):
        a = prog(t, 0.6 + k * 0.012, 0.25)
        if a <= 0:
            continue
        gx, gy = 1360 + (k % 12) * 36, 150 + (k // 12) * 26
        col = ORANGE if k in hot else (217, 210, 197)
        d.rounded_rectangle((gx, gy, gx + 28, gy + 18), 3, fill=col + (int(255 * a),))
    v = int(6764 * prog(t, 3.0, 1.6))
    reveal(c, f"${v:,} a month", 104, 900, 780, t, 2.9, colour=ORANGE)
    reveal(c, "for a 20-camera site, on one of the cheapest models", 30, 905, 925, t, 3.2, weight=500, colour=DIM)


def s3(c, t):  # title reveal
    c.alpha_composite(M["drone_blur"])
    c.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 120)))
    p = prog(t, 0.15, 0.8)
    title = text_img("Pay Per Pixel", 190, 800, (255, 255, 255))
    s = 0.92 + 0.08 * p
    tt = title.resize((int(title.size[0] * s), int(title.size[1] * s)))
    put(c, tt, (W - tt.size[0]) // 2, 330, alpha=p)
    tag = text_img("Only pay for the pixels that matter.", 56, 600, (255, 196, 150))
    put(c, tag, (W - tag.size[0]) // 2, 580, alpha=prog(t, 0.7, 0.5), dy=(1 - prog(t, 0.7, 0.5)) * 20)
    sub = text_img("A layer between your cameras and the AI", 34, 500, (210, 204, 194))
    put(c, sub, (W - sub.size[0]) // 2, 680, alpha=prog(t, 1.2, 0.5))


def s4(c, t):  # the real app
    c.paste((14, 14, 13, 255), (0, 0, W, H))
    n = len(M["app"])
    fr = Image.open(M["app"][min(n - 1, int(t * FPS))]).convert("RGBA")      # 1920x1080 window
    # camera: whole window -> the two videos -> the cost table
    views = [(0.0, (0, 0, 1920, 1080)), (2.6, (0, 0, 1920, 1080)), (3.8, (0, 100, 1920, 615)),
             (9.6, (0, 100, 1920, 615)), (10.8, (0, 712, 1320, 1080)), (13.5, (0, 712, 1320, 1080))]
    for (ta, va), (tb, vb) in zip(views, views[1:]):
        if ta <= t <= tb:
            e = ease((t - ta) / (tb - ta)) if tb > ta else 1
            v = [a + (b - a) * e for a, b in zip(va, vb)]
            break
    else:
        v = views[-1][1]
    x0, y0, x1, y1 = v
    vw, vh = x1 - x0, y1 - y0
    crop = fr.crop((int(x0), int(y0), int(x1), int(y1)))
    pw = 1760
    ph = int(pw * crop.size[1] / crop.size[0])
    if ph > 800:
        ph = 800
        pw = int(ph * crop.size[0] / crop.size[1])
    crop = rounded(crop.resize((pw, ph), Image.LANCZOS), 18)
    px, py = (W - pw) // 2, 70 + (800 - ph) // 2
    shadow(c, (px, py, px + pw, py + ph), alpha=160)
    c.alpha_composite(crop, (px, py))
    caps = [(0.0, 3.4, "This is the real app, running on a drone clip of a crossroads."),
            (3.6, 6.6, "Left, the original video. Right, what the AI actually gets."),
            (6.8, 10.4, "Sharp crops where things move, a cheap blurry glance everywhere else."),
            (10.6, 13.0, "Then it works out what you save, on every model.")]
    for a, b, txt in caps:
        if a <= t <= b + 0.3:
            al = prog(t, a, 0.4) * (1 - prog(t, b, 0.3))
            img = text_img(txt, 44, 600, (255, 255, 255), width=1500)
            put(c, img, (W - img.size[0]) // 2, 905, alpha=al, dy=(1 - prog(t, a, 0.4)) * 16)


def s5(c, t):  # the saving
    c.paste(PAPER + (255,), (0, 0, W, H))
    reveal(c, "THE SAVING", 26, 140, 120, t, 0.1, colour=ORANGE)
    p = int(85 * prog(t, 0.3, 1.4))
    reveal(c, f"{p}%", 300, 128, 150, t, 0.2, colour=ORANGE)
    reveal(c, "cheaper on Claude Haiku 5.5", 44, 145, 500, t, 0.6, weight=500, colour=(74, 70, 63))
    v = int(5738 * prog(t, 1.4, 1.5))
    reveal(c, f"${v:,}", 140, 1040, 210, t, 1.3)
    reveal(c, "saved a month across a 20-camera site", 40, 1046, 395, t, 1.6, weight=500, colour=(74, 70, 63), width=760)
    reveal(c, "70% cheaper on Gemini 3.8 Flash. Images and a text prompt on every call, at list prices.", 40, 145, 720, t, 3.0, weight=600, width=1500)


def s6(c, t):  # wildlife
    c.paste((13, 13, 12, 255), (0, 0, W, H))
    reveal(c, "WILDLIFE CENSUS", 26, 140, 110, t, 0.1, colour=ORANGE)
    reveal(c, "A year of trail-camera highlights from one log, split into 13 visits", 70, 135, 160, t, 0.25, colour=(243, 239, 231), width=1550)
    reveal(c, "The AI only paid for the moments with an animal in them.", 40, 140, 380, t, 0.9, weight=500, colour=(201, 194, 181))
    x = 140 - t * 120
    for k, tile in enumerate(M["tiles"] * 3):
        tx = x + k * 540
        if tx > W or tx < -520:
            continue
        a = prog(t, 0.4 + (k % len(M["tiles"])) * 0.1, 0.6)
        img = rounded(tile.resize((500, 281)), 16)
        put(c, img, tx, 560, alpha=a, dy=(1 - a) * 40)


def s7(c, t):  # chat storyboard
    c.paste((13, 13, 12, 255), (0, 0, W, H))
    reveal(c, "Claude can't watch video.", 80, 140, 120, t, 0.15, colour=(243, 239, 231))
    reveal(c, "So Pay Per Pixel turns three minutes of footage into three pictures like this, with 98% fewer tokens.", 42, 142, 250, t, 0.8,
           weight=500, colour=(255, 196, 150), width=1600)
    p = prog(t, 0.9, 0.8)
    sb = rounded(M["storyboard"].resize((1500, 562)), 16)
    shadow(c, (210, 420, 1710, 982), alpha=200)
    put(c, sb, 210, 420, alpha=p, dy=(1 - p) * 60)


def s8(c, t):  # use cases
    c.paste(PAPER + (255,), (0, 0, W, H))
    reveal(c, "WHERE NEXT", 26, 140, 120, t, 0.1, colour=ORANGE)
    reveal(c, "The only limit is finding the next use case", 84, 135, 165, t, 0.2, width=1500)
    uses = ["Police evidence review", "Wildlife conservation", "Traffic counts for councils", "Care-home safety",
            "UI test videos", "Shop footfall", "Farms and livestock", "Search and rescue drones", "Building-site safety"]
    x, y = 140, 450
    for k, u in enumerate(uses):
        img = pill(u, 38, dark=k < 2)
        if x + img.size[0] > W - 140:
            x, y = 140, y + 104
        p = prog(t, 0.6 + k * 0.16, 0.45)
        if p > 0:
            s = 0.85 + 0.15 * p
            im = img.resize((int(img.size[0] * s), int(img.size[1] * s)))
            float_y = math.sin((t + k) * 1.3) * 4 * p
            put(c, im, x + (img.size[0] - im.size[0]) / 2, y + (img.size[1] - im.size[1]) / 2, alpha=p, dy=float_y)
        x += img.size[0] + 22


def s9(c, t):  # outro
    crops_scene(c, 10.0, -1, -1)
    c.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 150)))
    p = prog(t, 0.1, 0.7)
    title = text_img("Pay Per Pixel", 160, 800, (255, 255, 255))
    put(c, title, (W - title.size[0]) // 2, 300, alpha=p, dy=(1 - p) * 30)
    tag = text_img("Only pay for the pixels that matter.", 54, 600, (255, 196, 150))
    put(c, tag, (W - tag.size[0]) // 2, 520, alpha=prog(t, 0.5, 0.5))
    repo = text_img("github.com/thegenuineadam/ComputeWorks", 34, 500, (230, 225, 215))
    put(c, repo, (W - repo.size[0]) // 2, 650, alpha=prog(t, 0.9, 0.5))
    small = text_img("ComputeWorks · Track 1: Stop Wasting Compute", 26, 500, (170, 164, 154))
    put(c, small, (W - small.size[0]) // 2, 720, alpha=prog(t, 1.1, 0.5))
    credit = text_img("Music: Sascha Ende, ende.app (CC BY 4.0)", 20, 400, (140, 134, 124))
    put(c, credit, W - credit.size[0] - 40, H - 50, alpha=prog(t, 1.2, 0.5))


SCENES = [s1, s2, s3, s4, s5, s6, s7, s8, s9]


def frame_at(t):
    k = max(i for i in range(len(SCENES)) if CUTS[i] <= t)
    a, b = CUTS[k], CUTS[k + 1]
    c = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    SCENES[k](c, t - a)
    # dip through black between scenes: in over 0.25 s, out over the last 0.22 s
    env = min(1.0, (t - a) / 0.25 if k > 0 else 1.0, (b - t) / 0.22 if k < len(SCENES) - 1 else (b - t) / 0.8)
    env = clamp(env)
    if env < 1:
        c = Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 255)), c, env)
    return c.convert("RGB")


def main():
    global M
    M = load_material()
    out = Path(sys.argv[1])
    if "--stills" in sys.argv:
        ts = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")]
        for t in ts:
            frame_at(t).save(out.parent / f"still_{t:05.2f}.jpg", quality=85)
        print("stills:", ts, "cuts:", [round(x, 2) for x in CUTS])
        return
    n = int(DUR * FPS)
    poster_t = CUTS[2] + 2.6   # settled title frame
    silent = WORK / "silent.mp4"
    gen = imageio_ffmpeg.write_frames(str(silent), (W, H), fps=FPS, codec="libx264", quality=None,
                                      output_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
                                      macro_block_size=1)
    gen.send(None)
    for i in range(n):
        t = i / FPS
        img = frame_at(poster_t if i == 0 else t)   # frame 0 is the poster, so every thumbnail shows it
        gen.send(np.asarray(img).tobytes())
        if i % 150 == 0:
            print(f"frame {i}/{n}", flush=True)
    gen.close()
    frame_at(poster_t).save(out.parent / "brag.jpg", quality=90)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(MUSIC),
                    "-filter_complex", f"[1:a]afade=t=out:st={DUR - 2.0}:d=2.0,volume=0.9[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-t", str(DUR), "-movflags", "+faststart", str(out)], check=True)
    print("written", out)


if __name__ == "__main__":
    main()
