# Foveated Vision

**An AI that watches video the way a human eye does: a blurry glance at the whole scene, and sharp focus only where something is happening.**

Built for the ComputeWorks hackathon, Track 1 (Stop Wasting Compute).

## The problem

Vision models are charged per image, and a bigger image costs more. A camera feed analysed twice a second sends about 170,000 images a day, and most of them show an empty room. Every one is paid for in full.

## The idea

Your eye has a small sharp centre (the *fovea*), and everything else you see is blurry. The blurry part is good at noticing movement, and when something moves your eye turns to look at it. You never process the whole scene in high detail, and you still don't miss things.

This app does the same for an AI. Each time the AI "looks", it gets one of four things:

| Mode | When | What the AI receives |
|---|---|---|
| **FULL** | First look, a scene cut, the camera moving, or most of the picture changing | The whole frame |
| **FOCUS** | Something moved, or recently stopped and is still there | A blurry low-res glance at the whole scene, plus sharp full-detail crops of just those areas |
| **GLANCE** | Nothing happening, but it's been a while (heartbeat) | Only the blurry glance, to catch slow changes such as smoke |
| **SKIP** | Nothing has changed | Nothing: the AI isn't called |

### The details that make it work

1. **Shake compensation.** Hand-held and wobbly cameras make the whole picture shift slightly, which looks like movement everywhere. We measure the shift against the empty scene (`cv2.phaseCorrelate`) and undo it before looking for movement.
2. **Stillness memory, with a "stopped or left?" check.** When something stops moving, simple motion detection forgets it. That's dangerous: in a care home, the critical moment after a fall is the person lying *still*. We keep watching an area after movement stops, but only while it still looks different from the empty scene. A person who sat down or fell stays in focus. A spot someone walked away from is dropped.
3. **The blurry glance gives context.** A crop on its own loses context: whose hand is that, and where? The low-res glance costs very few tokens and tells the AI where everything is.
4. **Full-detail crops can be more accurate than full frames.** Models shrink large images before looking at them, so small details in a 4K frame, like a number plate or a pill on a table, get blurred away. A crop sent at full resolution keeps them.
5. **Privacy as a side effect.** Only small crops leave the building, never a full picture of someone's room.

### How cost is estimated

Claude's published rule for images: `tokens = ceil(width / 28) × ceil(height / 28)`, after the image is shrunk to fit the model's limits (current models: 2,576 px long edge and 4,784 tokens). The baseline is "send the full frame every time the AI looks". We count the tokens for exactly the images we would send, and the app also saves those images (`outputs/<video>/payload/`).

## Running it

You need Python 3.10 or newer.

**Mac**

```bash
cd foveated-vision
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

**Windows (PowerShell)**

```powershell
cd foveated-vision
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then paste a YouTube link and press **Download & analyse**, or use **Open video file…**. Results are saved in `outputs/`, and **Open saved result…** reopens one without re-analysing.

**Offline test video:** `python tools/make_test_video.py test_video.mp4` makes a 30-second clip with a known script (a still room, a person who walks in and stops, a scene cut, a small dropped item). That's useful for checking behaviour, or as a backup demo.

## Settings

| Setting | What it does |
|---|---|
| AI looks per second | How often the AI checks the video (the baseline cost scales with this) |
| Analyse first | Only process the first N seconds of long videos |
| Stillness memory | The longest time to keep watching something after it stops moving |
| Heartbeat | Send a blurry glance at least this often, even when nothing moves |
| Sensitivity | How small a movement counts |
| Cost model / $ per M tokens | Which token rule and price to use for the estimate |

## Which videos it suits

It works best on **fixed cameras watching a scene**: CCTV, care homes, shops, warehouses, wildlife cameras, traffic cameras. On the test clip it sends about 8% of the tokens.

It saves little on **moving-camera or close-up footage** (vlogs, sport broadcasts, films), where the whole picture really is changing. It correctly falls back to full frames there. That's the honest answer, and worth saying in Q&A.

## Results so far

| Video | Saving | Notes |
|---|---|---|
| Test clip, 1280×720, 30 s | ~91% fewer tokens | Every event handled correctly: walk, stop, cut, dropped item |
| "Me at the zoo", 320×240, hand-held close-up | ~37% | The presenter fills the frame and moves the whole time |

## Next steps

1. **Prove "same result".** Send both versions to a vision model (Gemini or Claude) with the same question, and compare the answers on clips with known events. Report how many events each version caught (recall). This is the number that answers "did you miss anything?".
2. **Learned ignore zones.** Skip areas that move but never matter, such as TVs, trees outside windows, or flickering lights.
3. **Live webcam mode** for the stage demo.
4. **"Cameras per GPU"** figure for on-prem deployments (relevant to Argo Compute).

## Files

| File | What it is |
|---|---|
| `app.py` | The desktop app (PySide6) |
| `foveate.py` | The engine: motion detection, stillness memory, deciding what to send, the cost model, writing both videos |
| `youtube.py` | Downloads the picture-only stream with yt-dlp (no ffmpeg needed) |
| `tools/make_test_video.py` | Makes the scripted offline test clip |
