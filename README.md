# Pay Per Pixel

**A layer that sits between your cameras and the AI. It decides what the AI actually needs to see, so you only pay for the pixels that matter.**

Originally called "Foveated Vision", because it works like the human eye: a blurry glance at the whole scene, and sharp focus only where something is happening. Built for the ComputeWorks hackathon, Track 1 (Stop Wasting Compute).

The app itself calls no AI model and needs no API key. Everything runs locally with OpenCV, and the token and cost figures are estimates.

## The problem

Vision models are charged per image, and a bigger image costs more. A camera feed analysed twice a second sends about 170,000 images a day, and most of them show nothing new: an empty room, a test page waiting to load, a fan going round. Every one is paid for in full.

## The idea

Your eye has a small sharp centre (the *fovea*), and everything else you see is blurry. The blurry part is good at noticing movement, and when something moves your eye turns to look at it. This app gives an AI the same habit. Each time the AI "looks", it gets one of four things:

| Mode | When | What the AI receives |
|---|---|---|
| **FULL** | First look, a scene cut, the camera moving, a new page | The whole frame |
| **FOCUS** | Something moved, stopped but is still there, or is pinned | A blurry low-res glance at the whole scene, plus sharp full-detail crops of just those areas |
| **GLANCE** | Nothing happening, but it's been a while (heartbeat) | Only the blurry glance, to catch slow changes such as smoke |
| **SKIP** | Nothing new | Nothing: the AI isn't called |

### What makes it work

1. **Shake compensation.** Hand-held cameras make the whole picture shift slightly, which looks like movement everywhere. We measure the shift against the empty scene with phase correlation (`cv2.phaseCorrelate`) and undo it before looking for movement.
2. **Stillness memory, with a "stopped or left?" check.** In a care home, the critical moment after a fall is the person lying *still*. We keep watching an area after movement stops, but only while it still looks different from the empty scene. A person who sat down stays in focus. A spot someone walked away from is dropped.
3. **Routine motion is ignored.** Fans, trees, flickering lights and loading spinners move all the time but tell the AI nothing new. The app learns which areas are busy nearly all the time and stops paying for them, unless one suddenly gets much busier than usual for that spot. This was inspired by motion-amplification software (see Steve Mould's "Amplifying Invisible Motion"), which separates steady rhythmic motion from everything else.
4. **Pinned objects.** Drag a box around something, such as a suspect, a product or a jacket you want to edit, and it is followed (OpenCV's CSRT tracker) and kept in sharp focus for the rest of the clip. The pin ends at a scene cut.
5. **Screen-recording mode.** For app and UI-test recordings, the app keeps a copy of *what the AI has already seen* and sends only the parts of the screen that differ, much as video compression stores only the changes between frames. A login test then costs a few typed characters, a spinner and a clock, not 60 full screenshots.
6. **Activity timeline and events.** Looks are grouped into events, so you can jump between the moments that matter in long footage.
7. **Full-detail crops can be more accurate than full frames.** Models shrink large images before looking at them, so small details such as a number plate or a line of error text get blurred away. A crop sent at full resolution keeps them.

8. **Small-target mode.** For drone and distant footage, it looks for movement at twice the detail, joins far less, and allows up to 16 crops, so cars that pass close to each other keep separate boxes.

### How cost is estimated, and comparing Claude with Gemini

The baseline is "send the full frame every time the AI looks". Both sides also count a 100-token text instruction for every AI call made (a skipped look makes no call), and the camera presets check once a second, which is fast enough to catch a fall or a break-in. Every result shows a table comparing Claude Opus, Sonnet and Haiku 5.5 with Gemini 3.8 Flash, 3.1 Flash-Lite and 3.1 Pro.

- **Claude** charges by image size: `tokens = ceil(width / 28) × ceil(height / 28)`, after the image is shrunk to fit the model's limits (current models: 2,576 px long edge and 4,784 tokens). Small crops are cheap, so they're sent as separate images.
- **Gemini** (3.x and 4.x) charges a **fixed amount per image**, set by its "media resolution": 280 tokens (low), 560 (medium), 1,120 (high, the default) or 2,240 (ultra). Separate crops would cost more than the full frame. So each look's overview and crops are **packed into one image**, at the lowest detail level that keeps them as sharp as the full frame. A look therefore never costs less than 280 tokens, and that's why Gemini savings top out around 75%, plus whatever the skipped looks save.
- **Gemini's own video input** (checked 12 Dec 2026) is 66 tokens a frame at low detail (the default) or 258 at high detail, at 1 frame a second by default, plus 32 tokens a second of audio. It's cheaper than sending frames as images, but low detail. When a Gemini model is chosen, the cost-per-video table shows it as a reference. On Gemini, Pay Per Pixel costs about the same as its high-detail video input, and its value is sharp detail on what matters plus skipped empty stretches. Claude has no video input, and OpenAI documents image input only, so frames are sent as images. That's where the saving is largest.
- **Cost per video:** the results show what a 1, 5, 10 and 60-minute video would cost on the chosen model, both every-frame and with Pay Per Pixel, with the money saved.

Prices were checked on 10 December 2026. The app saves the exact images it would send, including Gemini's packed image, in `outputs/<video>/payload/`.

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

**Updating from an older copy:** the app now needs OpenCV's "contrib" build for object tracking. Inside your `.venv`, run `pip uninstall -y opencv-python-headless` and then `pip install -r requirements.txt`. The two builds can't be installed together.

### Using it

**Quickest start:** press **Run demo**. The first time, it downloads and analyses a top-down drone clip of a crossroads. After that, it opens the saved result instantly, with no Wi-Fi needed.

1. Pick a **Use case** preset: Drone / top-down (small targets), CCTV / care home, Search long footage, or UI test recording. Choose the **Model** whose prices drive the headline figure (default: Claude Haiku 5.5, a realistic cheap choice). Everything else is under **Advanced settings**.
2. Paste a YouTube link and press **Download & analyse**, or use **Open video file…**.
3. Watch the original and "what the AI receives" side by side. The coloured **timeline** shows every look: green full, orange focus, purple pinned only, grey glance, dark skipped. Click it to jump, or use **Next event** / **Previous event**.
4. To pin something: pause, press **Pin an object…**, drag a box around it on the left video, then press **Re-analyse**.
5. **Open saved result…** reopens an earlier analysis without redoing it.
6. **Make storyboard for chat** turns the video into a few picture sheets (one clean tile per visit, labelled with its time) plus `prompt.txt`, for chatbots that can't watch video. Attach the pictures to Claude.ai or ChatGPT and paste the prompt. A 3-minute log-bridge video became 4 pictures, about 98.5% fewer Claude tokens than every look as a full frame.
7. Under the videos, set **Cameras** to the size of a customer's site. The headline and table show monthly costs per camera and for the whole site, and update as soon as you change the model or the camera count.

**Test videos** (useful offline, or as a backup demo):

```bash
python tools/make_test_video.py test_video.mp4    # room: fan, a person walks in and stops, scene cut, dropped item
python tools/make_test_screen.py test_screen.mp4  # UI test: typing, sign-in, spinner, dashboard, "Test passed"
```

## Results so far

| Video | Saved on Claude | Saved on Gemini | Notes |
|---|---|---|---|
| Top-down drone over a crossroads, 1280×720, 60 s, small targets, once a second, with the prompt cost | **84.8%** | 70.3% | Each car gets its own box. Claude Haiku: $338 → $51 per camera a month; a 20-camera site saves about $5,700 |
| Room test clip, 1280×720, 30 s | **89.5%** | 73.8% | 3 events. Without the routine-motion filter, Claude 84.6%, and the fan looks like constant activity |
| UI-test screen recording, 1280×720, 30 s | **92.1%** | 76.2% | Only typed text, the spinner, the clock and the chart get sent |
| "Me at the zoo", 320×240 hand-held close-up | 51.5% | n/a | The presenter fills the frame and moves constantly |

It suits **fixed cameras and screen recordings** best: CCTV, care homes, shops, wildlife cameras, UI tests, screen-captured demos. It saves little on moving-camera footage (vlogs, sport, films), where the whole picture really is changing. It correctly falls back to full frames there.

## Use cases

- **Care homes and CCTV:** watch for falls or intruders without paying for empty rooms.
- **Searching long footage** (security, investigations): hours of video become a short list of events to review, and only those cost anything.
- **UI-test recordings** (Cypress, Playwright): AI test triage reads the steps that changed, not hundreds of near-identical screenshots, and crops keep small error text readable.
- **Wildlife camera traps and census:** about 76% of Snapshot Serengeti's 7.1 million images are empty ([LILA](https://lila.science/datasets/snapshot-serengeti)). The **Wildlife camera trap (census)** preset skips empty footage, ignores swaying leaves, and crops each animal sharply. It also adds a **counting mode**: motion-based crops miss animals that are standing still, so it sends one sharp full frame when a visit starts and every 5 seconds during it, letting the AI count the whole group. Every analysis writes a **visit log** (`visits.csv`, plus one picture per visit in `visits/`). That's the raw data ecologists use for occupancy and encounter-rate estimates. Uncertain species can be flagged for experts. On a one-year trail-camera compilation (first 180 s), it saves 73% on Claude with counting on, and 80% with it off.
- **Video editing:** a pinned and tracked region is what an editing model needs, for example to replace someone's jacket across a clip.

## Prior art (and what's different)

- Frame filtering and region streaming for small detectors are well studied: NoScope (VLDB 2017), Glimpse (SenSys 2015), Reducto and DDS (both SIGCOMM 2020), AccMPEG (MLSys 2022). Motion-gated CCTV is standard, for example Frigate.
- Visual-token pruning research (FastV, FlashVID and others) works *inside* the model.
- This app works **before** a paid, closed vision API is called. It crops pixels and decides when to call at all, so it works with any provider, and it measures cost with the provider's own token rule.

## Files

| File | What it is |
|---|---|
| `app.py` | The desktop app (PySide6) |
| `foveate.py` | The engine: motion detection, shake compensation, stillness memory, routine filter, pin tracking, screen mode, decisions, cost model, events, writing both videos |
| `youtube.py` | Downloads the picture-only stream with yt-dlp (no ffmpeg needed) |
| `tools/make_test_video.py`, `tools/make_test_screen.py` | Scripted test clips with known events |
| `NOTES.md` | Detailed design notes, lessons learnt and the ideas backlog |
