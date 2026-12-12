# Pay Per Pixel (originally Foveated Vision): working notes

Design notes, lessons learnt and the ideas backlog, kept so that work can continue
if the original chat history is lost. Last updated 10 December 2026, before the
ComputeWorks hackathon on Saturday 12 December 2026.

## 1. Context

- **Event:** ComputeWorks hackathon, London, Saturday 12 December 2026. Track 1, "Stop Wasting Compute": deliver the same result with less time, cost or compute, and show the before and after.
- **Format:** build 11:30 to 17:30, one-sentence idea checkpoint at 11:15, then a 5-minute live demo and Q&A. A backup recording is recommended.
- **Judges** (from the public event page): two from Argo Compute, which builds on-prem GPU infrastructure for enterprises (one an ex-quant), one from Google Cloud AI go-to-market, and one from Centerview Partners. They will care about hard numbers, real deployment pain, and a market.
- **Board sentence (draft):** "Our video AI sees like a human eye: a blurry glance at the whole scene and sharp focus only where something happens. It's around 90% cheaper on fixed cameras and screen recordings, and it reads details a downscaled frame misses."

## 1b. Name and pitch (12 Dec)

- **Renamed to "Pay Per Pixel".** The repo folder, module names (`foveate.py`) and GitHub repo name keep the old naming.
- **One-line description:** "A layer that sits between your cameras and the AI. It decides what the AI actually needs to see, so you only pay for the pixels that matter."
- **Realistic costs, not worst cases.** Nobody runs Opus on every frame all day. The default model is Claude Haiku 5.5 ($0.10 per million tokens), and the UI shows costs per camera per month (30 days) plus a Cameras box for site totals.
- **Demo-clip numbers** (drone preset, 2 looks a second, 100 cameras):
  - Haiku: $624 → $44 per camera per month, saving about $58k a month across the site
  - Gemini 3.8 Flash: $4,384 → $1,059 per camera per month

## 2. What the app does (no AI is called)

The app calls no AI model. It is a pre-processor that decides what *would* be sent to a vision model, and estimates the cost with Claude's image rule `ceil(w/28) * ceil(h/28)` after resizing (current Claude models: max 2,576 px long edge and 4,784 tokens; older: 1,568 / 1,568). The baseline is "send the full frame every time the AI looks".

At every **look** (default twice a second) it picks one mode:

| Mode | When |
|---|---|
| FULL | First look; scene cut; camera moved to a new view (drift above 15%); camera moving (more than 50% of pixels changing); crops would cover more than 60% of the frame; screen mode: a new page |
| FOCUS | Blurry low-res context thumbnail (about W/3, max 224 px wide) plus sharp native-resolution crops of changed, still-present or pinned areas (max 6 crops) |
| GLANCE | Camera mode only: context thumbnail as a heartbeat (default every 10 s) when nothing has been sent for a while |
| SKIP | Nothing new: 0 tokens |

Outputs, in `outputs/<title>/`:
- `original.mp4`: the source, trimmed
- `ai_view.mp4`: what the AI received, with a status bar
- `payload/`: the exact JPEGs that would be sent
- `meta.json`: everything else, see section 4

## 3. How the engine works (`foveate.py`)

### Camera mode (per frame)

1. **Downscale** to 320 px wide and blur. Detecting movement on the small copy is fast and less noisy.
2. **Cut detection:** HSV histogram correlation with the previous frame. Below 0.6 counts as a cut, which resets the scene and forces a FULL look.
3. **Shake compensation:** `cv2.phaseCorrelate(ref_grey, grey)` against the *empty-scene reference* (not the previous frame), then warp back. If drift goes above 15%, treat it as a new view.
4. **Motion mask:** MOG2 background subtraction, drop the shadow value (127), open, dilate. If more than 50% of pixels changed, the camera is moving: FULL.
5. **Reference update:** `accumulateWeighted` at alpha 0.005, only where nothing is moving.
6. **Routine filter** (`RoutineFilter`): a 16×9 grid. Per cell it keeps a running "share of time moving" (EMA, window `routine_seconds`, default 3 s) and a running motion level.
   - A cell is routine if it's busy more than 60% of the time.
   - A neighbour of a routine cell also counts if it's busy more than 20% of the time. This handles the edges of a fan.
   - Routine cells are removed from the mask unless the current motion is more than 2.5 times that cell's usual level (or more than 25%).
   - The filter learns *after* deciding, so a brand-new movement can't hide itself.
7. **Boxes:** contours, pad 15%, merge nearby boxes, cap at 6 by merging the pair that wastes least area.
8. **Stillness memory:**
   - A moving box replaces remembered areas it touches.
   - A small fragment (more than 70% inside, less than half the area) of a bigger remembered area keeps the bigger area, but doesn't reset its timer.
   - Non-moving areas are kept for at most `hold_seconds` (3 s), and only while `still_there()` says they still differ from the empty-scene reference. The box is then refit to what is still there, never growing.
   - Areas mostly inside ignored routine zones are dropped.
9. **Pins** (`PinTracker`):
   - CSRT tracker on a 640 px copy. The pin follows the tracker's *centre* but keeps the size the user drew.
   - A scene cut marks all pins lost.
   - A motion area more than 50% inside a pin is dropped, so the same thing isn't paid for twice.

### Target size (added 10 Dec)

`TARGET_SIZES` controls detection:
- **Normal:** 320 px detection, dilate 5×5 ×2, merge margin 4% of the width, pad 15%, up to 6 crops.
- **Small:** 640 px, area threshold ×0.15, dilate 3×3 ×1, merge margin 0.6%, pad 12%, up to 16 crops.

On the crossroads drone clip, Small gives on average 3.1 separate areas against 2.0, and saves *more* (92.9% against 89.7%), because tight boxes are smaller than group boxes. Small is about 40% slower to process.

### Cost models (added 10 Dec)

- Every look is costed for both families at once (`totals` and `model_costs` in the summary). `Settings.model` picks which family drives the status bar and the headline figure.
- **Claude:** separate crops, each charged by its size.
- **Gemini:** fixed tokens per image (`GEMINI_LEVELS`: 280/560/1120/2240). Crops and the overview are packed into one image (`pack_mosaic`), at the lowest level whose budget is at least `full_tokens × packed_pixels / frame_pixels`. That keeps the same detail per token as the baseline, a full frame at `gemini_level` (default high = 1,120).
- So a Gemini look costs at least 280 tokens, and per-look savings are capped at 75%. Skipped looks still save 100%. The packed image is saved as `lookNNNN_gemini_packed.jpg`.
- Gemini's native video (70 tokens a frame, low detail) is reported for reference only.
- Source: aistudio.google.com/docs/media-resolution and /docs/pricing, checked 10 Dec 2026. The docs don't say exactly how large images are downscaled within a level; the "same detail per token" rule is our assumption.

**Look rate:** up to 30 a second in the window, capped at the video's frame rate (`summary.looks_per_second`). Turn off "Save images sent to AI" at high rates (24 looks a second over 60 s is about 1,400 looks).

### Realistic costs (12 Dec, late)

- `prompt_tokens_per_call` (default 100) is added to every call made, on both sides. Skipped looks pay nothing.
- The CCTV, drone and wildlife presets check once a second, and the GUI defaults to 20 cameras.
- `ENGINE_VERSION` is 8.
- **Crossroads demo:** 84.8% saved on Claude (Haiku: $338 → $51 per camera a month, 20 cameras save $5,738) and 70.3% on Gemini 3.8 Flash.
- **The video's hook** uses a look at 8.0 s where all 5 moving boxes were verified (the share of each box's pixels changing over 0.25 s, after phase-correlation wobble correction, is above 0.12).
- **The video and slides:** the log-bridge video is a compilation of a year's highlights, so they say "a year of highlights split into 13 visits", never "19 visits in three minutes".
- **Video assets** live in `brag-output/work/assets/`, not `/tmp`.

### Counting mode and visit log (12 Dec)

- **Why counting mode exists:** motion-based crops miss animals standing still (a flock where only 3 of 12 turkeys move).
- **How it works:** `count_frame_seconds > 0` sends a FULL look ("count frame") when moving things appear after a look with none (a visit starts), then every N seconds while motion continues.
- **Where it's used:** the Wildlife camera trap (census) preset uses 5 s and Small targets. Other presets set it to 0.
- **Cost:** on the trail-cam clip `ff5c1P9xA7o` (first 180 s), Claude saving goes from 80.4% to 73.4%.
- **Visit splitting:** scene cuts, new views and new pages always start a new event, so compilations split into one visit per clip (3 → 10 visits on that clip).
- **Visit log:** `write_visit_log` saves `visits.csv` (visit, start/end/duration, looks, most areas at once, count frames, picture) and `visits/visit_NNN.jpg`, using the visit's first FULL frame (or its busiest look) with boxes drawn.
- **Version:** `ENGINE_VERSION` is now 5.
- **Census caveats:** the log gives visits per camera. Population estimates need survey design and methods such as occupancy models, the Random Encounter Model, or capture–recapture for individually marked species.

### Cost per video and storyboard (12 Dec)

- **Cost per video:** the GUI shows a 1, 5, 10 and 60-minute table: tokens per second × length × price, for every-frame and Pay Per Pixel.
- **Gemini comparison:** for Gemini models the table adds Gemini's own video input as a reference, using `GEMINI_VIDEO_TOKENS_PER_FRAME` (66 low, 258 high) at the same look rate, audio not counted. The media-resolution page says 70/280; the video page says 66/258.
- **Be honest about Gemini:** native high-detail video costs about the same as Pay Per Pixel on Gemini (crossroads clip: $1.39 against $1.42 an hour on 3.8 Flash).
- **Storyboard:** `make_storyboard(result)` writes `storyboard/storyboard_NN.jpg` (3×2 tiles of 640×360, a clean frame per visit from `visits[].frame`, with a time label; up to 8 sheets) plus `prompt.txt`. Each sheet is 1920×720, about 1,600–1,800 Claude tokens. `ENGINE_VERSION` is 7 (visits now record `frame`).

### Screen mode (`content_type = "Screen recording…"`)

- Detection runs at 800 px wide with no blur.
- `known` is the picture the AI has already seen, at detection resolution. The mask is `absdiff(current, known) > 20`, then a 2×2 open to remove compression specks, then a 5×5 dilate ×3 to join letters into words.
- After each look, the sent crops are pasted into `known` (a FULL look replaces it entirely). So a change stays "unsent" until the AI has received it, and nothing is lost between looks.
- No stillness memory, no shake compensation and no heartbeat. The routine filter still applies, which catches spinners and pulsing banners.

### Events

Looks with moving areas (state 1), or a FULL that isn't the first look, are grouped into events. Gaps shorter than 2 s join two looks into one event. The summary reports the event count and active seconds. The GUI timeline shows them, with Next and Previous buttons.

### GUI layout (12 Dec)

- **Main row:** Use case, Model, Target size, AI looks per second, and an Advanced settings toggle (hidden by default). Advanced holds content type, analyse length, stillness hold, heartbeat, sensitivity, routine filter, price, and "Save images sent to AI" (off by default).
- **Run demo:** loads `outputs/demo_crossroads/meta.json` if it exists; otherwise it downloads and analyses `DEMO_URL` with `DEMO_PRESET`.
- **Live costs:** the headline and table are recalculated in the GUI from `summary.model_costs` tokens, so changing Model, price or Cameras updates them instantly without re-analysing.
- **Older results:** results without `model_costs` fall back to a simple headline.
- **Version stamp:** `ENGINE_VERSION` in `foveate.py` (currently 4) is saved in each `meta.json`. Bump it whenever detection or costing changes. Run demo re-analyses an outdated demo result automatically, and opening any outdated result shows a "press Re-analyse" note.

## 4. `meta.json` format

```text
source, title, original, ai_view, bar_height
summary: frames, fps, duration_s, width, height, looks, modes{FULL,FOCUS,GLANCE,SKIP},
         full_frame_tokens, context_tokens, baseline_tokens, foveated_tokens, saved_pct,
         pixels_sent_pct, baseline/foveated_cost(_per_day), events, active_seconds,
         active_pct, settings{...all Settings fields including pins}
looks[]:  look, frame, t, mode, reason, tokens, images[], n_motion, n_moving, n_pins
events[]: start_t, end_t, start_frame, looks, reason
frames[]: r = [[x, y, w, h, state]]  state: 0 still, 1 moving, 2 pinned, 3 pin lost
          q = [[x, y, w, h]]          ignored routine-motion boxes
          look = index into looks, or null
```

## 5. Lessons learnt (bugs hit and why the code looks the way it does)

| Symptom | Cause | Fix |
|---|---|---|
| Hand-held video always sent FULL | Wobble made everything look like it was moving | Phase-correlation shake compensation |
| Camera "moved" while a person walked across | Correlating with the previous frame locked onto the moving person | Correlate against the empty-scene reference |
| Walking person left a trail of boxes | Remembered areas at old positions stayed | Moving boxes replace touching areas; still areas need `still_there()` |
| Stopped person's box shrank to their feet | Fragments of a slowing object replaced the big box | Fragment rule: keep the parent area |
| Boxes grew until they filled the frame (twice) | (a) unioning overlapping areas, (b) re-padding on each refit | Never union areas; a refit must stay inside the old box |
| Fan edges kept triggering looks | Cells at the rim are only touched part of the time | Routine status spreads to busy neighbours |
| Pinned box shrank over time | CSRT's own size estimate drifts | Keep the drawn size, follow the centre |
| Pin kept "tracking" in a new scene | The tracker latched onto something else | A scene cut marks pins lost |
| Status text cut off on small videos | Fixed font size | Shrink the font until the text fits |
| Grey cars on grey tarmac missed (dusk roundabout clip) | MOG2 labels "darker, same colour" pixels as shadow, and we discarded them | Small mode keeps shadow pixels and halves the threshold: 3.2 → 8.0 areas per look. CLAHE contrast boost tested but not enabled (it added doubtful boxes); the option `clahe=True` is in `TARGET_SIZES` |
| Log-bridge trail-cam videos saved only 47–65% | (a) running water triggered "camera moving", which reset the routine filter, so it never learnt the stream; (b) fades between clips sent 2–4 full frames of blended scenes | Routine areas are left out before the "whole picture changing" check, and that check no longer resets routine learning (only real cuts do). Settle rule: while the picture keeps changing, at most one FULL per `SETTLE_S` (1 s) with GLANCEs between, then one "picture settled" FULL, which also starts a new visit. Log clips rose to 65–71% (watching) and 62–65% (census). ENGINE_VERSION 6 |
| Pin stuck at the frame edge after a car drove out of view | The tracker has nothing left to follow and stays at the border | A pin whose centre comes within 0.3 of its size from the edge is marked lost |

Known limitations:
- **Flat-colour objects:** CSRT drifts vertically on synthetic flat colours, by about 70 px over 5 s. Textured real objects should be better.
- **Fragmented areas:** a close-up, moving subject (the zoo clip) gets many fragments and frequent FULL looks. That's the honest outcome.
- **Routine filter trade-off:** someone fidgeting in one spot for more than about 3 s could become "routine". The "unusual" check and the heartbeat reduce this, and you can turn the filter off.
- **Screen mode, context thumbnail:** it sends the thumbnail (about 48 tokens) with every FOCUS, even though the AI has already seen the screen. If the API keeps the conversation, it could be dropped. That's a possible saving.

## 6. Environment and testing

- **Dependencies:** PySide6, `opencv-contrib-python-headless` (needed for `TrackerCSRT_create`; conflicts with `opencv-python-headless`, so uninstall that first), numpy, yt-dlp.
- **No ffmpeg:** yt-dlp downloads a video-only stream (avc1 up to 720p first), so nothing needs merging. yt-dlp prints a warning about a missing JavaScript runtime; downloads still worked.
- **Headless test machine:** `QT_QPA_PLATFORM=offscreen`. A test can drive the window (`QTest.mousePress/Move/Release` on `w.left` for pins) and screenshot it with `w.grab().save(...)`.
- **Test clips with known scripts:** `tools/make_test_video.py` (room: fan the whole time, person walks 8–14 s then stops until 20 s, cut at 20 s, dropped item 22–27 s) and `tools/make_test_screen.py` (login typing, sign-in at 11.5 s, spinner, dashboard at 14 s, clock ticking, LIVE banner pulsing, badge at 20 s, chart 22–24 s, toast at 26 s).
- **Results on 10 December** (default settings):

| Clip | Tokens saved | Pixels sent | Events |
|---|---|---|---|
| Room | 89.5% | 9.8% | 3 |
| Room, routine filter off | 84.6% | 14.3% | 1 (fan looks like constant activity) |
| Screen | 92.1% | 7.4% | 1 (clock ticks every second) |
| Zoo, 320×240 hand-held | 51.5% | n/a | n/a |
| Room with person pinned | 88.7% | n/a | n/a |

## 6b. Demo clips tested (10 Dec, CCTV preset, first 90 s)

Top-down or static drone footage works best: the background stays still, the targets are separate, and slight drift is handled by the shake compensation. Licences were not checked, so these are for a private judges' demo only.

| Clip | Saved | Notes |
|---|---|---|
| Crossroads Traffic Aerial View, static drone (youtube `Mp6klx9oeZs`, 60 s) | 89.7% | Clean top-down junction, cars and a red bus. Best main demo. Pin a car or the bus. |
| DJI Spark hovering, static traffic (`sg6oQCPomoY`) | 88.8% | Quieter: 33 of 180 looks skipped, 6 events. Good for showing skips and Next event. |
| Stanford Aerial Pedestrian Dataset (`c6xQ6iz6wH8`) | 91.3% | Many pedestrians and cyclists, but the dataset's own annotation boxes are drawn into the video |
| Static roundabout (`EezAoCvNumg`) | 90.1% | Angled view, 7 events; FULL looks in the first 5 s while the drone settles |
| UK roundabout, Watford (`FjuDBr5YtdA`, 17 s) | 92.0% | Short |
| Parking garage rooftop CCTV (`u4SzzYX5HoI`) | 96.1% | Watermarked stock preview, 6 events |
| Busy intersections or roundabouts with constant traffic (`bfc2wsX29zk`, `Xdk0xYfZrA0`) | 51–60% | The drone moves, and something is always changing |

## 7. Research notes (gathered 10 December 2026; verify before quoting on stage)

**Prior art to acknowledge in Q&A:**
- NoScope (PVLDB 2017): difference detectors and specialised models before a big network.
- Glimpse (SenSys 2015): send trigger frames, track on the device.
- Reducto (SIGCOMM 2020): on-camera frame filtering, 51–97% of frames dropped.
- DDS (SIGCOMM 2020): low quality first, then the server asks for regions at high quality. This is the closest match.
- AccMPEG (MLSys 2022): per-block encoding quality.
- Frigate NVR: motion detection is its first check, and its GenAI review sends 180p frames to LLMs.
- The Home Assistant "LLM Vision" add-on sends camera events to OpenAI, Anthropic and Gemini.
- 2025–2026 preprints: BLUE (background suppression for surveillance VLMs, an estimated 53% fewer calls, arXiv 2607.19515), CodecSight (2604.06036) and Cerberus (2510.16290).

**Pitch angle:** token-pruning research (FastV, FlashVID, LLMind, the foveated-reasoning papers) works inside the model or needs its internals. We didn't find published work that crops pixels *before a closed API call* and uses the provider's own token rule. That gap is our angle. It's unverified as an absolute claim, so say "we didn't find", not "no one has".

**Provider pricing caveat:**
- Gemini samples video at 1 fps by default, at low tokens per frame (its own docs say 258, or about 70 on newer models, depending on the page).
- So be honest: on Gemini's native video path the frame cost is already low, but the frames are downscaled.
- Our pitch there is **detail where it matters at low-res prices**, plus fewer calls (SKIP).
- On image-priced APIs (Claude, OpenAI), cost grows with pixels, so cropping saves directly.
- A 1080p frame is 2,691 tokens on current Claude models.

**Use-case facts:**
- Snapshot Serengeti: 7.1 million images, about 76% empty (lila.science).
- Playwright records test videos (scaled to fit 800×800 by default, with a retain-on-failure option). Cypress Cloud records runs and offers AI error summaries.
- Axon's Draft One drafts police reports from body-cam *audio*, not video.
- SAM 2 tracks objects for video editing.
- We found no public cost figures for CCTV analytics or ad intelligence.

**Inspiration, Steve Mould's "Amplifying Invisible Motion":**
- Motion amplification picks a small area, analyses the frequencies of its motion over time, and amplifies or filters a chosen frequency band.
- His LED lights flickering at 13 Hz showed up as a false signal.
- The software can ignore large motion and track a small point, such as the pupil inside a moving head.
- The same phase maths (Fourier phase shift = displacement) is what `phaseCorrelate` uses for our shake compensation.
- Industrial vibration monitoring (RDI) watches for changes in rhythm. That's the justification for the routine filter: a steady rhythm carries no new information, a change in rhythm does.

## 8. Ideas backlog

Most valuable first:

1. **Prove "same result".**
   - Send both versions (every full frame vs foveated) to a real VLM with the same question ("did anyone fall?", "did the test fail, and why?") on clips with known events.
   - Report recall and answer agreement next to the cost. This is the number that answers "did you miss anything?".
   - Needs an API key (a Gemini free tier fits the sponsor).
   - Calls should go through each SDK, with the key read from the environment, never written in code.
2. **Live webcam mode** for the stage demo: a judge walks past and the cost ticker reacts.
3. **Frequency-based routine filter:** a per-cell FFT of intensity over a few seconds. Learn the normal rhythm, ignore it, and flag a *change of rhythm* (new frequency, amplitude, or it stops). That would allow "the machine started vibrating differently" alerts.
4. **Use-case demos to record:**
   - a CCTV clip with a fall (licensed or self-filmed)
   - a real Playwright or Cypress test video (e.g. one recorded with Playwright's `video: 'retain-on-failure'`)
   - long footage with a few events, to show the timeline jumping
5. **Pins from the AI:** let the VLM's answer pick what to pin ("follow the person in the red jacket"). An object detector or SAM 2 could create the pin from text or a click.
6. **Editing use case** (e.g. replace someone's clothes): export the tracked pin masks and crops so a generative editing model processes only that region. Pair with SAM 2 for exact masks.
7. **Ad and market research:** competitor adverts are full of cuts. Add a "shot list" export (one keyframe per shot plus the changes within it). Savings come from de-duplicating shots rather than from motion.
8. **Screen-mode refinements:**
   - skip the context thumbnail when the conversation keeps history
   - treat scrolling as a shift, not a new page (phase correlation on the screen)
   - read the cursor position and click events
9. **On-prem angle (Argo):** report "cameras per GPU" before and after, plus a throughput benchmark of the pre-processor itself (frames per second on a laptop CPU).
10. **More providers:** Claude and Gemini are done. Add OpenAI (tile or patch rules), and a Gemini mode that sends the overview at low detail and only the crops at high, as separate parts.
11. **Ignore zones drawn by hand:** like pins, but "never send this area" (a TV, a window).

## 9. Repo and workflow notes

- Repo: `github.com/thegenuineadam/ComputeWorks` (public). The first commit was the base app. Commits use the GitHub noreply email, never a work email.
- Commit messages follow the cbea.ms seven rules (short imperative subject, body explaining what and why).
