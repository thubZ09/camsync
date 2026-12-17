# Camera sync, measured on two phone cameras

Used an iphone and an android, both at 1080p60, about 4 minutes each, in two sessions: outdoor/daylight, and indoor under room light, and the honest answer is not one offset number but how far apart the clocks are, how fast they drift, and how much they scatter, plus what that means for an offside call…..

**Method.** A ball bounce is a sharp change in velocity that both cameras see at the same physical instant.
- In each camera I fit the fall and the rebound with a hinge model (gravity, and blur over the exposure), so the contact time comes out between frames, at sub ms level, not snapped to a frame.....
- then matched the bounces across the cameras and fit *iPhone time = android time + offset + drift × time*, and whatever doesn't fit that line is residual scatter, meaning clock jitter plus how well each bounce was timed in each camera, so it's an upper bound on jitter....
- everything runs on each file's own frame timestamps, never on frame numbers.....
- then I checked the method first on a physics simulator where the true answer is known, with 15 scenarios × 20 runs....
  - the ideal case recovers the offset to 0.04 ms...
  - the total error bars cover the truth in all 281 completed runs....
  - the 19 failures are the topdown view without the radius trigger, which is the failure that scenario exists to show…..

| | Daylight | Indoor |
|---|---|---|
| Bounces matched (drops) | 41 (13) | 20 (6) |
| Offset, 1σ statistical / total (with rolling shutter) | ±0.21 ms / ±6.0 ms | ±4.3 ms / ±8.8 ms |
| Drift (95% CI) | **38.5 ppm [32.4, 41.8] = 2.3 ms/min** | 45 ppm [−10, 102] |
| Residual scatter, sharp bounces (fit σ ≤ 1 ms, chosen before looking at residuals) | **1.0 ms** (21 of 41) | too few sharp bounces (1) |
| Residual scatter, robust (1.4826 × MAD, all bounces) | 1.5 ms | 2.5 ms |
| Residual scatter, all bounces (rms) | 3.4 ms | 4.0 ms |

indoor is consistent with the daylight drift but too loose to pin it down by itself, so the number I'd quote is 38.5 ppm. As a check, the first and second halves of the daylight session give offsets 0.26 ms apart, and the 95% interval on the daylight offset is ±0.33 ms (statistical)…..

**What wasn't obvious** (each one would have silently given a wrong answer):
- the iPhone runs at 59.94 fps and the android at 60.00, so matching by frame index slips 60 ms a minute, also the android's frame timestamps aren't evenly spaced and it drops frames, so treating them as evenly spaced fits 13× worse on the daylight data.....
- audio-to-video delay was −125 ms in daylight and −149 ms indoors, so it changes per recording.....
- each camera reads its image top to bottom over ~10 ms, which shifts the offset by a constant that never shows up in the residuals. In the simulator, a realistic rolling shutter moved the offset by 3.05 ms while the residuals stayed at 0.3 ms and the statistical error bar said 0.04 ms. That's why I quote ±6 ms total, not ±0.2 ms......
- dim light smears the falling ball, and the glossy floor puts its reflection right under it at contact, both are visible in the overlay videos. The per-bounce timing uncertainty roughly doubles indoors (median 0.6–0.7 → 1.3–1.6 ms).
- In daylight the iPhone was upside down, so "down" in its image was up, so gravity ws detected from the ball itself and cross checked it against the metadata, they agreed in both sessions.....
- bounces of one drop aren't independent, so the error bars are computed per drop, not per bounce.....

**What it means for us at FAIR.**
- **~1 ms of scatter is ~1 cm** at 10 m/s, small next to the 14 cm rms that 20 fps sampling already costs. Once the clocks are aligned, frame rate and interpolation are the real levers, as on the cameras slide…..
- **Drift is the real problem.** At 2.3 ms/min it overtakes that 1 ms scatter in under half a minute, and free running cameras are a full 20 fps frame apart after ~22 minutes, before half time, so sync has to be continuous, like PTP, and a timestamp taken at exposure on every frame.....
- "are timestamps still in sync?" can be this method running on the match itself. Kicks, headers and bounces are the same velocity jumps, so every match audits its own camera sync for free…..
- **rolling shutter may need a per row timestamp, or global shutter.** On a 4K rolling shutter camera, the top and bottom of the frame can be ~20 ms apart, about 20 cm at sprint speed.....

**Limits and next.**
- phones are not PoE cameras.
- the absolute offset is ±6 ms until torch flashes measure each camera's readout time. In the simulator, flashes cut the offset error from 3 ms to 0.13 ms and recover each readout time to 0.18 ms.
- bounce timing still has ~3 ms of scatter the model doesn't explain (χ²/dof 4.5). The error bars above are already inflated for it, and it's the next thing to fix.

these overlays are in the results folder as well (https://drive.google.com/drive/folders/1nX1_FAA0t5MHuFYbYQBOeGbacS8bPqsx?usp=sharing)