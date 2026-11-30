# How accurate are the angles?

Measured on 17 real portraits (head-and-shoulders, mostly facing the camera) plus synthetic tests. Conventions:
yaw > 0 = turned toward the image's right, pitch > 0 = looking up, roll > 0 = tilted clockwise.

## What was wrong, and what changed
| Issue found in review | Evidence | Fix |
|---|---|---|
| **Yaw was compressed.** MediaPipe's transformation matrix reports about half the real turn on turned faces. | On the same photos a depth-free landmark cue (nose offset vs eye span) gave Lena 26-37 deg vs 20 reported, Alex 20-29 vs 9, two-person photo 14-21 vs 5. Visual check on Lena agrees with the larger value. | Yaw now comes from landmark geometry (`yaw_from_landmarks`, nose protrusion ratio 0.38, anthropometric range 0.30-0.45). Matrix yaw kept as `yaw_matrix` for diagnostics. |
| **Body yaw had the wrong sign** (torso turned right read negative), and shoulder tilt had the opposite sign from head tilt. | Tom Hanks: head +23, body -21. Both depth sources (world and image landmarks) agree the image-right shoulder is farther when the torso turns right. | Signs fixed; head and body now agree on typical photos. |
| **Roll fought the ranking.** A reference tilted -18 deg penalised every upright photo, though tilt is fixed by rotating the layer. | Screenshot review. | Tilt is off by default; each card says "rotate N deg clockwise/counter-clockwise". Option "Also match head tilt". |
| **Hard 0%**: anything beyond the tolerance scored exactly 0, hiding the order of far-off photos. | Live re-rank test: target yaw 80 gave 0% for everything. | Smooth score: 50% at one tolerance (25 deg) of error, never 0. |
| **Small faces are noisy** (full-body concert shots). | 116-160 px faces give unstable angles. | Reliability factor, "angle uncertain" tag, default minimum face width 120 px. |
| Old cached analyses would keep the old numbers. | - | Analysis versioning: photos analysed by an older estimator are re-indexed automatically. |

## Verified
- **Roll** vs known in-plane rotation (+/-15 deg): mean error under 1 deg, std 1.7 deg (17 photos).
- **Mirroring** negates yaw/roll/gaze and keeps pitch: mean error yaw 2.5, pitch 1.4, roll 0.7 deg (max 10 deg on tiny faces found by the tiled fallback).
- **Signs of yaw and pitch** with the synthetic rotation rig (`tests/synth_rig.py`): a face rotated to look right/up reads positive; left/down reads negative (pytest `test_pose_truth.py`).
- Frontal faces read within 3 deg of zero yaw/roll.
- The yaw geometry recovers a known turn exactly for an idealised head and is unaffected by head tilt (unit tests).

## Not verified / known limits
- **Absolute yaw size** is still an estimate: it depends on the nose-protrusion ratio (+/-20% across people, i.e. a reading of 30 deg could be 25-37). No labelled head-pose dataset was reachable from the build environment.
- **Pitch** comes from MediaPipe's matrix. Its sign is verified, its size is not: the synthetic rig suggests it may read 15-25% low, and a landmark-only cue is too person-dependent to calibrate with. Pitch counts 0.7 as much as yaw in the score for that reason.
- **Gaze** is yaw/pitch of the head plus the iris offset inside the eye: roughly +/-10 deg, fails with sunglasses or closed eyes.
- **Body yaw** comes from shoulder depth in a single photo: noisy (mirror-consistency about 13 deg) and ambiguous when facing away. Shown as "approx." and weighted low.
- The synthetic rig only moves the inner face mesh (not ears or hair outline), so it can show signs but not true sizes.
- Perspective is deliberately **not** corrected: what the photo shows (the apparent angle from the camera) is what you need when swapping heads in Photoshop.
- Faces under about 120 px wide, extreme profiles, heavy occlusion and sunglasses can be wrong. Use **Fix pose** on a card to correct any photo by hand; your correction is remembered.
