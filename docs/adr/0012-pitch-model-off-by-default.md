# 0012. Pitch model off by default, and a demo without a radar

## Status

Accepted

## Context

The radar, the heatmaps, speed and distance all need a homography from the image to the pitch, and
that comes from the pitch keypoint model. The model was trained on Bundesliga TV broadcasts. The
demo uses openly licensed footage, which is mostly lower-league club recordings.

On 2026-12-22 we ran the pinned model on 19 matches: 18 first-team matches from Wikimedia Commons
and one from DVIDS. For each match we sampled one frame every 15 s, picked the three most promising
moments and analysed 18 s around each, frame by frame.

- No window reached the 60 % share of reliable frames set as the go/no-go threshold. The best four
  reached 52, 47, 43 and 41 %.
- Drawing the reconstructed pitch on the frames showed that the share was also too kind. In most of
  the best windows the model placed a penalty area on open grass. Its keypoints agreed with each
  other, so they passed the reliability gate (ADR 0009), but not with the painted lines.
- Input sizes of 960 and 1280 and cropping the sky did not help on the clip where we tried them.

A radar built on this would look convincing and show false positions.

## Decision

- `ModelsConfig.pitch_enabled` is `False` by default. The pipeline then neither downloads nor runs
  the pitch model.
- Outputs that need the pitch are left out, not written empty: there is no `radar.json` and no
  `heatmap.png`, and distance and maximum speed are null. Possession uses its image-space rule.
- The code, the published weights and their tests stay. The model is an experimental option for
  footage close to its training data.
- The demo shows the annotated video and the statistics that do not need the pitch.

## Alternatives considered

- Label about 50 frames of the demo footage and retrain. This is the most promising fix, but it
  needs manual work by the owner and may take more than one round. It is on the roadmap.
- Retrain a larger model with stronger augmentation and no new labels. The model would still never
  see this kind of footage.
- Lower the thresholds or publish the best windows anyway. That would raise the share, not the
  accuracy.

## Consequences

The demo loses its most striking view, and what it shows can be checked by eye against the video.
Clips no longer need visible pitch markings. Jobs are shorter, because one model fewer runs on each
frame. Clients must not assume that every artifact exists: a job lists the ones it has.

Bringing the radar back needs better weights and a check of the projected lines against the
painted ones, because agreement between keypoints is not enough. Pitch metrics published before
the stricter gate of ADR 0009 are not comparable with new ones.
