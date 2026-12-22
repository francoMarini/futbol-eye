# 0006. Detection and tracking are separate steps

## Status

Accepted

## Context

Ultralytics can detect and track in one call (`model.track`). That couples the detector to the
tracker: swapping either means changing both, and the tracking logic cannot be tested without
model weights. The ball is also a poor fit for a tracker: it is small, fast and often missing,
and ByteTrack's motion model is meant for people.

ByteTrack was removed from `supervision` in 0.31. It now lives in the separate `trackers`
package (`ByteTrackTracker`, Apache-2.0).

## Decision

- Detection and tracking are two steps behind two protocols, `Detector` and `Tracker`.
  `UltralyticsDetector` and `ByteTrackAdapter` are thin adapters, and each can be replaced
  alone.
- Association logic (Kalman prediction, two-stage matching, track lifecycle) stays in
  `trackers.ByteTrackTracker`. We write none of it. The adapter only filters to player,
  goalkeeper and referee, converts to `supervision.Detections`, carries each box's role
  through the tracker and drops boxes that are not yet confirmed tracks.
- Every tracker setting the adapter passes comes from `TrackingConfig`: the high-confidence and
  activation thresholds, the minimum IoU and the minimum consecutive frames. The lost-track
  buffer is configured in seconds and converted to frames from the clip's frame rate, never
  hard-coded. `trackers` has no separate low-confidence threshold, so there is no such setting.
- The ball is not tracked. `futbol_eye.ball` chooses it after pass 1, from every ball box of every
  frame:
  - The most confident box of a frame is often a bright shoe, which can score higher than the
    ball. The real ball is usually another box of the same frame.
  - Dynamic programming finds the best path over each shot, with at most one box per frame.
    Confidence adds to its score; fast movement, skipped frames and starting again at another
    place cost. The costs and limits are in `BallConfig`.
  - Short gaps in the path are filled by interpolation, but not where it starts again elsewhere.
- `trackers` is pinned (`trackers==2.7.1`) because the package is in beta and its signatures
  may change.
- The tracker is reset on scene cuts, so ids do not carry across a cut. There is no
  re-identification or track stitching in v1.
- When two people cross, the tracker sometimes carries an id over to the other person. Pass 1 reads
  the shirt colour of every tracked box, and a track is split where that colour changes for good,
  before anything else uses the ids:
  - Only the clip's own kits count, as shade and grass change the colour read. They are the
    `n_teams` most common colours of the boxes not read as referee, and each colour with at least
    `switch_referee_kit_min_s` worth of the boxes read as referee and at least
    `switch_referee_kit_min_share` of them. Boxes in other colours do not vote.
  - The change point maximises the sum of the majority counts of the two sides, with at least
    `switch_min_side_s` of voting boxes per side; ties go to the earliest. The track is split there
    if the two majority colours differ and each covers `switch_min_side_share` of its side. Each
    part is searched again.
  - The first part keeps the id. Later parts get new ids above all others, by first frame.

## Consequences

Tracking can be unit-tested with synthetic boxes and a fake `Tracker` in the pipeline tests.
The cost is one extra conversion per frame between our `Detections` and `supervision`. The
adapter is the only code that imports `trackers`, so a version bump or a different tracker
touches one file. Ids restart after every scene cut, so per-track statistics are per track
segment, not per real player.

Splitting on shirt colour is a heuristic tuned on six clips. It cannot see a switch between two
people of the same team. A goalkeeper's shirt is normally not one of the clip's kits, so his boxes
abstain and a switch between him and a player is not seen; the same holds for a referee whom the
detector almost never reads as one. The heuristic also misses a switch close to the start or end
of a track, and can miss a visit to another person and back, because one change point must leave a
clear majority on both sides. `switch_min_side_s` is not a strict minimum for either part: up to
30% of a side may be in another kit, so a switch seen for about 0.42 s, before or after it, can
still split the track, a few frames off. If both teams read as the same colour, the second most
common colour is not a team's kit, and may be shade. The cost is one small crop per box in pass 1:
under half a millisecond per 720p frame on a laptop.

The settings of the ball path were tuned on three of the six candidate clips for the demo (`dob`,
`ilirija` and `bilje`). The other three were checked by eye with the prototype, on sampled still
frames where the ball can be seen: the marker was on it in 25 of 32 (`bravo` 8 of 10, `sampion` 6
of 11, `beltinci` 11 of 11). That is a small sample, not a measured accuracy. The marker still goes
to a shoe at times, mostly when the ball is held or out of sight.
