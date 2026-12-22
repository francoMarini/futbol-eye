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
- The ball is not tracked. Short gaps in ball detection are filled by interpolation in
  `futbol_eye.ball`.
- `trackers` is pinned (`trackers==2.7.1`) because the package is in beta and its signatures
  may change.
- The tracker is reset on scene cuts, so ids do not carry across a cut. There is no
  re-identification or track stitching in v1.

## Consequences

Tracking can be unit-tested with synthetic boxes and a fake `Tracker` in the pipeline tests.
The cost is one extra conversion per frame between our `Detections` and `supervision`. The
adapter is the only code that imports `trackers`, so a version bump or a different tracker
touches one file. Ids restart after every scene cut, so per-track statistics are per track
segment, not per real player.
