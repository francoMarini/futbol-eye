# 0009. Homography gating and smoothing

## Status

Accepted

## Context

Per-frame homographies from keypoints jitter, drop out for a few frames, and become invalid
across camera cuts. Using them raw makes the radar flicker; blending across a cut smears two
unrelated views.

## Decision

- A fit is used only if `HomographyFit.is_reliable(cfg)`.
- The four image corners are projected to the pitch, smoothed with a One Euro filter
  (Casiez et al., CHI 2012), and the matrix is rebuilt with `cv2.getPerspectiveTransform`.
  Smoothing corners keeps the matrix a valid projective map, which element-wise matrix
  smoothing does not guarantee.
- A non-finite corner projection (a corner on the horizon) makes the fit count as unreliable.
- When no reliable fit exists the last state is held for `floor(hold_s * fps)` frames (status
  `HELD`); after that the status is `LOST` and no matrix is returned. `fps` is a constructor
  argument.
- A scene cut (HSV histogram correlation below `1 - scene_cut_threshold`) resets the filter and
  the hold, so a cut without a reliable fit is `LOST` at once.

- The hold counts `update` calls, so the caller makes exactly one call per frame. For frame 0
  there is no previous frame, so the caller passes `scene_cut=False`.
- The filter is also reset when the hold expires (LOST), so the first fit after a dropout is
  not blended with stale corners.

## Consequences

Downstream code sees `RELIABLE`, `HELD` or `LOST` and never a raw jittery or invalid matrix.
The hold is counted in frames, so it is deterministic. A held frame's polygon is the last
smoothed one, not extrapolated.
