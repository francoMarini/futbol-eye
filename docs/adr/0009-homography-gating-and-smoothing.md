# 0009. Homography gating and smoothing

## Status

Accepted

## Context

Per-frame homographies from keypoints jitter, drop out for a few frames, and become invalid
across camera cuts. Using them raw makes the radar flicker; blending across a cut smears two
unrelated views.

## Decision

- A fit is used only if `HomographyFit.is_reliable(cfg)`, which requires all of:
  - at least `min_inliers` (default 6) RANSAC inliers. A homography has 8 degrees of freedom, so
    it fits any 4 points exactly: the error is zero even when the points are wrong. Two more
    points give the redundancy that makes a wrong one visible;
  - inliers that are at least `min_inlier_ratio` (default 0.6) of the confident keypoints, so
    a fit that a large part of the keypoints contradicts is rejected;
  - an RMS reprojection error of at most `max_rms_error_m` (default 2.0 m). It is computed over
    the inliers only, which RANSAC already limits to `ransac_reproj_threshold_m` (default
    1.0 m), so with the defaults the first two conditions do the work.

  `min_points` (4) stays the minimum for attempting a fit, not for trusting it.
- The four image corners are projected to the pitch, smoothed with a One Euro filter
  (Casiez et al., CHI 2012), and the matrix is rebuilt with `cv2.getPerspectiveTransform`.
  Smoothing corners keeps the matrix a valid projective map, which element-wise matrix
  smoothing does not guarantee.
- Horizon in the frame. H is defined only up to sign, so it is sign-normalised to make the
  projective depth w = h31*x + h32*y + h33 positive at the bottom-centre pixel. If w there is
  not above `horizon_margin_rel` times the frame's w scale (|h31|*W + |h32|*H + |h33|), the fit
  is unusable and counts as unreliable. If every image corner has w at least
  `horizon_margin_rel` (default 0.05) times the bottom-centre w, the corners are smoothed as
  above. Otherwise a corner would project mirrored behind the camera or hundreds of metres
  away, so the frame is still `RELIABLE` but takes the raw, unsmoothed matrix, the One Euro
  filter is reset, and the camera polygon is the visible ground quad: the top edge of the
  frame moves down to the row y* where w at both top corners clears the margin (w is linear in
  y, so y* is solved directly). If y* would reach the bottom of the frame the fit is unusable.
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
smoothed one, not extrapolated. The pitch evaluation figures depend on this gate, so those computed
before it required redundant and mostly agreeing keypoints are not comparable with new ones.
