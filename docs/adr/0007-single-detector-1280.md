# 0007. One detector at 1280 for all four classes

## Status

Accepted

## Context

The ball is the smallest object in a broadcast frame, and detecting it is the hardest part of
the detector's job. Two ways to improve ball recall were considered: a second, ball-specific
model, or running the detector on image slices. Slicing costs 4 to 9 times more compute on CPU.
The pipeline has to process 20 s of 720p video in at most 600 s on 4 vCPU.

## Decision

- A single YOLO26s detector finds players, goalkeepers, referees and the ball.
- It runs at `imgsz` 1280 (`DetectionConfig.imgsz`). The higher input resolution helps the
  small ball more than a second model would, and one model keeps the CPU time within the
  600 s target.
- The detector's most confident ball box is not taken as the ball: `futbol_eye.ball` chooses a path
  among all the boxes and fills its short gaps by interpolation (ADR 0006). Ball recall is
  reported with the evaluation results instead of being claimed.
- Slicing and a ball-only model are rejected for v1.

## Consequences

One set of weights is trained, published and loaded. Ball recall will be lower than a
dedicated model with slicing could reach, and that is stated in the README and the model
card. If the CPU time measured by `render-demo` exceeds the target, `imgsz` is the first knob
to turn.
