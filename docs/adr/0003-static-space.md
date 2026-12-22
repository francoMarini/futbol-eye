# 0003. Static Space for the public demo

## Status

Accepted

## Context

The project needs a public demo that costs nothing and needs no credit card. Hugging Face Spaces
come in three kinds: Docker, Gradio and Static. Free accounts can no longer create Docker or Gradio
Spaces on CPU Basic, which now needs a PRO subscription. Static Spaces are still free.

A Space is also a single container, while the service is an API, a worker and Redis (ADR 0004).
Even a Docker Space would not run the stack that the repository describes.

## Decision

- The demo is a Static Space: plain HTML, CSS and JavaScript in `space/`, with no framework and no
  build step.
- `futbol-eye render-demo` analyses the clips ahead of time and writes `manifest.json`, with the
  videos, posters and statistics it points to. They are uploaded next to the page, which reads them.
- The page only formats what it reads. Every figure is computed in Python.

## Alternatives considered

- Docker Space. It needs PRO, and it would run everything in one container.
- Gradio Space. It needs PRO too, and it leaves less control over the design.

## Consequences

The demo has no server to keep alive, and visitors wait for a download, not for an analysis. They
cannot try their own clip: for that they run the Docker image. The page says so.

The results are as old as the last `render-demo` run, so a change to the pipeline or the weights
shows up only after the clips are rendered and uploaded again.

A few things are written in both languages, such as the names of the kit colours. A unit test
compares them, and a browser test checks the page against made-up clips.
