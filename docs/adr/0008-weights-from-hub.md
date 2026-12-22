# 0008. Model weights from the Hugging Face Hub at pinned revisions

## Status

Accepted

## Context

The pipeline uses three sets of weights: the detector, SigLIP and, when it is enabled, the pitch
keypoint model (ADR 0012).
Baking them into the Docker image would tie the code lifecycle to the model lifecycle and make
the image large. The detector and pitch models are published by the owner's training notebook
to the Hub as `best.pt`, next to `metrics.json` and a model card. The pipeline must also run
without them, as it had to before they were published.

## Decision

- Weights are downloaded from the Hub at worker start, at a repo and a commit SHA pinned in
  `ModelsConfig`, into a shared cache directory. The repos are public, so no token is used.
  The worker only downloads them: each job loads the models in its own process (ADR 0004).
- `futbol_eye.models.registry.resolve_models` returns the local paths. It takes a `Downloader`
  callable, so the logic is tested with a fake and the only network code is `hf_download.py`.
- A revision must be a 40-character lowercase hex SHA. Branch names such as `main` and
  abbreviated SHAs are rejected with a `ValueError`, because they can move or be ambiguous.
- The `hub` source needs a pinned detector revision and fails with a clear message without one.
- The pitch model is off by default (`pitch_enabled`, ADR 0012). Then `pitch` is `None`, nothing is
  downloaded for it, and the outputs that need the pitch are left out. When it is on, it needs a
  pinned pitch revision and fails with a clear message without one.
- The `coco` source uses the COCO-pretrained `yolo26n.pt` and no pitch model, so enabling the
  pitch model with it is an error. Ultralytics fetches that file by name, when a job first loads
  it. This is the fallback that needs none of our weights.
- SigLIP is a public third-party model and is pinned by commit SHA in the same way.
- `huggingface_hub` is in the `ml` extra, which the inference image installs, as well as in
  `train`.

## Consequences

Code and weights are released separately, and a run is reproducible from the config. A new
model version needs a config change to its new SHA. The first start downloads the files, so
the cache directory should be a volume. A typo in a SHA fails at start instead of loading
something else.
