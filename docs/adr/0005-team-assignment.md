# 0005. Team assignment

## Status

Accepted

## Context

Players must be split into two teams without labelled kit data. Roboflow's `sports` project
(MIT licence) shows an approach that works on broadcast footage: embed torso crops with SigLIP,
reduce them with UMAP and cluster them with KMeans. We follow that approach and credit it in
`CREDITS.md`; no code is copied.

Training images for our own detector are publicly available datasets. This decision does not
involve them: the team clusterer is unsupervised and trains on nothing.

## Decision

- Per track, `crops_per_track` frames are chosen at evenly spaced positions, and the torso
  (upper half of the box, trimmed by `torso_inset_fraction`) is cropped from each.
- All crops of the clip are embedded together (SigLIP), reduced (UMAP, `umap_n_components`) and
  clustered with `KMeans(n_clusters=n_teams, random_state=seed, n_init="auto")`.
- Each track takes the majority label of its crops. Ties go to the lowest label.
- The embedder and the reducer sit behind the `Embedder` and `Reducer` protocols. The SigLIP and
  UMAP adapters are the only code that imports `transformers`, `torch` or `umap`. `PcaReducer`
  (scikit-learn) is a core `Reducer`, so the clustering logic is unit-tested with a fake embedder.
- Degenerate input never reaches KMeans: if there are fewer crops or fewer distinct reduced
  rows than `n_teams` (a single track, or identical kits), every track gets team 0. Tracks with
  no usable crop are left out of the result.
- Team labels are arbitrary. Label 0 or 1 does not mean home, away, left or right. It is
  deterministic for a given seed and input.
- Goalkeepers look alike and are not clustered with outfield players. Each goalkeeper takes the
  team of the nearest team centroid, computed from that team's outfield players. All positions
  passed in must share one coordinate space. Ties go to the lowest team id, and with no placed
  players the goalkeeper stays unassigned.
- A track's role is the majority of the detector's per-frame roles. The detector reads some
  referees mostly as players, so after team fitting a player track becomes a referee when its
  most common shirt colour is neither team's, in at least `referee_kit_min_share` of its boxes
  with a colour, and either at least `referee_min_vote_share` of its frames were read as
  referee, or a majority-referee track seen for `referee_min_seen_s` has the same kit colour.
  Goalkeepers are assigned after that, so a recovered referee counts for no team. Neither sign is
  enough alone: goalkeepers and shaded players also have odd kit colours, and players are at
  times read as referees. Nothing changes unless both kit colours are known and differ.
- That rule uses the shirt colour of every box, read in pass 1 (ADR 0006), not of the few sampled
  crops: five crops can all miss the shirt of a referee who is partly covered by a player.

## Consequences

The core is deterministic and testable without model weights. UMAP's output can differ from
PCA's on real footage, so the real quality is judged on the integration clips, not in unit
tests. Because labels carry no meaning, the renderer draws each team in a colour
close to its shirts, taken from the same torso crops, and never names a side.

Recovering referees is a heuristic tuned on six clips, not a trained classifier. Its known failure is
a goalkeeper read as a player, in the referee's colour: it becomes a referee. People and objects
off the pitch in an odd colour (a corner flag, for example) can become referees too. Roles and teams
are decided per track after the tracks that change shirt are split (ADR 0006). Where a switch is not
seen, the track keeps one role and one team throughout.
