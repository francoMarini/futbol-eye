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
- Team labels are arbitrary. Label 0 or 1 does not mean home, away, left or right. They are
  repeatable for a given seed and input on one machine, not from one machine to another.
- A clear shirt colour decides the team, whatever the clustering says. A player track whose most
  common shirt colour is one team's kit, in at least `team_kit_min_share` of its boxes with a
  colour, belongs to that team. Every other track keeps the team of its cluster. This happens
  after the vote on the teams' kit colours, which still comes from the clusters, and before the
  goalkeepers are assigned. Nothing changes unless both kit colours are known and differ.
  - The reason: two renders of the same clip, with the same code and seed but on different
    machines, gave six tracks another team, and possession went from 22/78 to 45/55. Three of
    the six were players in blue in most of their boxes (between 59% and 96%), put in the yellow
    team. The colours read on the boxes do not depend on the clustering.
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
- Both rules use the shirt colour of every box, read in pass 1 (ADR 0006), not of the few sampled
  crops: five crops can all miss the shirt of a referee who is partly covered by a player.

## Consequences

The core is testable without model weights. UMAP's output can differ from PCA's on real
footage, so the real quality is judged on the integration clips, not in unit tests. Because labels
carry no meaning, the renderer draws each team in a colour close to its shirts, taken from the same
torso crops, and never names a side.

The team of a track that wears neither kit for most of its boxes (a ball kid, a player read in the
wrong colour) still comes from the clustering alone, so it can differ from one machine to another.
The other three tracks of that clip are of this kind. The kit colours come from the clusters too:
if a machine groups the players so badly that a team gets the wrong kit colour, or both get the
same one, the rule cannot correct it.

Recovering referees is a heuristic tuned on six clips, not a trained classifier. Its known failure is
a goalkeeper read as a player, in the referee's colour: it becomes a referee. People and objects
off the pitch in an odd colour (a corner flag, for example) can become referees too. Roles and teams
are decided per track after the tracks that change shirt are split (ADR 0006). Where a switch is not
seen, the track keeps one role and one team throughout.
