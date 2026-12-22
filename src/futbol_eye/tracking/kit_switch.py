"""Where a track moves to another person, seen as a change of shirt colour.

When two people cross, the tracker may carry an id over from one to the other. The shirt colour of
the boxes shows it, but shade and grass change the colour read too, so only colours that people in
the clip are known to wear count. A switch between two people in the same kit cannot be seen.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence, Set

import numpy as np

from futbol_eye.config import TrackingConfig
from futbol_eye.domain.timing import frames_for
from futbol_eye.domain.types import KitColor


def clip_kits(
    others: Counter[KitColor],
    referees: Counter[KitColor],
    n_teams: int,
    fps: float,
    cfg: TrackingConfig,
) -> frozenset[KitColor]:
    """The kit colours worn in the clip, from the coloured boxes of all its frames.

    `referees` counts the colours of the boxes read as referee, `others` those of all the other
    boxes. The kits are the `n_teams` most common colours of `others` (ties go to the first
    `KitColor`) and every colour of `referees` that is common enough not to be a misreading.
    """
    ranked = sorted(others, key=lambda kit: (-others[kit], list(KitColor).index(kit)))
    min_boxes = frames_for(cfg.switch_referee_kit_min_s, fps, mode="ceil")
    min_share = cfg.switch_referee_kit_min_share
    worn = {
        kit
        for kit, count in referees.items()
        if count >= min_boxes and count / referees.total() >= min_share
    }
    return frozenset(ranked[:n_teams]) | worn


def _change_point(colors: Sequence[KitColor], min_side: int, min_share: float) -> int | None:
    """Index of the first box after the switch, None if there is no clear one.

    It is the index that maximises the sum of the two sides' majority counts, with at least
    `min_side` boxes per side; ties go to the earliest. It is a switch only if the sides'
    majority colours differ and each covers at least `min_share` of its side.
    """
    n = len(colors)
    if n < 2 * min_side:
        return None
    names = sorted(set(colors))
    is_name = np.array([[c == name for name in names] for c in colors], dtype=np.int64)
    before = np.cumsum(is_name, axis=0)[min_side - 1 : n - min_side]
    after = is_name.sum(axis=0) - before
    best = int(np.argmax(before.max(axis=1) + after.max(axis=1)))
    left, right = before[best], after[best]
    if left.argmax() == right.argmax():
        return None
    if min(left.max() / left.sum(), right.max() / right.sum()) < min_share:
        return None
    return best + min_side


def find_switches(
    colors: Sequence[KitColor | None], kits: Set[KitColor], fps: float, cfg: TrackingConfig
) -> list[int]:
    """Indices of `colors` (one entry per box of a track, in time order) where a new person starts.

    Only boxes in one of `kits` vote. Each part is searched again for further switches. A new
    person starts at the first voting box after the switch: boxes that do not vote stay with the
    part before them. A short visit to another kit and back can be missed, as no single change
    point then leaves two sides with different, clear majorities.
    """
    voting = [(i, color) for i, color in enumerate(colors) if color is not None and color in kits]
    min_side = max(1, frames_for(cfg.switch_min_side_s, fps, mode="ceil"))
    found: list[int] = []
    parts = [voting]
    while parts:
        part = parts.pop()
        cut = _change_point([c for _, c in part], min_side, cfg.switch_min_side_share)
        if cut is not None:
            found.append(part[cut][0])
            parts += [part[:cut], part[cut:]]
    return sorted(found)
