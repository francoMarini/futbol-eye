"""Between pass 1 and everything else: split the tracks that move to a person in another kit."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from futbol_eye.config import PipelineConfig
from futbol_eye.domain.types import KitColor, Role
from futbol_eye.pipeline.scan import Scan
from futbol_eye.tracking.kit_switch import clip_kits, find_switches


def split_switched_tracks(scan: Scan, fps: float, cfg: PipelineConfig) -> Scan:
    """`scan` with a new track id from each frame where a track moves to another person.

    The first part of a track keeps its id. Later parts get ids above all those of the clip,
    in the order of their first frame, then of the track's old id.
    """
    boxes: dict[int, list[tuple[int, KitColor | None]]] = {}
    others: Counter[KitColor] = Counter()
    referees: Counter[KitColor] = Counter()
    for i, rec in enumerate(scan.records):
        for tid, role, kit in zip(
            rec.tracks.track_ids, rec.tracks.roles, rec.kit_colors, strict=True
        ):
            boxes.setdefault(int(tid), []).append((i, kit))
            if kit is not None:
                (referees if role is Role.REFEREE else others)[kit] += 1

    kits = clip_kits(others, referees, cfg.teams.n_teams, fps, cfg.tracking)
    starts = sorted(
        (rows[k][0], tid)
        for tid, rows in boxes.items()
        for k in find_switches([kit for _, kit in rows], kits, fps, cfg.tracking)
    )
    if not starts:
        return scan
    first_new = max(boxes) + 1
    new_ids = {start: first_new + n for n, start in enumerate(starts)}

    current: dict[int, int] = {}
    records = []
    for i, rec in enumerate(scan.records):
        ids = []
        for tid in rec.tracks.track_ids.tolist():
            current[tid] = new_ids.get((i, tid), current.get(tid, tid))
            ids.append(current[tid])
        tracks = replace(rec.tracks, track_ids=np.array(ids, dtype=np.int64))
        records.append(replace(rec, tracks=tracks))
    return replace(scan, records=tuple(records))
