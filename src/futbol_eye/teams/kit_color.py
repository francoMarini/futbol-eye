"""The named colour of each team's shirts, voted by the torso crops of its players."""

import math
from collections import Counter
from collections.abc import Mapping, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import KitColor

# OpenCV stores the hue of a uint8 image in half degrees.
_HUE_TURN = 180
_HUES: dict[KitColor, int] = {
    KitColor.RED: 0,
    KitColor.ORANGE: 12,
    KitColor.YELLOW: 28,
    KitColor.GREEN: 60,
    KitColor.BLUE: 108,
    KitColor.PURPLE: 145,
}


def crop_kit_color(crop: NDArray[np.uint8], cfg: TeamsConfig) -> KitColor | None:
    """The kit colour nearest to the median colour of a BGR `crop`; None if it is empty.

    The per-channel median is taken over the centre of the crop: around the shirt, a torso crop
    also holds grass and part of the head, on small players as many pixels as the shirt.
    """
    if crop.size == 0:
        return None
    height, width, channels = crop.shape
    dy = math.floor(height * cfg.kit_crop_inset_fraction)
    dx = math.floor(width * cfg.kit_crop_inset_fraction)
    centre = crop[dy : height - dy, dx : width - dx]
    median = np.median(centre.reshape(-1, channels), axis=0).astype(np.uint8)
    pixel = cv2.cvtColor(median.reshape(1, 1, -1), cv2.COLOR_BGR2HSV)[0, 0]
    hue, saturation, value = (int(v) for v in pixel)
    if value < cfg.kit_black_max_value:
        return KitColor.BLACK
    if saturation < cfg.kit_grey_max_saturation:
        return KitColor.WHITE if value > cfg.kit_white_min_value else KitColor.BLACK

    def distance(kit: KitColor) -> int:
        apart = abs(hue - _HUES[kit])
        return min(apart, _HUE_TURN - apart)

    return min(_HUES, key=distance)


def team_kit_colors(
    crops_by_track: Mapping[int, Sequence[NDArray[np.uint8]]],
    teams: Mapping[int, int],
    cfg: TeamsConfig,
) -> dict[int, KitColor]:
    """`{team: kit colour}` by a vote of one crop, one vote; ties go to the first `KitColor`.

    Pass crops of outfield players only: goalkeepers wear another colour. Tracks without a team
    do not vote, and a team without a usable crop is left out.
    """
    votes: dict[int, Counter[KitColor]] = {}
    for track_id, crops in crops_by_track.items():
        if track_id not in teams:
            continue
        names = (crop_kit_color(crop, cfg) for crop in crops)
        votes.setdefault(teams[track_id], Counter()).update(n for n in names if n is not None)
    return {team: max(KitColor, key=count.__getitem__) for team, count in votes.items() if count}
