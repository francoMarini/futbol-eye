"""Map a detector's class names to `Role`."""

from collections.abc import Mapping
from typing import Literal

from futbol_eye.domain.types import Role

Source = Literal["hub", "coco"]

# COCO classes kept for the generic fallback detector; every other class is dropped.
_COCO_ROLES = {"person": Role.PLAYER, "sports ball": Role.BALL}


def map_classes(names: Mapping[int, str], source: Source) -> dict[int, Role]:
    """Return `{class id: Role}` for the classes the pipeline uses.

    `hub`: the published weights use the dataset names, which equal the `Role` values; an
    unknown name raises rather than silently dropping detections. `coco`: only `person`
    (player) and `sports ball` (ball) are kept.
    """
    if source == "hub":
        roles = {role.value: role for role in Role}
        unknown = sorted(name for name in names.values() if name not in roles)
        if unknown:
            raise ValueError(f"unknown class names for the hub source: {unknown}")
        return {idx: roles[name] for idx, name in names.items()}
    if source == "coco":
        return {idx: _COCO_ROLES[name] for idx, name in names.items() if name in _COCO_ROLES}
    raise ValueError(f"source must be 'hub' or 'coco', got {source!r}")
