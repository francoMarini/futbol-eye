"""Detection, track and video value types."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_BOX_COORDS = 4
_BOX_NDIM = 2


# Number of coordinates in a 2-D position (x, y).
XY_DIMS = 2
_POINTS_NDIM = 2


class Role(StrEnum):
    BALL = "ball"
    GOALKEEPER = "goalkeeper"
    PLAYER = "player"
    REFEREE = "referee"


class KitColor(StrEnum):
    """The named shirt colours a team can be drawn in."""

    BLACK = "black"
    WHITE = "white"
    RED = "red"
    ORANGE = "orange"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"
    PURPLE = "purple"


class HomographyStatus(StrEnum):
    RELIABLE = "reliable"
    HELD = "held"
    LOST = "lost"


def _as_boxes(xyxy: FloatArray) -> FloatArray:
    """Return a copied float64 (N, 4) array; accept the flat empty (0,) case."""
    arr = np.array(xyxy, dtype=np.float64, copy=True)
    if arr.shape == (0,):
        arr = arr.reshape(0, _BOX_COORDS)
    if arr.ndim != _BOX_NDIM or arr.shape[1] != _BOX_COORDS:
        raise ValueError(f"xyxy must have shape (N, {_BOX_COORDS}), got {arr.shape}")
    return arr


@dataclass(frozen=True, eq=False)
class _Boxes:
    """Shared validation and selection logic for per-box collections.

    Instances hold ndarrays, so they compare and hash by identity.
    """

    # 1-D per-box array fields (besides xyxy) and their dtypes.
    _ARRAY_DTYPES: ClassVar[dict[str, type[np.generic]]] = {"confidence": np.float64}

    xyxy: FloatArray
    confidence: FloatArray
    roles: tuple[Role, ...]

    def __post_init__(self) -> None:
        xyxy = _as_boxes(self.xyxy)
        n = len(xyxy)
        object.__setattr__(self, "xyxy", xyxy)
        for name, dtype in self._ARRAY_DTYPES.items():
            arr = np.array(getattr(self, name), dtype=dtype, copy=True)
            if arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
            object.__setattr__(self, name, arr)
        roles = tuple(Role(r) for r in self.roles)
        if len(roles) != n:
            raise ValueError(f"roles must have length {n}, got {len(roles)}")
        object.__setattr__(self, "roles", roles)

    @classmethod
    def empty(cls) -> Self:
        extras = {name: np.zeros(0, dtype=dt) for name, dt in cls._ARRAY_DTYPES.items()}
        return cls(xyxy=np.zeros((0, _BOX_COORDS)), roles=(), **extras)

    def __len__(self) -> int:
        return len(self.xyxy)

    def filter(self, mask: NDArray[np.bool_]) -> Self:
        mask = np.asarray(mask, dtype=np.bool_)
        if mask.shape != (len(self),):
            raise ValueError(f"mask must have shape ({len(self)},), got {mask.shape}")
        kept: dict[str, Any] = {
            f.name: getattr(self, f.name)[mask] for f in fields(self) if f.name != "roles"
        }
        kept["roles"] = tuple(r for r, keep in zip(self.roles, mask, strict=True) if keep)
        return type(self)(**kept)

    def of_roles(self, *roles: Role) -> Self:
        return self.filter(np.array([r in roles for r in self.roles], dtype=np.bool_))


@dataclass(frozen=True, eq=False)
class Detections(_Boxes):
    """Per-frame detections."""


@dataclass(frozen=True, eq=False)
class Tracks(_Boxes):
    """Per-frame tracked boxes with persistent ids."""

    _ARRAY_DTYPES: ClassVar[dict[str, type[np.generic]]] = {
        "confidence": np.float64,
        "track_ids": np.int64,
    }

    track_ids: IntArray


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps


def as_points(xy: ArrayLike, name: str) -> FloatArray:
    """Return `xy` as a float64 (N, 2) array of 2-D points; accept the flat empty (0,) case.

    Raises ValueError naming `name` for any other shape, instead of silently reshaping.
    """
    arr = np.asarray(xy, dtype=np.float64)
    if arr.shape == (0,):
        return arr.reshape(0, XY_DIMS)
    if arr.ndim != _POINTS_NDIM or arr.shape[1] != XY_DIMS:
        raise ValueError(f"{name} must have shape (N, {XY_DIMS}), got {arr.shape}")
    return arr


def bottom_center(xyxy: FloatArray) -> FloatArray:
    """Bottom-centre point (x centre, y bottom) of each box, shape (N, 2)."""
    xyxy = _as_boxes(xyxy)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]], axis=1)
