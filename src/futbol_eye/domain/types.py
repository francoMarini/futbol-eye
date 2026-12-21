"""Detection, track and video value types."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_BOX_COORDS = 4


class Role(StrEnum):
    BALL = "ball"
    GOALKEEPER = "goalkeeper"
    PLAYER = "player"
    REFEREE = "referee"


class HomographyStatus(StrEnum):
    RELIABLE = "reliable"
    HELD = "held"
    LOST = "lost"


@dataclass(frozen=True)
class _Boxes:
    """Shared validation and selection logic for per-box collections."""

    xyxy: FloatArray
    confidence: FloatArray
    roles: tuple[Role, ...]

    def __post_init__(self) -> None:
        xyxy = np.asarray(self.xyxy, dtype=np.float64)
        if xyxy.size == 0:
            xyxy = xyxy.reshape(0, _BOX_COORDS)
        if xyxy.ndim < 1 or xyxy.shape[1:] != (_BOX_COORDS,):
            raise ValueError(f"xyxy must have shape (N, 4), got {xyxy.shape}")
        n = len(xyxy)
        object.__setattr__(self, "xyxy", xyxy)
        for name, dtype in self._array_fields().items():
            arr = np.asarray(getattr(self, name), dtype=dtype)
            if arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
            object.__setattr__(self, name, arr)
        roles = tuple(self.roles)
        if len(roles) != n:
            raise ValueError(f"roles must have length {n}, got {len(roles)}")
        object.__setattr__(self, "roles", roles)

    @classmethod
    def _array_fields(cls) -> dict[str, Any]:
        """1-D per-box array fields (besides xyxy) and their dtypes."""
        return {
            f.name: np.int64 if f.name == "track_ids" else np.float64
            for f in fields(cls)
            if f.name not in ("xyxy", "roles")
        }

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


@dataclass(frozen=True)
class Detections(_Boxes):
    @classmethod
    def empty(cls) -> Self:
        return cls(np.zeros((0, 4)), np.zeros(0), ())


@dataclass(frozen=True)
class Tracks(_Boxes):
    track_ids: IntArray

    @classmethod
    def empty(cls) -> Self:
        return cls(np.zeros((0, 4)), np.zeros(0), (), np.zeros(0, dtype=np.int64))


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps


def bottom_center(xyxy: FloatArray) -> FloatArray:
    """Bottom-centre point (x centre, y bottom) of each box, shape (N, 2)."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]], axis=1)
