import pytest

from futbol_eye.detection.class_map import map_classes
from futbol_eye.domain.types import Role


def test_hub_mapping_is_one_to_one() -> None:
    names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    assert map_classes(names, "hub") == {
        0: Role.BALL,
        1: Role.GOALKEEPER,
        2: Role.PLAYER,
        3: Role.REFEREE,
    }


def test_hub_mapping_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="coach"):
        map_classes({0: "ball", 1: "coach"}, "hub")


def test_coco_mapping_keeps_person_and_ball_only() -> None:
    names = {0: "person", 1: "bicycle", 32: "sports ball", 56: "chair"}
    assert map_classes(names, "coco") == {0: Role.PLAYER, 32: Role.BALL}


def test_coco_mapping_may_be_empty() -> None:
    assert map_classes({1: "bicycle"}, "coco") == {}


def test_unknown_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="source"):
        map_classes({0: "ball"}, "other")  # type: ignore[arg-type]
