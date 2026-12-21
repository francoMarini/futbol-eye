import numpy as np

from futbol_eye.teams.goalkeepers import assign_goalkeepers


def _xy(x: float, y: float) -> np.ndarray:
    return np.array([x, y])


PLAYERS = {1: _xy(10, 30), 2: _xy(12, 38), 3: _xy(95, 30), 4: _xy(93, 38)}
TEAMS = {1: 0, 2: 0, 3: 1, 4: 1}


def test_goalkeeper_joins_nearest_team() -> None:
    gks = {10: _xy(2, 34), 11: _xy(103, 34)}
    assert assign_goalkeepers(gks, PLAYERS, TEAMS) == {10: 0, 11: 1}


def test_tie_goes_to_lowest_team() -> None:
    assert assign_goalkeepers({10: _xy(52.5, 34)}, PLAYERS, TEAMS) == {10: 0}


def test_no_players_returns_empty() -> None:
    assert assign_goalkeepers({10: _xy(2, 34)}, {}, {}) == {}


def test_players_missing_from_team_map_are_ignored() -> None:
    assert assign_goalkeepers({10: _xy(2, 34)}, PLAYERS, {3: 1}) == {10: 1}
    assert assign_goalkeepers({10: _xy(2, 34)}, PLAYERS, {}) == {}


def test_no_goalkeepers() -> None:
    assert assign_goalkeepers({}, PLAYERS, TEAMS) == {}
