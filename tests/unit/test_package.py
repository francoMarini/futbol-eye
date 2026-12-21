import futbol_eye


def test_version_is_semver() -> None:
    parts = futbol_eye.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)
