from collections.abc import Iterator

import pytest
import structlog

from futbol_eye.config import load_settings


@pytest.fixture(autouse=True)
def _isolate_global_state() -> Iterator[None]:
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()
    structlog.reset_defaults()
