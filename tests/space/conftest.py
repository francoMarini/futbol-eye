"""Playwright is only in the `space` dependency group: without it there is nothing to collect."""

from importlib.util import find_spec

collect_ignore = [] if find_spec("playwright") else ["test_space_smoke.py"]
