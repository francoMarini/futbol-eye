"""Structure checks for the Colab training notebook (it holds no logic of its own)."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "train_colab.ipynb"

SECRET_PATTERNS = {
    "huggingface token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "wandb key": re.compile(r"\b[0-9a-f]{40}\b"),
    "roboflow key": re.compile(r"rf_[A-Za-z0-9]{10,}"),
}


@pytest.fixture(scope="module")
def cells() -> list[dict[str, Any]]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return list(notebook["cells"])


def _source(cell: dict[str, Any]) -> str:
    return "".join(cell["source"])


def test_every_code_cell_preceded_by_markdown(cells: list[dict[str, Any]]) -> None:
    assert any(c["cell_type"] == "code" for c in cells)
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            assert i > 0, "the first cell is code"
            assert cells[i - 1]["cell_type"] == "markdown", f"cell {i} has no markdown"


def test_has_three_sections(cells: list[dict[str, Any]]) -> None:
    headings = {
        line.strip()
        for c in cells
        if c["cell_type"] == "markdown"
        for line in _source(c).splitlines()
    }
    for heading in ("## Detection", "## Pitch keypoints", "## Evaluate & publish"):
        assert heading in headings


def test_no_outputs_committed(cells: list[dict[str, Any]]) -> None:
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_no_secret_literals(cells: list[dict[str, Any]]) -> None:
    text = "\n".join(_source(c) for c in cells)
    for name, pattern in SECRET_PATTERNS.items():
        assert not pattern.search(text), f"possible {name} literal in the notebook"


def test_secrets_read_via_userdata(cells: list[dict[str, Any]]) -> None:
    code = "\n".join(_source(c) for c in cells if c["cell_type"] == "code")
    assert "from google.colab import userdata" in code
    for name in ("ROBOFLOW_API_KEY", "WANDB_API_KEY", "HF_TOKEN"):
        assert re.search(rf"userdata\.get\(\s*[\"']{name}[\"']", code)


def test_shell_continuations_end_with_one_backslash(cells: list[dict[str, Any]]) -> None:
    """IPython hands ``\\ `` to bash when a continuation ends in two backslashes."""
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        lines = _source(cell).splitlines()
        for i, line in enumerate(lines):
            assert not line.endswith("\\\\"), f"double backslash: {line!r}"
            if line.endswith("\\"):
                assert i + 1 < len(lines), f"continuation at the end of a cell: {line!r}"
                assert lines[i + 1].strip(), f"continuation into a blank line: {line!r}"
