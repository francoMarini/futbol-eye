"""The catalogue of licensed clips shown in the public demo."""

from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

# The source of a clip is saved as `<slug>` and this suffix.
SOURCE_SUFFIX = ".webm"
MIN_CLIP_S = 15.0
MAX_CLIP_S = 20.0
MAX_SLUG_LENGTH = 64
# Lower-case words joined by hyphens: no separators or dots, so it is safe as a directory name.
SLUG_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"
HTTPS_URL_PATTERN = r"^https://\S+$"

HttpsUrl = Annotated[str, Field(pattern=HTTPS_URL_PATTERN)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DemoClip(BaseModel):
    """One segment of a licensed match video."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str = Field(
        pattern=SLUG_PATTERN,
        max_length=MAX_SLUG_LENGTH,
        description="Identifier of the clip, also its output directory name.",
    )
    title: Text = Field(description="Title of the source video.")
    match: Text = Field(description='Short name of the match, such as "Nafta 1903 v Roltek Dob".')
    source_url: HttpsUrl = Field(description="Page of the source video.")
    download_url: HttpsUrl = Field(description="Video file the segment is cut from.")
    start_s: float = Field(
        ge=0, allow_inf_nan=False, description="Start of the segment in the source video, s."
    )
    duration_s: float = Field(
        ge=MIN_CLIP_S,
        le=MAX_CLIP_S,
        allow_inf_nan=False,
        description="Length of the segment, s.",
    )
    source_duration_s: float = Field(
        gt=0, allow_inf_nan=False, description="Length of the whole source video, s."
    )
    license: Literal["CC-BY-3.0"] = Field(description="SPDX identifier of the video licence.")
    attribution: Text = Field(description="Author to credit.")
    license_url: HttpsUrl = Field(description="Text of the licence.")

    @model_validator(mode="after")
    def _segment_is_inside_the_source(self) -> Self:
        end_s = self.start_s + self.duration_s
        if end_s > self.source_duration_s:
            raise ValueError(
                f"the segment ends at {end_s:g} s, after source_duration_s "
                f"({self.source_duration_s:g} s)"
            )
        return self


_CATALOG = TypeAdapter(list[DemoClip])


def load_catalog(path: Path) -> list[DemoClip]:
    """Read and validate the clip catalogue, a YAML list with a unique slug per clip."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None or data == []:
        raise ValueError(f"{path}: the clip catalogue is empty")
    clips = _CATALOG.validate_python(data)
    duplicates = [slug for slug, count in Counter(clip.slug for clip in clips).items() if count > 1]
    if duplicates:
        raise ValueError(f"{path}: duplicate clip slug: {', '.join(duplicates)}")
    return clips
