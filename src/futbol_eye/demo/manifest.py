"""The index of the public demo: what the static page reads from `manifest.json`."""

from pydantic import AwareDatetime, BaseModel, ConfigDict


class ManifestClip(BaseModel):
    """One rendered clip and the credit its licence requires."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    title: str
    match: str
    source_url: str
    attribution: str
    license: str  # SPDX identifier
    license_url: str
    video: str  # POSIX path relative to the manifest
    stats: str  # POSIX path relative to the manifest
    poster: str  # POSIX path relative to the manifest
    processing_seconds: float


class Manifest(BaseModel):
    """`clips` in catalogue order; `models` names the weights that analysed them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clips: list[ManifestClip]
    generated_at: AwareDatetime
    models: dict[str, str]
