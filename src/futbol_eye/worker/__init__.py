"""Job artifact storage shared by the API and the worker."""

from futbol_eye.worker.store import ArtifactName, ArtifactStore, LocalArtifactStore

__all__ = ["ArtifactName", "ArtifactStore", "LocalArtifactStore"]
