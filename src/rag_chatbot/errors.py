class RagError(RuntimeError):
    """User-facing failure with a safe message."""


class IngestError(RagError):
    """The uploaded file could not be ingested."""


class NotFoundError(RagError):
    """Requested document does not exist."""
