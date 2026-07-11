"""FirstRate-specific exceptions, mapped to port-level errors at adapter boundaries."""


class FirstRateAdapterError(Exception):
    """Base class for FirstRate adapter errors."""


class FirstRateFileMissing(FirstRateAdapterError):
    """The expected CSV file was not found on disk."""


class FirstRateBadFormat(FirstRateAdapterError):
    """The CSV did not have the expected schema."""
