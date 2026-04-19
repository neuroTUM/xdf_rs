from typing import Any, TypeAlias, Optional
import numpy as np
import numpy.typing as npt

# Represents the values within the XML metadata structure.
# XDF metadata is recursive: tags contain lists of either strings or nested structures.
XdfXmlValue: TypeAlias = str | "XdfXmlData"
XdfXmlData: TypeAlias = dict[str, str | list[XdfXmlValue]]

# Supported numeric types for time series data.
XdfNumeric: TypeAlias = np.int8 | np.int16 | np.int32 | np.int64 | np.float32 | np.float64

# The time series can be a 2D NumPy array of numbers (samples x channels) 
# or a list of strings for marker streams.
XdfTimeSeries: TypeAlias = npt.NDArray[XdfNumeric] | list[str]

class XDFError(Exception):
    """Exception raised for errors during XDF file parsing."""
    ...

class Stream:
    """
    A stream from an XDF file containing time-series data and metadata.
    """
    @property
    def info(self) -> XdfXmlData: 
        """
        Metadata for the stream parsed from the XML header.
        Keys starting with '@' are attributes, others are child tags mapping to lists of values.
        """
        ...
    
    @property
    def time_series(self) -> XdfTimeSeries:
        """
        The actual samples of the stream. 
        - For numeric streams: 2D numpy array of shape (n_samples, n_channels).
        - For marker streams: List of strings.
        """
        ...
    
    @property
    def time_stamps(self) -> npt.NDArray[np.float64]:
        """
        The timestamps for each sample as a 1D numpy array of float64.
        """
        ...

    @property
    def name(self) -> str | None:
        """The name of the stream, if available."""
        ...

    @property
    def type(self) -> str | None:
        """The type of the stream (e.g., 'EEG', 'Markers'), if available."""
        ...

    @property
    def channel_count(self) -> int:
        """The number of channels in this stream."""
        ...

    @property
    def nominal_srate(self) -> float | None:
        """The nominal sampling rate in Hz. None if irregular."""
        ...

class Header:
    """
    The file-level header of an XDF file.
    """
    @property
    def info(self) -> XdfXmlData:
        """
        File-level metadata parsed from the main XML header.
        """
        ...

    @property
    def version(self) -> float:
        """The XDF version of the file."""
        ...

def load_xdf(path: str) -> tuple[list[Stream], Header]:
    """
    Load an XDF file and return its streams and file header.
    
    Args:
        path: Path to the .xdf file to be loaded.
        
    Returns:
        A tuple containing (list of Stream objects, Header object).
        
    Raises:
        XDFError: If the XDF file is malformed or cannot be parsed.
        OSError: If the file cannot be read from disk.
    """
    ...
