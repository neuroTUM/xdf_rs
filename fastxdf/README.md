# fastxdf

_Blazingly_ Fast XDF reader for Python, powered by Rust.

## Installation

This project uses `uv` for dependency management. To build and install `fastxdf` in your local environment:

```sh
cd fastxdf
uv run maturin develop
```

## Usage

`fastxdf` provides an interface similar to `pyxdf` but with improved type hints and performance.

```python
import fastxdf

# Load the file
streams, header = fastxdf.load_xdf("path/to/file.xdf")

# Iterate through streams
for stream in streams:
    # Access metadata (info is a dict)
    name = stream.info["name"][0]

    # Access data (time_series is a numpy array or list of strings)
    data = stream.time_series
    timestamps = stream.time_stamps

    print(f"Stream: {name}, Samples: {len(data)}")
```
