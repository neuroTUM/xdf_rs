import fastxdf
import os
import numpy as np

def test_load_minimal():
    # Use the minimal.xdf from the tests directory
    test_file = "../tests/minimal.xdf"
    if not os.path.exists(test_file):
        # Try local tests dir if running from root
        test_file = "tests/minimal.xdf"
        if not os.path.exists(test_file):
            print(f"Test file {test_file} not found.")
            return

    print(f"Loading {test_file}...")
    streams, header = fastxdf.load_xdf(test_file)
    
    print(f"XDF Header Version: {header.version}")
    print(f"XDF Header Info: {header.info}")
    print(f"Found {len(streams)} streams.")
    
    for i, stream in enumerate(streams):
        print(f"\nStream {i}:")
        print(f"  Name: {stream.name}")
        print(f"  Type: {stream.type}")
        print(f"  Channels: {stream.channel_count}")
        print(f"  Nominal Rate: {stream.nominal_srate}")
        print(f"  Time series shape: {getattr(stream.time_series, 'shape', len(stream.time_series))}")
        print(f"  Time stamps shape: {stream.time_stamps.shape}")
        
        if len(stream.time_stamps) > 0:
            print(f"  First timestamp: {stream.time_stamps[0]}")
            if isinstance(stream.time_series, np.ndarray):
                print(f"  First sample: {stream.time_series[0]}")
            else:
                print(f"  First marker: {stream.time_series[0]}")

if __name__ == "__main__":
    try:
        test_load_minimal()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print("Note: You need to build and install fastxdf first using 'uv run maturin develop' inside the fastxdf directory.")
