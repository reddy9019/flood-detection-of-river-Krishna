import os
import sys
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Path fix
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

def extract_precipitation_at_coord(file_path, lat=15.8, lon=74.5):
    """
    Extracts the precipitation value at a specific coordinate from a GPM IMERG HDF5 file.
    
    Args:
        file_path (str): Path to HDF5 file.
        lat (float): Latitude.
        lon (float): Longitude.
        
    Returns:
        float: Precipitation rate (mm/hr).
    """
    try:
        with h5py.File(file_path, 'r') as f:
            # GPM IMERG V07 structure: (time, lon, lat)
            # lon: -180 to 180 (3600 intervals)
            # lat: -90 to 90 (1800 intervals)
            precip_ds = f['Grid/precipitation']
            
            # Map coords to indices
            lon_idx = int((lon + 180) / 0.1)
            lat_idx = int((lat + 90) / 0.1)
            
            # Bounds check
            if 0 <= lon_idx < 3600 and 0 <= lat_idx < 1800:
                # GPM V7 shape is (1, 3600, 1800)
                val = precip_ds[0, lon_idx, lat_idx]
                return float(val)
            else:
                return 0.0
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return 0.0

def process_all_rainfall_files(directory="data/raw/rainfall/"):
    """
    Processes all HDF5 files in the directory and returns a DataFrame.
    """
    data = []
    files = sorted(Path(directory).glob("*.HDF5"))
    
    for f in files:
        # Extract date from filename: 3B-HHR.MS.MRG.3IMERG.20190807-S000000...
        try:
            date_str = f.name.split('.')[4].split('-')[0] # 20190807
            time_str = f.name.split('.')[4].split('-')[1][1:5] # 0000
            dt = datetime.strptime(f"{date_str}{time_str}", "%Y%m%d%H%M")
            
            val = extract_precipitation_at_coord(f)
            data.append({"timestamp": dt, "rainfall_mm_hr": val})
        except Exception as e:
            print(f"Error parsing filename {f.name}: {e}")
            
    df = pd.DataFrame(data)
    if not df.empty:
        df = df.sort_values("timestamp")
    return df

if __name__ == "__main__":
    df = process_all_rainfall_files()
    print(df)
