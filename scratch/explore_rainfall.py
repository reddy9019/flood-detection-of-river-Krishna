import h5py
import numpy as np
import os

file_path = "data/raw/rainfall/3B-HHR.MS.MRG.3IMERG.20190807-S000000-E002959.0000.V07B.HDF5"

def explore_hdf5(file_path):
    print(f"Exploring {file_path}")
    try:
        with h5py.File(file_path, 'r') as f:
            if 'Grid' in f:
                grid = f['Grid']
                print(f"Keys in Grid: {list(grid.keys())}")
                
                # Try finding precipitation
                target_key = None
                for key in grid.keys():
                    if 'precipitation' in key:
                        target_key = f"Grid/{key}"
                        print(f"Found potential key: {target_key}")
                
                if target_key:
                    ds = f[target_key]
                    print(f"Shape: {ds.shape}")
                    print(f"Dtype: {ds.dtype}")
                    
                    # Read a slice. GPM IMERG is usually (lon, lat) or (time, lon, lat)
                    # For V07, it's often (1, 3600, 1800)
                    if len(ds.shape) == 3:
                        sample = ds[0, :, :]
                    else:
                        sample = ds[:]
                    
                    print(f"Max value in whole dataset: {np.max(sample)}")
                    print(f"Min value in whole dataset: {np.min(sample)}")
                    
                    # Check the coordinates for Belagavi 15.8, 74.5
                    # Mapping: index = (coord - start) / step
                    # Typically: lon index = (lon + 180) / 0.1
                    # lat index = (lat + 90) / 0.1
                    lon_idx = int((74.5 + 180) / 0.1)
                    lat_idx = int((15.8 + 90) / 0.1)
                    
                    print(f"Indices for 15.8, 74.5: lon={lon_idx}, lat={lat_idx}")
                    if len(ds.shape) == 3:
                        val = ds[0, lon_idx, lat_idx]
                    else:
                        val = ds[lon_idx, lat_idx]
                    print(f"Value at Belagavi: {val}")

            else:
                print("Grid group not found. Keys at root:")
                print(list(f.keys()))
    except Exception as e:
        print(f"Error: {e}")

explore_hdf5(file_path)
