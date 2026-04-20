import os
import numpy as np
import rasterio

def compute_backscatter_difference(pre_path: str, flood_path: str, output_path: str) -> None:
    '''
    Computes the backscatter difference between flood and pre-flood SAR images.
    
    Args:
        pre_path (str): Path to the pre-flood mosaic raster.
        flood_path (str): Path to the flood mosaic raster.
        output_path (str): Output path for the difference raster.
    '''
    if not os.path.exists(pre_path) or not os.path.exists(flood_path):
        print("Warning: Input images not found for backscatter difference.")
        return

    try:
        with rasterio.open(pre_path) as pre_src, rasterio.open(flood_path) as flood_src:
            pre_data = pre_src.read(1).astype(float)
            flood_data = flood_src.read(1).astype(float)
            
            # Align shapes if they differ by a few pixels (orbit differences)
            min_h = min(pre_data.shape[0], flood_data.shape[0])
            min_w = min(pre_data.shape[1], flood_data.shape[1])
            pre_data = pre_data[:min_h, :min_w]
            flood_data = flood_data[:min_h, :min_w]
            
            # A valid pixel in SAR is one that has a raw DN > 0.
            # This cleanly removes the artificial black borders around the geocoded scenes.
            valid_geom_mask = (pre_data > 0) & (flood_data > 0)
            
            # Avoid divide-by-zero or log of zero by setting a tiny minimum
            pre_data[pre_data <= 0] = 1e-10
            flood_data[flood_data <= 0] = 1e-10
            
            # Convert DN values to dB: 10 * log10(pixel_value)
            pre_db = 10 * np.log10(pre_data)
            flood_db = 10 * np.log10(flood_data)
            
            # Compute difference
            diff = flood_db - pre_db
            
            # Set differences outside valid geometry to NaN to ignore them in thresholding
            diff[~valid_geom_mask] = np.nan
            
            out_meta = pre_src.meta.copy()
            out_meta.update({
                "dtype": "float32",
                "count": 1,
                "height": min_h,
                "width": min_w
            })
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(diff.astype(np.float32), 1)
                
        print(f"Successfully computed backscatter difference to {output_path}")

    except Exception as e:
        print(f"Error computing backscatter: {e}")

def threshold_flood_mask(diff_path: str, output_path: str, std_multiplier: float = 1.1) -> None:
    '''
    Creates a binary flood mask using a classical threshold on backscatter difference.
    
    Args:
        diff_path (str): Path to the backscatter difference raster.
        output_path (str): Output path for the resulting binary mask.
        std_multiplier (float): Multiplier for standard deviation to set the threshold.
    '''
    if not os.path.exists(diff_path):
        print(f"Warning: Diff raster {diff_path} not found.")
        return

    try:
        with rasterio.open(diff_path) as src:
            diff = src.read(1)
            
            # Mask out invalid data (like exact zeros outside bounds if any)
            valid_mask = ~np.isnan(diff)
            diff_valid = diff[valid_mask]
            
            # Robust fixed + relative thresholding
            # We ignore the NaN values (edges) when computing statistics
            mean_val = np.nanmean(diff_valid)
            std_val = np.nanstd(diff_valid)
            # Water causes a very sharp drop in backscatter. -4.5 dB is a more conservative floor
            # combined with statistical variance from the remaining valid pixels.
            # We use a more aggressive std multiplier (1.5) to capture only the most certain areas
            threshold = min(-4.5, mean_val - (1.5 * std_val))
            
            from scipy.ndimage import median_filter, binary_opening
            # Binary mask: flood_mask = (diff < threshold).astype(uint8)
            flood_mask = ((diff < threshold) & valid_mask & (~np.isnan(diff))).astype(np.uint8)
            
            # Binary opening to remove small disconnected noise points before median
            # This is very effective for getting that "clean" expert GIS look
            flood_mask = binary_opening(flood_mask, structure=np.ones((3,3))).astype(np.uint8)
            
            # Size 7 provides superior smoothing for large 30m/10m rasters while preserving
            # the core flood dynamics. This prevents the "scattered points" look.
            flood_mask = median_filter(flood_mask, size=7)
            
            out_meta = src.meta.copy()
            out_meta.update({
                "dtype": "uint8",
                "count": 1
            })
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(flood_mask, 1)
                
        print(f"Successfully mapped flood boundaries via classical method to {output_path}")

    except Exception as e:
        print(f"Error computing threshold flood mask: {e}")
