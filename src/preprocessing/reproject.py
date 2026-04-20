import os
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

def reproject_raster(input_path: str, output_path: str, target_crs: str) -> None:
    '''
    Reprojects a raster to a target Coordinate Reference System (CRS).
    
    Args:
        input_path (str): Path to the single input raster.
        output_path (str): Path for the reprojected output raster.
        target_crs (str): The target CRS, e.g., 'EPSG:4326'.
    '''
    if not os.path.exists(input_path):
        print(f"Warning: Input raster {input_path} does not exist.")
        return

    try:
        with rasterio.open(input_path) as src:
            transform, width, height = calculate_default_transform(
                src.crs, target_crs, src.width, src.height, *src.bounds)
                
            kwargs = src.meta.copy()
            kwargs.update({
                'crs': target_crs,
                'transform': transform,
                'width': width,
                'height': height
            })

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, 'w', **kwargs) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        resampling=Resampling.nearest)
                        
        print(f"Successfully reprojected raster to {output_path} ({target_crs})")
    
    except Exception as e:
        print(f"Error reprojecting raster: {e}")
