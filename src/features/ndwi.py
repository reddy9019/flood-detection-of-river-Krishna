import os
import numpy as np
import rasterio

def compute_ndwi(image_path: str, green_band: int, nir_band: int, output_path: str) -> None:
    '''
    Computes NDWI (Normalized Difference Water Index) typical for multispectral imagery.
    Note: For SAR data, use backscatter difference as the primary water index.
    
    Formula: NDWI = (Green - NIR) / (Green + NIR)
    
    Args:
        image_path (str): Path to multispectral raster image.
        green_band (int): 1-indexed band number for Green channel.
        nir_band (int): 1-indexed band number for NIR channel.
        output_path (str): Output path for the resulting NDWI raster.
    '''
    if not os.path.exists(image_path):
        print(f"Warning: Image {image_path} not found.")
        return

    try:
        with rasterio.open(image_path) as src:
            green = src.read(green_band).astype(float)
            nir = src.read(nir_band).astype(float)
            
            # Handles division by zero
            # Set to 0 if Green + NIR == 0, else compute NDWI
            denominator = green + nir
            ndwi = np.where(denominator == 0, 0, (green - nir) / denominator)
            
            out_meta = src.meta.copy()
            out_meta.update({
                "dtype": "float32",
                "count": 1
            })
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(ndwi.astype(np.float32), 1)
                
        print(f"Successfully computed NDWI to {output_path}")

    except Exception as e:
        print(f"Error computing NDWI: {e}")
