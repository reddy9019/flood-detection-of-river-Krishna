import os
import glob
import rasterio
from rasterio.merge import merge

def create_mosaic(input_dir: str, output_path: str, crs: str = "EPSG:4326") -> None:
    '''
    Merges all .tif files in a directory into a single mosaic.
    
    Args:
        input_dir (str): Directory containing input .tif files.
        output_path (str): File path for the resulting merged .tif.
        crs (str): Target CRS (not strictly applied during merge, but documented).
    '''
    search_criteria = os.path.join(input_dir, "**", "*_geocoded.tif")
    tif_files = glob.glob(search_criteria, recursive=True)
    
    if not tif_files:
        print(f"Warning: No .tif files found in {input_dir}.")
        return

    src_files_to_mosaic = []
    try:
        for fp in tif_files:
            src = rasterio.open(fp)
            src_files_to_mosaic.append(src)
            
        mosaic, out_trans = merge(src_files_to_mosaic)
        
        # Copy metadata from the first file
        out_meta = src_files_to_mosaic[0].meta.copy()
        
        out_meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
        })
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(mosaic)
            
        print(f"Successfully created mosaic at {output_path}")
        
    except Exception as e:
        print(f"Error creating mosaic: {e}")
    finally:
        for src in src_files_to_mosaic:
            src.close()
