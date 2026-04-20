import os
import rasterio
import rasterio.mask
from shapely.geometry import box
import geopandas as gpd

def clip_to_basin(input_path: str, output_path: str, bbox: list) -> None:
    '''
    Clips a raster file to a specific bounding box.
    
    Args:
        input_path (str): Path to the input raster to be clipped.
        output_path (str): File path for the output clipped raster.
        bbox (list): Bounding box list [minx, miny, maxx, maxy].
    '''
    if not os.path.exists(input_path):
        print(f"Warning: Input raster {input_path} does not exist.")
        return

    try:
        minx, miny, maxx, maxy = bbox
        bbox_geom = box(minx, miny, maxx, maxy)
        
        # We need to create a GeoDataFrame to ensure CRS is correct if needed,
        # but rasterio.mask works directly with shapely geometries.
        geo_json = [bbox_geom.__geo_interface__]
        
        with rasterio.open(input_path) as src:
            out_image, out_transform = rasterio.mask.mask(src, geo_json, crop=True)
            out_meta = src.meta.copy()
            
            out_meta.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform
            })
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(out_image)
                
        print(f"Successfully clipped raster to {output_path}")
        
    except Exception as e:
        print(f"Error clipping raster: {e}")
