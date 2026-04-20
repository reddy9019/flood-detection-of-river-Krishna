import os
import glob
import rasterio
from rasterio.transform import from_gcps
from rasterio.warp import calculate_default_transform, reproject, Resampling

def geocode_s1_files(input_dir):
    """
    Finds raw Sentinel-1 TIFF files in the directory and uses their embedded 
    Ground Control Points (GCPs) to approximate an Affine transform, then warps 
    the images to EPSG:4326 so rasterio can natively process them.
    """
    tif_files = glob.glob(os.path.join(input_dir, "**", "*.tiff"), recursive=True)
    dst_crs = 'EPSG:4326'
    
    for fpath in tif_files:
        dir_name = os.path.dirname(fpath)
        base_name = os.path.basename(fpath).replace(".tiff", "_geocoded.tif")
        out_path = os.path.join(dir_name, base_name)
        
        print(f"Processing {base_name}...")
        try:
            with rasterio.open(fpath) as src:
                if not src.gcps or not src.gcps[0]:
                    print("  No GCPs found. Skipping.")
                    continue
                
                gcps, gcp_crs = src.gcps
                
                # Approximate the affine transform from the GCPs
                # Using rasterio's built in least-squares solver
                approx_transform = from_gcps(gcps)
                
                # Calculate the exact bounds and new transform for EPSG:4326
                transform, width, height = calculate_default_transform(
                    gcp_crs, dst_crs, src.width, src.height, *rasterio.transform.array_bounds(src.height, src.width, approx_transform)
                )
                
                # Update metadata for output
                kwargs = src.meta.copy()
                kwargs.update({
                    'crs': dst_crs,
                    'transform': transform,
                    'width': width,
                    'height': height,
                    'driver': 'GTiff'
                })
                
                with rasterio.open(out_path, 'w', **kwargs) as dst:
                    for i in range(1, src.count + 1):
                        reproject(
                            source=rasterio.band(src, i),
                            destination=rasterio.band(dst, i),
                            src_transform=approx_transform,
                            src_crs=gcp_crs,
                            dst_transform=transform,
                            dst_crs=dst_crs,
                            resampling=Resampling.nearest
                        )
            print("  Done.")
        except Exception as e:
            print(f"  Failed: {e}")

if __name__ == '__main__':
    print("Geocoding Pre-Flood...")
    geocode_s1_files("data/raw/pre_flood")
    print("Geocoding Flood...")
    geocode_s1_files("data/raw/flood")
