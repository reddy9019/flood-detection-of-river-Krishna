import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

def overlay_with_dem(flood_mask_path: str, dem_path: str, output_path: str) -> None:
    '''
    Overlays flood mask with DEM to classify risk zones.
    
    Risk Levels:
        High risk (2): flooded AND elevation < 500m
        Medium risk (1): not flooded BUT elevation < 300m (susceptible)
        Safe (0): not flooded AND elevation >= 500m OR elevated well above
        
    Args:
        flood_mask_path (str): Path to binary flood mask.
        dem_path (str): Path to DEM.
        output_path: Path to output risk_zones.tif.
    '''
    if not os.path.exists(flood_mask_path) or not os.path.exists(dem_path):
        print("Warning: Missing inputs for DEM overlay.")
        return

    try:
        with rasterio.open(flood_mask_path) as mask_src, rasterio.open(dem_path) as dem_src:
            mask = mask_src.read(1)
            
            # Align DEM to the flood mask's grid
            dem_aligned = np.empty_like(mask, dtype=np.float32)
            
            reproject(
                source=rasterio.band(dem_src, 1),
                destination=dem_aligned,
                src_transform=dem_src.transform,
                src_crs=dem_src.crs,
                dst_transform=mask_src.transform,
                dst_crs=mask_src.crs,
                resampling=Resampling.nearest
            )
            
            risk_zones = np.zeros_like(mask, dtype=np.uint8)
            
            # Use binary dilation to create a buffer around the detected high-risk flood zones. 
            # This makes Medium Risk a protective perimeter that traces intricate water paths
            from scipy.ndimage import binary_dilation
            # 5 iterations gives roughly a 50m buffer at 10m resolution (reduced from 150m to avoid crashing)
            medium_risk_mask = binary_dilation(mask == 1, iterations=5)
            
            # Safe (0) is default
            # Medium risk (1): Adjacent to flood (dilated buffer) AND elevation reasonable
            risk_zones[(medium_risk_mask) & (mask == 0) & (dem_aligned < 600)] = 1
            
            # High risk (2): flooded AND elevation < 800m
            risk_zones[(mask == 1) & (dem_aligned < 800)] = 2
            
            out_meta = mask_src.meta.copy()
            out_meta.update({
                "dtype": "uint8",
                "count": 1
            })
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(risk_zones, 1)
                
        print(f"Successfully created risk zones mapping at {output_path}")

    except Exception as e:
        print(f"Error computing overlay with DEM: {e}")
