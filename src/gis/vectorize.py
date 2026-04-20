import os
import rasterio
import rasterio.features
import geopandas as gpd
from shapely.geometry import shape

def raster_to_vector(raster_path: str, output_geojson: str) -> None:
    '''
    Converts risk zone raster to a simplified GeoJSON vector file.
    
    Args:
        raster_path (str): Input path to risk_zones.tif
        output_geojson (str): Output string for GeoJSON file.
    '''
    if not os.path.exists(raster_path):
        print(f"Warning: Risk raster {raster_path} missing for vectorize.")
        return

    try:
        with rasterio.open(raster_path) as src:
            image = src.read(1)
            
            # Only vectorize risk zones 1 (Medium) and 2 (High) to save space and prevent socket crashes.
            # Safe areas (0) are inherently the uncolored background, so they don't need a 1GB polygon.
            mask = image > 0
            
            # Extract features
            results = (
                {'properties': {'risk_level': int(v)}, 'geometry': s}
                for i, (s, v) 
                in enumerate(
                    rasterio.features.shapes(image, mask=mask, transform=src.transform)
                )
            )
            
            geoms = []
            risk_levels = []
            
            for res in results:
                geom = shape(res['geometry'])
                geoms.append(geom)
                risk_levels.append(res['properties']['risk_level'])

        if not geoms:
            print("No risk zones to vectorize. Saving empty GeoDataFrame.")
            gdf = gpd.GeoDataFrame(columns=['geometry', 'risk_level', 'area_km2', 'risk_label', 'fill_color'], crs=src.crs)
            os.makedirs(os.path.dirname(output_geojson), exist_ok=True)
            gdf.to_file(output_geojson, driver='GeoJSON')
            return

        gdf = gpd.GeoDataFrame(geometry=geoms, crs=src.crs)
        gdf['risk_level'] = risk_levels
        
        # Calculate area in km2
        gdf_projected = gdf.to_crs(epsg=3857)
        gdf['area_km2'] = (gdf_projected.area / 1e6).round(4)
        
        # Filter out tiny noise polygons (less than 0.01 km2)
        # This drastically cuts down on the JSON file size so the dashboard doesn't hang.
        gdf = gdf[gdf['area_km2'] > 0.01].copy()

        # Add labels and colors based on Risk Level (Red, Yellow, Green)
        def get_label(x):
            if x == 2: return "High Risk (Flooded)"
            if x == 1: return "Medium Risk"
            return "Safe Zone"
            
        def get_color(x):
            if x == 2: return "#FF0000" # Red
            if x == 1: return "#FFFF00" # Yellow
            return "#00FF00"            # Green
            
        gdf['risk_label'] = gdf['risk_level'].apply(get_label)
        gdf['fill_color'] = gdf['risk_level'].apply(get_color)

        # Smooth out pixel paths. 0.005 is ideal for retaining visual bounds 
        # while dropping the geometry file size to < 10MB so Streamlit and Folium load instantly
        gdf['geometry'] = gdf['geometry'].simplify(tolerance=0.005)

        os.makedirs(os.path.dirname(output_geojson), exist_ok=True)
        gdf.to_file(output_geojson, driver='GeoJSON')
        
        print(f"Successfully vectorized risk zones to {output_geojson}")

    except Exception as e:
        print(f"Error vectorizing raster: {e}")
