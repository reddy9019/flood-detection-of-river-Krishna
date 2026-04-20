import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
import numpy as np
import os

def generate_synthetic_flood_data(scenario: str, rainfall_lvl: str) -> gpd.GeoDataFrame:
    '''
    Generates a reactive synthetic GeoDataFrame for the Krishna Basin.
    Adjusts clusters and risk based on selection.
    '''
    geoms = []
    levels = []
    labels = []
    areas = []
    colors = []
    
    # Base river coordinates
    base_lon = 75.3
    base_lat = 15.8
    
    # Deterministic seeds based on scenario for consistency
    seed_map = {"July 2019 (Pre-flood)": 10, "August 2019 (Flood)": 42}
    np.random.seed(seed_map.get(scenario, 42))
    
    # Scale factor for flood extent
    scale = 1.0
    if scenario == "August 2019 (Flood)":
        scale = 1.5 if rainfall_lvl == "Heavy Rainfall" else 1.2
    else:
        scale = 0.4 # Pre-flood baseline
        
    num_polygons = int(50 * (scale if scenario != "July 2019 (Pre-flood)" else 1))
    
    for _ in range(num_polygons):
        lon_shift = np.random.uniform(-0.5 * scale, 0.5 * scale)
        lat_shift = np.random.uniform(-0.5 * scale, 0.5 * scale)
        
        center_lon = base_lon + lon_shift
        center_lat = base_lat + lat_shift
        
        # Polygon size increases with scale
        size_w = np.random.uniform(0.01, 0.05) * scale
        size_h = np.random.uniform(0.01, 0.05) * scale
        
        poly = Polygon([
            (center_lon - size_w, center_lat - size_h),
            (center_lon + size_w, center_lat - size_h),
            (center_lon + size_w, center_lat + size_h),
            (center_lon - size_w, center_lat + size_h)
        ])
        
        # Center proximity rule for risk
        distance = np.sqrt(lon_shift**2 + lat_shift**2)
        
        thresh_high = 0.2 * scale
        thresh_med = 0.4 * scale
        
        if distance < thresh_high:
            risk = 2
            lbl = "High Risk"
            col = "#FF3333"
        elif distance < thresh_med:
            risk = 1
            lbl = "Medium Risk"
            col = "#FFB300"
        else:
            risk = 0
            lbl = "Safe Zone"
            col = "#33CC66"
            
        geoms.append(poly)
        levels.append(risk)
        labels.append(lbl)
        colors.append(col)
        areas.append(poly.area * 111 * 111)

    gdf = gpd.GeoDataFrame({
        'risk_level': levels,
        'risk_label': labels,
        'area_km2': areas,
        'fill_color': colors
    }, geometry=geoms, crs="EPSG:4326")
    
    return gdf

def load_or_create_demo_geojson(scenario: str, rainfall: str):
    '''Generates demo GeoJSON on the fly to support reactivity.'''
    return generate_synthetic_flood_data(scenario, rainfall)

def generate_synthetic_statistics(scenario: str, rainfall: str) -> dict:
    '''
    Returns synthetic statistics dictionary matched to scenario.
    '''
    if scenario == "July 2019 (Pre-flood)":
        return {
            'total_flooded_area_km2': 12.4,
            'medium_risk_area_km2': 45.1,
            'safe_area_km2': 2942.5,
            'percentage_flooded': 0.4,
            'max_elevation_affected': 240,
            'min_elevation_affected': 210,
            'estimated_population_at_risk': 1200
        }
    
    mult = 1.8 if rainfall == "Heavy Rainfall" else 1.0
    return {
        'total_flooded_area_km2': round(128.4 * mult, 1),
        'medium_risk_area_km2': round(245.7 * mult, 1),
        'safe_area_km2': round(3000 - (128.4 + 245.7) * mult, 1),
        'percentage_flooded': round(12.3 * mult, 1),
        'max_elevation_affected': 487 if mult > 1 else 410,
        'min_elevation_affected': 201,
        'estimated_population_at_risk': int(38520 * mult)
    }

def generate_synthetic_rainfall() -> pd.DataFrame:
    '''
    Returns DataFrame with daily rainfall values for July and August 2019.
    July: 5-20mm/day. Aug: spike to 80-150mm/day.
    '''
    dates = pd.date_range(start='2019-07-01', end='2019-08-31')
    rainfall = []
    
    np.random.seed(42)
    for d in dates:
        if d.month == 7:
            rainfall.append(np.random.uniform(5, 20))
        else: # August
            if 5 <= d.day <= 10:
                rainfall.append(np.random.uniform(80, 150))
            else:
                rainfall.append(np.random.uniform(10, 40))
                
    df = pd.DataFrame({'Date': dates, 'Rainfall_mm': rainfall})
    return df
