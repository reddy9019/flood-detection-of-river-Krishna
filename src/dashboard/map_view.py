import folium
import geopandas as gpd

def create_folium_map(geojson_data: gpd.GeoDataFrame, center: list, zoom: int) -> folium.Map:
    '''
    Creates a premium folium map with dark tiles and a glassmorphism legend.
    '''
    m = folium.Map(location=center, zoom_start=zoom)
    
    if geojson_data is not None and not geojson_data.empty:
        style_function = lambda feature: {
            'fillColor': feature['properties'].get('fill_color', '#808080'),
            'color': 'none' if feature['properties'].get('risk_level', 0) == 0 else 'white', 
            'weight': 0.5 if feature['properties'].get('risk_level', 0) != 0 else 0,
            'fillOpacity': 0.8 if feature['properties'].get('risk_level', 0) > 0 else 0.1
        }
        
        folium.GeoJson(
            geojson_data,
            name="Flood Risk Zones",
            style_function=style_function,
            tooltip=folium.features.GeoJsonTooltip(
                fields=['risk_label', 'area_km2'],
                aliases=['Risk Level:', 'Area (km²):'],
                labels=True,
                sticky=True,
                style="background-color: rgba(12, 18, 29, 0.9); color: white; border: 1px solid rgba(255,255,255,0.2); border-radius: 5px; font-family: Inter, sans-serif;"
            )
        ).add_to(m)
        
    folium.LayerControl().add_to(m)
    
    # Custom HTML Legend (Classic style)
    legend_html = '''
     <div style="position: fixed; 
     bottom: 30px; left: 30px; width: 180px; z-index:9999; 
     background: white; border: 2px solid grey;
     padding: 10px; color: black; font-family: Arial, sans-serif;
     box-shadow: 2px 2px 5px rgba(0,0,0,0.3);">
     <b style="font-size: 14px; display: block; margin-bottom: 5px;">Flood Risk Legend</b>
     <div style="display: flex; align-items: center; margin-bottom: 4px;">
        <i style="background:#FF0000; width:15px; height:15px; display: inline-block; margin-right:8px;"></i> High Risk (Flooded)
     </div>
     <div style="display: flex; align-items: center; margin-bottom: 4px;">
        <i style="background:#FFFF00; width:15px; height:15px; display: inline-block; margin-right:8px;"></i> Medium Risk
     </div>
     <div style="display: flex; align-items: center;">
        <i style="background:#00FF00; width:15px; height:15px; display: inline-block; margin-right:8px;"></i> Safe Zone
     </div>
     </div>
     '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Add minimap
    from folium.plugins import MiniMap
    minimap = MiniMap(toggle_display=True, position='bottomright')
    m.add_child(minimap)
    
    return m
