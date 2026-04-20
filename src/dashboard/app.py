import streamlit as st
from streamlit_folium import st_folium
import yaml
import os
import sys
import io
import pandas as pd
import geopandas as gpd

# Ensure the root directory is in the python path for imports to work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.dashboard.demo_data import load_or_create_demo_geojson, generate_synthetic_statistics, generate_synthetic_rainfall
from src.dashboard.map_view import create_folium_map
from src.dashboard.charts import plot_rainfall_chart, plot_elevation_profile, plot_area_bar_chart, plot_model_comparison
from src.dashboard.alerts import get_alert_level
from src.gis.statistics import compute_flood_statistics
from src.features.rainfall_analysis import process_all_rainfall_files

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Flood Inundation Dashboard — Krishna Basin",
    layout="wide",
    page_icon="🌊"
)

def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Outfit:wght@400;600;800&display=swap');

        /* Main app background */
        .stApp {
            background-color: #0c121d;
            color: #e0e6ed;
            font-family: 'Inter', sans-serif;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(14, 25, 45, 0.95) 0%, rgba(10, 18, 30, 0.98) 100%);
            backdrop-filter: blur(20px);
            border-right: 1px solid rgba(0, 212, 255, 0.1);
        }

        /* Sidebar Glassmorphism Widgets */
        div[data-testid="stSelectbox"], div[data-testid="stCheckbox"] {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 10px;
            padding: 5px;
            margin-bottom: 10px;
        }

        /* Sidebar Title */
        .sidebar-title {
            font-family: 'Outfit', sans-serif;
            font-size: 1.6rem;
            font-weight: 800;
            background: linear-gradient(90deg, #00d4ff, #0080ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 5px;
        }
        .sidebar-subtitle {
            font-size: 0.75rem;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 2px;
            margin-bottom: 25px;
        }

        /* Headers */
        h1, h2, h3, .stHeader {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            color: #ffffff;
        }

        /* Metrics */
        div[data-testid="stMetricValue"] {
            font-family: 'Outfit', sans-serif;
            font-size: 2.2rem;
            font-weight: 800;
            color: #00d4ff;
        }
        div[data-testid="stMetricLabel"] {
            font-family: 'Inter', sans-serif;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #94a3b8;
        }

        /* Cards / Containers */
        .st-emotion-cache-1r6slb0 {
            background-color: #1a2233;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid rgba(255, 255, 255, 0.05);
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }

        /* Custom Stat Card Class */
        .stat-card {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 24px;
            transition: transform 0.2s ease, border 0.2s ease;
        }
        .stat-card:hover {
            transform: translateY(-5px);
            border: 1px solid rgba(0, 212, 255, 0.3);
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
            background-color: transparent;
        }
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            background-color: transparent;
            border: none;
            color: #94a3b8;
            font-family: 'Inter', sans-serif;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            color: #00d4ff !important;
            border-bottom: 2px solid #00d4ff !important;
        }

        /* Buttons */
        .stButton>button {
            border-radius: 8px;
            background: linear-gradient(135deg, #00d4ff 0%, #0080ff 100%);
            color: white;
            border: none;
            font-weight: 600;
            padding: 10px 24px;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            box-shadow: 0 0 20px rgba(0, 212, 255, 0.4);
            transform: scale(1.02);
        }
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# Load Config
def load_config():
    if os.path.exists("config.yaml"):
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    return {}

config = load_config()

# --- SIDEBAR (Input Panel) ---
with st.sidebar:
    st.markdown('<div class="sidebar-title">🌊 KRISHNA AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">Control Center v2.0</div>', unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### 🛠 Configuration")
    demo_mode = st.checkbox("Enable Demo Mode", value=False, help="Uses pre-generated synthetic data for demonstration if real satellite files are missing.")
    
    # Use Container for parameter grouping
    with st.container():
        st.markdown("### 📍 Scenario Analysis")
        scenario = st.selectbox(
            "Target Period", 
            ["July 2019 (Pre-flood)", "August 2019 (Flood)"],
            index=1 if "August" in st.session_state.get('last_scenario', "August") else 0,
            help="Select the specific time window for flood analysis."
        )
        
        rainfall = st.selectbox(
            "Rainfall Intensity", 
            ["Normal Rainfall", "Heavy Rainfall"],
            index=1 if "Heavy" in st.session_state.get('last_rainfall', "Normal") else 0,
            help="Simulate impacts based on precipitation levels."
        )

    st.divider()
    
    # Detect scenario change to clear cache
    if 'last_scenario' not in st.session_state:
        st.session_state.last_scenario = scenario
    if 'last_rainfall' not in st.session_state:
        st.session_state.last_rainfall = rainfall

    if st.session_state.last_scenario != scenario or st.session_state.last_rainfall != rainfall:
        st.session_state.geojson_data = gpd.GeoDataFrame()
        st.session_state.stats = {}
        st.session_state.last_scenario = scenario
        st.session_state.last_rainfall = rainfall

    generate_btn = st.button("Generate Flood Map", use_container_width=True)
    
    if st.button("🔄 Reset Global Session", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    with st.expander("ℹ INTELLIGENCE NOTES", expanded=False):
        st.markdown("""
        **Operational Core**  
        *Krishna Basin Decision Support*
        
        This portal fuses:
        - 🛰 **Sentinel-1 SAR** (Radar)
        - ⛰ **SRTM 30m** (Terrain)
        - 🌧 **GPM IMERG** (Rainfall)
        
        Powered by **U-Net Segmentation** and topological risk overlay.
        """)

# --- MAIN LOGIC ---
# Use Session State to persist data between tab switches and interactions
if 'geojson_data' not in st.session_state:
    st.session_state.geojson_data = gpd.GeoDataFrame()
if 'stats' not in st.session_state:
    st.session_state.stats = {}
if 'rainfall_df' not in st.session_state:
    st.session_state.rainfall_df = pd.DataFrame()

if generate_btn:
    with st.spinner("Processing satellite and rainfall data..."):
        if demo_mode:
            st.session_state.geojson_data = load_or_create_demo_geojson(scenario, rainfall)
            st.session_state.stats = generate_synthetic_statistics(scenario, rainfall)
            st.session_state.rainfall_df = generate_synthetic_rainfall()
        else:
            # Load from config paths instead of demo
            try:
                # Dynamic file path based on scenario
                scenario_suffix = "july" if "July" in scenario else "august"
                geojson_path = config.get('paths', {}).get(f'flood_geojson_{scenario_suffix}', f'outputs/flood_zones_{scenario_suffix}.geojson')
                
                dem_path = config.get('paths', {}).get('dem', 'data/raw/dem/srtm_belagavi.tif')
                rainfall_dir = config.get('paths', {}).get('rainfall', 'data/raw/rainfall/')
                
                if os.path.exists(geojson_path):
                    st.session_state.geojson_data = gpd.read_file(geojson_path)
                else:
                    st.warning(f"Scenario-specific data not found for {scenario}. Please ensure the pipeline has been run for this scenario.")
                    st.session_state.geojson_data = gpd.GeoDataFrame()

                
                st.session_state.stats = compute_flood_statistics(geojson_path, dem_path, rainfall_dir)
                
                # --- REAL RAINFALL PROCESSING ---
                st.session_state.rainfall_df = process_all_rainfall_files(rainfall_dir)
                if st.session_state.rainfall_df.empty:
                    st.session_state.rainfall_df = generate_synthetic_rainfall() # Fallback
                    
            except Exception as e:
                st.error(f"Error loading real data: {e}. Falling back to demo data.")
                st.session_state.geojson_data = load_or_create_demo_geojson(scenario, rainfall)
                st.session_state.stats = generate_synthetic_statistics(scenario, rainfall)
                st.session_state.rainfall_df = generate_synthetic_rainfall()

# Local aliases for cleaner code below
geojson_data = st.session_state.geojson_data
stats = st.session_state.stats
rainfall_df = st.session_state.rainfall_df

# --- MAIN LAYOUT ---
st.markdown(f"<h1>🌊 Flood Intelligence Command Center</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #94a3b8; font-size: 1.1rem;'>Krishna Basin Flood Mapping & Risk Assessment Platform</p>", unsafe_allow_html=True)

# Status indicators
badge_html = """
<div style="display: flex; gap: 10px; margin-bottom: 20px;">
    <span style="background: rgba(0, 212, 255, 0.1); color: #00d4ff; padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; border: 1px solid rgba(0, 212, 255, 0.2);">🛰 SENTINEL-1 ACTIVE</span>
    <span style="background: rgba(51, 204, 102, 0.1); color: #33cc66; padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; border: 1px solid rgba(51, 204, 102, 0.2);">📡 SYSTEM ONLINE</span>
</div>
"""
st.markdown(badge_html, unsafe_allow_html=True)

col1, col2 = st.columns([7, 3])

# --- COLUMN 1: MAIN MAP ---
with col1:
    with st.container():
        st.markdown("### Interactive Flood Map")
        map_center = config.get('dashboard', {}).get('map_center', [15.8, 74.5])
        zoom_start = config.get('dashboard', {}).get('zoom_start', 9)
        
        m = create_folium_map(geojson_data, center=map_center, zoom=zoom_start)
        st_folium(
            m, 
            width=None, 
            height=550, 
            use_container_width=True,
            returned_objects=[],
            key="flood_map_main"
        )
        
        # Action Buttons
        dl_col1, dl_col2, dl_col3 = st.columns(3)
        with dl_col1:
            st.button("📸 Export Scene as PNG")
        with dl_col2:
            if not geojson_data.empty:
                geojson_str = geojson_data.to_json()
                st.download_button("💾 Download Layer (GeoJSON)", data=geojson_str, file_name="flood_zones.geojson", mime="application/json")
        with dl_col3:
            if stats:
                stats_csv = pd.DataFrame([stats]).to_csv(index=False)
                st.download_button("📊 Download Report (CSV)", data=stats_csv, file_name="flood_stats.csv", mime="text/csv")

# --- COLUMN 2: INTELLIGENCE & ALERTS ---
with col2:
    st.markdown("### 🔔 Alert Status")
    if stats:
        alert_type, messages = get_alert_level(scenario, rainfall)
        
        # Custom Alert Box
        alert_colors = {
            "critical": ("rgba(255, 51, 51, 0.1)", "#ff3333"),
            "warning": ("rgba(255, 179, 0, 0.1)", "#ffb300"),
            "safe": ("rgba(51, 204, 102, 0.1)", "#33cc66"),
            "info": ("rgba(0, 212, 255, 0.1)", "#00d4ff")
        }
        bg, fg = alert_colors.get(alert_type, alert_colors["info"])
        
        alert_html = f"""
        <div style="background: {bg}; border: 1px solid {fg}; padding: 15px; border-radius: 10px; margin-bottom: 25px;">
            <h4 style="color: {fg}; margin-top: 0;">{alert_type.upper()} ANALYSIS</h4>
            <ul style="color: #e0e6ed; margin-bottom: 0; padding-left: 20px;">
                {''.join([f'<li>{msg}</li>' for msg in messages])}
            </ul>
        </div>
        """
        st.markdown(alert_html, unsafe_allow_html=True)
    else:
        st.info("Awaiting analysis. Click 'Generate Flood Map' to view alerts.")

    st.markdown("### 📈 Key Impact Metrics")
    if stats:
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Flooded Area", f"{stats.get('total_flooded_area_km2', 0)} km²")
            st.metric("% Area Impacted", f"{stats.get('percentage_flooded', 0)}%")
        with m2:
            st.metric("Population at Risk", f"{stats.get('estimated_population_at_risk', 0):,}")
            st.metric("Max Elevation", f"{stats.get('max_elevation_affected', 0)}m")
        
        # Visualization
        st.plotly_chart(plot_area_bar_chart(stats), use_container_width=True)

    st.markdown("---")
    st.markdown("### 🏷 Legend")
    st.markdown("""
    🔴 **High Risk**: Flooded (Elevation < 1100m).  
    🟡 **Medium Risk**: Elevation < 800m (Susceptible).  
    🟢 **Safe Zone**: Satellite background visible.
    """)

# --- BOTTOM SECTION: TABS ---
st.markdown("---")
tab1, tab2, tab3, tab4 = st.tabs(["Flood Extent Map", "Rainfall Chart", "Elevation Profile", "Model Performance"])

with tab1:
    st.markdown("#### Matplotlib Static View")
    if not geojson_data.empty:
        st.info("Static overview of the detected flood zones and risk levels (Matplotlib View).")
        import matplotlib.pyplot as plt
        import contextily as ctx
        
        # Reproject to Web Mercator (EPSG:3857) to accurately align with contextily basemaps
        gdf_3857 = geojson_data.to_crs(epsg=3857)
        
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150) # Higher DPI for sharpness
        
        # Plot with different opacities so Safe Zone doesn't block satellite imagery
        safe_zones = gdf_3857[gdf_3857['risk_level'] == 0]
        risk_zones = gdf_3857[gdf_3857['risk_level'] > 0]
        
        if not safe_zones.empty:
            safe_zones.plot(color=safe_zones['fill_color'], ax=ax, alpha=0.15, edgecolor='none')
        if not risk_zones.empty:
            risk_zones.plot(color=risk_zones['fill_color'], ax=ax, alpha=0.85, edgecolor='none')
        
        try:
            # Add the exact satellite background 
            ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)
            ax.set_axis_off() 
        except Exception as e:
            st.warning(f"Could not load satellite basemap: {e}")
        
        # Manual legend to ensure correctness
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='High Risk (Flooded)', markerfacecolor='#FF0000', markersize=12),
            Line2D([0], [0], marker='o', color='w', label='Medium Risk', markerfacecolor='#FFFF00', markersize=12),
            Line2D([0], [0], marker='o', color='w', label='Safe Zone (No Flood)', markerfacecolor='#00FF00', markersize=12)
        ]
        if not risk_zones.empty:
            ax.legend(handles=legend_elements, loc='upper right', frameon=True, facecolor='#1a2233', labelcolor='white')
        else:
            ax.text(0.5, 0.5, "No Flood Zones Detected", transform=ax.transAxes, ha='center', color='white', fontsize=12)

        
        ax.set_title("Static Vector Plot of Risk Zones")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        st.pyplot(fig)
    else:
        if scenario and "July" in scenario:
            st.success("✅ **Baseline Stable:** No active flood hazard zones detected during the July Pre-Flood baseline period.")
        else:
            st.warning("No flood data currently loaded in this session. Click 'Generate Flood Map' to view the analysis.")

with tab2:
    if not rainfall_df.empty:
        st.plotly_chart(plot_rainfall_chart(rainfall_df), use_container_width=True)
    else:
        st.write("No rainfall data generated.")

with tab3:
    st.plotly_chart(plot_elevation_profile(), use_container_width=True)

with tab4:
    st.subheader("Validation Metrics: Classical vs U-Net")
    st.plotly_chart(plot_model_comparison(), use_container_width=True)
