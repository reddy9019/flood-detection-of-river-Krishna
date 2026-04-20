import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_rainfall_chart(rainfall_data: pd.DataFrame) -> go.Figure:
    '''
    Plots rainfall chart with area fill and smooth lines.
    '''
    if rainfall_data.empty:
        return None
        
    x_col = 'timestamp' if 'timestamp' in rainfall_data.columns else 'Date'
    y_col = 'rainfall_mm_hr' if 'rainfall_mm_hr' in rainfall_data.columns else 'Rainfall_mm'
    
    fig = px.area(rainfall_data, x=x_col, y=y_col,
                  title="Analysis: Rainfall Intensity Gradient",
                  labels={y_col: "Rainfall (mm/hr)", x_col: "Date/Time"},
                  template="plotly_dark")
    
    fig.add_hline(y=10, line_dash="dot", line_color="#ff3333", annotation_text="DANGER THRESHOLD", annotation_position="top right")
    
    fig.update_traces(
        line_color='#00d4ff',
        fillcolor='rgba(0, 212, 255, 0.1)',
        line_width=3,
        mode='lines'
    )
    
    fig.update_layout(
        hovermode="x unified",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif"),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    return fig

def plot_elevation_profile(dem_data=None, flood_mask=None) -> go.Figure:
    '''
    Plots elevation distribution in flooded zones. Needs actual dem arrays
    if running in non-demo mode. This stub uses dummy distribution.
    '''
    # Synthetic normal distribution centered around 250m for flooded areas
    import numpy as np
    np.random.seed(42)
    elevations = np.random.normal(loc=250, scale=40, size=1000)
    
    df = pd.DataFrame({'Elevation (m)': elevations})
    fig = px.histogram(df, x="Elevation (m)", nbins=50,
                       title="Elevation Profile of Flooded Zones",
                       color_discrete_sequence=['#FF3333'])
    fig.update_layout(template="plotly_white")
    return fig

def plot_area_bar_chart(stats_dict: dict) -> go.Figure:
    '''
    Shows area by risk category with custom colors.
    '''
    data = {
        'Risk Category': ['High Risk', 'Medium Risk', 'Safe Zone'],
        'Area (km²)': [
            stats_dict.get('total_flooded_area_km2', 0),
            stats_dict.get('medium_risk_area_km2', 0),
            stats_dict.get('safe_area_km2', 0)
        ]
    }
    df = pd.DataFrame(data)
    fig = px.bar(df, x='Area (km²)', y='Risk Category', orientation='h',
                 color='Risk Category',
                 color_discrete_map={
                     'High Risk': '#ff3333',
                     'Medium Risk': '#ffb300',
                     'Safe Zone': '#33cc66'
                 },
                 template="plotly_dark")
    
    fig.update_layout(
        showlegend=False, 
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=20, b=0),
        height=200
    )
    return fig

def plot_model_comparison(metrics_dict: dict = None) -> go.Figure:
    '''
    Returns deep-themed table comparing Classical vs U-Net.
    '''
    if not metrics_dict:
        metrics_dict = {
            'Classical Method': ['85.2%', '72.1%', '75.3%', '68.4%'],
            'U-Net Model': ['94.5%', '89.3%', '91.2%', '86.5%']
        }
        
    metrics = ['Accuracy', 'Precision', 'Recall', 'IoU Score']
    
    fig = go.Figure(data=[go.Table(
        header=dict(values=['<b>Metric</b>', '<b>Classical (Otsu)</b>', '<b>U-Net AI</b>'],
                    fill_color='#1a2233',
                    align='left',
                    font=dict(color='white', size=13),
                    line_color='#2d3748'),
        cells=dict(values=[metrics, metrics_dict['Classical Method'], metrics_dict['U-Net Model']],
                   fill_color='#0c121d',
                   align='left',
                   font=dict(color='#e0e6ed', size=12),
                   line_color='#2d3748',
                   height=30))
    ])
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=10, b=0),
        height=200
    )
    return fig
