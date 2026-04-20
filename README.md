# Flood Inundation Mapping and Risk Assessment
It serves as a decision-support dashboard for the Krishna Basin (Belagavi region), detecting flooded areas using Sentinel-1 SAR satellite imagery and displaying the results on a Streamlit dashboard.

### Rainfall Data Download
To fetch the real rainfall data for the 2019 flood event:
1. Ensure you have an account at [urs.earthdata.nasa.gov](https://urs.earthdata.nasa.gov/).
2. Run the downloader script:
   ```bash
   python src/data/download_rainfall.py
   ```
3. Enter your credentials when prompted. The files will be saved to `data/raw/rainfall/`.

## Architecture

```
[Sentinel-1 SAR Data & DEM] 
         |
         v
[Preprocessing Module (Mosaic, Clip, Reproject)]
         |
         v
[Feature Extraction & Flood Detection]
    |--> Classical Thresholding
    |--> U-Net Deep Learning Model
         |
         v
[GIS Integration (Overlay, Vectorize, Statistics)]
         |
         v
[Streamlit Interactive Dashboard]
```

## Prerequisites
- **Python 3.11** (Highly Recommended). Please note: the specific versions of `tensorflow` and `rasterio` used in this project **do not** currently support cutting-edge Python versions (3.12+) out of the box due to strict C++ build dependencies.
- QGIS 3.x (optional, for verification of geospatial outputs)

## Installation Steps

### Windows - Automated Setup (Recommended)
If you are on Windows, we have provided an automated script that creates a virtual environment, bypasses PowerShell execution restrictions, and installs all dependencies securely.
1. Clone the repository to your local machine.
2. Run the `install.bat` file. You can either double-click it in the file explorer, or run it via your terminal:
   ```cmd
   .\install.bat
   ```
3. Whenever you want to run the project in a new terminal session, activate the environment using the classic Command Prompt script:
   ```cmd
   cmd /c "venv\Scripts\activate.bat"
   ```
   *(Note: Depending on your system's group policies, running the standard PowerShell `.ps1` activation scripts might be blocked or throw an error. Using `activate.bat` completely avoids this issue).*

### Manual Setup (Linux/macOS)
1. Clone this repository to your local machine.
2. Create and activate a Python 3.11 virtual environment:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```
3. Install the python dependencies:
   ```bash
   pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   ```

## Dataset Download Instructions
- **Sentinel-1 SAR Data:** [Copernicus Data Space](https://dataspace.copernicus.eu/browser/) -> GRD, IW mode, VV & VH, Belagavi region. Needs July (pre-flood) and August (flood) periods logic.
- **DEM:** [USGS EarthExplorer](https://earthexplorer.usgs.gov/) -> SRTM 1 Arc-Second Global for the Belagavi Region.
- **Rainfall:** [NASA EarthData](https://search.earthdata.nasa.gov/search) -> GPM IMERG Final Run.

## How to Run

### 1. Run the Data Pipeline

The central entry point for the project is `run_pipeline.py`. It orchestrates preprocessing, feature extraction, flood detection (classical and U-Net), and GIS integration.

To run the pipeline on real satellite data (requires raw data in `data/raw/`):
```bash
python run_pipeline.py
```

**Available Pipeline Arguments:**
- `--demo-mode`: Uses pre-generated synthetic data — ideal for a quick offline demo without needing heavy satellite imagery.
- `--skip-preprocess`: Skips the heavy geocoding and mosaicking steps (use if you've already preprocessed the data).
- `--skip-training`: Skips the U-Net model training step, using classical detection or existing model weights.

*Example - Running with real data but skipping training:*
```bash
python run_pipeline.py --skip-training
```

### 2. Launch the Interactive Dashboard

Once the pipeline has processed the data (or after running `--demo-mode`), you can deploy the interactive web dashboard to visualize the results:

```bash
streamlit run src/dashboard/app.py
```

This will launch a local Streamlit server. Open the provided URL in your web browser to interact with the map, toggle between Pre-flood and Flood scenarios, and view the risk assessment statistics.

## Screenshots

<p align="center">
  <i>(Screenshot coming soon)</i>
</p>



