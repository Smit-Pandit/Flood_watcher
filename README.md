# FloodWatch — AI Satellite Flood Extent & Exposure Monitor

An interactive geospatial web dashboard and FastAPI inference backend for satellite-based flood extent mapping and population exposure estimation, powered by **IBM-NASA Prithvi-EO-2.0** (`ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11`).

![FloodWatch Dashboard Preview](assets/dashboard-preview.png)
*FloodWatch dashboard showing an auto-geolocated GeoTIFF flood extent overlay, demographic impact metrics, and live run log.*

---

## Project Structure

```
Flood_watcher/
├── index.html                   # Main dashboard UI (Leaflet map, controls, impact HUD)
├── css/                         # Modular stylesheets
│   ├── main.css                 # Theme tokens, typography, contour motif
│   ├── layout.css               # Topbar and 3-column dashboard grid
│   ├── components.css           # Controls, upload dropzone, metric cards, run log
│   └── map.css                  # Leaflet map container, legend, scan overlay
├── js/                          # Modular frontend application
│   ├── config.js                # Preset basins (Assam, Bihar, Kerala) & app state
│   ├── map.js                   # Leaflet map, Esri imagery, coordinate tracker, polygons
│   ├── compare.js               # Before / after split-screen slider
│   ├── upload.js                # GeoTIFF / JPG upload, EXIF GPS parser, map overlay
│   ├── inference.js             # Backend API integration, HUD updates, offline fallback
│   └── app.js                   # Event bindings and initialization
├── backend/                     # FastAPI + TerraTorch geospatial backend
│   ├── main.py                  # FastAPI app (/health, /api/regions, /api/predict, /api/predict/upload)
│   ├── model.py                 # Prithvi-EO-2.0-300M-TL-Sen1Floods11 loader & fallback heuristics
│   ├── geo_utils.py             # GeoTIFF CRS reprojection, EXIF GPS, GeoJSON & impact metrics
│   ├── config.py                # Model paths, Hugging Face repo ID, preset basin metadata
│   ├── download_model.py        # Downloads weights, config & sample GeoTIFFs from Hugging Face
│   ├── requirements.txt         # Python dependencies
│   └── README.md                # Backend setup and API reference
├── assets/                      # Static assets & sample documentation
│   ├── dashboard-preview.png    # Dashboard preview screenshot
│   └── README.md
├── Spain_7370579_S1Hand.tif     # Sample Sentinel-1 SAR GeoTIFF (2-band, EPSG:4326)
├── PROJECT_REPORT.md            # Technical project report
└── LICENSE                      # Apache-2.0 License
```

---

## Features

1. **Prithvi-EO-2.0 Flood Segmentation (Sentinel-2 GeoTIFFs):**
   - Runs IBM-NASA's fine-tuned `Prithvi-EO-2.0-300M-TL-Sen1Floods11` UperNet model via `terratorch` and PyTorch (CUDA or CPU) on 6-, 12-, or 13-band Sentinel-2 GeoTIFFs with tiled `512x512` inference.
2. **Automatic Geolocation & WGS84 GeoJSON Export:**
   - Extracts bounds from GeoTIFF geotransforms (`rasterio` + CRS reprojection to EPSG:4326), falls back to JPEG EXIF GPS tags or map center coordinates, and vectorizes water masks into WGS84 GeoJSON polygons.
3. **Interactive Satellite Basemap & Monitoring Sites:**
   - Esri World Imagery + boundaries/labels with live cursor Lat/Lon tracking and presets for **Assam (Brahmaputra Basin)**, **Bihar (Kosi River)**, and **Kerala (Periyar Basin)**.
4. **Demographic Exposure Estimation:**
   - Computes flooded area ($\text{km}^2$), severity tier, model confidence, estimated population exposed, evacuation priority, and settlement count with an adjustable settlement density slider.
5. **Transparent Fallbacks:**
   - Clearly labels inference provenance in the API response and UI run log (`Prithvi-EO-2.0-300M-TL-Sen1Floods11`, Sentinel-1 low-backscatter candidate heuristic, reference mask identification, or demonstration spatial fallback).

---

## Getting Started

### 1. Create Virtual Environment & Install Dependencies
Python 3.11–3.13 is recommended.

```bash
# From the repository root
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install PyTorch (with CUDA if using an NVIDIA GPU, e.g. CUDA 12.8) and project dependencies:

```bash
# Optional CUDA PyTorch (recommended for GPU inference)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install backend + TerraTorch dependencies
pip install -r backend/requirements.txt
```

### 2. Download Model Weights from Hugging Face
Download the official fine-tuned `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11` checkpoint (~1.28 GB), `config.yaml`, and official example Sentinel-2 GeoTIFFs:

```bash
python backend/download_model.py
```

Files are saved to `backend/models/prithvi_2_0_sen1floods11/` (git-ignored).

### 3. Start Backend & Frontend Servers

Start the FastAPI backend (port `8000`):

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

In a second terminal, serve the frontend static files (port `8080`):

```bash
python -m http.server 8080
```

Open **http://localhost:8080** in your browser (API docs at **http://localhost:8000/docs**).

---

## Testing with Sample GeoTIFFs

After running `python backend/download_model.py`, upload any of the official Sentinel-2 GeoTIFFs from `backend/models/prithvi_2_0_sen1floods11/examples/` (`India_900498_S2Hand.tif`, `Spain_7370579_S2Hand.tif`, `USA_430764_S2Hand.tif`) in the dashboard to run full Prithvi-EO-2.0 inference and auto-zoom to the scene's coordinates.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
