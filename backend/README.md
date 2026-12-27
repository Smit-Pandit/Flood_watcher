# FloodWatch AI Backend — Prithvi-EO-2.0 Engine

FastAPI backend powered by the **IBM-NASA Prithvi-EO-2.0** Sen1Floods11 segmentation model (`ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11`), generating WGS84 GeoJSON flood polygons and demographic exposure estimates.

---

## Setup & Installation

### 1. Create Virtual Environment
```bash
# From project root
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
# Install CUDA PyTorch first if you have an NVIDIA GPU (optional)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install FastAPI, geospatial libs, and TerraTorch
pip install -r backend/requirements.txt
```

### 3. Download Prithvi-EO-2.0 Sen1Floods11 Weights
```bash
python backend/download_model.py
```
This downloads `Prithvi-EO-V2-300M-TL-Sen1Floods11.pt` (~1.28 GB), `config.yaml`, and example Sentinel-2 GeoTIFFs into `backend/models/prithvi_2_0_sen1floods11/`.

---

## Running the FastAPI Server

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

- **Swagger UI:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

---

## API Endpoints

### `GET /health`
Returns server health, device (`cuda` or `cpu`), and whether `Prithvi-EO-2.0-300M-TL-Sen1Floods11` weights are loaded.

### `GET /api/regions`
Returns preset monitoring basins (`assam`, `bihar`, `kerala`) with `[min_lat, min_lon, max_lat, max_lon]` bounding boxes and default population density.

### `POST /api/predict`
Runs inference or demonstration fallback on a preset monitoring region.

```json
{
  "region": "assam",
  "date": "2026-08-14",
  "source": "sar",
  "mode": "single",
  "density": 398
}
```

### `POST /api/predict/upload`
Accepts multipart file uploads (`.tif`, `.tiff`, `.jpg`, `.jpeg`; `.png` is disabled):
- **6-, 12-, or 13-band Sentinel-2 GeoTIFFs:** Runs tiled `512x512` `Prithvi-EO-2.0-300M-TL-Sen1Floods11` inference on bands `[BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2]`.
- **2-band Sentinel-1 SAR GeoTIFFs / JPGs / Reference Masks:** Runs labelled fallback heuristics or reference mask parsing.
- **Geolocation priority:** GeoTIFF CRS reprojection (`EPSG:4326`) > EXIF GPS > user/map coordinates > regional default.
