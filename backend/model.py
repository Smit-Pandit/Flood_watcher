from __future__ import annotations

"""FloodWatch Prithvi-EO-2.0 Sen1Floods11 inference and fallback classifiers."""

import logging
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

try:
    import torch
except ImportError:
    torch = None

from .config import DEVICE, MODEL_CHECKPOINT_FILE, MODEL_CONFIG_FILE, MODEL_DIR

logger = logging.getLogger("floodwatch.prithvi")
_S2_SCALE = 10_000.0
_NO_DATA = -9999.0
_NO_DATA_FLOAT = 0.0001
_TILE_SIZE = 512
_PRITHVI_BAND_ORDER = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
_S2_BAND_NAMES = ("B2", "B3", "B4", "B8A", "B11", "B12")


class Prithvi2FloodDetector:
    """Loads IBM-NASA Prithvi-EO-2.0-300M-TL-Sen1Floods11 when available, with safe fallbacks."""

    def __init__(self, device: str = DEVICE):
        self.device = device
        self.lightning_model = None
        self.is_loaded = False
        self.weights_loaded = False
        self.last_inference_method = "Not run"

        checkpoint = MODEL_DIR / MODEL_CHECKPOINT_FILE
        config_path = MODEL_DIR / MODEL_CONFIG_FILE

        if torch is None:
            self.model_status = "PyTorch not installed (fallback heuristics active)"
            logger.warning(self.model_status)
            return

        if not checkpoint.exists() or not config_path.exists():
            self.model_status = "Prithvi checkpoint is not installed"
            logger.warning(self.model_status)
            return

        try:
            self._load_prithvi_model(config_path, checkpoint)
        except Exception as exc:
            self.model_status = f"Prithvi load failed ({exc}); fallback heuristics active"
            logger.exception("Failed to load Prithvi-EO-2.0-300M-TL-Sen1Floods11")

    def _load_prithvi_model(self, config_path: Path, checkpoint_path: Path) -> None:
        from terratorch.cli_tools import LightningInferenceModel

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # Checkpoint already contains trained backbone + decoder weights; skip re-downloading base backbone.
        model_args = cfg.get("model", {}).get("init_args", {}).get("model_args", {})
        if "backbone_pretrained" in model_args:
            model_args["backbone_pretrained"] = False

        tmp_cfg_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False, encoding="utf-8"
            ) as tmp:
                yaml.safe_dump(cfg, tmp)
                tmp_cfg_path = Path(tmp.name)

            lm = LightningInferenceModel.from_config(str(tmp_cfg_path), str(checkpoint_path))
        finally:
            if tmp_cfg_path and tmp_cfg_path.exists():
                tmp_cfg_path.unlink(missing_ok=True)

        lm.model.eval()
        lm.model.to(self.device)
        self.lightning_model = lm
        self.is_loaded = True
        self.weights_loaded = True
        self.model_status = f"Prithvi-EO-2.0-300M-TL-Sen1Floods11 ({self.device})"
        logger.info("Loaded %s", self.model_status)

    def preprocess_sentinel_bands(self, bands_dict: Dict[str, np.ndarray]) -> Optional[Any]:
        if torch is None:
            return None
        stacked = np.stack(
            [np.clip(bands_dict[name] / _S2_SCALE, 0.0, 1.0) for name in _PRITHVI_BAND_ORDER], axis=0
        )
        return torch.from_numpy(stacked).unsqueeze(0).float().to(self.device)

    def _select_s2_prithvi_bands(
        self,
        data: np.ndarray,
        descriptions: Optional[Tuple[Optional[str], ...]] = None,
    ) -> Optional[np.ndarray]:
        count = data.shape[0]
        if count == 6:
            return data

        if descriptions:
            upper_desc = [str(d).upper().strip() if d else "" for d in descriptions]
            if all(b in upper_desc for b in _S2_BAND_NAMES):
                idx = [upper_desc.index(b) for b in _S2_BAND_NAMES]
                return data[idx]

        if count >= 13:
            # Standard 13-band Sentinel-2 L1C order (B1..B12 including B8A at index 8, B10 at index 10)
            return data[[1, 2, 3, 8, 11, 12]]

        if count == 12:
            # Standard 12-band Sentinel-2 L2A order (without B10)
            return data[[1, 2, 3, 8, 10, 11]]

        return None

    def _run_prithvi_6band(self, bands_6hw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Runs IBM-NASA Prithvi-EO-2.0 Sen1Floods11 tiled inference on (6, H, W) reflectance/DN array."""
        assert self.lightning_model is not None and torch is not None
        arr = bands_6hw.astype(np.float32).copy()
        invalid = ~np.isfinite(arr) | (arr == _NO_DATA)
        arr[invalid] = _NO_DATA_FLOAT

        valid_vals = arr[~invalid]
        if valid_vals.size > 0 and float(np.mean(valid_vals)) > 1.5:
            arr[~invalid] = arr[~invalid] / _S2_SCALE

        _, orig_h, orig_w = arr.shape
        pad_h = (_TILE_SIZE - (orig_h % _TILE_SIZE)) % _TILE_SIZE
        pad_w = (_TILE_SIZE - (orig_w % _TILE_SIZE)) % _TILE_SIZE
        if pad_h > 0 or pad_w > 0:
            arr = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

        padded_h, padded_w = arr.shape[1], arr.shape[2]
        mask_out = np.zeros((padded_h, padded_w), dtype=np.uint8)
        conf_out = np.zeros((padded_h, padded_w), dtype=np.float32)

        aug = self.lightning_model.datamodule.aug
        model = self.lightning_model.model

        with torch.no_grad():
            for y0 in range(0, padded_h, _TILE_SIZE):
                for x0 in range(0, padded_w, _TILE_SIZE):
                    tile = arr[:, y0:y0 + _TILE_SIZE, x0:x0 + _TILE_SIZE]
                    tile_hwc = np.moveaxis(tile, 0, -1)
                    x_aug = aug({"image": tile_hwc})["image"]
                    if x_aug.ndim == 3:
                        x_aug = x_aug.unsqueeze(0)
                    x_aug = x_aug.to(self.device)

                    logits = model(x_aug).output
                    probs = torch.softmax(logits, dim=1)
                    pred = probs.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
                    conf = (probs.max(dim=1).values[0].detach().cpu().numpy() * 100.0).astype(np.float32)

                    mask_out[y0:y0 + _TILE_SIZE, x0:x0 + _TILE_SIZE] = pred
                    conf_out[y0:y0 + _TILE_SIZE, x0:x0 + _TILE_SIZE] = conf

        return mask_out[:orig_h, :orig_w], conf_out[:orig_h, :orig_w]

    def _ndwi_heuristic(self, bands: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        green = bands["GREEN"].astype(np.float32) / _S2_SCALE
        nir = bands["NIR_NARROW"].astype(np.float32) / _S2_SCALE
        swir1 = bands["SWIR_1"].astype(np.float32) / _S2_SCALE
        ndwi = np.where(green + nir > 0, (green - nir) / (green + nir + 1e-8), 0.0)
        mndwi = np.where(green + swir1 > 0, (green - swir1) / (green + swir1 + 1e-8), 0.0)
        mask = np.zeros(green.shape, dtype=np.uint8)
        mask[(ndwi > 0.05) | (mndwi > 0.0)] = 1
        mask[(ndwi > 0.25) & (mndwi > 0.15)] = 2
        confidence = np.clip(np.abs(ndwi) * 100, 60, 97).astype(np.float32)
        return mask, confidence

    def predict_uploaded_geotiff(self, file_bytes: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read scientific TIFF bands with rasterio and run Prithvi-EO-2.0 when 6/12/13 optical bands exist."""
        try:
            from rasterio.io import MemoryFile
            with MemoryFile(file_bytes) as memory_file:
                with memory_file.open() as dataset:
                    data = dataset.read(masked=True).astype(np.float32).filled(np.nan)
                    descriptions = dataset.descriptions
        except Exception as exc:
            raise ValueError(f"Unsupported GeoTIFF raster: {exc}") from exc
        if data.ndim != 3 or data.shape[0] == 0:
            raise ValueError("GeoTIFF contains no raster bands")

        count, height, width = data.shape
        confidence = np.full((height, width), 88.0, dtype=np.float32)
        name = filename.lower()
        raw, valid = data[0], np.isfinite(data[0])

        # Sen1Floods11 labels are reference data, never model predictions.
        if "jrcwater" in name:
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[valid & (raw > 0)] = 2
            self.last_inference_method = "Uploaded JRC permanent-water reference mask (not model inference)"
            return mask, confidence
        if "labelhand" in name or "s1otsulabel" in name:
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[valid & (raw == 1)] = 1
            self.last_inference_method = "Uploaded Sen1Floods11 reference flood label (not model inference)"
            return mask, confidence

        # Run official IBM-NASA Prithvi-EO-2.0-300M-TL-Sen1Floods11 on 6/12/13-band Sentinel-2 GeoTIFFs
        prithvi_bands = self._select_s2_prithvi_bands(data, descriptions)
        if prithvi_bands is not None and self.is_loaded:
            self.last_inference_method = (
                f"IBM-NASA Prithvi-EO-2.0-300M-TL-Sen1Floods11 ({self.device})"
            )
            return self._run_prithvi_6band(prithvi_bands)

        # Fallback if model is unavailable for 12/13-band optical GeoTIFF
        if count >= 12:
            self.last_inference_method = "Uploaded Sentinel-2 NDWI/MNDWI water-index heuristic"
            return self._ndwi_heuristic({"GREEN": data[2], "NIR_NARROW": data[7], "SWIR_1": data[11]})

        # Low backscatter is only a visual water candidate, not flood confirmation.
        if count >= 2:
            mask = np.zeros((height, width), dtype=np.uint8)
            if valid.any():
                mask[valid & (raw <= np.nanpercentile(raw[valid], 12))] = 1
            self.last_inference_method = "Uploaded Sentinel-1 low-backscatter water-candidate heuristic"
            return mask, confidence

        finite = np.isfinite(data)
        if not finite.any():
            return np.zeros((height, width), dtype=np.uint8), confidence
        low, high = np.nanpercentile(data[finite], [1, 99])
        scaled = np.zeros_like(data) if high <= low else np.clip((data - low) / (high - low), 0, 1)
        gray = scaled[0]
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[gray < .32] = 2
        mask[(gray >= .32) & (gray < .52)] = 1
        self.last_inference_method = "Uploaded GeoTIFF luminance water heuristic"
        return mask, confidence

    def predict(
        self,
        region_id: str,
        source: str = "sar",
        mode: str = "single",
        input_image: Optional[np.ndarray] = None,
        bands_tensor: Optional[Any] = None,
        bands_dict: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if bands_dict is not None:
            if self.is_loaded and all(b in bands_dict for b in _PRITHVI_BAND_ORDER):
                stacked = np.stack([bands_dict[b] for b in _PRITHVI_BAND_ORDER], axis=0)
                self.last_inference_method = (
                    f"Live Sentinel-2 + IBM-NASA Prithvi-EO-2.0-300M-TL-Sen1Floods11 ({self.device})"
                )
                return self._run_prithvi_6band(stacked)
            self.last_inference_method = "Live Sentinel-2 NDWI/MNDWI water-index classifier"
            return self._ndwi_heuristic(bands_dict)

        height, width = input_image.shape[:2] if input_image is not None else (256, 256)
        mask = np.zeros((height, width), dtype=np.uint8)
        confidence = np.full((height, width), 88.0, dtype=np.float32)
        y, x = np.ogrid[:height, :width]
        if region_id == "assam":
            channel = np.abs(y / height - .48 - np.sin(x / width * 4 * math.pi) * .15) < .05
            flood = (np.abs(y / height - .48 - np.sin(x / width * 4 * math.pi) * .25) < .22) & ~channel
            mask[flood], mask[channel] = 1, 2
            self.last_inference_method = "Demonstration spatial fallback (no SAR scene supplied)"
        elif region_id == "bihar":
            channel = np.abs(x / width - .52 - np.cos(y / height * 3 * math.pi) * .12) < .06
            flood = (np.abs(x / width - .52 - np.cos(y / height * 3 * math.pi) * .22) < .26) & ~channel
            mask[flood], mask[channel] = 1, 2
            self.last_inference_method = "Demonstration spatial fallback (no SAR scene supplied)"
        elif region_id == "kerala":
            dist = np.sqrt((x / width - .5) ** 2 + (y / height - .5) ** 2)
            mask[(dist < .32) & (dist >= .12)], mask[dist < .12] = 1, 2
            self.last_inference_method = "Demonstration spatial fallback (no SAR scene supplied)"
        elif input_image is not None:
            gray = np.mean(input_image, axis=2) / 255.0
            mask[gray < .32] = 2
            mask[(gray >= .32) & (gray < .52)] = 1
            self.last_inference_method = "Uploaded RGB luminance water heuristic"
        else:
            self.last_inference_method = "Demonstration spatial fallback"
        return mask, confidence


detector = Prithvi2FloodDetector()
