"""
Download Script for NASA-IBM Prithvi 2.0 Model Weights
Downloads foundation model checkpoints and configs from Hugging Face Hub.
"""

import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

from config import MODEL_DIR, HF_REPO_ID, MODEL_CHECKPOINT_FILE, MODEL_CONFIG_FILE

def download_prithvi_weights(repo_id: str = HF_REPO_ID, target_dir: Path = MODEL_DIR):
    """
    Downloads IBM-NASA Prithvi-EO-2.0-300M-TL-Sen1Floods11 weights and config from HuggingFace.
    """
    print(f"🛰️  Target Repository: {repo_id}")
    print(f"📁 Destination Folder: {target_dir.resolve()}")
    target_dir.mkdir(parents=True, exist_ok=True)

    print("\n⏳ Fetching model files from Hugging Face Hub...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        allow_patterns=["*.pt", "*.json", "*.yaml", "*.md", "examples/*.tif"]
    )
    print(f"\n✅ Prithvi 2.0 Sen1Floods11 weights downloaded successfully into: {target_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Prithvi 2.0 Foundation Model Weights")
    parser.add_argument("--repo", type=str, default=HF_REPO_ID, help="HuggingFace Repository ID")
    args = parser.parse_args()
    
    download_prithvi_weights(repo_id=args.repo)
