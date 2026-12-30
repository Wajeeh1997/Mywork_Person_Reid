"""Download the text logs (no model weights) of every run from the private Hugging Face backup.

Usage:   set HF_TOKEN in your environment (never write it in a file), then
         python scripts/fetch_logs.py [--repo Wajeeh110925/reid-results] [--out results/logs]
"""
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Wajeeh110925/reid-results")
ap.add_argument("--out", default="results/logs")
args = ap.parse_args()

token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("Set the HF_TOKEN environment variable first (do not paste the token into a file or chat).")

from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id=args.repo, repo_type="model", token=token, local_dir=args.out,
    allow_patterns=["*/config.yaml", "*/log.txt", "*/metrics.json", "*/DONE.json",
                    "*/last_checkpoint", "*/eval_both/*", "*/cross_duke/*", "*.csv", "*.md"],
    ignore_patterns=["*.pth", "*.pt", "*.safetensors", "*tfevents*"])
print("Text logs saved to", path)
