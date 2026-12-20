"""Create (or update) a Hugging Face Space and upload this folder.

Usage (from the folder that contains app.py, requirements.txt, README.md, artifacts/ and .streamlit/):
    pip install huggingface_hub
    set HF_TOKEN=hf_xxx            (Windows cmd)   |   $env:HF_TOKEN="hf_xxx"   (PowerShell)
    python deploy_to_hf.py  <your-username>/mediscan
Create the token at https://huggingface.co/settings/tokens (role: write). Large files (.pt) are uploaded through LFS automatically.
"""
import os, sys
from huggingface_hub import HfApi

repo_id = sys.argv[1] if len(sys.argv) > 1 else None
if not repo_id or "/" not in repo_id: sys.exit("Give the Space id, e.g.  python deploy_to_hf.py yourname/mediscan")
need = ["app.py", "requirements.txt", "README.md", "artifacts/resnet50_nvo_best.pt", "artifacts/efficientnet_b0_nvo_best.pt", "artifacts/test_metrics_nvo.json"]
missing = [p for p in need if not os.path.exists(p)]
if missing: sys.exit(f"Missing files: {missing}")
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(folder_path=".", repo_id=repo_id, repo_type="space",
                  ignore_patterns=[".mediscan_session.json", "__pycache__/*", "mlruns/*", "mlflow.db", "*.zip", "split_*.csv", "deploy_to_hf.py", ".git/*"])
print(f"Uploaded. Build logs and the app: https://huggingface.co/spaces/{repo_id}")
