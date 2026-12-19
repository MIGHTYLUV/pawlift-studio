"""Generates notebook/pawlift_ml_pipeline.ipynb cleanly from verified Python code."""
import json
from pathlib import Path

def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }

def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }

script_code = Path(__file__).resolve().parent.joinpath("train_and_export.py").read_text(encoding="utf-8")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "cells": [
        md_cell(
            "# PawLift Studio — Zero-Cost AI Fundraising Engine for PetFinder.my\n\n"
            "End-to-end reproducible ML pipeline for **PetFinder.my - AI Fur Good**.\n\n"
            "### Design Goals\n"
            "- **30% Data Science & Modeling:** Real validation with zero rescuer leakage (`StratifiedGroupKFold` grouped by `RescuerID`), sensible baselines, calibrated models, and honest error analysis.\n"
            "- **10% Operating Cost & $5k Budget Deployment Award:** Exports compact JSON model weights (~5–10 KB) to run 100% client-side in the browser (**$0.00 hosting + $0.00 inference per 1,000 MAU**).\n"
            "- **Community & Premium Feature Loops:** Combines Long-Stay Risk triage (Sponsor-a-Stay), Photo Quality & Uplift Studio ($2.99 HD Poster Packs, simulated), and an Anti-Bot Integrity Filter protecting Corporate Sponsor Match Pools."
        ),
        code_cell(
            "import os, json\n"
            "from pathlib import Path\n"
            "import numpy as np, pandas as pd\n"
            "print('Kaggle input root contents:')\n"
            "for root in ['/kaggle/input/petfinder-ai-fur-good', '/kaggle/input/competitions/petfinder-ai-fur-good']:\n"
            "    if os.path.exists(root):\n"
            "        print('FOUND:', root, os.listdir(root))"
        ),
        md_cell("## Full Training, Validation & Browser JSON Export\n"
                "Trains all 3 models, plots validation diagnostics, and writes `pawlift_models.json` ready to drop into `app/public/models/pawlift_models.json`."),
        code_cell(script_code + "\n\n# Run end-to-end inside Kaggle Notebook\nmain()"),
        md_cell("## Inspect Exported Bundle & Honest Limitations\n"
                "- **Pawpularity 12-flag metadata** alone carries very weak predictive power (`R² ≈ 0`, RMSE `~20.59` vs mean baseline `~20.59`). Rather than pretending metadata flags alone predict virality, PawLift Studio pairs them with **live browser Canvas pixel checks** (lighting, contrast, sharpness, framing) to give rescuers genuinely useful photo advice.\n"
                "- **Anti-Bot benchmark** uses clearly documented synthetic supporter events (`human` vs `script burst / duplicate hash`). It is intended as a practical v1 safeguard before calibrating on real PetFinder.my traffic logs.\n"
                "- **Payments & sponsor matches** in the web demo are explicitly simulated (no real money charged)."),
        code_cell(
            "from IPython.display import Image, display\n"
            "for img_name in ['ml/artifacts/long_stay_validation.png', 'ml/artifacts/pawpularity_uplifts.png']:\n"
            "    p = Path(img_name)\n"
            "    if p.exists():\n"
            "        display(Image(filename=str(p)))\n"
            "bundle_path = Path('app/public/models/pawlift_models.json')\n"
            "if bundle_path.exists():\n"
            "    b = json.loads(bundle_path.read_text())\n"
            "    print('Bundle size (KB):', round(bundle_path.stat().st_size / 1024, 2))\n"
            "    print('Unit economics:', json.dumps(b['unit_economics'], indent=2))"
        ),
    ],
}

out_path = Path(__file__).resolve().parent.parent / "notebook" / "pawlift_ml_pipeline.ipynb"
out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"NOTEBOOK_WRITTEN={out_path}")
