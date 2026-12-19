# PawLift Studio — Zero-Cost AI Fundraising Engine for PetFinder.my

**Live Demo:** https://pawlift-studio.vercel.app/ · **Video:** https://youtu.be/Ih5vrRyzXhA · **Kaggle Notebook:** https://www.kaggle.com/code/bhargavaluv/pawlift-studio-ml-pipeline · **Repository:** https://github.com/MIGHTYLUV/pawlift-studio

Built for **PetFinder.my - AI Fur Good** (Kaggle Research Hackathon).

**Target Awards:** Main Track ($35k) + Budget Deployment ($5k) + Community Engagement ($5k) + Premium Feature ($5k).

## Architecture (Zero Cloud Bills)
- **ML Pipeline (`ml/train_and_export.py` & `notebook/pawlift_ml_pipeline.ipynb`):**
  - Model 1: `Long-Stay Risk Predictor` (`petfinder-adoption-prediction`, 5-fold `StratifiedGroupKFold` grouped by `RescuerID` to prevent leakage).
  - Model 2: `Pawpularity Photo-Composition Uplift` (`petfinder-pawpularity-score`, 9,912 real photos, 5-fold CV comparing mean baseline vs Ridge vs HistGradientBoosting).
  - Model 3: `Anti-Bot Sponsor Match Filter` (documented synthetic supporter-event benchmark, 2,000 events).
  - Exports **`app/public/models/pawlift_models.json` (~5 KB)** for exact client-side inference.
- **Static Web App (`app/`):** Next.js 15 (`output: "export"`). **$0.00 hosting + $0.00 inference per 1,000 MAU**, `<1 ms` local scoring, works offline.

## Quick Start

```bash
# 1. Re-run ML pipeline (place adoption_train.csv & pawpularity_train.csv in data/, or run notebook on Kaggle)
python ml/train_and_export.py

# 2. Run static web app locally
cd app
npm install
npm run dev   # http://localhost:3001
```

## License
- Code & exported model weights: **MIT License** ([LICENSE](LICENSE))
- Documentation & Writeup: **CC BY 4.0**
