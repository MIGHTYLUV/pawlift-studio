# PawLift Studio — Zero-Cost AI Fundraising Engine for PetFinder.my

- **Live Demo:** https://pawlift-studio.vercel.app/ (`$0.00/mo` static export, in-browser ML)
- **Demo Video:** https://youtu.be/Ih5vrRyzXhA
- **Public Kaggle Notebook:** https://www.kaggle.com/code/bhargavaluv/pawlift-studio-ml-pipeline
- **GitHub Repo:** https://github.com/MIGHTYLUV/pawlift-studio (MIT code, CC BY 4.0 docs)

*(Draft Kaggle Writeup for **PetFinder.my - AI Fur Good** — under 1,500 words.)*

## Problem & Motivation
Animal shelters and independent rescuers often pay for food, vaccines, sterilization, and vet care out of pocket. Fundraising tools built on heavy LLM chains or GPU servers create recurring monthly bills that eat directly into donations. **PawLift Studio** is a purely digital fundraising system designed to run at **$0.00/month hosting and $0.00/1,000 MAU inference cost** by shipping compact, cross-validated ML weights (`~5 KB` JSON) directly inside a static web app.

## How Money Reaches Shelters & Rescuers
PawLift connects three sustainable digital revenue loops inside one interface (all payment flows and sponsor match pools are clearly labeled as simulated for judging):
1. **Sponsor-a-Stay (Main Track):** Ranks unadopted pets by predicted long-stay risk (`AdoptionSpeed == 4`, 100+ days) multiplied by estimated shelter care cost (daily food, vaccines, deworming, sterilization, vet checks). Donors fund concrete tiers (`$12` 10d food, `$25` vaccine + vet, `$50` full care pack) directly tied to the pet's stay forecast.
2. **Verified Community Match Pool ($5k Community Engagement):** Verified supporter shares unlock `$0.50` per valid event from a simulated Corporate Sponsor Match Pool. Every event passes through an in-browser anti-bot logistic detector before unlocking match dollars.
3. **Rescuer & Owner Poster Studio ($5k Premium Feature):** Rescuers drop any pet photo to get an instant local pixel-quality check (lighting, contrast, Laplacian sharpness, framing), a ready-to-copy adoption bio, and a downloadable PNG fundraising poster (`$2.99` simulated HD Pack unlock for owners/creators).

## Data Science & Validation Methodology (`https://www.kaggle.com/code/bhargavaluv/pawlift-studio-ml-pipeline`)
1. **Long-Stay Risk Model (`petfinder-adoption-prediction`, 14,993 real rows, positive rate `27.97%`):**
   - Binary target: `long_stay = (AdoptionSpeed == 4)` (100+ days unadopted).
   - Validation: **5-fold `StratifiedGroupKFold` grouped by `RescuerID`** (zero rescuer leakage between train and validation folds).
   - Majority Baseline: `ROC-AUC 0.4995`, `PR-AUC 0.2797`, `Brier 0.2016`, `LogLoss 0.5929`.
   - **LogisticRegression (Exported Browser JSON, `13.16 KB`):** **`ROC-AUC 0.7185`**, **`PR-AUC 0.4861`**, `Brier 0.1777`, `LogLoss 0.5339`.
   - **HistGradientBoosting Benchmark:** `ROC-AUC 0.7348`, `PR-AUC 0.4978`, `Brier 0.1739`, `LogLoss 0.5225`.
   - Shipping the calibrated logistic model keeps inference at **`$0.00 / 1,000 MAU`** while retaining **97.8%** of the gradient-boosted tree's AUC (`0.7185` vs `0.7348`).
2. **Pawpularity Photo-Composition Uplift (`petfinder-pawpularity-score`, 9,912 real photos):**
   - 5-fold CV comparing mean baseline (`RMSE 20.5919`, `MAE 15.4273`, `R² -0.0001`), Ridge (`RMSE 20.5941`, `MAE 15.4230`, `R² -0.0003`), and HistGradientBoosting (`RMSE 20.6015`, `MAE 15.4175`, `R² -0.0010`).
   - **Honest negative result:** The 12 binary composition flags alone carry near-zero predictive variance without pixel embeddings. Rather than pretending metadata flags alone predict virality, PawLift pairs them with **live browser Canvas pixel checks** (exposure, contrast, sharpness, framing).
3. **Anti-Bot Engagement Integrity Filter (documented synthetic benchmark, 2,000 events):**
   - Evaluates 5 behavioral features (`events_per_min`, `timing_cv`, `duplicate_ratio`, `session_dwell_sec`, `verified_device`).
   - 5-fold stratified CV: `ROC-AUC 1.0000`, `Precision 1.0000`, `Recall 0.9975`, `F1 0.9987`. Explicitly labeled synthetic — intended as a practical v1 safeguard before calibrating on real PetFinder.my traffic logs.

## Operating Cost & Unit Economics (per 1,000 Active Users / Month)
- **Hosting (static Next.js export on Vercel Hobby / Cloudflare Pages):** `$0.00`
- **ML Inference (client-side JSON weights, ~5 KB, <1 ms):** `$0.00`
- **Image Storage (Canvas processing happens locally; photos stay on device):** `$0.00`

| Scenario | Sponsor Conv. | Poster Pack ($2.99) | Match Grants | Op. Cost | Net / 1k MAU |
|---|---:|---:|---:|---:|---:|
| Conservative | 1.0% × $12 | 0.5% × $2.99 | $45 | **$0.00** | **$179.95** |
| Base | 1.8% × $15 | 1.0% × $2.99 | $90 | **$0.00** | **$389.90** |
| Strong Campaign | 3.0% × $18 | 1.8% × $2.99 | $160 | **$0.00** | **$753.82** |

## Compliance & Limitations
- Zero scraping of live PetFinder.my endpoints; zero physical merchandise.
- All payments and sponsor match pools are simulated.
- Code & exported model weights are **MIT** licensed; documentation is **CC BY 4.0**.
- Honest limitations: anti-bot thresholds must be recalibrated on real traffic, and Ridge metadata flags are only directional heuristics without CNN pixel embeddings.
