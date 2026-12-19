export interface LinearModelExport {
  name: string;
  status?: string;
  dataset_rows?: number;
  rows?: number;
  positive_rate?: number;
  bot_rate?: number;
  cv_scheme?: string;
  data_source?: string;
  metrics: Record<string, Record<string, number>> | Record<string, number> | null;
  error_analysis?: Record<string, Record<string, { n: number; positive_rate: number; roc_auc: number; brier: number }>> | null;
  features: string[];
  mean: number[];
  scale: number[];
  coef: number[];
  intercept: number;
}

export interface RidgeModelExport {
  name: string;
  dataset_rows: number;
  mean_target: number;
  cv_scheme: string;
  metrics: Record<string, { rmse: number; mae: number; r2: number }>;
  features: string[];
  coef: number[];
  intercept: number;
  note: string;
}

export interface UnitEconomicsScenario {
  name: string;
  sponsor_conv_pct: number;
  avg_sponsor_usd: number;
  poster_conv_pct: number;
  poster_price_usd: number;
  sponsor_match_usd: number;
  gross_usd_per_1k_mau: number;
  net_usd_per_1k_mau: number;
}

export interface PawLiftBundle {
  version: string;
  generated_by: string;
  long_stay: LinearModelExport;
  pawpularity: RidgeModelExport;
  antibot: LinearModelExport;
  unit_economics: {
    hosting_usd_per_1k_mau: number;
    inference_usd_per_1k_mau: number;
    storage_usd_per_1k_mau: number;
    notes: string;
    scenarios: UnitEconomicsScenario[];
  };
}

export function sigmoid(z: number): number {
  const clamped = Math.max(-20, Math.min(20, z));
  return 1 / (1 + Math.exp(-clamped));
}

export function predictLogistic(model: LinearModelExport, featureValues: Record<string, number>): {
  probability: number;
  contributions: { feature: string; value: number; impact: number }[];
} {
  let logit = model.intercept;
  const contributions = model.features.map((feat, i) => {
    const raw = featureValues[feat] ?? 0;
    const scaled = (raw - model.mean[i]) / (model.scale[i] || 1);
    const impact = scaled * model.coef[i];
    logit += impact;
    return { feature: feat, value: raw, impact };
  });
  contributions.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  return { probability: sigmoid(logit), contributions };
}

export function predictRidge(model: RidgeModelExport, flags: Record<string, number>): {
  score: number;
  uplifts: { feature: string; active: boolean; coef: number }[];
} {
  let pred = model.intercept;
  const uplifts = model.features.map((feat, i) => {
    const active = Boolean(flags[feat]);
    const coef = model.coef[i];
    if (active) pred += coef;
    return { feature: feat, active, coef };
  });
  uplifts.sort((a, b) => b.coef - a.coef);
  return {
    score: Math.max(1, Math.min(100, pred)),
    uplifts,
  };
}

export interface PetProfileInput {
  name: string;
  isDog: boolean;
  ageMonths: number;
  isMixedBreed: boolean;
  isMale: boolean;
  isGroup: boolean;
  maturitySize: number; // 1-4
  furLength: number; // 1-3
  vaccinated: boolean;
  dewormed: boolean;
  sterilized: boolean;
  healthImpaired: boolean;
  quantity: number;
  feeRm: number;
  photoAmt: number;
  hasVideo: boolean;
  descLen: number;
  isBlackPrimary: boolean;
}

export function buildAdoptionFeatures(p: PetProfileInput): Record<string, number> {
  return {
    is_dog: p.isDog ? 1 : 0,
    age_months: p.ageMonths,
    age_log1p: Math.log1p(Math.max(0, p.ageMonths)),
    is_puppy_kitten: p.ageMonths <= 6 ? 1 : 0,
    is_senior: p.ageMonths >= 48 ? 1 : 0,
    is_mixed_breed: p.isMixedBreed ? 1 : 0,
    is_male: p.isMale ? 1 : 0,
    is_group_gender: p.isGroup ? 1 : 0,
    maturity_size: p.maturitySize,
    fur_length: p.furLength,
    vaccinated: p.vaccinated ? 1 : 0,
    dewormed: p.dewormed ? 1 : 0,
    sterilized: p.sterilized ? 1 : 0,
    health_impaired: p.healthImpaired ? 1 : 0,
    quantity_log1p: Math.log1p(Math.max(1, p.quantity)),
    has_fee: p.feeRm > 0 ? 1 : 0,
    fee_log1p: Math.log1p(Math.max(0, p.feeRm)),
    photo_amt_log1p: Math.log1p(Math.max(0, p.photoAmt)),
    no_photo: p.photoAmt === 0 ? 1 : 0,
    has_video: p.hasVideo ? 1 : 0,
    desc_len_log1p: Math.log1p(Math.max(0, p.descLen)),
    has_name: p.name.trim().length >= 2 ? 1 : 0,
    color_count: 2,
    is_black_primary: p.isBlackPrimary ? 1 : 0,
  };
}

export function estimateCareCost(p: PetProfileInput, longStayProb: number) {
  const estDays = Math.round(22 + longStayProb * 95);
  const dailyFoodUsd = p.isDog ? 1.15 : 0.75;
  const vaccineUsd = p.vaccinated ? 0 : 14;
  const dewormUsd = p.dewormed ? 0 : 6;
  const sterilizeUsd = p.sterilized ? 0 : p.isDog ? 42 : 28;
  const vetCheckUsd = p.healthImpaired ? 35 : 10;
  const totalUsd = Math.round(estDays * dailyFoodUsd + vaccineUsd + dewormUsd + sterilizeUsd + vetCheckUsd);
  const totalRm = Math.round(totalUsd * 4.4);
  return { estDays, totalUsd, totalRm, dailyFoodUsd, vaccineUsd, dewormUsd, sterilizeUsd, vetCheckUsd };
}

export interface PhotoMetrics {
  width: number;
  height: number;
  brightness: number;
  contrast: number;
  sharpness: number;
  aspectOk: boolean;
  overallScore: number;
  tips: string[];
  dataUrl: string;
}

export async function analyzePetPhotoLocal(file: File): Promise<PhotoMetrics> {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image."));
      el.src = url;
    });
    const maxS = 256;
    const scale = Math.min(1, maxS / Math.max(img.naturalWidth, img.naturalHeight));
    const sw = Math.max(24, Math.round(img.naturalWidth * scale));
    const sh = Math.max(24, Math.round(img.naturalHeight * scale));
    const c = document.createElement("canvas");
    c.width = sw;
    c.height = sh;
    const ctx = c.getContext("2d");
    let brightness = 128;
    let contrast = 42;
    let sharpness = 26;
    if (ctx) {
      ctx.drawImage(img, 0, 0, sw, sh);
      const { data } = ctx.getImageData(0, 0, sw, sh);
      const lum = new Float32Array(sw * sh);
      let sum = 0;
      for (let i = 0, p = 0; i < data.length; i += 4, p++) {
        const y = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        lum[p] = y;
        sum += y;
      }
      brightness = sum / lum.length;
      let varSum = 0;
      for (let i = 0; i < lum.length; i++) varSum += (lum[i] - brightness) ** 2;
      contrast = Math.sqrt(varSum / lum.length);

      let lapSum = 0;
      let lapSq = 0;
      let cnt = 0;
      for (let y = 1; y < sh - 1; y++) {
        for (let x = 1; x < sw - 1; x++) {
          const idx = y * sw + x;
          const lap = 4 * lum[idx] - lum[idx - 1] - lum[idx + 1] - lum[idx - sw] - lum[idx + sw];
          lapSum += lap;
          lapSq += lap * lap;
          cnt++;
        }
      }
      const mean = cnt ? lapSum / cnt : 0;
      sharpness = cnt ? Math.sqrt(Math.max(0, lapSq / cnt - mean * mean)) : 20;
    }

    const aspect = img.naturalWidth / Math.max(1, img.naturalHeight);
    const aspectOk = aspect >= 0.65 && aspect <= 1.65;
    const tips: string[] = [];
    let score = 100;

    if (brightness < 65) {
      score -= 18;
      tips.push("Move closer to natural window light so eye expression is visible.");
    } else if (brightness > 225) {
      score -= 12;
      tips.push("Slightly overexposed — avoid harsh overhead flash.");
    }
    if (sharpness < 14) {
      score -= 22;
      tips.push("Soft focus detected — tap the pet's eyes to lock focus before shooting.");
    }
    if (contrast < 26) {
      score -= 12;
      tips.push("Low subject-background contrast — use a simple, contrasting blanket or wall.");
    }
    if (!aspectOk) {
      score -= 10;
      tips.push("Crop to a square (1:1) or 4:5 portrait so mobile adopters see the face instantly.");
    }
    if (img.naturalWidth < 500 || img.naturalHeight < 500) {
      score -= 14;
      tips.push("Resolution is small (<500px) — upload a sharper original photo for poster packs.");
    }
    if (tips.length === 0) {
      tips.push("Great framing, lighting, and clarity — ready for a high-converting adoption card.");
    }

    // Generate clean preview dataUrl (<=900px) locally — never uploaded anywhere
    const pScale = Math.min(1, 900 / Math.max(img.naturalWidth, img.naturalHeight));
    const pw = Math.round(img.naturalWidth * pScale);
    const ph = Math.round(img.naturalHeight * pScale);
    const pc = document.createElement("canvas");
    pc.width = pw;
    pc.height = ph;
    const pctx = pc.getContext("2d");
    if (pctx) pctx.drawImage(img, 0, 0, pw, ph);
    const dataUrl = pc.toDataURL("image/jpeg", 0.9);

    return {
      width: img.naturalWidth,
      height: img.naturalHeight,
      brightness: Math.round(brightness),
      contrast: Math.round(contrast),
      sharpness: Math.round(sharpness),
      aspectOk,
      overallScore: Math.max(25, Math.min(100, score)),
      tips,
      dataUrl,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}
