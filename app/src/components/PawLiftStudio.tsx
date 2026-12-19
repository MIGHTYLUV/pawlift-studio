"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Copy,
  Download,
  Heart,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  analyzePetPhotoLocal,
  buildAdoptionFeatures,
  estimateCareCost,
  predictLogistic,
  predictRidge,
  type PawLiftBundle,
  type PetProfileInput,
  type PhotoMetrics,
} from "@/lib/pawlift-ml";

type TabId = "triage" | "poster" | "antibot" | "economics";

const DEFAULT_PET: PetProfileInput = {
  name: "Kopi",
  isDog: true,
  ageMonths: 54,
  isMixedBreed: true,
  isMale: true,
  isGroup: false,
  maturitySize: 3,
  furLength: 1,
  vaccinated: false,
  dewormed: true,
  sterilized: false,
  healthImpaired: false,
  quantity: 1,
  feeRm: 0,
  photoAmt: 1,
  hasVideo: false,
  descLen: 140,
  isBlackPrimary: true,
};

const PAW_FLAG_TIPS: Record<string, string> = {
  "Subject Focus": "Keep one pet clearly centered",
  Eyes: "Show bright, visible eyes",
  Face: "Show the full face facing forward",
  Near: "Shoot closer (torso/face fills frame)",
  Action: "Candid playful moment",
  Accessory: "Simple collar or bandana",
  Group: "Multiple pets in one photo",
  Collage: "Split-screen collage",
  Human: "Human hands or person visible",
  Occlusion: "Bars, leash, or object blocking pet",
  Info: "Text or phone number overlay",
  Blur: "Motion blur or soft focus",
};

export function PawLiftStudio() {
  const fileRef = useRef<HTMLInputElement>(null);
  const [bundle, setBundle] = useState<PawLiftBundle | null>(null);
  const [tab, setTab] = useState<TabId>("triage");

  // Tab 1: Sponsor Triage state
  const [pet, setPet] = useState<PetProfileInput>(DEFAULT_PET);
  const [fundedTotalUsd, setFundedTotalUsd] = useState(0);
  const [donationLog, setDonationLog] = useState<{ petName: string; usd: number; label: string }[]>([]);

  // Tab 2: Photo & Poster Studio state
  const [photo, setPhoto] = useState<PhotoMetrics | null>(null);
  const [pawFlags, setPawFlags] = useState<Record<string, number>>({
    "Subject Focus": 1,
    Eyes: 1,
    Face: 1,
    Near: 1,
    Action: 0,
    Accessory: 0,
    Group: 0,
    Collage: 0,
    Human: 0,
    Occlusion: 0,
    Info: 0,
    Blur: 0,
  });
  const [bioCopied, setBioCopied] = useState(false);
  const [packUnlocked, setPackUnlocked] = useState(false);

  // Tab 3: Anti-Bot & Sponsor Match state
  const [eventsPerMin, setEventsPerMin] = useState(2.2);
  const [timingCv, setTimingCv] = useState(0.82);
  const [dupRatio, setDupRatio] = useState(0.06);
  const [dwellSec, setDwellSec] = useState(65);
  const [verifiedDevice, setVerifiedDevice] = useState(true);
  const [matchPoolUnlocked, setMatchPoolUnlocked] = useState(14.5);
  const [blockedCount, setBlockedCount] = useState(3);
  const [verifiedCount, setVerifiedCount] = useState(29);
  const [lastDecision, setLastDecision] = useState<{ blocked: boolean; prob: number } | null>(null);

  useEffect(() => {
    fetch("/models/pawlift_models.json")
      .then((r) => r.json())
      .then((d: PawLiftBundle) => setBundle(d))
      .catch(() => setBundle(null));
  }, []);

  const longStayResult = useMemo(() => {
    if (!bundle) return null;
    const feats = buildAdoptionFeatures(pet);
    return predictLogistic(bundle.long_stay, feats);
  }, [bundle, pet]);

  const careCost = useMemo(() => {
    const p = longStayResult?.probability ?? 0.45;
    return estimateCareCost(pet, p);
  }, [pet, longStayResult]);

  const pawResult = useMemo(() => {
    if (!bundle) return null;
    return predictRidge(bundle.pawpularity, pawFlags);
  }, [bundle, pawFlags]);

  const botResult = useMemo(() => {
    if (!bundle) return null;
    return predictLogistic(bundle.antibot, {
      events_per_min: eventsPerMin,
      timing_cv: timingCv,
      duplicate_ratio: dupRatio,
      session_dwell_sec: dwellSec,
      verified_device: verifiedDevice ? 1 : 0,
    });
  }, [bundle, eventsPerMin, timingCv, dupRatio, dwellSec, verifiedDevice]);

  function handleSponsor(usd: number, label: string) {
    setFundedTotalUsd((v) => v + usd);
    setDonationLog((prev) => [{ petName: pet.name || "Unnamed Rescue", usd, label }, ...prev].slice(0, 5));
  }

  async function handlePhotoUpload(file: File | undefined) {
    if (!file) return;
    const res = await analyzePetPhotoLocal(file);
    setPhoto(res);
  }

  const adoptionBio = useMemo(() => {
    const typeWord = pet.isDog ? "dog" : "cat";
    const statusParts = [
      pet.vaccinated ? "vaccinated" : "needs vaccination sponsor",
      pet.sterilized ? "sterilized" : "needs sterilization sponsor",
    ].join(" · ");
    return `Meet ${pet.name || "our rescue"} (${pet.ageMonths} mo ${typeWord}, ${pet.isMixedBreed ? "mixed breed" : "purebred"}) — ${statusParts}. Estimated stay cost: $${careCost.totalUsd} (RM ${careCost.totalRm}). Sponsor ${pet.name || "them"} for food, vaccines & care, or share to help unlock a shelter match grant.`;
  }, [pet, careCost]);

  async function handleDownloadPoster() {
    const canvas = document.createElement("canvas");
    canvas.width = 1080;
    canvas.height = 1350;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#f6f4ee";
    ctx.fillRect(0, 0, 1080, 1350);

    // Top bar
    ctx.fillStyle = "#1d5c48";
    ctx.fillRect(0, 0, 1080, 150);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 48px Georgia, serif";
    ctx.fillText(`Meet ${pet.name || "Rescue Pet"}`, 64, 96);
    ctx.font = "500 22px system-ui, sans-serif";
    ctx.fillText("SPONSOR-A-STAY · PAWLIFT STUDIO DEMO", 64, 130);

    // Photo frame
    ctx.fillStyle = "#e6e0d5";
    ctx.fillRect(64, 190, 952, 720);
    if (photo?.dataUrl) {
      const img = await new Promise<HTMLImageElement>((resolve) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.src = photo.dataUrl;
      });
      const ratio = Math.max(952 / img.width, 720 / img.height);
      const dw = img.width * ratio;
      const dh = img.height * ratio;
      ctx.save();
      ctx.beginPath();
      ctx.rect(64, 190, 952, 720);
      ctx.clip();
      ctx.drawImage(img, 64 + (952 - dw) / 2, 190 + (720 - dh) / 2, dw, dh);
      ctx.restore();
    } else {
      ctx.fillStyle = "#5c574f";
      ctx.font = "500 28px system-ui, sans-serif";
      ctx.fillText("Upload a pet photo to place it in this HD poster", 215, 560);
    }

    // Bottom info card
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(64, 945, 952, 300);
    ctx.strokeStyle = "#dfd8cb";
    ctx.lineWidth = 3;
    ctx.strokeRect(64, 945, 952, 300);

    ctx.fillStyle = "#171614";
    ctx.font = "700 34px system-ui, sans-serif";
    const riskPct = Math.round((longStayResult?.probability ?? 0.45) * 100);
    ctx.fillText(`${pet.isDog ? "Dog" : "Cat"} · ${pet.ageMonths} months · Long-stay risk: ${riskPct}%`, 104, 1020);
    ctx.fillStyle = "#1d5c48";
    ctx.font = "700 30px system-ui, sans-serif";
    ctx.fillText(`Care goal: $${careCost.totalUsd} (RM ${careCost.totalRm}) · est. ${careCost.estDays} days`, 104, 1080);
    ctx.fillStyle = "#5c574f";
    ctx.font = "400 24px system-ui, sans-serif";
    ctx.fillText(`$12 = 10 days food · $25 = Vaccine + deworm · $50 = Full care pack`, 104, 1140);
    ctx.fillText("Simulated PetFinder.my fundraising card · Client-side ML ($0 inference)", 104, 1200);

    const a = document.createElement("a");
    a.download = `pawlift-${(pet.name || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-")}-poster.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  }

  function handleSimulateEvent() {
    if (!botResult) return;
    const isBlocked = botResult.probability >= 0.5;
    setLastDecision({ blocked: isBlocked, prob: botResult.probability });
    if (isBlocked) {
      setBlockedCount((c) => c + 1);
    } else {
      setVerifiedCount((c) => c + 1);
      setMatchPoolUnlocked((v) => +(v + 0.5).toFixed(2));
    }
  }

  function applyPreset(kind: "human" | "bot") {
    if (kind === "human") {
      setEventsPerMin(2.0);
      setTimingCv(0.88);
      setDupRatio(0.05);
      setDwellSec(72);
      setVerifiedDevice(true);
    } else {
      setEventsPerMin(28.0);
      setTimingCv(0.09);
      setDupRatio(0.78);
      setDwellSec(4);
      setVerifiedDevice(false);
    }
    setLastDecision(null);
  }

  const riskPct = Math.round((longStayResult?.probability ?? 0.45) * 100);
  const riskTier = riskPct >= 55 ? "Urgent" : riskPct >= 30 ? "Moderate" : "Low";
  const isProvisional = bundle?.long_stay.status === "awaiting_adoption_train_csv";

  return (
    <div className="min-h-screen bg-[#f6f4ee] text-[#171614]">
      <header className="sticky top-0 z-20 border-b border-[#dfd8cb] bg-[#f6f4ee]/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#1d5c48] text-white font-display text-xl font-semibold">
              P
            </div>
            <div>
              <h1 className="font-display text-2xl leading-none tracking-[-0.01em]">
                PawLift <span className="text-[#1d5c48]">Studio</span>
              </h1>
              <p className="mt-0.5 text-[11px] text-[#5c574f]">
                Zero-cost browser ML fundraising engine for PetFinder.my
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#e6f2ed] border border-[#c9e1d7] px-2.5 py-1 font-medium text-[#1d5c48]">
              <Sparkles className="h-3.5 w-3.5" />
              $0.00 / 1k MAU · In-Browser ML
            </span>
            <span className="inline-flex items-center gap-1 rounded-full pill px-2.5 py-1 font-medium">
              <Heart className="h-3.5 w-3.5 text-[#b4532a]" />
              Simulated Raised: ${fundedTotalUsd + matchPoolUnlocked}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 space-y-6">
        {/* Navigation Tabs */}
        <nav className="flex flex-wrap gap-2 border-b border-[#dfd8cb] pb-3">
          {(
            [
              { id: "triage", label: "1. Sponsor Triage", icon: Heart },
              { id: "poster", label: "2. Photo & Poster Studio", icon: Camera },
              { id: "antibot", label: "3. Sponsor Match & Anti-Bot", icon: ShieldCheck },
              { id: "economics", label: "4. Model Card & Economics", icon: BarChart3 },
            ] as const
          ).map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-2 text-xs font-semibold transition ${
                tab === id
                  ? "border-[#1d5c48] bg-[#1d5c48] text-white"
                  : "border-[#dfd8cb] bg-white text-[#5c574f] hover:text-[#171614]"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </nav>

        {/* Tab 1: Sponsor Triage */}
        {tab === "triage" && (
          <div className="grid gap-6 lg:grid-cols-12 items-start">
            <section className="card p-5 lg:col-span-7 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-display text-2xl leading-tight">Long-Stay Risk Triage</h2>
                  <p className="text-xs text-[#5c574f]">
                    Evaluates adoption delay risk in &lt;1 ms locally to prioritize pets with the highest shelter care cost.
                  </p>
                </div>
                {isProvisional && (
                  <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[10px] font-medium text-amber-800">
                    Provisional weights until Kaggle Notebook run
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 text-xs">
                <label className="space-y-1">
                  <span className="font-medium text-[#5c574f]">Pet Name</span>
                  <input
                    value={pet.name}
                    onChange={(e) => setPet({ ...pet, name: e.target.value })}
                    className="w-full rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[#5c574f]">Species</span>
                  <select
                    value={pet.isDog ? "dog" : "cat"}
                    onChange={(e) => setPet({ ...pet, isDog: e.target.value === "dog" })}
                    className="w-full rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1.5"
                  >
                    <option value="dog">Dog</option>
                    <option value="cat">Cat</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[#5c574f]">Age (months)</span>
                  <input
                    type="number"
                    min={0}
                    max={240}
                    value={pet.ageMonths}
                    onChange={(e) => setPet({ ...pet, ageMonths: Math.max(0, Number(e.target.value) || 0) })}
                    className="w-full rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[#5c574f]">Photos Listed</span>
                  <input
                    type="number"
                    min={0}
                    max={30}
                    value={pet.photoAmt}
                    onChange={(e) => setPet({ ...pet, photoAmt: Math.max(0, Number(e.target.value) || 0) })}
                    className="w-full rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[#5c574f]">Adoption Fee (RM)</span>
                  <input
                    type="number"
                    min={0}
                    max={2000}
                    value={pet.feeRm}
                    onChange={(e) => setPet({ ...pet, feeRm: Math.max(0, Number(e.target.value) || 0) })}
                    className="w-full rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[#5c574f]">Bio Length (chars)</span>
                  <input
                    type="number"
                    min={0}
                    max={2000}
                    value={pet.descLen}
                    onChange={(e) => setPet({ ...pet, descLen: Math.max(0, Number(e.target.value) || 0) })}
                    className="w-full rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1.5"
                  />
                </label>
              </div>

              <div className="flex flex-wrap gap-2 text-xs">
                {(
                  [
                    ["vaccinated", "Vaccinated"],
                    ["dewormed", "Dewormed"],
                    ["sterilized", "Sterilized"],
                    ["isMixedBreed", "Mixed Breed"],
                    ["isBlackPrimary", "Black Coat"],
                    ["hasVideo", "Has Video"],
                    ["healthImpaired", "Medical Needs"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setPet({ ...pet, [key]: !pet[key] })}
                    className={`rounded-full border px-3 py-1 font-medium transition ${
                      pet[key]
                        ? "border-[#1d5c48] bg-[#e6f2ed] text-[#1d5c48]"
                        : "border-[#dfd8cb] bg-white text-[#5c574f]"
                    }`}
                  >
                    {pet[key] ? "✓ " : ""}
                    {label}
                  </button>
                ))}
              </div>
            </section>

            <section className="card p-5 lg:col-span-5 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold">Sponsor-a-Stay Forecast</h3>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                    riskTier === "Urgent"
                      ? "bg-red-100 text-red-800"
                      : riskTier === "Moderate"
                      ? "bg-amber-100 text-amber-800"
                      : "bg-[#e6f2ed] text-[#1d5c48]"
                  }`}
                >
                  {riskTier} Priority
                </span>
              </div>

              <div className="rounded-xl border border-[#dfd8cb] bg-[#faf8f3] p-4 space-y-2">
                <div className="flex items-baseline justify-between">
                  <span className="text-xs text-[#5c574f]">P(Long Stay ≥ 100 days)</span>
                  <span className="font-display text-4xl text-[#1d5c48]">{riskPct}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[#dfd8cb]">
                  <div className="h-full rounded-full bg-[#1d5c48] transition-all" style={{ width: `${riskPct}%` }} />
                </div>
                <p className="text-xs text-[#5c574f]">
                  Est. shelter stay: <strong>{careCost.estDays} days</strong> · Total care cost:{" "}
                  <strong>${careCost.totalUsd} (RM {careCost.totalRm})</strong>
                </p>
              </div>

              <div className="grid grid-cols-3 gap-2">
                {[
                  { usd: 12, label: "10d Food" },
                  { usd: 25, label: "Vaccine+Vet" },
                  { usd: 50, label: "Full Pack" },
                ].map((tier) => (
                  <button
                    key={tier.usd}
                    type="button"
                    onClick={() => handleSponsor(tier.usd, tier.label)}
                    className="rounded-xl border border-[#1d5c48] bg-white p-2.5 text-center hover:bg-[#e6f2ed] transition"
                  >
                    <p className="text-sm font-bold text-[#1d5c48]">${tier.usd}</p>
                    <p className="text-[10px] text-[#5c574f]">{tier.label}</p>
                  </button>
                ))}
              </div>
              <p className="text-[10px] text-[#5c574f]">
                Simulated Stripe test-mode flow — no real card or payment is processed.
              </p>

              {donationLog.length > 0 && (
                <div className="space-y-1.5 border-t border-[#dfd8cb] pt-3">
                  <p className="text-xs font-semibold">Recent Simulated Pledges</p>
                  {donationLog.map((d, i) => (
                    <div key={i} className="flex items-center justify-between text-[11px] text-[#5c574f]">
                      <span>{d.petName} · {d.label}</span>
                      <span className="font-semibold text-[#1d5c48]">+${d.usd}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}

        {/* Tab 2: Photo & Poster Studio */}
        {tab === "poster" && (
          <div className="grid gap-6 lg:grid-cols-12 items-start">
            <section className="card p-5 lg:col-span-5 space-y-4">
              <div>
                <h2 className="font-display text-2xl leading-tight">Local Photo Doctor</h2>
                <p className="text-xs text-[#5c574f]">
                  Runs in-browser on Canvas — photos never leave your device ($0 upload/inference cost).
                </p>
              </div>
              <input
                ref={fileRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => handlePhotoUpload(e.target.files?.[0])}
              />
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="flex w-full flex-col items-center justify-center rounded-xl border border-dashed border-[#c2b9aa] bg-[#faf8f3] p-5 text-center hover:border-[#1d5c48] transition"
              >
                {photo ? (
                  <img src={photo.dataUrl} alt="Uploaded pet preview" className="max-h-60 rounded-lg object-contain" />
                ) : (
                  <div className="py-8 space-y-2">
                    <Upload className="mx-auto h-6 w-6 text-[#1d5c48]" />
                    <p className="text-xs font-medium">Upload any pet photo</p>
                    <p className="text-[11px] text-[#5c574f]">Instant lighting, contrast &amp; sharpness check</p>
                  </div>
                )}
              </button>

              {photo && (
                <div className="rounded-xl border border-[#dfd8cb] bg-[#faf8f3] p-3.5 space-y-2">
                  <div className="flex items-center justify-between text-xs font-semibold">
                    <span>Pixel Quality Score</span>
                    <span className="text-[#1d5c48]">{photo.overallScore}/100</span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[11px] text-[#5c574f]">
                    <span>Light: {photo.brightness}/255</span>
                    <span>Sharp: {photo.sharpness}</span>
                    <span>Contrast: {photo.contrast}</span>
                  </div>
                  <ul className="space-y-1 text-[11px]">
                    {photo.tips.map((t) => (
                      <li key={t} className="flex items-start gap-1.5">
                        <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#1d5c48]" />
                        <span>{t}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </section>

            <section className="card p-5 lg:col-span-7 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold">Pawpularity Composition Flags (9,912 Real Photos)</h3>
                  <p className="text-[11px] text-[#5c574f]">
                    Honest Ridge baseline: metadata alone has R² ≈ 0 (RMSE 20.59), so we pair flags with live pixel checks.
                  </p>
                </div>
                {pawResult && (
                  <span className="rounded-full bg-[#e6f2ed] px-3 py-1 text-xs font-semibold text-[#1d5c48]">
                    Est. {pawResult.score.toFixed(1)} / 100
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {Object.keys(PAW_FLAG_TIPS).map((flag) => (
                  <button
                    key={flag}
                    type="button"
                    onClick={() => setPawFlags((prev) => ({ ...prev, [flag]: prev[flag] ? 0 : 1 }))}
                    className={`rounded-lg border p-2 text-left text-xs transition ${
                      pawFlags[flag]
                        ? "border-[#1d5c48] bg-[#e6f2ed] text-[#1d5c48]"
                        : "border-[#dfd8cb] bg-white text-[#5c574f]"
                    }`}
                  >
                    <p className="font-semibold">{pawFlags[flag] ? "✓ " : ""}{flag}</p>
                    <p className="text-[10px] opacity-80">{PAW_FLAG_TIPS[flag]}</p>
                  </button>
                ))}
              </div>

              <div className="rounded-xl border border-[#dfd8cb] bg-[#faf8f3] p-4 space-y-3">
                <p className="text-xs font-semibold">Auto-Drafted Adoption &amp; Fundraising Bio</p>
                <p className="text-xs text-[#4a4640] leading-relaxed">{adoptionBio}</p>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(adoptionBio);
                      setBioCopied(true);
                      setTimeout(() => setBioCopied(false), 2000);
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#dfd8cb] bg-white px-3 py-2 text-xs font-medium hover:bg-[#ede8dd] transition"
                  >
                    <Copy className="h-3.5 w-3.5" />
                    {bioCopied ? "Copied!" : "Copy Bio"}
                  </button>
                  <button
                    type="button"
                    onClick={handleDownloadPoster}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#1d5c48] px-3 py-2 text-xs font-semibold text-white hover:bg-[#154536] transition"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download Fundraising Poster PNG
                  </button>
                  <button
                    type="button"
                    onClick={() => setPackUnlocked(true)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#b4532a] bg-white px-3 py-2 text-xs font-semibold text-[#b4532a] hover:bg-orange-50 transition"
                  >
                    {packUnlocked ? "HD Pack Unlocked (Demo)" : "Premium HD Pack ($2.99 Sim)"}
                  </button>
                </div>
              </div>
            </section>
          </div>
        )}

        {/* Tab 3: Anti-Bot & Sponsor Match */}
        {tab === "antibot" && (
          <div className="grid gap-6 lg:grid-cols-12 items-start">
            <section className="card p-5 lg:col-span-7 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-display text-2xl leading-tight">Anti-Bot Sponsor Match Filter</h2>
                  <p className="text-xs text-[#5c574f]">
                    Protects Corporate Sponsor Match Pools from click farms using our exported logistic detector (documented synthetic benchmark).
                  </p>
                </div>
                <div className="flex gap-2">
                  <button type="button" onClick={() => applyPreset("human")} className="rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1 text-xs font-medium hover:bg-[#e6f2ed]">
                    Load Human
                  </button>
                  <button type="button" onClick={() => applyPreset("bot")} className="rounded-lg border border-[#dfd8cb] bg-white px-2.5 py-1 text-xs font-medium hover:bg-red-50">
                    Load Bot Burst
                  </button>
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2 text-xs">
                <label className="space-y-1">
                  <div className="flex justify-between"><span>Events / min</span><strong>{eventsPerMin.toFixed(1)}</strong></div>
                  <input type="range" min={0.5} max={40} step={0.5} value={eventsPerMin} onChange={(e) => setEventsPerMin(Number(e.target.value))} className="w-full accent-[#1d5c48]" />
                </label>
                <label className="space-y-1">
                  <div className="flex justify-between"><span>Timing Variance (CV)</span><strong>{timingCv.toFixed(2)}</strong></div>
                  <input type="range" min={0.02} max={1.5} step={0.02} value={timingCv} onChange={(e) => setTimingCv(Number(e.target.value))} className="w-full accent-[#1d5c48]" />
                </label>
                <label className="space-y-1">
                  <div className="flex justify-between"><span>Duplicate Hash Ratio</span><strong>{Math.round(dupRatio * 100)}%</strong></div>
                  <input type="range" min={0} max={1} step={0.02} value={dupRatio} onChange={(e) => setDupRatio(Number(e.target.value))} className="w-full accent-[#1d5c48]" />
                </label>
                <label className="space-y-1">
                  <div className="flex justify-between"><span>Session Dwell (sec)</span><strong>{dwellSec}s</strong></div>
                  <input type="range" min={1} max={180} step={1} value={dwellSec} onChange={(e) => setDwellSec(Number(e.target.value))} className="w-full accent-[#1d5c48]" />
                </label>
              </div>

              <label className="inline-flex items-center gap-2 text-xs cursor-pointer">
                <input type="checkbox" checked={verifiedDevice} onChange={(e) => setVerifiedDevice(e.target.checked)} className="h-4 w-4 accent-[#1d5c48]" />
                <span>Verified Device / Session Cookie Present</span>
              </label>

              <div>
                <button
                  type="button"
                  onClick={handleSimulateEvent}
                  className="inline-flex items-center gap-2 rounded-lg bg-[#1d5c48] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#154536] transition"
                >
                  <ShieldCheck className="h-4 w-4" />
                  Run Engagement Check (+$0.50 match if human)
                </button>
              </div>

              {lastDecision && (
                <div
                  className={`rounded-xl border p-3 text-xs flex items-center gap-2 ${
                    lastDecision.blocked
                      ? "border-red-200 bg-red-50 text-red-900"
                      : "border-[#c9e1d7] bg-[#e6f2ed] text-[#1d5c48]"
                  }`}
                >
                  {lastDecision.blocked ? <AlertTriangle className="h-4 w-4" /> : <CheckCircle2 className="h-4 w-4" />}
                  <span>
                    {lastDecision.blocked
                      ? `Blocked as suspected bot (score ${(lastDecision.prob * 100).toFixed(1)}%). Sponsor match pool protected.`
                      : `Verified human share (bot score ${(lastDecision.prob * 100).toFixed(1)}%). +$0.50 unlocked from Corporate Match Pool.`}
                  </span>
                </div>
              )}
            </section>

            <section className="card p-5 lg:col-span-5 space-y-3">
              <h3 className="text-sm font-semibold">Live Integrity Telemetry</h3>
              <div className="grid grid-cols-2 gap-3 text-center">
                <div className="rounded-xl border border-[#dfd8cb] bg-[#faf8f3] p-3">
                  <p className="font-display text-3xl text-[#1d5c48]">{verifiedCount}</p>
                  <p className="text-[11px] text-[#5c574f]">Verified Shares</p>
                </div>
                <div className="rounded-xl border border-[#dfd8cb] bg-[#faf8f3] p-3">
                  <p className="font-display text-3xl text-[#b4532a]">{blockedCount}</p>
                  <p className="text-[11px] text-[#5c574f]">Bots Blocked</p>
                </div>
              </div>
              <div className="rounded-xl border border-[#c9e1d7] bg-[#e6f2ed] p-3.5 text-center">
                <p className="text-[11px] text-[#1d5c48]">Simulated Corporate Match Unlocked</p>
                <p className="font-display text-3xl text-[#1d5c48]">${matchPoolUnlocked.toFixed(2)}</p>
              </div>
              <p className="text-[11px] text-[#5c574f]">
                Benchmark metrics (synthetic): ROC-AUC <strong>1.000</strong> · Precision <strong>1.000</strong> · Recall <strong>0.9975</strong> · F1 <strong>0.9987</strong>.
              </p>
            </section>
          </div>
        )}

        {/* Tab 4: Model Card & Unit Economics */}
        {tab === "economics" && bundle && (
          <div className="space-y-6">
            <div className="grid gap-4 md:grid-cols-4">
              <div className="card p-5 space-y-1">
                <p className="text-xs text-[#5c574f]">Monthly Hosting + Inference / 1k MAU</p>
                <p className="font-display text-4xl text-[#1d5c48]">$0.00</p>
                <p className="text-[11px] text-[#5c574f]">Static export + 13 KB client-side JSON weights.</p>
              </div>
              <div className="card p-5 space-y-1">
                <p className="text-xs text-[#5c574f]">Long-Stay Risk (14,993 Real Pets)</p>
                <p className="font-display text-4xl text-[#171614]">AUC 0.719</p>
                <p className="text-[11px] text-[#5c574f]">Grouped CV (RescuerID) · PR-AUC 0.486 vs 0.280 base.</p>
              </div>
              <div className="card p-5 space-y-1">
                <p className="text-xs text-[#5c574f]">Pawpularity (9,912 Real Photos)</p>
                <p className="font-display text-4xl text-[#171614]">RMSE 20.59</p>
                <p className="text-[11px] text-[#5c574f]">5-fold CV vs 20.59 mean baseline (honest null finding).</p>
              </div>
              <div className="card p-5 space-y-1">
                <p className="text-xs text-[#5c574f]">Anti-Bot Benchmark (Synthetic)</p>
                <p className="font-display text-4xl text-[#171614]">F1 0.999</p>
                <p className="text-[11px] text-[#5c574f]">2,000 documented events; ready to tune on live logs.</p>
              </div>
            </div>

            <section className="card p-5 overflow-x-auto space-y-3">
              <h2 className="font-display text-2xl leading-tight">Unit Economics per 1,000 Active Users (MAU)</h2>
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-[#dfd8cb] text-[#5c574f]">
                    <th className="py-2 pr-3">Scenario</th>
                    <th className="py-2 pr-3">Sponsor Conv.</th>
                    <th className="py-2 pr-3">Poster Pack ($2.99)</th>
                    <th className="py-2 pr-3">Match Grants</th>
                    <th className="py-2 pr-3">Op. Cost</th>
                    <th className="py-2">Net / 1k MAU</th>
                  </tr>
                </thead>
                <tbody>
                  {bundle.unit_economics.scenarios.map((s) => (
                    <tr key={s.name} className="border-b border-[#ede8dd]">
                      <td className="py-2.5 pr-3 font-semibold">{s.name}</td>
                      <td className="py-2.5 pr-3">{s.sponsor_conv_pct}% × ${s.avg_sponsor_usd}</td>
                      <td className="py-2.5 pr-3">{s.poster_conv_pct}% × ${s.poster_price_usd}</td>
                      <td className="py-2.5 pr-3">${s.sponsor_match_usd}</td>
                      <td className="py-2.5 pr-3 text-[#1d5c48] font-medium">$0.00</td>
                      <td className="py-2.5 font-bold text-[#1d5c48]">${s.net_usd_per_1k_mau.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-[11px] text-[#5c574f]">
                All payments and sponsor matches are simulated for judging. Reproducible Kaggle Notebook: <code>notebook/pawlift_ml_pipeline.ipynb</code> (MIT code / CC BY 4.0 docs).
              </p>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
