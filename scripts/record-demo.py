"""
Records a clean ~55-second 1280x720 WebM demo video and 4 screenshots
of PawLift Studio live on https://pawlift-studio.vercel.app/.

Outputs to: E:\\hackathon\\PetFinder\\demo-video\\
"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path(r"E:\hackathon\PetFinder\demo-video")
OUT_DIR.mkdir(parents=True, exist_ok=True)
APP_URL = "https://pawlift-studio.vercel.app/"


def pause(page, ms: int):
    page.wait_for_timeout(ms)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome")
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(OUT_DIR),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()

        # 1. Tab 1: Sponsor Triage (real 14,993-row weights)
        page.goto(APP_URL, wait_until="networkidle")
        page.wait_for_selector("text=Long-Stay Risk Triage", timeout=20000)
        pause(page, 2200)

        # Toggle medical needs & photo count to show instant <1 ms client-side ML re-scoring
        page.get_by_role("button", name="Medical Needs").click()
        pause(page, 1200)
        page.get_by_role("button", name="Has Video").click()
        pause(page, 1200)
        page.get_by_role("button", name="$25").click()
        pause(page, 1800)
        page.screenshot(path=str(OUT_DIR / "01-sponsor-triage.png"))

        # 2. Tab 2: Photo & Poster Studio
        page.get_by_role("button", name="2. Photo & Poster Studio").click()
        page.wait_for_selector("text=Local Photo Doctor", timeout=10000)
        pause(page, 1800)
        page.get_by_role("button", name="Blur").click()
        pause(page, 900)
        page.get_by_role("button", name="Copy Bio").click()
        pause(page, 900)
        page.get_by_role("button", name="Premium HD Pack ($2.99 Sim)").click()
        pause(page, 1600)
        page.screenshot(path=str(OUT_DIR / "02-photo-poster-studio.png"))

        # 3. Tab 3: Anti-Bot & Sponsor Match
        page.get_by_role("button", name="3. Sponsor Match & Anti-Bot").click()
        page.wait_for_selector("text=Anti-Bot Sponsor Match Filter", timeout=10000)
        pause(page, 1500)
        page.get_by_role("button", name="Load Human").click()
        pause(page, 800)
        page.get_by_role("button", name="Run Engagement Check").click()
        pause(page, 1800)
        page.get_by_role("button", name="Load Bot Burst").click()
        pause(page, 800)
        page.get_by_role("button", name="Run Engagement Check").click()
        pause(page, 2200)
        page.screenshot(path=str(OUT_DIR / "03-antibot-match.png"))

        # 4. Tab 4: Model Card & Unit Economics
        page.get_by_role("button", name="4. Model Card & Economics").click()
        page.wait_for_selector("text=Unit Economics per 1,000 Active Users", timeout=10000)
        pause(page, 2800)
        page.screenshot(path=str(OUT_DIR / "04-model-card-economics.png"))

        video_path = page.video.path()
        context.close()
        browser.close()

        target_webm = OUT_DIR / "pawlift-studio-demo.webm"
        if target_webm.exists():
            target_webm.unlink()
        os.rename(video_path, target_webm)
        print(f"VIDEO_SAVED={target_webm}")
        print(f"SIZE_MB={target_webm.stat().st_size / (1024 * 1024):.2f}")


if __name__ == "__main__":
    main()
