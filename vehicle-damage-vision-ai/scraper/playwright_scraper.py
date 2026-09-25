import os
import sys
import time
import logging
import asyncio
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup

from src.config import RAW_DATA_DIR, SAMPLES_DIR
from scraper.deduplicator import ImageDeduplicatorAndFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class VehicleImageScraper:
    """
    Automated Scraper for Vehicle Damage & Automotive Inspection Datasets.
    Supports asynchronous page scrolling, image extraction, and real-time pHash deduplication.
    """

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or RAW_DATA_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.deduplicator = ImageDeduplicatorAndFilter()
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }

    def download_image(self, url: str, filename_prefix: str = "scraped") -> Optional[Path]:
        """
        Downloads an individual image from URL and validates it with the Deduplicator quality gate.
        """
        try:
            resp = requests.get(url, headers=self.headers, timeout=10, stream=True)
            if resp.status_code != 200:
                return None

            timestamp = int(time.time() * 1000)
            temp_path = self.output_dir / f"temp_{timestamp}.jpg"
            
            with open(temp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)

            # Pass through Deduplicator
            is_valid, reason, meta = self.deduplicator.inspect_and_filter(temp_path)
            if not is_valid:
                logger.info(f"Discarding scraped image ({reason})")
                temp_path.unlink(missing_ok=True)
                return None

            # Keep and rename to canonical format
            final_path = self.output_dir / f"{filename_prefix}_{meta['phash'][:8]}_{timestamp}.jpg"
            temp_path.rename(final_path)
            logger.info(f"Saved & Verified: {final_path.name} (Blur: {meta['blur_score']}, Res: {meta['width']}x{meta['height']})")
            return final_path

        except Exception as e:
            logger.warning(f"Failed to download image {url}: {e}")
            return None

    def scrape_from_urls(self, image_urls: List[str], label_tag: str = "vehicle") -> List[Path]:
        """
        Downloads a batch of image URLs and runs the quality gate.
        """
        saved = []
        logger.info(f"Starting batch download of {len(image_urls)} images for tag '{label_tag}'...")
        for i, url in enumerate(image_urls):
            path = self.download_image(url, filename_prefix=label_tag)
            if path:
                saved.append(path)
            time.sleep(0.2) # Polite scraping delay
        return saved

    async def scrape_dynamic_page_playwright(self, target_url: str, max_images: int = 20) -> List[Path]:
        """
        Asynchronously launches headless Playwright browser to scroll dynamic JS auction listings.
        """
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            logger.warning("Playwright is not installed. Install with `pip install playwright && playwright install`")
            return []

        saved_images = []
        logger.info(f"Launching Playwright scraper for: {target_url}")
        
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.set_viewport_size({"width": 1280, "height": 800})
            
            try:
                await page.goto(target_url, timeout=30000, wait_until="networkidle")
            except Exception as e:
                logger.warning(f"Navigation warning ({e}), continuing page parse...")

            # Simulated smooth scrolling to trigger lazy-loaded image tags
            for scroll_idx in range(5):
                await page.evaluate("window.scrollBy(0, 1000)")
                await asyncio.sleep(1.0)

            # Extract img tags
            img_elements = await page.query_selector_all("img")
            logger.info(f"Discovered {len(img_elements)} image elements on page.")

            for img_el in img_elements:
                src = await img_el.get_attribute("src") or await img_el.get_attribute("data-src")
                if src and src.startswith("http") and not any(ext in src.lower() for ext in [".svg", ".gif", "logo", "icon"]):
                    saved_path = self.download_image(src, filename_prefix="playwright_auto")
                    if saved_path:
                        saved_images.append(saved_path)
                    if len(saved_images) >= max_images:
                        break

            await browser.close()

        logger.info(f"Playwright scraping session complete: {len(saved_images)} high-quality images stored.")
        return saved_images

if __name__ == "__main__":
    scraper = VehicleImageScraper()
    print("Vehicle Image Scraper initialized ready for URLs or Playwright sessions.")
