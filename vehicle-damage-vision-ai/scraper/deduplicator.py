import os
import sys
import logging
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import List, Dict, Tuple, Set, Optional, Any
from PIL import Image
import numpy as np

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class ImageDeduplicatorAndFilter:
    """
    Quality control & deduplication engine for web-scraped vehicle images.
    - Uses Perceptual Hashing (pHash) to detect exact and near-duplicate images.
    - Uses Laplacian Variance / Gradient Energy to detect and discard motion-blurred images.
    - Filters out low-resolution and corrupted files.
    """

    def __init__(
        self,
        hash_size: int = 8,
        hamming_distance_threshold: int = 5,
        min_width: int = 400,
        min_height: int = 300,
        min_blur_variance: float = 60.0
    ):
        self.hash_size = hash_size
        self.hamming_distance_threshold = hamming_distance_threshold
        self.min_width = min_width
        self.min_height = min_height
        self.min_blur_variance = min_blur_variance
        self.seen_hashes: Dict[str, Path] = {}

    def compute_phash(self, img: Image.Image) -> str:
        """Computes perceptual hash for an image."""
        if HAS_IMAGEHASH:
            try:
                return str(imagehash.phash(img, hash_size=self.hash_size))
            except Exception:
                pass
        
        # High quality fallback difference hash using numpy
        img_gray = img.convert("L").resize((self.hash_size + 1, self.hash_size), Image.Resampling.LANCZOS)
        pixels = np.array(img_gray)
        diff = pixels[:, 1:] > pixels[:, :-1]
        bit_str = "".join(["1" if b else "0" for b in diff.flatten()])
        return hex(int(bit_str, 2))[2:].zfill(16)

    def calculate_blur_variance(self, image_path: Path) -> float:
        """
        Calculates Laplacian variance or high-frequency gradient variance.
        """
        try:
            if HAS_CV2:
                cv_img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                if cv_img is not None:
                    return float(cv2.Laplacian(cv_img, cv2.CV_64F).var())

            # Pure PIL + NumPy Laplacian kernel approximation
            with Image.open(image_path) as im:
                gray = np.array(im.convert("L"), dtype=np.float32)
                # Compute discrete laplacian
                lap = (
                    -4 * gray[1:-1, 1:-1]
                    + gray[:-2, 1:-1]
                    + gray[2:, 1:-1]
                    + gray[1:-1, :-2]
                    + gray[1:-1, 2:]
                )
                return float(np.var(lap))
        except Exception as e:
            logger.warning(f"Error computing blur score for {image_path}: {e}")
            return 100.0

    @staticmethod
    def hamming_distance(hash1: str, hash2: str) -> int:
        """Calculates hamming distance between two hex string hashes."""
        try:
            val1 = int(hash1, 16)
            val2 = int(hash2, 16)
            return bin(val1 ^ val2).count("1")
        except ValueError:
            return 999

    def inspect_and_filter(self, image_path: Path) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Inspects an image against resolution, corruption, blur, and duplicate constraints.
        Returns: (is_valid, reason_or_status, metadata)
        """
        metadata = {
            "path": str(image_path),
            "width": 0,
            "height": 0,
            "blur_score": 0.0,
            "phash": "",
            "status": "rejected"
        }

        if not image_path.exists():
            return False, "File not found", metadata

        try:
            with Image.open(image_path) as img:
                w, h = img.size
                metadata["width"] = w
                metadata["height"] = h

                # 1. Resolution Check
                if w < self.min_width or h < self.min_height:
                    metadata["status"] = f"Rejected: Low resolution ({w}x{h} < {self.min_width}x{self.min_height})"
                    return False, metadata["status"], metadata

                # 2. Perceptual Hash
                p_hash = self.compute_phash(img)
                metadata["phash"] = p_hash

            # 3. Blur Variance Check
            blur_score = self.calculate_blur_variance(image_path)
            metadata["blur_score"] = round(blur_score, 2)
            if blur_score < self.min_blur_variance:
                metadata["status"] = f"Rejected: Blurry image (Variance {blur_score:.1f} < {self.min_blur_variance})"
                return False, metadata["status"], metadata

            # 4. Duplicate Check
            for existing_hash, existing_path in self.seen_hashes.items():
                dist = self.hamming_distance(p_hash, existing_hash)
                if dist <= self.hamming_distance_threshold:
                    metadata["status"] = f"Rejected: Duplicate of {existing_path.name} (Hamming dist: {dist})"
                    return False, metadata["status"], metadata

            # Passed all checks
            self.seen_hashes[p_hash] = image_path
            metadata["status"] = "Accepted (Clean & High Quality)"
            return True, "Accepted", metadata

        except Exception as e:
            metadata["status"] = f"Rejected: Corrupt image file ({e})"
            return False, metadata["status"], metadata

    def filter_directory(self, input_dir: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
        """
        Processes an entire directory of scraped images, filtering out duplicates and artifacts.
        """
        image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        all_files = [p for p in input_dir.iterdir() if p.suffix.lower() in image_extensions]
        
        accepted_files = []
        rejected_files = []

        logger.info(f"Analyzing {len(all_files)} scraped images in {input_dir}...")
        for img_p in all_files:
            is_valid, reason, meta = self.inspect_and_filter(img_p)
            if is_valid:
                accepted_files.append(meta)
                if output_dir:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    target = output_dir / img_p.name
                    with open(img_p, "rb") as src, open(target, "wb") as dst:
                        dst.write(src.read())
            else:
                rejected_files.append(meta)

        logger.info(f"Deduplication complete: {len(accepted_files)} Accepted, {len(rejected_files)} Discarded.")
        return {
            "total": len(all_files),
            "accepted_count": len(accepted_files),
            "rejected_count": len(rejected_files),
            "accepted": accepted_files,
            "rejected": rejected_files
        }

if __name__ == "__main__":
    from src.config import SAMPLES_DIR
    dedup = ImageDeduplicatorAndFilter()
    report = dedup.filter_directory(SAMPLES_DIR)
    print(f"Filter Summary: {report['accepted_count']} accepted / {report['total']} total")
