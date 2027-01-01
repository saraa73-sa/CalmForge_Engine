import numpy as np
from PIL import Image, ImageFilter

class GouacheAesthetics:
    def __init__(self, width: int, height: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        raw_grain = rng.normal(0, 3.0, (height, width)).astype(np.float32)
        grain_img = Image.fromarray(np.clip(raw_grain + 128.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.1))
        self.paper_grain = (np.array(grain_img, dtype=np.float32) - 128.0)[:, :, np.newaxis]

        y, x = np.ogrid[:height, :width]
        cx, cy = width / 2.0, height / 2.0
        dist = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
        self.vignette = (1.0 - np.clip((dist - 0.52) * 0.36, 0.0, 0.26))[:, :, np.newaxis]

    def apply(self, frame: np.ndarray, is_sleep: bool = False) -> np.ndarray:
        pil_img = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8))
        softened = pil_img.filter(ImageFilter.GaussianBlur(radius=0.85))
        img = np.array(softened, dtype=np.float32) * 0.78 + frame.astype(np.float32) * 0.22

        grain_strength = 0.25 if is_sleep else 1.0
        img = (img + self.paper_grain * grain_strength) * self.vignette
        img = np.clip(img, 0.0, 255.0)
        if is_sleep:
            norm = img / 255.0
            # Preserve mountain/tree layers between 3% and 12% while keeping moon peak <= 14.5%
            lifted = 0.028 + 0.117 * np.power(norm, 0.45)
            img = np.clip(lifted, 0.0, 0.145) * 255.0
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def get_fade_alpha(elapsed: float, total_duration: float, fade_sec: float = 3.0) -> float:
        if elapsed < 0 or elapsed > total_duration:
            return 0.0
        if elapsed < fade_sec:
            return elapsed / fade_sec
        if elapsed > total_duration - fade_sec:
            return (total_duration - elapsed) / fade_sec
        return 1.0
