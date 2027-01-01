import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from .constitution import Palette, Specs
from .timeline import hex_to_rgb, lerp_color

VALID_MOON_PHASES = ("new_moon", "crescent", "quarter", "gibbous", "full")

class SkyCelestialSystem:
    def __init__(self, width: int, height: int, seed: int = 42, moon_phase: str = "full"):
        self.w, self.h = width, height
        self.moon_phase = moon_phase if moon_phase in VALID_MOON_PHASES else "full"
        self.rng = np.random.default_rng(seed)
        self.y_grad = np.linspace(0.84, 1.16, self.h, dtype=np.float32)[:, np.newaxis, np.newaxis]

        num_stars = 140
        self.stars_x = self.rng.integers(12, self.w - 12, size=num_stars)
        self.stars_y = self.rng.integers(12, int(self.h * 0.50), size=num_stars)
        self.stars_size = self.rng.choice([1, 2], size=num_stars, p=[0.82, 0.18])
        self.stars_base = self.rng.uniform(0.35, 0.85, size=num_stars)
        self.stars_phase = self.rng.uniform(0.0, 2.0 * math.pi, size=num_stars)
        self.stars_freq = self.rng.uniform(0.15, 0.40, size=num_stars)

    def get_sky_background(self, sky_rgb: np.ndarray, chapter: int, t_cycle: float) -> np.ndarray:
        clay_rgb = hex_to_rgb(Palette.WARM_CLAY)
        dawn_dur = max(Specs.DAWN_BRIDGE_SEC, 480.0)
        dawn_start = Specs.CORE_SEC - dawn_dur

        bg = np.broadcast_to(sky_rgb * self.y_grad, (self.h, self.w, 3)).copy()
        horizon_glow = 0.0
        if chapter == 2:
            horizon_glow = math.sin(((t_cycle - 2 * Specs.CHAPTER_SEC) / Specs.CHAPTER_SEC) * math.pi) * 0.45
        elif t_cycle >= dawn_start:
            horizon_glow = math.sin(((t_cycle - dawn_start) / dawn_dur) * math.pi) * 0.40

        if horizon_glow > 0.01:
            glow_band = np.exp(-((np.arange(self.h) - self.h * 0.54) / (self.h * 0.16)) ** 2)[:, np.newaxis, np.newaxis]
            bg = lerp_color(bg, clay_rgb, np.clip(glow_band * horizon_glow, 0.0, 0.6))
        return bg

    def _draw_moon_phase(self, draw: ImageDraw.ImageDraw, mx: int, my: int, r: int, cream_col: tuple, dark_sky_col: tuple, alpha_scale: float):
        a_halo = int(32 * alpha_scale)
        a_body = int(175 * alpha_scale)
        if a_body <= 2:
            return
        if self.moon_phase == "new_moon":
            draw.ellipse([mx - r, my - r, mx + r, my + r], outline=cream_col + (int(40 * alpha_scale),), width=1)
            return

        draw.ellipse([mx - r * 2.6, my - r * 2.6, mx + r * 2.6, my + r * 2.6], fill=cream_col + (a_halo,))
        draw.ellipse([mx - r, my - r, mx + r, my + r], fill=cream_col + (a_body,))

        mask_a = int(235 * alpha_scale)
        if self.moon_phase == "crescent":
            draw.ellipse([mx - r + int(r * 0.55), my - r, mx + r + int(r * 0.55), my + r], fill=dark_sky_col + (mask_a,))
        elif self.moon_phase == "quarter":
            draw.rectangle([mx, my - r, mx + r + 1, my + r + 1], fill=dark_sky_col + (mask_a,))
        elif self.moon_phase == "gibbous":
            draw.ellipse([mx + int(r * 0.35), my - r, mx + r + int(r * 0.85), my + r], fill=dark_sky_col + (int(215 * alpha_scale),))

    def render_sky(self, sim_t: float, state: dict) -> np.ndarray:
        sky_rgb, chapter = state["sky_color"], state["chapter"]
        is_sleep = bool(state.get("is_sleep", False))
        cream_rgb = hex_to_rgb(Palette.SOFT_CREAM)
        clay_rgb = hex_to_rgb(Palette.WARM_CLAY)
        t_cycle = sim_t % Specs.CORE_SEC
        day_total_sec = 3 * Specs.CHAPTER_SEC
        dawn_dur = max(Specs.DAWN_BRIDGE_SEC, 480.0)
        dawn_start = Specs.CORE_SEC - dawn_dur

        frame = self.get_sky_background(sky_rgb, chapter, t_cycle)

        star_vis = 1.0 if is_sleep else 0.0
        if not is_sleep:
            if t_cycle >= dawn_start:
                star_vis = max(0.0, 1.0 - (t_cycle - dawn_start) / (dawn_dur * 0.65))
            elif chapter == 3:
                star_vis = min(1.0, (t_cycle - day_total_sec) / 450.0)

        if star_vis > 0.01:
            stars_map = np.zeros((self.h, self.w, 1), dtype=np.float32)
            drift_rate = 0.005 if is_sleep else 0.04
            drift = int((sim_t * drift_rate) % self.w)
            twinkle = (0.92 + 0.08 * np.sin(sim_t * 0.08 + self.stars_phase)) if is_sleep else (0.82 + 0.18 * np.sin(sim_t * self.stars_freq + self.stars_phase))
            brightness = self.stars_base * twinkle * star_vis * (0.65 if is_sleep else 1.0)
            xs = (self.stars_x - drift) % self.w
            for x, y, s, b in zip(xs, self.stars_y, self.stars_size, brightness):
                stars_map[y:y + s, x:x + s, 0] = b
            frame = frame * (1.0 - stars_map) + cream_rgb * stars_map

        celestial_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(celestial_layer, "RGBA")

        if not is_sleep and t_cycle < day_total_sec + 300.0:
            sun_prog = min(1.0, t_cycle / day_total_sec)
            sun_alpha = 1.0 if t_cycle < day_total_sec - 450.0 else max(0.0, (day_total_sec + 300.0 - t_cycle) / 750.0)
            if sun_alpha > 0.01:
                sun_x = int(self.w * (0.82 - 0.64 * sun_prog))
                sun_arc = math.sin(sun_prog * math.pi)
                sun_y = int(self.h * (0.56 - 0.40 * sun_arc))
                halo_col = tuple(lerp_color(cream_rgb, clay_rgb, 1.0 - sun_arc).astype(int))
                core_col = tuple(lerp_color(cream_rgb, clay_rgb, (1.0 - sun_arc) * 0.65).astype(int))
                draw.ellipse([sun_x - 95, sun_y - 95, sun_x + 95, sun_y + 95], fill=halo_col + (int(42 * sun_alpha),))
                draw.ellipse([sun_x - 34, sun_y - 34, sun_x + 34, sun_y + 34], fill=core_col + (int(195 * sun_alpha),))

        if is_sleep or t_cycle >= day_total_sec - 150.0:
            if is_sleep:
                moon_alpha = 0.70
                moon_x = int(self.w * (0.28 + 0.03 * math.sin(sim_t / 3600.0)))
                moon_y = int(self.h * 0.22)
            else:
                moon_span = (Specs.CORE_SEC - day_total_sec)
                moon_prog = float(np.clip((t_cycle - day_total_sec) / moon_span, 0.0, 1.0))
                fade_in = min(1.0, max(0.0, (t_cycle - (day_total_sec - 150.0)) / 600.0))
                fade_out = 1.0 if t_cycle < dawn_start else max(0.0, 1.0 - (t_cycle - dawn_start) / (dawn_dur * 0.7))
                moon_alpha = fade_in * fade_out
                moon_x = int(self.w * (0.78 - 0.56 * moon_prog))
                moon_arc = math.sin(moon_prog * math.pi)
                moon_y = int(self.h * (0.52 - 0.34 * moon_arc))

            if moon_alpha > 0.01:
                cream_col = tuple(cream_rgb.astype(int))
                dark_sky_col = tuple(np.clip(sky_rgb * 0.92, 0, 255).astype(int))
                self._draw_moon_phase(draw, moon_x, moon_y, 18, cream_col, dark_sky_col, moon_alpha)

        celestial_layer = celestial_layer.filter(ImageFilter.GaussianBlur(radius=3.5))
        base_img = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).convert("RGBA")
        composited = Image.alpha_composite(base_img, celestial_layer).convert("RGB")
        return np.array(composited, dtype=np.float32)
