import math
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from .constitution import Palette
from .timeline import TimelineController, hex_to_rgb, lerp_color

VALID_MOON_PHASES = ("new_moon", "crescent", "quarter", "gibbous", "full")

@dataclass(frozen=True)
class _CosmicLock:
    SUN_RADIUS_RATIO: float = 0.026
    MOON_RADIUS_RATIO: float = 0.017
    ARC_WIDTH_START: float = 0.86
    ARC_WIDTH_SPAN: float = 0.72
    ZENITH_MARGIN: float = 0.14
    STAR_COUNT: int = 180
    STAR_ANGULAR_SPEED: float = 0.00018

_LOCK = _CosmicLock()

class SkyCelestialSystem:
    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 42,
        moon_phase: str = "full",
        horizon_ratio: float = 0.58,
        sky_tint: str | None = None,
        brightness_scale: float = 1.0,
    ):
        self.w, self.h = width, height
        self.moon_phase = moon_phase if moon_phase in VALID_MOON_PHASES else "full"

        self.horizon_ratio = float(np.clip(horizon_ratio, 0.35, 0.85))
        self.sky_tint = hex_to_rgb(sky_tint) if sky_tint else None
        self.brightness_scale = float(np.clip(brightness_scale, 0.5, 1.3))

        self.rng = np.random.default_rng(seed)
        self.y_grad = np.linspace(0.84, 1.16, self.h, dtype=np.float32)[:, np.newaxis, np.newaxis]

        n = _LOCK.STAR_COUNT
        self.pole_x = self.w * 0.22
        self.pole_y = -self.h * 0.15
        max_r = math.hypot(self.w, self.h * self.horizon_ratio)
        self.star_r = self.rng.uniform(self.h * 0.18, max_r, size=n).astype(np.float32)
        self.star_theta0 = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)

        self.stars_size = self.rng.choice([1, 2, 3], size=n, p=[0.74, 0.21, 0.05])
        self.stars_base = self.rng.uniform(0.30, 0.95, size=n).astype(np.float32)
        self.stars_phase1 = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)
        self.stars_phase2 = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)
        self.stars_freq1 = self.rng.uniform(1.8, 4.5, size=n).astype(np.float32)
        self.stars_freq2 = self.rng.uniform(5.0, 11.0, size=n).astype(np.float32)
        self.stars_warmth = self.rng.uniform(0.0, 0.35, size=n).astype(np.float32)

    def _compute_celestial_coords(self, angle: float, is_sun: bool) -> tuple[int, int, float]:
        eff_angle = angle if is_sun else (angle + math.pi)
        altitude = math.sin(eff_angle)
        prog = 0.5 * (1.0 - math.cos(eff_angle))

        x = int(self.w * (_LOCK.ARC_WIDTH_START - _LOCK.ARC_WIDTH_SPAN * prog))
        horizon_y = self.h * self.horizon_ratio
        zenith_y = self.h * _LOCK.ZENITH_MARGIN
        y = int(horizon_y - max(-0.25, altitude) * (horizon_y - zenith_y))
        return x, y, altitude

    def _draw_radial_glow(self, layer: Image.Image, cx: int, cy: int, max_radius: int, color_rgb: np.ndarray, peak_alpha: float):
        if peak_alpha <= 0.01 or max_radius <= 2:
            return
        x0, y0 = max(0, cx - max_radius), max(0, cy - max_radius)
        x1, y1 = min(self.w, cx + max_radius), min(self.h, cy + max_radius)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist_norm = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / float(max_radius)
        falloff = np.exp(-3.6 * (dist_norm ** 1.7)) * np.clip(1.0 - dist_norm, 0.0, 1.0)
        alpha_patch = np.clip(falloff * peak_alpha * 255.0, 0, 255).astype(np.uint8)

        patch = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        patch[:, :, 0] = int(color_rgb[0])
        patch[:, :, 1] = int(color_rgb[1])
        patch[:, :, 2] = int(color_rgb[2])
        patch[:, :, 3] = alpha_patch
        layer.alpha_composite(Image.fromarray(patch, mode="RGBA"), dest=(x0, y0))
    def get_sky_background(self, sky_rgb: np.ndarray, sun_alt: float) -> np.ndarray:
        clay_rgb = hex_to_rgb(Palette.WARM_CLAY)
        cream_rgb = hex_to_rgb(Palette.SOFT_CREAM)

        base_sky = sky_rgb.copy()
        if self.sky_tint is not None:
            base_sky = lerp_color(base_sky, self.sky_tint, 0.22)
        base_sky = np.clip(base_sky * self.brightness_scale, 0.0, 255.0)

        bg = np.broadcast_to(base_sky * self.y_grad, (self.h, self.w, 3)).copy()

        if -0.12 <= sun_alt <= 0.28:
            horizon_glow = math.exp(-((sun_alt - 0.04) / 0.11) ** 2) * 0.52
            horizon_px = self.h * self.horizon_ratio
            glow_band = np.exp(-((np.arange(self.h) - horizon_px) / (self.h * 0.18)) ** 2)[:, np.newaxis, np.newaxis]
            horizon_tint = lerp_color(clay_rgb, cream_rgb, 0.25)
            bg = lerp_color(bg, horizon_tint, np.clip(glow_band * horizon_glow, 0.0, 0.65))
        return bg

    def _draw_moon_phase(self, layer: Image.Image, draw: ImageDraw.ImageDraw, mx: int, my: int, r: int, cream_rgb: np.ndarray, dark_sky_col: tuple, alpha_scale: float):
        if alpha_scale <= 0.01:
            return
        cream_col = tuple(cream_rgb.astype(int))
        phase_lum = {"new_moon": 0.12, "crescent": 0.45, "quarter": 0.65, "gibbous": 0.85, "full": 1.0}[self.moon_phase]

        self._draw_radial_glow(layer, mx, my, int(r * 7.5), cream_rgb, peak_alpha=0.22 * alpha_scale * phase_lum)
        self._draw_radial_glow(layer, mx, my, int(r * 2.8), cream_rgb, peak_alpha=0.35 * alpha_scale * phase_lum)

        if self.moon_phase == "new_moon":
            draw.ellipse([mx - r, my - r, mx + r, my + r], outline=cream_col + (int(45 * alpha_scale),), width=1)
            return

        draw.ellipse([mx - r, my - r, mx + r, my + r], fill=cream_col + (int(210 * alpha_scale),))
        mask_a = int(245 * alpha_scale)
        if self.moon_phase == "crescent":
            draw.ellipse([mx - r + int(r * 0.58), my - r, mx + r + int(r * 0.58), my + r], fill=dark_sky_col + (mask_a,))
        elif self.moon_phase == "quarter":
            draw.rectangle([mx, my - r, mx + r + 1, my + r + 1], fill=dark_sky_col + (mask_a,))
        elif self.moon_phase == "gibbous":
            draw.ellipse([mx + int(r * 0.38), my - r, mx + r + int(r * 0.88), my + r], fill=dark_sky_col + (int(225 * alpha_scale),))

    def render_sky(self, sim_t: float, state: dict) -> np.ndarray:
        sky_rgb = state["sky_color"]
        is_sleep = bool(state.get("is_sleep", False))
        angle = float(state["solar_angle"]) if "solar_angle" in state else TimelineController.compute_solar_angle(sim_t)
        sun_alt = float(state["sun_altitude"]) if "sun_altitude" in state else math.sin(angle)

        cream_rgb = hex_to_rgb(Palette.SOFT_CREAM)
        clay_rgb = hex_to_rgb(Palette.WARM_CLAY)
        frame = self.get_sky_background(sky_rgb, sun_alt)

        star_vis = 1.0 if is_sleep else (0.0 if sun_alt > -0.02 else float(np.clip((-sun_alt - 0.02) / 0.18, 0.0, 1.0)))

        if star_vis > 0.01:
            horizon_limit = int(self.h * self.horizon_ratio)
            theta = self.star_theta0 + sim_t * _LOCK.STAR_ANGULAR_SPEED
            xs = np.round(self.pole_x + self.star_r * np.cos(theta)).astype(int)
            ys = np.round(self.pole_y + self.star_r * np.sin(theta)).astype(int)

            rate = 0.35 if is_sleep else 1.0
            scint = 0.72 + 0.18 * np.sin(sim_t * self.stars_freq1 * rate + self.stars_phase1) + 0.10 * np.cos(sim_t * self.stars_freq2 * rate + self.stars_phase2)
            alt_factor = np.clip(ys / max(1.0, float(horizon_limit)), 0.2, 1.0)
            scint = 1.0 - (1.0 - scint) * (0.5 + 0.7 * alt_factor)
            brightness = self.stars_base * scint * star_vis * (0.65 if is_sleep else 1.0)

            valid = (xs >= 4) & (xs < self.w - 5) & (ys >= 4) & (ys < horizon_limit - 5)
            for x, y, s, b, w_mix in zip(xs[valid], ys[valid], self.stars_size[valid], brightness[valid], self.stars_warmth[valid]):
                star_col = lerp_color(cream_rgb, clay_rgb, float(w_mix))
                frame[y:y + s, x:x + s] = frame[y:y + s, x:x + s] * (1.0 - b) + star_col * b
                if s >= 2 and b > 0.45:
                    hb = b * 0.32
                    frame[y - 1:y + s + 1, x:x + s] = frame[y - 1:y + s + 1, x:x + s] * (1.0 - hb) + star_col * hb
                    frame[y:y + s, x - 1:x + s + 1] = frame[y:y + s, x - 1:x + s + 1] * (1.0 - hb) + star_col * hb

        celestial_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(celestial_layer, "RGBA")

        if not is_sleep:
            sun_x, sun_y, s_alt = self._compute_celestial_coords(angle, is_sun=True)
            if s_alt > -0.10:
                sun_alpha = float(np.clip((s_alt + 0.10) / 0.16, 0.0, 1.0))
                sun_r = max(4, int(self.h * _LOCK.SUN_RADIUS_RATIO))
                warmth = float(np.clip(1.0 - max(0.0, s_alt) / 0.45, 0.0, 1.0))
                halo_col = lerp_color(cream_rgb, clay_rgb, warmth * 0.85)
                core_col = lerp_color(cream_rgb, clay_rgb, warmth * 0.35)

                self._draw_radial_glow(celestial_layer, sun_x, sun_y, int(sun_r * 7.5), halo_col, peak_alpha=0.28 * sun_alpha)
                self._draw_radial_glow(celestial_layer, sun_x, sun_y, int(sun_r * 2.6), core_col, peak_alpha=0.55 * sun_alpha)
                draw.ellipse([sun_x - sun_r, sun_y - sun_r, sun_x + sun_r, sun_y + sun_r], fill=tuple(core_col.astype(int)) + (int(235 * sun_alpha),))

        if is_sleep:
            moon_x, moon_y, moon_alpha = int(self.w * (0.30 + 0.04 * math.sin(sim_t / 3600.0))), int(self.h * 0.22), 0.72
        else:
            moon_x, moon_y, m_alt = self._compute_celestial_coords(angle, is_sun=False)
            moon_alpha = float(np.clip((m_alt + 0.05) / 0.18, 0.0, 1.0)) if m_alt > -0.05 else 0.0

        if moon_alpha > 0.01:
            moon_r = max(3, int(self.h * _LOCK.MOON_RADIUS_RATIO))
            dark_sky_col = tuple(np.clip(sky_rgb * 0.90, 0, 255).astype(int))
            self._draw_moon_phase(celestial_layer, draw, moon_x, moon_y, moon_r, cream_rgb, dark_sky_col, moon_alpha)

        horizon_cut = int(self.h * self.horizon_ratio) + 4
        if horizon_cut < self.h:
            celestial_arr = np.array(celestial_layer, dtype=np.uint8)
            celestial_arr[horizon_cut:, :, 3] = 0
            celestial_layer = Image.fromarray(celestial_arr, mode="RGBA")

        celestial_layer = celestial_layer.filter(ImageFilter.GaussianBlur(radius=1.2))
        base_img = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).convert("RGBA")
        return np.array(Image.alpha_composite(base_img, celestial_layer).convert("RGB"), dtype=np.float32)
