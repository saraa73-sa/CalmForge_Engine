import math
from dataclasses import dataclass
import numpy as np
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
    STAR_COUNT: int = 240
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
        self.y_coords = np.arange(self.h, dtype=np.float32)[:, np.newaxis, np.newaxis]

        n = _LOCK.STAR_COUNT
        self.pole_x = self.w * 0.22
        self.pole_y = -self.h * 0.15
        max_r = math.hypot(self.w, self.h * self.horizon_ratio)
        self.star_r = self.rng.uniform(self.h * 0.16, max_r, size=n).astype(np.float32)
        self.star_theta0 = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)

        self.stars_size = self.rng.choice([2, 3, 4], size=n, p=[0.68, 0.25, 0.07])
        self.stars_base = self.rng.uniform(0.55, 1.00, size=n).astype(np.float32)
        self.stars_phase1 = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)
        self.stars_phase2 = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)
        self.stars_freq1 = self.rng.uniform(2.0, 5.0, size=n).astype(np.float32)
        self.stars_freq2 = self.rng.uniform(6.0, 12.0, size=n).astype(np.float32)
        self.stars_warmth = self.rng.uniform(0.0, 0.30, size=n).astype(np.float32)

    def _compute_celestial_coords(self, angle: float, is_sun: bool) -> tuple[int, int, float, bool]:
        eff_angle = (angle if is_sun else (angle + math.pi)) % (2.0 * math.pi)
        is_above_horizon = (0.0 <= eff_angle <= math.pi)
        altitude = math.sin(eff_angle)
        prog = 0.5 * (1.0 - math.cos(eff_angle))

        x = int(self.w * (_LOCK.ARC_WIDTH_START - _LOCK.ARC_WIDTH_SPAN * prog))
        horizon_y = self.h * self.horizon_ratio
        zenith_y = self.h * _LOCK.ZENITH_MARGIN
        y = int(horizon_y - max(0.0, altitude) * (horizon_y - zenith_y))
        return x, y, altitude, is_above_horizon

    def _blend_radial_patch(self, frame: np.ndarray, cx: int, cy: int, max_r: int, color_rgb: np.ndarray, peak_alpha: float, horizon_cut: int):
        if peak_alpha <= 0.005 or max_r <= 2:
            return
        x0, y0 = max(0, cx - max_r), max(0, cy - max_r)
        x1, y1 = min(self.w, cx + max_r), min(horizon_cut, cy + max_r)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist_norm = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / float(max_r)
        alpha = (np.exp(-3.6 * (dist_norm ** 1.7)) * np.clip(1.0 - dist_norm, 0.0, 1.0) * peak_alpha)[:, :, np.newaxis]
        frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1.0 - alpha) + color_rgb * alpha

    def _blend_disc_patch(self, frame: np.ndarray, cx: int, cy: int, r: int, color_rgb: np.ndarray, peak_alpha: float, horizon_cut: int):
        if peak_alpha <= 0.005 or r <= 1:
            return
        pad = r + 3
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(self.w, cx + pad), min(horizon_cut, cy + pad)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        edge = np.clip((r + 1.2 - dist) / 2.2, 0.0, 1.0)
        alpha = (edge * peak_alpha)[:, :, np.newaxis]
        frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1.0 - alpha) + color_rgb * alpha
    def get_sky_background(self, sky_rgb: np.ndarray, sun_alt: float) -> np.ndarray:
        clay_rgb = hex_to_rgb(Palette.WARM_CLAY)
        cream_rgb = hex_to_rgb(Palette.SOFT_CREAM)

        base_sky = sky_rgb.copy()
        if self.sky_tint is not None:
            base_sky = lerp_color(base_sky, self.sky_tint, 0.22)
        base_sky = np.clip(base_sky * self.brightness_scale, 0.0, 255.0)

        bg = (base_sky * self.y_grad).repeat(self.w, axis=1)

        if -0.12 <= sun_alt <= 0.28:
            horizon_glow = math.exp(-((sun_alt - 0.04) / 0.11) ** 2) * 0.52
            horizon_px = self.h * self.horizon_ratio
            glow_band = np.exp(-((self.y_coords - horizon_px) / (self.h * 0.18)) ** 2)
            horizon_tint = lerp_color(clay_rgb, cream_rgb, 0.25)
            bg = lerp_color(bg, horizon_tint, np.clip(glow_band * horizon_glow, 0.0, 0.65))
        return bg

    def _draw_moon_phase_fast(self, frame: np.ndarray, mx: int, my: int, r: int, cream_rgb: np.ndarray, dark_sky_rgb: np.ndarray, alpha_scale: float, horizon_cut: int):
        if alpha_scale <= 0.01:
            return
        phase_lum = {"new_moon": 0.12, "crescent": 0.45, "quarter": 0.65, "gibbous": 0.85, "full": 1.0}[self.moon_phase]

        self._blend_radial_patch(frame, mx, my, int(r * 7.5), cream_rgb, 0.22 * alpha_scale * phase_lum, horizon_cut)
        self._blend_radial_patch(frame, mx, my, int(r * 2.8), cream_rgb, 0.35 * alpha_scale * phase_lum, horizon_cut)

        if self.moon_phase == "new_moon":
            self._blend_disc_patch(frame, mx, my, r, cream_rgb, 0.18 * alpha_scale, horizon_cut)
            return

        self._blend_disc_patch(frame, mx, my, r, cream_rgb, 0.84 * alpha_scale, horizon_cut)
        if self.moon_phase == "crescent":
            self._blend_disc_patch(frame, mx + int(r * 0.55), my, r, dark_sky_rgb, 0.94 * alpha_scale, horizon_cut)
        elif self.moon_phase == "quarter":
            self._blend_disc_patch(frame, mx + int(r * 0.85), my, int(r * 1.15), dark_sky_rgb, 0.94 * alpha_scale, horizon_cut)
        elif self.moon_phase == "gibbous":
            self._blend_disc_patch(frame, mx + int(r * 0.95), my, int(r * 0.85), dark_sky_rgb, 0.88 * alpha_scale, horizon_cut)

    def render_sky(self, sim_t: float, state: dict) -> np.ndarray:
        sky_rgb = state["sky_color"]
        is_sleep = bool(state.get("is_sleep", False))
        angle = float(state["solar_angle"]) if "solar_angle" in state else TimelineController.compute_solar_angle(sim_t)
        sun_alt = float(state["sun_altitude"]) if "sun_altitude" in state else math.sin(angle)

        cream_rgb = hex_to_rgb(Palette.SOFT_CREAM)
        clay_rgb = hex_to_rgb(Palette.WARM_CLAY)
        frame = self.get_sky_background(sky_rgb, sun_alt)
        horizon_limit = int(self.h * self.horizon_ratio)
        horizon_cut = min(self.h, horizon_limit + 4)

        star_vis = 1.0 if is_sleep else (0.0 if sun_alt > -0.02 else float(np.clip((-sun_alt - 0.02) / 0.16, 0.0, 1.0)))

        if star_vis > 0.01:
            theta = self.star_theta0 + sim_t * _LOCK.STAR_ANGULAR_SPEED
            xs = np.round(self.pole_x + self.star_r * np.cos(theta)).astype(int)
            ys = np.round(self.pole_y + self.star_r * np.sin(theta)).astype(int)

            rate = 0.35 if is_sleep else 1.0
            scint = 0.68 + 0.20 * np.sin(sim_t * self.stars_freq1 * rate + self.stars_phase1) + 0.12 * np.cos(sim_t * self.stars_freq2 * rate + self.stars_phase2)
            alt_factor = np.clip(ys / max(1.0, float(horizon_limit)), 0.2, 1.0)
            scint = 1.0 - (1.0 - scint) * (0.5 + 0.7 * alt_factor)
            brightness = np.clip(self.stars_base * scint * star_vis * (0.75 if is_sleep else 1.15), 0.0, 1.0)

            valid = (xs >= 5) & (xs < self.w - 6) & (ys >= 5) & (ys < horizon_limit - 6)
            for x, y, s, b, w_mix in zip(xs[valid], ys[valid], self.stars_size[valid], brightness[valid], self.stars_warmth[valid]):
                star_col = lerp_color(cream_rgb, clay_rgb, float(w_mix))
                frame[y:y + s, x:x + s] = frame[y:y + s, x:x + s] * (1.0 - b) + star_col * b
                if s >= 3 and b > 0.40:
                    hb = b * 0.42
                    frame[y - 1:y + s + 1, x + 1:x + s - 1] = frame[y - 1:y + s + 1, x + 1:x + s - 1] * (1.0 - hb) + star_col * hb
                    frame[y + 1:y + s - 1, x - 1:x + s + 1] = frame[y + 1:y + s - 1, x - 1:x + s + 1] * (1.0 - hb) + star_col * hb

        if not is_sleep:
            sun_x, sun_y, s_alt, sun_above = self._compute_celestial_coords(angle, is_sun=True)
            if sun_above and s_alt > 0.0:
                sun_alpha = float(np.clip(s_alt / 0.12, 0.0, 1.0))
                sun_r = max(4, int(self.h * _LOCK.SUN_RADIUS_RATIO))
                warmth = float(np.clip(1.0 - s_alt / 0.45, 0.0, 1.0))
                halo_col = lerp_color(cream_rgb, clay_rgb, warmth * 0.85)
                core_col = lerp_color(cream_rgb, clay_rgb, warmth * 0.35)

                self._blend_radial_patch(frame, sun_x, sun_y, int(sun_r * 7.5), halo_col, 0.28 * sun_alpha, horizon_cut)
                self._blend_radial_patch(frame, sun_x, sun_y, int(sun_r * 2.6), core_col, 0.55 * sun_alpha, horizon_cut)
                self._blend_disc_patch(frame, sun_x, sun_y, sun_r, core_col, 0.92 * sun_alpha, horizon_cut)

        if is_sleep:
            moon_x, moon_y, moon_alpha = int(self.w * (0.30 + 0.04 * math.sin(sim_t / 3600.0))), int(self.h * 0.22), 0.72
        else:
            moon_x, moon_y, m_alt, moon_above = self._compute_celestial_coords(angle, is_sun=False)
            moon_alpha = float(np.clip(m_alt / 0.14, 0.0, 1.0)) if (moon_above and m_alt > 0.0) else 0.0

        if moon_alpha > 0.01:
            moon_r = max(3, int(self.h * _LOCK.MOON_RADIUS_RATIO))
            dark_sky_rgb = np.clip(sky_rgb * 0.90, 0, 255)
            self._draw_moon_phase_fast(frame, moon_x, moon_y, moon_r, cream_rgb, dark_sky_rgb, moon_alpha, horizon_cut)

        return np.clip(frame, 0.0, 255.0)
