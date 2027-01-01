import math
import numpy as np
from .constitution import Palette, Specs

def hex_to_rgb(hex_color: str) -> np.ndarray:
    hex_color = hex_color.lstrip('#')
    return np.array([int(hex_color[i:i+2], 16) for i in (0, 2, 4)], dtype=np.float32)

def lerp_color(c1: np.ndarray, c2: np.ndarray, t: float) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    smooth_t = t * t * (3.0 - 2.0 * t)
    return c1 * (1.0 - smooth_t) + c2 * smooth_t

class TimelineController:
    def __init__(self, mode: str = "core", time_scale: float = 1.0):
        self.mode = mode
        self.time_scale = time_scale
        self.cream = hex_to_rgb(Palette.SOFT_CREAM)
        self.muted = hex_to_rgb(Palette.MUTED_CREAM)
        self.clay = hex_to_rgb(Palette.WARM_CLAY)
        self.pine = hex_to_rgb(Palette.PINE_GREEN)
        self.night = (self.pine * Palette.NIGHT_PINE_SCALE).astype(np.float32)

    @staticmethod
    def compute_solar_angle(t_cycle: float) -> float:
        phase = (t_cycle / Specs.CORE_SEC) * 2.0 * math.pi
        return phase + 1.15

    def get_state(self, real_t: float) -> dict:
        t = (real_t * self.time_scale) % Specs.CORE_SEC
        if self.mode == "sleep":
            return {
                "chapter": 3, "sky_color": self.night, "is_night_locked": True,
                "is_sleep": True, "light_intensity": 0.14,
                "sun_altitude": -0.85, "moon_altitude": 0.72, "solar_angle": -math.pi * 0.4,
            }

        angle = self.compute_solar_angle(t)
        sun_alt = math.sin(angle)
        ch = int(t // Specs.CHAPTER_SEC)

        if sun_alt >= 0.45:
            sky = lerp_color(self.muted, self.cream, (sun_alt - 0.45) / 0.55)
            lum = 0.92 + 0.08 * ((sun_alt - 0.45) / 0.55)
        elif sun_alt >= 0.15:
            sky = lerp_color(self.clay, self.muted, (sun_alt - 0.15) / 0.30)
            lum = 0.68 + 0.24 * ((sun_alt - 0.15) / 0.30)
        elif sun_alt >= -0.06:
            dusk_base = lerp_color(self.pine * 0.65, self.clay, 0.75)
            sky = lerp_color(dusk_base, self.clay, (sun_alt + 0.06) / 0.21)
            lum = 0.35 + 0.33 * ((sun_alt + 0.06) / 0.21)
        elif sun_alt >= -0.22:
            twilight = lerp_color(self.night, self.pine * 0.65, 0.85)
            sky = lerp_color(self.night, twilight, (sun_alt + 0.22) / 0.16)
            lum = 0.15 + 0.20 * ((sun_alt + 0.22) / 0.16)
        else:
            sky, lum = self.night, 0.15

        return {
            "chapter": ch, "sky_color": sky, "is_night_locked": bool(sun_alt < -0.05),
            "is_sleep": False, "light_intensity": float(lum),
            "sun_altitude": float(sun_alt), "moon_altitude": float(-sun_alt), "solar_angle": float(angle),
        }
