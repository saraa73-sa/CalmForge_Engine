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

    def get_state(self, real_t: float) -> dict:
        t = (real_t * self.time_scale) % Specs.CORE_SEC
        if self.mode == "sleep":
            return {"chapter": 3, "sky_color": self.night, "is_night_locked": True, "is_sleep": True, "light_intensity": 0.14}

        day_end = 3 * Specs.CHAPTER_SEC
        dawn_dur = 2100.0  # 35 minutes ultra-smooth dawn transition
        dawn_start = Specs.CORE_SEC - dawn_dur

        if t >= dawn_start:
            p = (t - dawn_start) / dawn_dur
            s_p = p * p * (3.0 - 2.0 * p)
            if p < 0.45:
                sky = lerp_color(self.night, self.pine * 0.78, p / 0.45)
            elif p < 0.78:
                sky = lerp_color(self.pine * 0.78, self.clay, (p - 0.45) / 0.33)
            else:
                sky = lerp_color(self.clay, self.muted, (p - 0.78) / 0.22)
            return {"chapter": 3, "sky_color": sky, "is_night_locked": True, "light_intensity": 0.15 + 0.85 * s_p}

        if t < day_end:
            day_p = t / day_end
            ch = int(t // Specs.CHAPTER_SEC)
            if day_p < 0.58:
                sky = lerp_color(self.muted, self.cream, day_p / 0.58)
                lum = 1.0
            elif day_p < 0.82:
                sky = lerp_color(self.cream, self.clay, (day_p - 0.58) / 0.24)
                lum = lerp_color(np.array([1.0]), np.array([0.72]), (day_p - 0.58) / 0.24)[0]
            else:
                u = (day_p - 0.82) / 0.18
                sky = lerp_color(self.clay, self.night, u)
                lum = lerp_color(np.array([0.72]), np.array([0.15]), u)[0]
            return {"chapter": ch, "sky_color": sky, "is_night_locked": False, "light_intensity": float(lum)}

        return {"chapter": 3, "sky_color": self.night, "is_night_locked": True, "light_intensity": 0.15}
