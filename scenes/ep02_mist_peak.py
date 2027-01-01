import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from engine.constitution import Palette, Specs
from engine.timeline import hex_to_rgb, lerp_color
from engine.scheduler import SubSceneSpec, ScheduledEvent
from engine.aesthetics import GouacheAesthetics
from engine.sky import SkyCelestialSystem

SCENE_INFO = {
    "ep_num": 2,
    "series_code": "Forest",
    "scene_name": "MistPeak",
    "title_ar": "قمة الضباب",
    "scene_title_en": "Misty Mountain Peak",
    "sound_desc_en": "Gentle Mountain Wind & Ambient Air",
    "moon_phase": "full",
    "keywords": ["mountain wind sounds", "misty mountain ambience", "deep sleep sounds", "study ambience no music", "relaxing nature sounds"]
}

class MistPeakScene:
    def __init__(self, width: int, height: int, seed: int):
        self.w, self.h = width, height
        self.rng = np.random.default_rng(seed)
        self.sky = SkyCelestialSystem(width, height, seed=seed, moon_phase=SCENE_INFO.get("moon_phase", "full"))

        x = np.linspace(0, 1, self.w)
        ridge_params = [(0.55, 0.055, 2.0), (0.64, 0.095, 1.8), (0.74, 0.115, 1.4), (0.86, 0.085, 2.4)]
        self.ridge_masks, self.ridge_rims = [], []
        self.tower_pos = (0, 0)
        y_grid = np.arange(self.h, dtype=np.float32)[:, np.newaxis]

        for idx, (base_y, amp, freq) in enumerate(ridge_params):
            phase = self.rng.uniform(0, 6)
            brush = 0.004 * np.sin(x * np.pi * 18 + phase) + 0.002 * np.cos(x * np.pi * 33)
            ry_px = (base_y - amp * (np.sin(x * np.pi * freq + phase) * 0.6 + np.cos(x * np.pi * freq * 2.1 - phase) * 0.4) + brush) * self.h
            if idx == 2:
                tx = int(self.w * 0.31)
                self.tower_pos = (tx, int(ry_px[tx]))
            dist = y_grid - ry_px[np.newaxis, :]
            self.ridge_masks.append(np.clip(dist / 2.2, 0.0, 1.0)[:, :, np.newaxis])
            self.ridge_rims.append((np.clip(1.0 - np.abs(dist - 4.0) / 8.0, 0.0, 1.0) * (dist >= 0))[:, :, np.newaxis])

        f2 = Image.fromarray(np.clip(self.rng.normal(0.45, 0.28, (height // 10, width // 10)) * 255, 0, 255).astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=22))
        valley = np.clip((np.arange(height, dtype=np.float32) - height * 0.45) / (height * 0.55), 0.0, 1.0)[:, np.newaxis]
        self.fog_near = (np.array(f2, dtype=np.float32) / 255.0) * valley * 0.22

        self.pine_frame_mask = self._build_pine_framing()
        self._cached_fg_key = None
        self._cached_fg = None

    def _build_pine_framing(self) -> np.ndarray:
        mask_img = Image.new("L", (self.w, self.h), 0)
        draw = ImageDraw.Draw(mask_img)
        trees = [
            (int(self.w * 0.03), self.h, int(self.h * 0.34), int(self.w * 0.075)),
            (int(self.w * 0.09), self.h, int(self.h * 0.23), int(self.w * 0.055)),
            (int(self.w * 0.14), self.h, int(self.h * 0.14), int(self.w * 0.038)),
            (int(self.w * 0.97), self.h, int(self.h * 0.36), int(self.w * 0.080)),
            (int(self.w * 0.91), self.h, int(self.h * 0.25), int(self.w * 0.060)),
            (int(self.w * 0.85), self.h, int(self.h * 0.15), int(self.w * 0.040)),
        ]
        for cx, by, th, mw in trees:
            for t in range(6):
                prog = t / 6.0
                top_y = by - th + int(prog * th * 0.68)
                half_w = int(mw * (0.28 + 0.72 * prog))
                draw.polygon([(cx, top_y), (cx - half_w, top_y + int(th * 0.36)), (cx + half_w, top_y + int(th * 0.36))], fill=255)
        return (np.array(mask_img.filter(ImageFilter.GaussianBlur(radius=1.4)), dtype=np.float32) / 255.0)[:, :, np.newaxis]

    @staticmethod
    def get_subscene_specs():
        return [
            SubSceneSpec("Distant Eagle", (5, 42), (2, 3), (60, 85)),
            SubSceneSpec("Golden Eagle", (50, 85), (2, 3), (65, 90)),
            SubSceneSpec("Dusk Flock", (92, 128), (1, 2), (45, 65)),
        ]

    def _update_foreground_layers(self, sky_rgb, intensity, chapter, t_cycle):
        cache_key = (int(t_cycle // 2), chapter)
        if self._cached_fg_key == cache_key:
            return self._cached_fg

        pine_base, cream_rgb, clay_rgb = hex_to_rgb(Palette.PINE_GREEN), hex_to_rgb(Palette.SOFT_CREAM), hex_to_rgb(Palette.WARM_CLAY)
        fg = np.zeros((self.h, self.w, 3), dtype=np.float32)
        fg_alpha = np.zeros((self.h, self.w, 1), dtype=np.float32)
        tower_col = np.zeros(3, dtype=np.float32)

        for idx, (soft_mask, rim_mask) in enumerate(zip(self.ridge_masks, self.ridge_rims)):
            layer_col = lerp_color(sky_rgb, pine_base * intensity, 0.35 + (idx * 0.22))
            rim_col = lerp_color(layer_col, cream_rgb * intensity, 0.14)
            paint = layer_col * (1.0 - rim_mask) + rim_col * rim_mask
            fg = fg * (1.0 - soft_mask) + paint * soft_mask
            fg_alpha = np.maximum(fg_alpha, soft_mask)
            if idx == 2:
                tower_col = layer_col

        tx, ty = self.tower_pos
        fg[ty - 28:ty + 4, tx - 10:tx + 10] = tower_col
        fg_alpha[ty - 28:ty + 4, tx - 10:tx + 10] = 1.0
        for row in range(13):
            half_w = int(15 * (1 - row / 13.0))
            fg[ty - 28 - row, tx - half_w:tx + half_w] = tower_col
            fg_alpha[ty - 28 - row, tx - half_w:tx + half_w] = 1.0

        day_p = (t_cycle % Specs.CORE_SEC) / (3.0 * Specs.CHAPTER_SEC)
        if chapter >= 2 or day_p > 0.65:
            yy, xx = np.ogrid[max(0, ty - 45):min(self.h, ty + 15), max(0, tx - 35):min(self.w, tx + 35)]
            dist_sq = (xx - tx) ** 2 + (yy - (ty - 18)) ** 2
            halo = np.exp(-dist_sq / 260.0)[:, :, np.newaxis] * 0.55
            warm_lantern = lerp_color(clay_rgb, cream_rgb, 0.35)
            sub = fg[max(0, ty - 45):min(self.h, ty + 15), max(0, tx - 35):min(self.w, tx + 35)]
            fg[max(0, ty - 45):min(self.h, ty + 15), max(0, tx - 35):min(self.w, tx + 35)] = sub * (1.0 - halo) + warm_lantern * halo
            fg[ty - 22:ty - 13, tx - 4:tx + 4] = warm_lantern

        fg = fg * (1.0 - self.pine_frame_mask) + (pine_base * (intensity * 0.55)) * self.pine_frame_mask
        fg_alpha = np.maximum(fg_alpha, self.pine_frame_mask)

        self._cached_fg_key = cache_key
        self._cached_fg = (fg, fg_alpha)
        return self._cached_fg

    def render_frame(self, sim_t: float, state: dict, schedule: list[ScheduledEvent]) -> np.ndarray:
        sky_rgb, intensity, chapter = state["sky_color"], state["light_intensity"], state["chapter"]
        pine_base, muted_cream = hex_to_rgb(Palette.PINE_GREEN), hex_to_rgb(Palette.MUTED_CREAM)
        t_cycle = sim_t % Specs.CORE_SEC

        frame = self.sky.render_sky(sim_t, state)
        fg, fg_alpha = self._update_foreground_layers(sky_rgb, intensity, chapter, t_cycle)

        frame = frame * (1.0 - fg_alpha) + fg * fg_alpha
        fog_color = lerp_color(sky_rgb, muted_cream * intensity, 0.55)
        fog_near_alpha = np.roll(self.fog_near, int((sim_t * 4.5) % self.w), axis=1)[:, :, np.newaxis]
        frame = frame * (1.0 - fog_near_alpha) + fog_color * fog_near_alpha

        img_final = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8))
        if not state["is_night_locked"]:
            draw_ev = ImageDraw.Draw(img_final, "RGBA")
            for ev in schedule:
                if ev.start_sec <= sim_t <= ev.start_sec + ev.duration_sec:
                    elapsed = sim_t - ev.start_sec
                    fade_t = min(3.0, ev.duration_sec * 0.18)
                    alpha = GouacheAesthetics.get_fade_alpha(elapsed, ev.duration_sec, fade_sec=fade_t)
                    progress = elapsed / ev.duration_sec
                    ex = int(self.w * (0.14 + 0.72 * progress))
                    ey = int(self.h * 0.34 - math.sin(progress * math.pi) * 28)
                    wing = math.sin(progress * math.pi * 10.0) * 6.0
                    bird_col = tuple((pine_base * intensity * 0.45).astype(int)) + (int(225 * alpha),)
                    if "Flock" in ev.name or "سرب" in ev.name:
                        for b in range(5):
                            bx, by = ex - b * 22, ey + (b % 2) * 14
                            draw_ev.line([(bx - 10, by - wing * 0.6), (bx, by), (bx + 10, by - wing * 0.6)], fill=bird_col, width=2)
                    else:
                        draw_ev.line([(ex - 18, ey - wing), (ex, ey), (ex + 18, ey - wing)], fill=bird_col, width=3)

        return np.array(img_final, dtype=np.uint8)
