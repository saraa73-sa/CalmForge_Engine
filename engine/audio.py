import os
import subprocess
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.ndimage import uniform_filter1d
from scipy.io import wavfile
from .constitution import Specs

class ProceduralAudioEngine:
    def __init__(self, seed: int, sample_rate: int = 48000):
        self.rng = np.random.default_rng(seed)
        self.sr = sample_rate

    def _bandpass_filter(self, data: np.ndarray, lowcut: float, highcut: float, order: int = 4) -> np.ndarray:
        nyq = 0.5 * self.sr
        sos = butter(order, [lowcut / nyq, highcut / nyq], btype='band', output='sos')
        return sosfilt(sos, data).astype(np.float32)

    def _stabilize_envelope(self, sig: np.ndarray) -> np.ndarray:
        win = int(3.0 * self.sr)
        power = uniform_filter1d(sig ** 2, size=win, mode='reflect')
        env = np.sqrt(power + 1e-8)
        target = float(np.median(env))
        gain = np.clip(target / env, 0.78, 1.28)
        smooth_gain = uniform_filter1d(gain, size=int(1.5 * self.sr), mode='reflect')
        return sig * smooth_gain

    def _build_channel(self, duration_sec: int, total_samples: int, is_sleep: bool) -> np.ndarray:
        w1 = self.rng.normal(0, 1, total_samples).astype(np.float32)
        w2 = self.rng.normal(0, 1, total_samples).astype(np.float32)
        deep_wind = self._bandpass_filter(w1, lowcut=55.0, highcut=210.0, order=4)
        mid_foliage = self._bandpass_filter(w2, lowcut=160.0, highcut=430.0, order=4)

        t = np.linspace(0, duration_sec, total_samples, dtype=np.float32)
        p1, p2 = self.rng.uniform(0, 2 * np.pi, size=2)
        mod_deep = 0.96 + 0.03 * np.sin(2 * np.pi * (1.0 / 43.0) * t + p1)
        mod_mid = 0.94 + 0.04 * np.cos(2 * np.pi * (1.0 / 31.0) * t + p2)

        mix = (deep_wind * mod_deep * 1.55) + (mid_foliage * mod_mid * 0.35)
        mix = self._stabilize_envelope(mix)
        if not is_sleep:
            mix = self._add_sub_sounds(mix, duration_sec)
        return mix

    def generate_track(self, duration_sec: int, output_aac_path: str, is_sleep: bool = False):
        total_samples = int(duration_sec * self.sr)
        left = self._build_channel(duration_sec, total_samples, is_sleep)
        right = self._build_channel(duration_sec, total_samples, is_sleep)

        fade_len = min(int(3.0 * self.sr), total_samples // 5)
        if fade_len > 0:
            fade_in = np.sin(np.linspace(0, np.pi / 2, fade_len, dtype=np.float32)) ** 2
            fade_out = np.cos(np.linspace(0, np.pi / 2, fade_len, dtype=np.float32)) ** 2
            left[:fade_len] *= fade_in; right[:fade_len] *= fade_in
            left[-fade_len:] *= fade_out; right[-fade_len:] *= fade_out

        stereo = np.vstack((left, right)).T
        rms = np.sqrt(np.mean(stereo ** 2)) + 1e-9
        target_rms = 10 ** (-18.0 / 20.0)
        stereo = stereo * (target_rms / rms)

        ceiling = 10 ** (-2.5 / 20.0)
        stereo = ceiling * np.tanh(stereo / ceiling)

        temp_wav = output_aac_path + ".temp.wav"
        stereo_int16 = np.int16(np.clip(stereo, -1.0, 1.0) * 32767)
        wavfile.write(temp_wav, self.sr, stereo_int16)

        cmd = [
            "ffmpeg", "-y", "-i", temp_wav,
            "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
            output_aac_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        os.remove(temp_wav)

    def _add_sub_sounds(self, mix: np.ndarray, duration_sec: int) -> np.ndarray:
        night_start = 3 * Specs.CHAPTER_SEC
        cursor = min(self.rng.uniform(4.0, 8.0), duration_sec * 0.2)
        while cursor < min(duration_sec - 4.0, night_start - 30):
            sub_dur = min(self.rng.uniform(6.0, 10.0), duration_sec - cursor - 1.0)
            start_idx = int(cursor * self.sr)
            end_idx = min(len(mix), int((cursor + sub_dur) * self.sr))
            length = end_idx - start_idx
            if length > self.sr * 4:
                noise = self.rng.normal(0, 1, length).astype(np.float32)
                breeze = self._bandpass_filter(noise, 240.0, 460.0, order=4)
                breeze /= (np.max(np.abs(breeze)) + 1e-6)
                fade_samples = int(min(3.0, sub_dur * 0.35) * self.sr)
                envelope = np.ones(length, dtype=np.float32)
                envelope[:fade_samples] = np.sin(np.linspace(0, np.pi / 2, fade_samples)) ** 2
                envelope[-fade_samples:] = np.cos(np.linspace(0, np.pi / 2, fade_samples)) ** 2
                mix[start_idx:end_idx] += breeze * envelope * self.rng.uniform(0.09, 0.13)
            step = self.rng.uniform(300, 720) if duration_sec > 600 else self.rng.uniform(6.0, 11.0)
            cursor += sub_dur + step
        return mix
