import os
import shutil
import subprocess
from .constitution import Specs
from .timeline import TimelineController
from .scheduler import EventScheduler
from .aesthetics import GouacheAesthetics
from .audio import ProceduralAudioEngine
from .renderer import VideoExporter, merge_video_audio

AUTHENTICITY_STATEMENT = (
    "All visuals, animations, and ambient soundscapes in this video are custom-coded and crafted exclusively for this channel.\n"
    "جميع المشاهد البصرية، التحريك، والمؤثرات الصوتية في هذا المقطع تم تصميمها وبرمجتها حصرياً لهذه القناة."
)

class EpisodeProducer:
    def __init__(self, ep_num: int, series_code: str, scene_name: str, scene_title_en: str, sound_desc_en: str, keywords: list[str]):
        self.ep_prefix = f"EP{ep_num:02d}_{series_code}_{scene_name}"
        self.out_dir = os.path.join("output", self.ep_prefix)
        os.makedirs(self.out_dir, exist_ok=True)
        self.scene_title_en = scene_title_en
        self.sound_desc_en = sound_desc_en
        self.keywords = keywords

    def build_all_versions(self, scene_class, seed_a: int = 1001, seed_b: int = 2002, seed_sleep: int = 3003, time_scale: float = 1.0):
        core_dur = int(Specs.CORE_SEC / time_scale)
        sleep_dur = int(Specs.SLEEP_SEC / time_scale)

        print(f"\n[PRODUCER] Starting full production package: {self.ep_prefix} -> {self.out_dir}")

        render_a_path = os.path.join(self.out_dir, f"{self.ep_prefix}_3H_RenderA.mp4")
        self._render_single_track(scene_class, core_dur, seed_a, render_a_path, mode="core", time_scale=time_scale)

        focus_path = os.path.join(self.out_dir, f"{self.ep_prefix}_3H_Focus.mp4")
        shutil.copyfile(render_a_path, focus_path)
        self._write_seo_package(focus_path, version="3H_Focus")

        render_b_path = os.path.join(self.out_dir, f"{self.ep_prefix}_3H_RenderB.mp4")
        self._render_single_track(scene_class, core_dur, seed_b, render_b_path, mode="core", time_scale=time_scale)

        full_6h_path = os.path.join(self.out_dir, f"{self.ep_prefix}_6H_Full.mp4")
        self._concat_videos([render_a_path, render_b_path], full_6h_path)
        self._write_seo_package(full_6h_path, version="6H_Full")

        sleep_8h_path = os.path.join(self.out_dir, f"{self.ep_prefix}_8H_Sleep.mp4")
        self._render_single_track(scene_class, sleep_dur, seed_sleep, sleep_8h_path, mode="sleep", time_scale=time_scale)
        self._write_seo_package(sleep_8h_path, version="8H_Sleep")

        self._generate_shorts(scene_class, seed_a, time_scale)
        print(f"[OK] Completed production & SEO package in: {self.out_dir}")

    def _render_single_track(self, scene_class, duration_sec: int, seed: int, out_path: str, mode: str, time_scale: float):
        is_sleep = (mode == "sleep")
        temp_audio = out_path + ".aac"
        temp_video = out_path + ".silent.mp4"

        ProceduralAudioEngine(seed=seed).generate_track(duration_sec, temp_audio, is_sleep=is_sleep)

        scene = scene_class(Specs.WIDTH_LONG, Specs.HEIGHT_LONG, seed=seed)
        schedule = [] if is_sleep else EventScheduler(seed=seed).generate_schedule(scene.get_subscene_specs())
        timeline = TimelineController(mode=mode, time_scale=time_scale)
        aesthetics = GouacheAesthetics(Specs.WIDTH_LONG, Specs.HEIGHT_LONG, seed=seed)
        exporter = VideoExporter(temp_video, Specs.WIDTH_LONG, Specs.HEIGHT_LONG, is_sleep=is_sleep)

        total_frames = duration_sec * Specs.FPS
        for i in range(total_frames):
            real_t = i / Specs.FPS
            sim_t = real_t * time_scale
            state = timeline.get_state(real_t)
            state["is_sleep"] = is_sleep
            raw = scene.render_frame(sim_t, state, schedule)
            exporter.write_frame(aesthetics.apply(raw, is_sleep=is_sleep))

        exporter.close()
        merge_video_audio(temp_video, temp_audio, out_path)
        os.remove(temp_audio)
        os.remove(temp_video)

    def _concat_videos(self, paths: list[str], output_path: str):
        list_file = os.path.join(self.out_dir, "concat_temp.txt")
        with open(list_file, "w", encoding="utf-8") as f:
            for p in paths:
                f.write(f"file '{os.path.abspath(p)}'\n")
        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", output_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        os.remove(list_file)

    def _generate_shorts(self, scene_class, seed: int, time_scale: float):
        from .scheduler import ScheduledEvent
        short_dur = 20
        scene = scene_class(Specs.WIDTH_SHORT, Specs.HEIGHT_SHORT, seed=seed)
        aesthetics = GouacheAesthetics(Specs.WIDTH_SHORT, Specs.HEIGHT_SHORT, seed=seed)
        timeline = TimelineController(mode="core", time_scale=1.0)
        specs = scene.get_subscene_specs()

        moments_min = [35, 72, 118]
        for idx, m_min in enumerate(moments_min, start=1):
            short_path = os.path.join(self.out_dir, f"{self.ep_prefix}_Short0{idx}.mp4")
            temp_v = short_path + ".silent.mp4"
            temp_a = short_path + ".aac"

            ProceduralAudioEngine(seed=seed + idx).generate_track(short_dur, temp_a, is_sleep=False)
            exporter = VideoExporter(temp_v, Specs.WIDTH_SHORT, Specs.HEIGHT_SHORT)

            base_sim_t = m_min * 60.0
            ev_name = specs[idx % len(specs)].name if specs else "Distant Bird"
            sched = [ScheduledEvent(ev_name, start_sec=base_sim_t + 30.0, duration_sec=300.0, path_seed=seed + idx)]
            for f in range(short_dur * Specs.FPS):
                sim_t = base_sim_t + (f / Specs.FPS) * 18.0
                state = timeline.get_state(sim_t)
                raw = scene.render_frame(sim_t, state, sched)
                exporter.write_frame(aesthetics.apply(raw, is_sleep=False))

            exporter.close()
            merge_video_audio(temp_v, temp_a, short_path)
            os.remove(temp_v)
            os.remove(temp_a)
            self._write_seo_package(short_path, version=f"Short0{idx}")

    def _write_seo_package(self, video_path: str, version: str):
        txt_path = video_path.replace(".mp4", "_YouTube_SEO.txt")
        kw_str = ", ".join(self.keywords)

        if version == "6H_Full":
            title = f"{self.scene_title_en} | 6 Hours {self.sound_desc_en} for Deep Relaxation, Study & Sleep (No Music)"
            chapters = (
                "00:00:00 Peaceful Noon\n00:45:00 Golden Hour\n01:30:00 Sunset & Dusk\n02:15:00 Night & Stars\n"
                "03:00:00 Peaceful Noon (Cycle 2)\n03:45:00 Golden Hour\n04:30:00 Sunset & Dusk\n05:15:00 Night & Stars"
            )
            hook = f"Immerse yourself in 6 continuous hours of {self.sound_desc_en.lower()} set in a warm, hand-crafted digital gouache landscape of {self.scene_title_en.lower()}. Designed with a natural day-to-night cycle and zero music to help you unwind, focus, or fall asleep naturally."
        elif version == "3H_Focus":
            title = f"{self.scene_title_en} Ambience | 3 Hours {self.sound_desc_en} for Deep Focus, Reading & Work"
            chapters = "00:00:00 Peaceful Noon\n00:45:00 Golden Hour\n01:30:00 Sunset & Dusk\n02:15:00 Night & Stars"
            hook = f"Create a calm, distraction-free workspace with 3 hours of pure {self.sound_desc_en.lower()} from {self.scene_title_en.lower()}. Gently shifts from soft daylight to a quiet starry night without sudden audio spikes or music."
        elif version == "8H_Sleep":
            title = f"Dark Screen for Deep Sleep: {self.scene_title_en} | 8 Hours {self.sound_desc_en} (No Sudden Sounds)"
            chapters = "\n".join([f"{h:02d}:00:00 Night & Stars" for h in range(8)])
            hook = f"Fall asleep faster and stay asleep with 8 uninterrupted hours of low-frequency {self.sound_desc_en.lower()} and a dim, eye-friendly night scene (capped under 15% brightness). No sudden sounds, no birds, and no music."
        else:
            title = f"60 Seconds of Pure Calm: {self.scene_title_en} #shorts #naturesounds #relaxation"
            chapters = "00:00:00 Ambient Loop"
            hook = f"Take a deep breath and pause with gentle {self.sound_desc_en.lower()} in {self.scene_title_en.lower()}."

        content = (
            f"=== YOUTUBE TITLE ===\n{title}\n\n"
            f"=== YOUTUBE DESCRIPTION ===\n{hook}\n\n"
            f"Chapters:\n{chapters}\n\n"
            f"{AUTHENTICITY_STATEMENT}\n\n"
            f"=== YOUTUBE TAGS ===\n{kw_str}, ambient nature sounds, no music, white noise alternative, study ambience, sleep sounds\n"
        )
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(content)
