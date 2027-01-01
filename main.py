import os
import importlib
import inspect
from engine.constitution import Specs
from engine.timeline import TimelineController
from engine.scheduler import ScheduledEvent
from engine.aesthetics import GouacheAesthetics
from engine.audio import ProceduralAudioEngine
from engine.renderer import VideoExporter, merge_video_audio
from engine.producer import EpisodeProducer
from engine.qa_checker import QualityAssuranceChecker, audit_output_folder

def discover_scenes():
    scenes = []
    for fname in sorted(os.listdir("scenes")):
        if fname.endswith(".py") and not fname.startswith("__"):
            mod_name = f"scenes.{fname[:-3]}"
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "SCENE_INFO"):
                scene_cls = next(
                    obj for _, obj in inspect.getmembers(mod, inspect.isclass)
                    if obj.__module__ == mod_name
                )
                scenes.append((mod.SCENE_INFO, scene_cls))
    return scenes

def run_quick_qa_test(info: dict, scene_cls):
    prefix = f"EP{info['ep_num']:02d}_{info['series_code']}_{info['scene_name']}"
    ep_dir = os.path.join("output", prefix)
    os.makedirs(ep_dir, exist_ok=True)
    checker = QualityAssuranceChecker()

    for mode_label, is_sleep, start_t in [("DayTest", False, Specs.CORE_SEC - 45), ("SleepTest", True, 0)]:
        out_mp4 = os.path.join(ep_dir, f"{prefix}_{mode_label}_30s.mp4")
        tmp_a, tmp_v = out_mp4 + ".aac", out_mp4 + ".silent.mp4"
        print(f"\n[TEST] Generating {mode_label} sample (30s) -> {out_mp4}")
        ProceduralAudioEngine(seed=2026).generate_track(30, tmp_a, is_sleep=is_sleep)

        scene = scene_cls(Specs.WIDTH_LONG, Specs.HEIGHT_LONG, seed=2026)
        timeline = TimelineController(mode="sleep" if is_sleep else "core", time_scale=1.0)
        aesthetics = GouacheAesthetics(Specs.WIDTH_LONG, Specs.HEIGHT_LONG, seed=2026)
        exporter = VideoExporter(tmp_v, Specs.WIDTH_LONG, Specs.HEIGHT_LONG, is_sleep=is_sleep)
        sched = [] if is_sleep else [ScheduledEvent("Distant Bird", start_sec=start_t + 3, duration_sec=22, path_seed=7)]

        for f in range(30 * Specs.FPS):
            sim_t = (start_t + f / Specs.FPS) % Specs.CORE_SEC
            state = timeline.get_state(sim_t)
            state["is_sleep"] = is_sleep
            raw = scene.render_frame(sim_t, state, sched)
            exporter.write_frame(aesthetics.apply(raw, is_sleep=is_sleep))
        exporter.close()
        merge_video_audio(tmp_v, tmp_a, out_mp4)
        os.remove(tmp_a)
        os.remove(tmp_v)
        checker.check_video(out_mp4, is_sleep=is_sleep)

def main():
    scenes = discover_scenes()
    print("\n==========================================")
    print("   CalmForge_Engine Control Panel")
    print("==========================================")
    for idx, (info, _) in enumerate(scenes, 1):
        print(f"  [{idx}] EP{info['ep_num']:02d} - {info['scene_title_en']}")

    s_choice = int(input("\nSelect episode number: ").strip() or "1") - 1
    info, scene_cls = scenes[s_choice]

    print("\nSelect execution mode:")
    print("  [1] Quick QA Test (30s Day + 30s Sleep + QA Audit)")
    print("  [2] Compressed Full Package Preview (360x + QA Audit)")
    print("  [3] Full Real-Time Production Build (1x)")
    mode = input("\nMode number: ").strip()

    if mode == "1":
        run_quick_qa_test(info, scene_cls)
    elif mode in ("2", "3"):
        scale = 360.0 if mode == "2" else 1.0
        producer = EpisodeProducer(info["ep_num"], info["series_code"], info["scene_name"], info["scene_title_en"], info["sound_desc_en"], info["keywords"])
        producer.build_all_versions(scene_cls, time_scale=scale)
        audit_output_folder(producer.out_dir)

if __name__ == "__main__":
    main()
