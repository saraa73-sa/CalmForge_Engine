import os, sys, re, importlib, inspect, py_compile
import numpy as np
sys.path.insert(0, os.path.abspath("."))

from engine.constitution import Palette, Specs
from engine.timeline import TimelineController
from engine.scheduler import EventScheduler
from engine.aesthetics import GouacheAesthetics
from engine.qa_checker import QualityAssuranceChecker

ALLOWED_HEX = {Palette.PINE_GREEN.upper(), Palette.WARM_CLAY.upper(), Palette.SOFT_CREAM.upper(), Palette.MUTED_CREAM.upper()}

def audit_codebase():
    print("\n=== 1. STATIC & CONSTITUTION AUDIT ===")
    py_files = [os.path.join(r, f) for r, _, fs in os.walk(".") for f in fs if f.endswith(".py") and ".venv" not in r]
    for path in sorted(py_files):
        py_compile.compile(path, doraise=True)
        with open(path, "r", encoding="utf-8") as fp:
            src = fp.read()
        hex_codes = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}", src)}
        illegal = hex_codes - ALLOWED_HEX
        if illegal:
            print(f"[FAIL] {path}: Illegal colors outside Constitution -> {illegal}")
        else:
            print(f"[OK] {path}: Syntax & Palette compliant")

def audit_logic_and_timeline():
    print("\n=== 2. LOGIC, SCHEDULER & LOOP CONTINUITY AUDIT ===")
    tl_core = TimelineController(mode="core", time_scale=1.0)
    s_start = tl_core.get_state(0.0)
    s_end = tl_core.get_state(Specs.CORE_SEC - 0.01)
    color_diff = float(np.max(np.abs(s_start["sky_color"] - s_end["sky_color"])))
    print(f"[{'OK' if color_diff < 3.0 else 'WARN'}] Dawn Loop Continuity (Start vs End RGB delta): {color_diff:.2f}")

    for fname in sorted(os.listdir("scenes")):
        if not fname.endswith(".py") or fname.startswith("__"): continue
        mod = importlib.import_module(f"scenes.{fname[:-3]}")
        scene_cls = next(o for _, o in inspect.getmembers(mod, inspect.isclass) if o.__module__ == mod.__name__)
        
        for seed in range(100, 110):
            sched = EventScheduler(seed=seed).generate_schedule(scene_cls.get_subscene_specs())
            for i, ev in enumerate(sched):
                assert ev.start_sec + ev.duration_sec <= 3 * Specs.CHAPTER_SEC, f"Night violation in {fname}"
                if i > 0:
                    gap = ev.start_sec - (sched[i-1].start_sec + sched[i-1].duration_sec)
                    assert gap >= 239.0, f"Gap < 4m ({gap}s) in {fname}"
        print(f"[OK] {fname}: Scheduler passed 10 seeds (No night events, gaps >= 4m)")

        sc = scene_cls(640, 360, seed=42)
        ae = GouacheAesthetics(640, 360, seed=42)
        times = (0, 3000, 6000, 9000, 10700)
        for t_check in times:
            st = tl_core.get_state(t_check)
            st["is_sleep"] = True
            out = ae.apply(sc.render_frame(t_check, st, list()), is_sleep=True)
            peak_pct = (float(np.max(out)) / 255.0) * 100.0
            assert peak_pct <= 15.0, f"Sleep brightness exceeded 15% ({peak_pct:.1f}%) at t={t_check}"
        print(f"[OK] {fname}: Sleep brightness locked <= 15% across all 5 chapter checkpoints")

def audit_outputs():
    print("\n=== 3. OUTPUT MEDIA QA AUDIT ===")
    checker = QualityAssuranceChecker()
    found = False
    for r, _, fs in os.walk("output"):
        for f in sorted(fs):
            if f.endswith(".mp4"):
                found = True
                checker.check_video(os.path.join(r, f), is_sleep=("Sleep" in f))
    if not found:
        print("[INFO] No rendered .mp4 files found in output/ yet.")

if __name__ == "__main__":
    audit_codebase()
    audit_logic_and_timeline()
    audit_outputs()
