import os
import re
import json
import subprocess
import numpy as np
from PIL import Image
from .constitution import Specs

class QualityAssuranceChecker:
    def check_video(self, video_path: str, is_sleep: bool = False) -> dict:
        if not os.path.exists(video_path):
            return {"status": "ERROR", "message": f"File not found: {video_path}"}

        print(f"\n[QA] Checking file: {os.path.basename(video_path)}")
        report = {"file": os.path.basename(video_path), "passed": True, "details": []}

        probe_cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", video_path]
        probe_data = json.loads(subprocess.check_output(probe_cmd).decode("utf-8"))
        v_stream = next((s for s in probe_data["streams"] if s["codec_type"] == "video"), None)
        a_stream = next((s for s in probe_data["streams"] if s["codec_type"] == "audio"), None)

        if v_stream:
            w, h = int(v_stream["width"]), int(v_stream["height"])
            fps_parts = v_stream["r_frame_rate"].split("/")
            fps = round(int(fps_parts[0]) / int(fps_parts[1]), 1)
            report["details"].append(f"[OK] Video: {w}x{h} @ {fps}fps ({v_stream['codec_name']})")
        
        if a_stream:
            report["details"].append(f"[OK] Audio: {a_stream['codec_name']} @ {int(a_stream['sample_rate'])}Hz")
            loud_cmd = ["ffmpeg", "-i", video_path, "-af", "ebur128=peak=true", "-f", "null", "-"]
            res = subprocess.run(loud_cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, encoding="utf-8", errors="ignore")
            summary = res.stderr.split("Summary:")[-1] if "Summary:" in res.stderr else res.stderr
            
            i_match = re.search(r"I:\s+(-?\d+\.\d+)\s+LUFS", summary)
            tp_match = re.search(r"Peak:\s+(-?\d+\.\d+)\s+dBFS", summary)
            if i_match:
                lufs = float(i_match.group(1))
                ok_lufs = (-19.0 <= lufs <= -15.5)
                if not ok_lufs: report["passed"] = False
                report["details"].append(f"{'[OK]' if ok_lufs else '[WARN]'} Integrated Loudness: {lufs} LUFS (Target: -18 to -16)")
            if tp_match:
                peak = float(tp_match.group(1))
                ok_peak = (peak <= -1.8)
                if not ok_peak: report["passed"] = False
                report["details"].append(f"{'[OK]' if ok_peak else '[WARN]'} True Peak: {peak} dBTP (Target: <= -2.0)")
        else:
            report["passed"] = False
            report["details"].append("[FAIL] Audio: No audio stream found!")

        temp_frame = os.path.join(os.path.dirname(video_path) or "output", "qa_sample.png")
        subprocess.run(["ffmpeg", "-y", "-ss", "00:00:05", "-i", video_path, "-frames:v", "1", temp_frame], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if os.path.exists(temp_frame):
            img_arr = np.array(Image.open(temp_frame), dtype=np.float32) / 255.0
            max_b, avg_b = float(np.max(img_arr)) * 100.0, float(np.mean(img_arr)) * 100.0
            os.remove(temp_frame)
            if is_sleep:
                ok_sleep = max_b <= (Specs.SLEEP_MAX_BRIGHTNESS * 100.0 + 0.5)
                if not ok_sleep: report["passed"] = False
                report["details"].append(f"{'[OK]' if ok_sleep else '[FAIL]'} Sleep Brightness: Peak {max_b:.1f}% / Avg {avg_b:.1f}% (Max: 15%)")
            else:
                report["details"].append(f"[INFO] Sample Brightness: Peak {max_b:.1f}% / Avg {avg_b:.1f}%")

        for line in report["details"]:
            print("  ", line)
        return report

def audit_output_folder(target_dir: str = "output"):
    if not os.path.exists(target_dir):
        print(f"[QA] Directory not found: {target_dir}")
        return
    checker = QualityAssuranceChecker()
    for f in sorted(os.listdir(target_dir)):
        if f.endswith(".mp4") and not f.startswith("sky_") and "Test_30s" not in f:
            checker.check_video(os.path.join(target_dir, f), is_sleep=("Sleep" in f))
