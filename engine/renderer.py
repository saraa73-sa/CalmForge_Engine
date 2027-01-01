import subprocess
import numpy as np
from .constitution import Specs

class VideoExporter:
    def __init__(self, output_path: str, width: int, height: int, is_sleep: bool = False):
        self.output_path = output_path
        self.width = width
        self.height = height
        bitrate = "7M" if is_sleep else "10M"
        maxrate = "8M" if is_sleep else "12M"
        
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgb24",
            "-r", str(Specs.FPS), "-i", "-",
            "-c:v", "h264_nvenc",          # تفعيل شريحة NVENC لكرت RTX 5060
            "-preset", "p6",               # توازن مثالي بين السرعة وأعلى جودة بصرية
            "-tune", "hq",                 # تحسين نعومة التدرجات ومنع التقطّع (banding)
            "-rc", "vbr",                  # معدل بت متغير ذكي
            "-b:v", bitrate,
            "-maxrate", maxrate,
            "-bufsize", "20M",
            "-pix_fmt", "yuv420p",
            output_path
        ]
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write_frame(self, frame_rgb: np.ndarray):
        self.process.stdin.write(frame_rgb.tobytes())

    def close(self):
        self.process.stdin.close()
        self.process.wait()

def merge_video_audio(video_path: str, audio_path: str, final_output: str):
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path, "-i", audio_path,
        "-c:v", "copy", "-c:a", "copy",
        final_output
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
