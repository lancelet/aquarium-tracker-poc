"""Frame-accurate video reading and H.264 writing through ffmpeg pipes."""

import json
import subprocess

import numpy as np


def probe(path):
    """Return width, height, fps and duration (seconds) of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate:format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(num) / float(den),
        "duration": float(data["format"]["duration"]),
    }


def read_frames(path, start_s=0.0, duration_s=None, crop=None, max_frames=None):
    """Yield RGB frames (H, W, 3 uint8) from start_s for duration_s seconds.

    crop is an optional (x, y, w, h) rectangle in source pixels.
    """
    info = probe(path)
    width, height = info["width"], info["height"]
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s:.3f}", "-i", str(path)]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    if crop is not None:
        x, y, width, height = crop
        cmd += ["-vf", f"crop={width}:{height}:{x}:{y}"]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    if proc.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg failed reading {path} (exit {proc.returncode})")


def read_frame(path, time_s):
    """Return the single RGB frame at time_s."""
    frames = list(read_frames(path, time_s, max_frames=1))
    if frames:
        return frames[0]
    raise RuntimeError(f"no frame at {time_s}s in {path}")


class Writer:
    """Write RGB frames to an H.264 MP4 that plays in browsers and chat apps."""

    def __init__(self, path, width, height, fps, crf=20):
        self.size = (width, height)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", f"{fps}", "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
        )

    def write(self, frame):
        assert (frame.shape[1], frame.shape[0]) == self.size, frame.shape
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
