"""Raises the frame rate of a video with NVIDIA Video Frame Generation (RTX 40/50)."""
import json
import math
import os
import shutil
import subprocess
import threading
import time
from fractions import Fraction
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOG = Path.home() / ".plynule" / "ffmpeg.log"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
_sibling = Path(FFPROBE).with_name("ffmpeg.exe")
FFMPEG = str(_sibling) if _sibling.exists() else "ffmpeg"

STANDARD = [Fraction(n) for n in (24, 25, 30, 48, 50, 60, 90, 100, 120, 144, 240)]
STANDARD += [f * 1000 / 1001 for f in STANDARD]
# How much red and blue count towards brightness.
SD, HD, UHD = (0.299, 0.114), (0.2126, 0.0722), (0.2627, 0.0593)
MATRICES = {"bt709": HD, "smpte170m": SD, "bt470bg": SD, "bt2020nc": UHD}
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
SNAP = 0.02  # closer than this to a real frame: use the real frame


class Failed(Exception):
    """Message is shown to the user as is."""


class Cancelled(Exception):
    pass


def probe(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, creationflags=NO_WINDOW)
    data = json.loads(r.stdout or b"{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")), None)
    duration = float((v or {}).get("duration") or data.get("format", {}).get("duration") or 0)
    if not v or not duration or v.get("avg_frame_rate", "0/0").startswith("0"):
        raise Failed("Tohle není video, které umím přečíst.")

    avg, nominal = Fraction(v["avg_frame_rate"]), Fraction(v["r_frame_rate"])
    fps = nominal if abs(nominal - avg) < avg * Fraction(1, 50) else avg
    nearest = min(STANDARD, key=lambda s: abs(s - fps))
    if abs(nearest - fps) < 0.005:
        fps = nearest

    w, h, sar = v["width"], v["height"], v.get("sample_aspect_ratio", "1:1").replace(":", "/")
    turn = next((d["rotation"] for d in v.get("side_data_list", []) if "rotation" in d), 0)
    if abs(round(turn)) % 180 == 90:  # ffmpeg turns phone clips upright while decoding
        w, h, sar = h, w, "/".join(reversed(sar.split("/")))
    return {
        "path": str(path), "width": w // 2 * 2, "height": h // 2 * 2, "fps": fps, "duration": duration,
        "sar": None if sar in ("1/1", "0/1", "1/0", "N/A") else sar,
        "ten_bit": "10" in v.get("pix_fmt", "") or "12" in v.get("pix_fmt", ""),
        "range": "pc" if v.get("color_range") == "pc" else "tv",
        "matrix": MATRICES.get(v.get("color_space"), HD if min(w, h) >= 720 else SD),
        "tags": {k: v[k] for k in ("color_space", "color_primaries", "color_transfer")
                 if v.get(k) not in (None, "unknown", "reserved", "gbr")},
        "audio": [s["codec_name"] for s in streams if s["codec_type"] == "audio" and "codec_name" in s],
    }


def poster(info):
    """One JPEG frame of the clip for the preview."""
    r = subprocess.run([FFMPEG, "-v", "error", "-ss", str(info["duration"] * 0.3), "-i", info["path"],
                        "-frames:v", "1", "-vf", "scale=1200:1200:force_original_aspect_ratio=decrease",
                        "-f", "mjpeg", "-q:v", "3", "-"], capture_output=True, creationflags=NO_WINDOW)
    return r.stdout


def target_rate(src, wanted):
    """60 means 59.94 for a 23.976/29.97/59.94 clip, so new frames land evenly between the real ones."""
    ntsc = src.denominator % 1001 == 0
    return Fraction(wanted) * (Fraction(1000, 1001) if ntsc else 1)


def output_path(path, wanted):
    p = Path(path)
    out, n = p.with_name(f"{p.stem} - {wanted}fps.mp4"), 2
    while out.exists():
        out, n = p.with_name(f"{p.stem} - {wanted}fps ({n}).mp4"), n + 1
    return out


def pixel_format(info):
    return "yuv420p10le" if info["ten_bit"] else "yuv420p"


def decode_command(info):
    vf = f"fps={info['fps']}:start_time=0,crop=trunc(iw/2)*2:trunc(ih/2)*2"
    if info["range"] == "pc":
        vf += ",scale=in_range=pc:out_range=tv"
    return [FFMPEG, "-v", "error", "-i", info["path"], "-map", "0:V:0", "-an", "-sn",
            "-vf", f"{vf},format={pixel_format(info)}", "-f", "rawvideo", "-"]


def encode_command(info, rate, out):
    w, h = info["width"], info["height"]
    # H.264 plays everywhere, but stops at 8-bit and about 4K60.
    hevc = info["ten_bit"] or max(w, h) > 4096 or w * h * rate > 4096 * 2176 * 60
    video = ["-c:v", "hevc_nvenc", "-tag:v", "hvc1"] if hevc else ["-c:v", "h264_nvenc"]
    audio = "copy" if set(info["audio"]) <= MP4_AUDIO else "aac"
    names = {"color_space": "colorspace", "color_primaries": "color_primaries", "color_transfer": "color_trc"}
    vf = "setparams=" + ":".join(["range=tv", *(f"{names[k]}={v}" for k, v in info["tags"].items())])
    if info["ten_bit"]:
        vf += ",format=p010le"
    if info["sar"]:
        vf += f",setsar={info['sar']}"
    return [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pixel_format(info), "-s", f"{w}x{h}",
            "-r", str(rate), "-i", "-", "-i", info["path"], "-map", "0:v", "-map", "1:a?", "-map_metadata", "1",
            "-vf", vf, *video, "-preset", "p6", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-spatial-aq", "1",
            "-c:a", audio, *(["-b:a", "256k"] if audio == "aac" else []),
            "-movflags", "+faststart", "-f", "mp4", str(out)]


class Colors:
    """Converts raw YUV 4:2:0 frames to the packed 10-bit RGB the model takes, and back, on the GPU.

    Only generated frames go through this; original frames are written byte for byte.
    ffmpeg's own conversion dithers, which showed up as a dotted pattern in dark scenes.
    """

    def __init__(self, info):
        self.w, self.h = info["width"], info["height"]
        self.kr, self.kb = info["matrix"]
        self.dtype, self.unit = ("uint16", 4) if info["ten_bit"] else ("uint8", 1)
        self.size = self.w * self.h * 3 // 2 * (2 if info["ten_bit"] else 1)

    def to_rgb(self, raw):
        import numpy as np
        import torch
        import torch.nn.functional as F
        w, h, n = self.w, self.h, self.w * self.h
        x = torch.from_numpy(np.frombuffer(raw, self.dtype).astype(self.dtype)).cuda().float() / self.unit
        y = (x[:n].view(h, w) - 16) / 219
        c = (x[n:].view(1, 2, h // 2, w // 2) - 128) / 224
        cb, cr = F.interpolate(c, scale_factor=2, mode="bilinear")[0]
        r, b = y + 2 * (1 - self.kr) * cr, y + 2 * (1 - self.kb) * cb
        g = (y - self.kr * r - self.kb * b) / (1 - self.kr - self.kb)
        r, g, b = (torch.stack((r, g, b)).clamp(0, 1) * 1023).round().long()
        return (r | g << 10 | b << 20 | 3 << 30).to(torch.uint32).contiguous()

    def to_yuv(self, packed):
        import torch
        import torch.nn.functional as F
        x = packed.long()
        r, g, b = (((x >> s) & 1023).float() / 1023 for s in (0, 10, 20))
        y = self.kr * r + (1 - self.kr - self.kb) * g + self.kb * b
        c = F.avg_pool2d(torch.stack(((b - y) / (2 - 2 * self.kb), (r - y) / (2 - 2 * self.kr)))[None], 2)
        flat = torch.cat(((y * 219 + 16).flatten(), (c * 224 + 128).flatten()))
        return (flat * self.unit).round().cpu().numpy().astype(self.dtype).tobytes()


class Job:
    """One conversion running in its own thread; read `status()` for progress."""

    def __init__(self, info, wanted):
        self.info, self.wanted = info, wanted
        self.state, self.message, self.output = "running", "", None
        self.done_frames, self.started = 0, None
        self.rate = target_rate(info["fps"], wanted)
        self.total = max(1, math.ceil(info["duration"] * self.rate))
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self._stop.set()

    def status(self):
        progress = min(1, self.done_frames / self.total)
        eta = None
        if self.started and self.done_frames > 30:
            eta = (time.monotonic() - self.started) * (1 - progress) / max(progress, 1e-6)
        return {"state": self.state, "progress": 1 if self.state == "done" else progress, "eta": eta,
                "message": self.message, "output": str(self.output) if self.output else None}

    def _guarded(self):
        out = output_path(self.info["path"], self.wanted)
        part = out.with_name(out.stem + ".part")
        try:
            self._convert(part)
            os.replace(part, out)
            self.output, self.state = out, "done"
        except Cancelled:
            self.state = "cancelled"
        except Failed as e:
            self.state, self.message = "error", str(e)
        except Exception as e:  # anything unexpected still has to reach the window
            self.state, self.message = "error", f"Převod selhal: {e}"
        finally:
            if self.state != "done":
                part.unlink(missing_ok=True)

    def _convert(self, part):
        import torch
        from nvvfx import VideoFrameGeneration as VFG

        w, h, src = self.info["width"], self.info["height"], self.info["fps"]
        try:
            fx = VFG(VFG.Mode.HIGH, image_encoding=VFG.ImageEncoding.RGB10A2)
            fx.input_width, fx.input_height = w, h
            fx.automatic_shot_change_detection_enabled = True
            fx.load()
        except Exception as e:
            raise Failed(f"Grafika tohle video nezvládla připravit. Je potřeba GeForce RTX 40 nebo 50. ({e})") from e

        LOG.parent.mkdir(exist_ok=True)
        colors, step, k, prev, n = Colors(self.info), src / self.rate, 0, None, 0
        with open(LOG, "wb") as log:
            dec = subprocess.Popen(decode_command(self.info), stdout=subprocess.PIPE, stderr=log, creationflags=NO_WINDOW)
            enc = subprocess.Popen(encode_command(self.info, self.rate, part), stdin=subprocess.PIPE, stderr=log,
                                   creationflags=NO_WINDOW)

            def write(frame):
                nonlocal k
                if self._stop.is_set():
                    raise Cancelled
                enc.stdin.write(frame)
                k += 1
                self.done_frames = k

            try:
                self.started = time.monotonic()
                while len(raw := dec.stdout.read(colors.size)) == colors.size:
                    cur = colors.to_rgb(raw)
                    if prev is not None:
                        while (t := float(k * step - (n - 1))) < 1 - SNAP:
                            if t < SNAP:
                                write(prev_raw)
                            else:
                                write(colors.to_yuv(torch.from_dlpack(fx.run_at_timestep(prev, cur, t).image)))
                    prev, prev_raw, n = cur, raw, n + 1
                if not n:
                    raise Failed("Z videa se nepodařilo načíst žádný snímek.")
                while k * step < n:
                    write(prev_raw)
                enc.stdin.close()
                if dec.wait() or enc.wait():
                    raise OSError
            except OSError as e:
                enc.wait(10)
                log.flush()
                lines = LOG.read_text("utf-8", "replace").strip().splitlines()
                raise Failed("Video se nepodařilo zapsat: " + (lines[0] if lines else "neznámá chyba ffmpeg")) from e
            finally:
                for p in (dec, enc):
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                fx.close()
                prev = cur = None
                torch.cuda.empty_cache()
