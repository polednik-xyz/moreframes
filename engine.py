"""Raises the frame rate of a video and cleans up and enlarges its picture, with NVIDIA's video models."""
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HOME = Path(os.environ.get("MOREFRAMES_HOME") or Path.home() / ".moreframes")
LOG = HOME / "ffmpeg.log"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
_sibling = Path(FFPROBE).with_name("ffmpeg.exe")
FFMPEG = str(_sibling) if _sibling.exists() else "ffmpeg"

# Files that only list other files (playlists, scripts) could open those, even on a stranger's network share.
ONLY = ["-format_whitelist", "mov,matroska,avi"]
STANDARD = [Fraction(n) for n in (24, 25, 30, 48, 50, 60, 90, 100, 120, 144, 240)]
STANDARD += [f * 1000 / 1001 for f in STANDARD]
# How much red and blue count towards brightness.
SD, HD, UHD = (0.299, 0.114), (0.2126, 0.0722), (0.2627, 0.0593)
MATRICES = {"bt709": HD, "smpte170m": SD, "bt470bg": SD, "bt2020nc": UHD}
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
SNAP = 0.02  # closer than this to a real frame: use the real frame
CODECS = ("av1", "h264")
CLEAN = (0, 0.35, 0.65, 1.0)  # how strongly noise is removed: off, light, medium, strong
SIZES = {1080: "1080p", 1440: "1440p", 2160: "4K"}  # by the short side, so upright videos work too
# bytes from ffmpeg, the model's input, and its brightness at a short side of 90 and 720 pixels
Frame = namedtuple("Frame", "raw rgb thumb detail")


class Failed(Exception):
    """Message is shown to the user as is."""


class Cancelled(Exception):
    pass


def run(*command, **options):
    """Runs a program without a console window and returns what it printed."""
    return subprocess.run(command, capture_output=True, creationflags=NO_WINDOW, **options).stdout


def probe(path):
    data = json.loads(run(FFPROBE, "-v", "error", *ONLY, "-show_streams", "-show_format", "-of", "json", str(path)) or b"{}")
    streams, fmt = data.get("streams", []), data.get("format", {})
    v = next((s for s in streams if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")), None)
    duration = float((v or {}).get("duration") or fmt.get("duration") or 0)
    if not v or not duration or v.get("avg_frame_rate", "0/0").startswith("0"):
        raise Failed("This file is not a video I can read.")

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
        "codec": v.get("codec_name", "?"), "size": int(fmt.get("size", 0)),
        "path": str(path), "width": w // 2 * 2, "height": h // 2 * 2, "fps": fps, "duration": duration,
        "sar": None if sar in ("1/1", "0/1", "1/0", "N/A") else sar,
        "ten_bit": "10" in v.get("pix_fmt", "") or "12" in v.get("pix_fmt", ""),
        "range": "pc" if v.get("color_range") == "pc" else "tv",
        "matrix": MATRICES.get(v.get("color_space"), HD if min(w, h) >= 720 else SD),
        "hdr": v.get("color_transfer") in ("smpte2084", "arib-std-b67"),
        "tags": {k: v[k] for k in ("color_space", "color_primaries", "color_transfer")
                 if v.get(k) not in (None, "unknown", "reserved", "gbr")},
        "audio": [s["codec_name"] for s in streams if s["codec_type"] == "audio" and "codec_name" in s],
    }


def poster(info, at, width, height):
    """One JPEG frame of the clip, shrunk to fit into width x height."""
    return run(FFMPEG, "-v", "error", "-ss", f"{at:.3f}", *ONLY, "-i", info["path"], "-frames:v", "1", "-vf",
               f"scale='min({int(width)},iw)':'min({int(height)},ih)':force_original_aspect_ratio=decrease",
               "-f", "mjpeg", "-q:v", "3", "-")


def target_rate(src, wanted):
    """60 means 59.94 for a 23.976/29.97/59.94 clip, so new frames land evenly between the real ones."""
    ntsc = src.denominator % 1001 == 0
    return Fraction(wanted) * (Fraction(1000, 1001) if ntsc else 1)


def make_plan(info, wanted):
    """Fills in and checks what the user asked for.

    `wanted` may hold fps (0 keeps the frame rate), size (0 keeps it, or a key of SIZES), clean (0-3), codec, and
    start and end in seconds. Returns it with the output's rate, picture and name.
    """
    p = {"fps": 0, "size": 0, "clean": 0, "codec": "av1", "start": 0, "end": 0, **wanted}
    if p["codec"] not in CODECS or p["size"] not in (0, *SIZES) or p["clean"] not in range(len(CLEAN)):
        raise Failed("These settings are not valid.")
    if info["hdr"] and (p["size"] or p["clean"]):
        raise Failed("Clean-up and a larger size work only with SDR video. This one is HDR.")
    p["start"] = max(0, float(p["start"]))
    p["end"] = min(info["duration"], float(p["end"]) or info["duration"])
    if p["end"] - p["start"] < 0.1:
        raise Failed("The selected part is too short.")
    p["rate"] = target_rate(info["fps"], int(p["fps"])) if p["fps"] else info["fps"]
    if p["rate"] < info["fps"] or p["rate"] > 240:
        raise Failed("The new frame rate has to be higher than the original one, up to 240.")
    short = min(info["width"], info["height"])
    if p["size"] <= short:
        p["size"] = 0
    out = p["picture"] = {**info, "duration": p["end"] - p["start"]}
    if p["size"]:  # steps of 8, so that 854x480 becomes 1920x1080 and not 1922x1080
        out["width"], out["height"] = (round(info[k] * (p["size"] / short) / 8) * 8 for k in ("width", "height"))
    if max(out["width"], out["height"]) > 8192:
        raise Failed("The result would be wider than 8192 pixels, which the graphics card cannot encode.")
    if p["size"] and "color_space" not in info["tags"]:
        # Players guess the colours of an unmarked video from its size, so a larger one would change colour.
        out["tags"] = {**info["tags"], "color_space": "bt709" if info["matrix"] == HD else "smpte170m"}
    p["name"] = " ".join(filter(None, (f"{p['fps']}fps" if p["fps"] else "", SIZES.get(p["size"], ""),
                                       "clean" if p["clean"] else ""))) or "cut"
    return p


def part_path(out):
    """The name of the result while it is being written."""
    return out.with_name(out.stem + ".part")


def output_path(path, name):
    p = Path(path)
    out, n = p.with_name(f"{p.stem} - {name}.mp4"), 2
    while out.exists() or part_path(out).exists():
        out, n = p.with_name(f"{p.stem} - {name} ({n}).mp4"), n + 1
    return out


def output_codec(info, rate, codec):
    """H.264 plays everywhere, but stops at 8 bits and about 4K60. Past that, HEVC takes its place."""
    big = max(info["width"], info["height"]) > 4096 or info["width"] * info["height"] * rate > 4096 * 2176 * 60
    return "hevc" if codec == "h264" and (info["ten_bit"] or big) else codec


def pixel_format(info):
    return "yuv420p10le" if info["ten_bit"] else "yuv420p"


def cut(plan):
    """ffmpeg's options for reading only the selected part."""
    return ["-ss", f"{plan['start']:.3f}", "-t", f"{plan['end'] - plan['start']:.3f}"]


def decode_command(info, *cut):
    vf = f"fps={info['fps']}:start_time=0,crop=trunc(iw/2)*2:trunc(ih/2)*2"
    if info["range"] == "pc":
        vf += ",scale=in_range=pc:out_range=tv"
    return [FFMPEG, "-v", "error", *cut, *ONLY, "-i", info["path"], "-map", "0:V:0", "-an", "-sn",
            "-vf", f"{vf},format={pixel_format(info)}", "-f", "rawvideo", "-"]


def encode_command(info, rate, out, codec, *cut):
    w, h = info["width"], info["height"]
    video = {"av1": ["-c:v", "av1_nvenc", "-cq", "30"], "h264": ["-c:v", "h264_nvenc", "-cq", "23"],
             "hevc": ["-c:v", "hevc_nvenc", "-tag:v", "hvc1", "-cq", "23"]}[output_codec(info, rate, codec)]
    audio = "copy" if set(info["audio"]) <= MP4_AUDIO else "aac"
    names = {"color_space": "colorspace", "color_primaries": "color_primaries", "color_transfer": "color_trc"}
    vf = "setparams=" + ":".join(["range=tv", *(f"{names[k]}={v}" for k, v in info["tags"].items())])
    if info["ten_bit"]:
        vf += ",format=p010le"
    if info["sar"]:
        vf += f",setsar={info['sar']}"
    return [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pixel_format(info), "-s", f"{w}x{h}",
            "-r", str(rate), "-i", "-", *cut, *ONLY, "-i", info["path"], "-map", "0:v", "-map", "1:a?",
            "-map_metadata", "1", "-vf", vf, *video, "-preset", "p6", "-rc", "vbr", "-b:v", "0", "-spatial-aq", "1",
            "-c:a", audio, *(["-b:a", "256k"] if audio == "aac" else []),
            "-movflags", "+faststart", "-f", "mp4", str(out)]


def pack(rgb):
    """Red, green and blue (0-1023) as the packed 10-bit pixels the model takes."""
    import torch
    r, g, b = rgb
    return (r | g << 10 | b << 20 | -1 << 30).view(torch.uint32)  # the top two bits are set


def unpack(packed):
    import torch
    packed = packed.view(torch.int32)  # 64 bits would take twice the memory and time
    return torch.stack([(packed >> s) & 1023 for s in (0, 10, 20)])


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

    def load(self, raw):
        """A raw frame as numbers on the GPU. `raw` has to be writable, or torch complains."""
        import numpy as np
        import torch
        return torch.from_numpy(np.frombuffer(raw, self.dtype)).cuda().float()

    def dump(self, x):
        import torch
        return memoryview(x.round().to(getattr(torch, self.dtype)).cpu().numpy()).cast("B")

    def frame(self, raw):
        x = self.load(raw)
        return Frame(raw, self.to_rgb(x), *self.brightness(x))

    def brightness(self, x):
        """The frame's brightness (16-235), shrunk to a short side of 90 and of at most 720 pixels.

        Levels outside 16-235 look the same as the limit, so an empty frame has to come out as one flat level.
        """
        import torch.nn.functional as F
        y = (x[:self.w * self.h].view(1, 1, self.h, self.w) / self.unit).clamp(16, 235)
        scales = (side / min(self.w, self.h) for side in (90, min(720, self.w, self.h)))
        return [F.interpolate(y, (max(1, round(self.h * s)), max(1, round(self.w * s))), mode="area") for s in scales]

    def to_rgb(self, x):
        import torch
        import torch.nn.functional as F
        w, h, n = self.w, self.h, self.w * self.h
        x = x / self.unit
        y = (x[:n].view(h, w) - 16) / 219
        c = (x[n:].view(1, 2, h // 2, w // 2) - 128) / 224
        cb, cr = F.interpolate(c, scale_factor=2, mode="bilinear")[0]
        r, b = y + 2 * (1 - self.kr) * cr, y + 2 * (1 - self.kb) * cb
        g = (y - self.kr * r - self.kb * b) / (1 - self.kr - self.kb)
        return pack((torch.stack((r, g, b)).clamp(0, 1) * 1023).round().int())

    def to_yuv(self, packed):
        import torch
        import torch.nn.functional as F
        r, g, b = unpack(packed).float() / 1023
        y = self.kr * r + (1 - self.kr - self.kb) * g + self.kb * b
        c = F.avg_pool2d(torch.stack(((b - y) / (2 - 2 * self.kb), (r - y) / (2 - 2 * self.kr)))[None], 2)
        flat = torch.cat(((y * 219 + 16).flatten(), (c * 224 + 128).flatten()))
        return (flat * self.unit).round()

    def keep(self, original, generated, *masks):
        """The generated frame with the original pixels where any of the masks is 1."""
        import torch
        import torch.nn.functional as F
        a = self.load(original)
        y, c = (torch.stack([F.interpolate(m, size, mode="bilinear").flatten() for m in masks]).amax(0)
                for size in ((self.h, self.w), (self.h // 2, self.w // 2)))
        m = torch.cat((y, c, c))
        return a * m + generated * (1 - m)


class Enhancer:
    """Cleans up and enlarges raw frames with NVIDIA Video Super Resolution, before any frames are generated.

    That order is quicker, because only the original frames are processed, and the generated ones then come from a
    clean picture.
    """

    def __init__(self, info, plan):
        from nvvfx import ImageEncoding, QualityLevel, VideoSuperRes
        self.source, self.target, self.effects = Colors(info), Colors(plan["picture"]), []
        steps = [("DENOISE_ULTRA", CLEAN[plan["clean"]], self.source)] if plan["clean"] else []
        if plan["size"]:  # the high-bitrate model leaves grain alone, the usual one also removes compression blocks
            steps.append(("ULTRA" if plan["clean"] else "HIGHBITRATE_ULTRA", 1.0, self.target))
        try:
            for quality, strength, size in steps:
                fx = VideoSuperRes(quality=QualityLevel[quality], strength=strength, image_encoding=ImageEncoding.RGB10A2)
                self.effects.append(fx)
                fx.output_width, fx.output_height = size.w, size.h
                fx.load()
        except Exception as e:
            self.close()
            raise Failed(f"The graphics card could not start the clean-up model. ({e})") from e

    def rgb(self, raw):
        import torch
        x = self.source.to_rgb(self.source.load(raw))
        for fx in self.effects:
            x = torch.from_dlpack(fx.run(x).image).contiguous()  # its rows are padded at some widths
        return x

    def __call__(self, raw):
        return self.target.dump(self.target.to_yuv(self.rgb(raw)))

    def close(self):
        for fx in self.effects:
            fx.close()


def png(packed, width, height, center=None):
    """A packed frame as PNG: shrunk to fit into width x height, or that many pixels cut out around `center`."""
    import struct
    import zlib
    import torch
    import torch.nn.functional as F
    x = unpack(packed)[None].float()
    h, w = x.shape[-2:]
    if center:
        cw, ch = min(width, w), min(height, h)
        left, top = (max(0, min(n - c, round(at * n - c / 2))) for at, n, c in ((center[0], w, cw), (center[1], h, ch)))
        x = x[..., top:top + ch, left:left + cw]
    elif (scale := min(width / w, height / h)) < 1:
        x = F.interpolate(x, (max(1, round(h * scale)), max(1, round(w * scale))), mode="area")
    x = (x[0] * 255 / 1023).round().byte().permute(1, 2, 0)
    h, w = x.shape[:2]
    rows = torch.cat((torch.zeros(h, 1, dtype=torch.uint8), x.reshape(h, -1).cpu()), 1).numpy().tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))


def compare(info, enhancer, at, width, height, center):
    """The same frame before and after the enhancer, as two PNGs, and the spot where they differ most.

    See `png` for the size and `center`. The spot is [x, y] from 0 to 1, ready to be a `center`.
    """
    import torch.nn.functional as F
    raw = bytearray(run(*decode_command(info, "-ss", f"{at:.3f}")[:-1], "-frames:v", "1", "-"))
    if len(raw) != enhancer.source.size:
        raise Failed("This frame could not be read.")
    after = enhancer.rgb(raw)
    x = unpack(enhancer.source.to_rgb(enhancer.source.load(raw)))[None].float()
    x = F.interpolate(x, after.shape, mode="bicubic").clamp(0, 1023).round().int()[0]
    # Averaged over blocks, so that a single bright edge does not win over an area of noise.
    h, w = after.shape
    side = min(256, h, w)
    step = max(1, side // 4)
    blocks = F.avg_pool2d((unpack(after) - x).abs().float().mean(0)[None, None], side, step)[0, 0]
    top, left = divmod(blocks.argmax().item(), blocks.shape[1])
    spot = [(left * step + side / 2) / w, (top * step + side / 2) / h]
    return [png(p, width, height, center) for p in (pack(x), after)], spot


class Job:
    """One conversion running in its own thread; read `status()` for progress."""

    def __init__(self, info, wanted):
        self.info, self.plan = info, make_plan(info, wanted)
        self.state, self.message, self.output = "running", "", None
        self.done_frames, self.started = 0, None
        self.generated, self.held, self.flashes, self.log, self.part = 0, 0, [], [], None
        self.picture, self.rate, self.last = self.plan["picture"], self.plan["rate"], None
        self.total = max(1, math.ceil(self.picture["duration"] * self.rate))
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self._stop.set()

    def note(self, text):
        # Logs get pasted into public bug reports, so without personal folders, however they are written.
        text = text.replace("\\\\", "\\").replace(str(Path(self.info["path"]).parent), "...")
        home = r"[\\/]".join(re.escape(p) for p in re.split(r"[\\/]", str(Path.home())))
        text = re.sub(home, lambda _: "%USERPROFILE%", text, flags=re.I)
        self.log.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def snapshot(self, width, height):
        """The newest finished frame as a small PNG."""
        colors, last = Colors(self.picture), self.last
        return png(colors.to_rgb(colors.load(last)), width, height) if last else None

    def status(self, seen):
        """`seen` is how many log lines the caller already has."""
        progress = min(1, self.done_frames / self.total)
        eta = speed = None
        if self.started and self.done_frames > 30:
            took = time.monotonic() - self.started
            eta, speed = took * (1 - progress) / max(progress, 1e-6), self.done_frames / took
        try:
            size = os.path.getsize(self.output or self.part)
        except (OSError, TypeError):
            size = 0
        return {"state": self.state, "progress": 1 if self.state == "done" else progress, "eta": eta, "speed": speed,
                "message": self.message, "output": str(self.output) if self.output else None, "size": size,
                "frames": self.done_frames, "total": self.total, "generated": self.generated, "held": self.held,
                "flashes": [t / self.picture["duration"] for t in self.flashes], "log": self.log[seen:]}

    def _guarded(self):
        out = output_path(self.info["path"], self.plan["name"])
        part = self.part = part_path(out)
        try:
            self._convert(part)
            os.replace(part, out)
            took = time.monotonic() - self.started
            self.note(f"done in {took:.1f} s, {self.done_frames / took:.1f} fps, "
                      f"{self.generated} generated, {self.held} held, {os.path.getsize(out) / 1e6:.1f} MB")
            self.output, self.state = out, "done"
        except Cancelled:
            self.note("cancelled")
            self.state = "cancelled"
        except Failed as e:
            self.note(f"error: {e}")
            self.state, self.message = "error", str(e)
        except Exception as e:  # anything unexpected still has to reach the window
            self.note(f"error: {e!r}")
            self.state, self.message = "error", f"Conversion failed: {e}"
        finally:
            if self.state != "done":
                part.unlink(missing_ok=True)

    def _convert(self, part):
        import flashes
        import torch
        from nvvfx import VideoFrameGeneration as VFG

        w, h, src = self.picture["width"], self.picture["height"], self.info["fps"]
        fx = enhance = None
        if self.rate != src:
            try:
                fx = VFG(VFG.Mode.HIGH, image_encoding=VFG.ImageEncoding.RGB10A2)
                fx.input_width, fx.input_height = w, h
                fx.automatic_shot_change_detection_enabled = True
                fx.load()
            except Exception as e:
                raise Failed(f"The graphics card could not start the model. It needs a GeForce RTX 40 or 50. ({e})") from e
        if self.plan["size"] or self.plan["clean"]:
            enhance = Enhancer(self.info, self.plan)

        LOG.parent.mkdir(exist_ok=True)
        colors, step, k, n = Colors(self.picture), src / self.rate, 0, 0
        source = enhance.source if enhance else colors
        part_of = cut(self.plan) if self.picture["duration"] < self.info["duration"] else []
        decode = decode_command(self.info, *part_of)
        encode = encode_command(self.picture, self.rate, part, self.plan["codec"], *part_of)
        self.note(f"model ready, {w}x{h}, {float(src):.3f} -> {float(self.rate):.3f} fps, {self.total} frames")
        for name, command in (("decode", decode), ("encode", encode)):
            self.note(f"{name}: {subprocess.list2cmdline(['ffmpeg', *command[1:]])}")
        with open(LOG, "wb") as log:
            dec = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=log, creationflags=NO_WINDOW)
            enc = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=log, creationflags=NO_WINDOW)

            # Reading and writing run beside the GPU work, one frame ahead and one behind, so that it does not wait.
            reader, writer, written = ThreadPoolExecutor(1), ThreadPoolExecutor(1), None

            def read():
                raw = bytearray(source.size)
                return raw if dec.stdout.readinto(raw) == source.size else None

            def write(frame):
                nonlocal k, written
                if self._stop.is_set():
                    raise Cancelled
                if written:
                    written.result()  # raises what went wrong with the frame before
                written = writer.submit(enc.stdin.write, frame)
                k += 1
                self.done_frames, self.last = k, frame

            def generate(a, b, t):
                self.generated += 1
                return colors.to_yuv(torch.from_dlpack(fx.run_at_timestep(a.rgb, b.rgb, t).image))

            def fill(before, a, b, after):
                """Write everything from frame a up to frame b, the newest pair but one."""
                flash, sources = flashes.is_flash(a.thumb, b.thumb), None
                around = [f.thumb for f in (before, a, b, after)] if before and after else None
                back = bool(around) and flashes.goes_back(*around)
                if flash and around and not back:
                    flash = not (flashes.is_fade(*around)
                                 or flashes.is_movement(*around) and not flashes.title_switches(a.detail, b.detail))
                switch = flashes.switch_mask(before.detail, a.detail, b.detail, after.detail) if around else None
                if flash:
                    sources = flashes.flash_source(a, after, b), flashes.flash_source(b, before, a)
                    at, held = float((n - 1) / src), sources == (None, None)
                    is_cut = held and around and not back
                    if not is_cut:
                        self.flashes.append(at)
                    self.note(f"{'cut' if is_cut else 'flash'} at {int(at // 60)}:{at % 60:06.3f}, "
                              + ("holding original frames" if held else "keeping the motion"))
                while (t := float(k * step - (n - 1))) < 1 - SNAP:
                    if t < SNAP:
                        write(a.raw)
                        continue
                    near, source = (a, (b, None)) if t < 0.5 else (b, (a, None))
                    if flash:
                        source = sources[0] if near is a else sources[1]
                    if not source:
                        self.held += 1
                        write(near.raw)
                        continue
                    other, *masks = source
                    if near is a:
                        frame = generate(a, other, t if other is b else t / 2)
                    else:
                        frame = generate(other, b, t if other is a else (1 + t) / 2)
                    masks = [m for m in (*masks, switch) if m is not None]
                    write(colors.dump(colors.keep(near.raw, frame, *masks) if masks else frame))

            try:
                self.started = time.monotonic()
                before = a = b = None  # the newest frame waits one round, so that a flash can look past itself
                ahead = reader.submit(read)
                while True:
                    raw = ahead.result()
                    if raw:
                        ahead = reader.submit(read)
                    if raw and enhance:
                        raw = enhance(raw)
                    if not fx:  # the frame rate stays, so there is nothing to look for between the frames
                        if not raw:
                            break
                        write(raw)
                        continue
                    new = colors.frame(raw) if raw else None
                    if a:
                        fill(before, a, b, new)
                    if not new:
                        break
                    before, a, b, n = a, b, new, n + 1 if b else 0
                if not k and not b:
                    raise Failed("No frames could be read from this video.")
                while b and k * step < n + 1:
                    write(b.raw)
                if written:
                    written.result()
                enc.stdin.close()
                if dec.wait() or enc.wait():
                    raise OSError
            except OSError as e:
                enc.wait(10)
                log.flush()
                lines = LOG.read_text("utf-8", "replace").strip().splitlines()
                raise Failed("The video could not be written: " + (lines[0] if lines else "unknown ffmpeg error")) from e
            finally:
                for p in (dec, enc):
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                reader.shutdown()  # only now, because a thread can wait for a program that has just ended
                writer.shutdown()
                for effect in filter(None, (fx, enhance)):
                    effect.close()
                before = a = b = new = None
                torch.cuda.empty_cache()
