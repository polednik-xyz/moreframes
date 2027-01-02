"""Raises the frame rate of a video and cleans up and enlarges its picture, with NVIDIA's video models."""
import contextlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque, namedtuple
from fractions import Fraction
from pathlib import Path

import kernels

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
QUALITIES = ("high", "auto", "medium")
CLEAN = (0, 0.35, 0.65, 1.0)  # how strongly noise is removed: off, light, medium, strong
SIZES = {1080: "1080p", 1440: "1440p", 2160: "4K"}  # by the short side, so upright videos work too
# bytes/pinned buffer (or None when enhanced and copied lazily), GPU YUV, model input, brightness at 90 and 720
Frame = namedtuple("Frame", "raw yuv rgb thumb detail")


class _PinnedBuf:
    """Reference-counted pinned host buffer shared safely across reader, GPU DMA, writer and snapshots."""

    __slots__ = ("tensor", "view", "recycle_event", "_pool", "_refs", "_lock")

    def __init__(self, tensor, pool):
        self.tensor, self.view = tensor, memoryview(tensor.numpy()).cast("B")
        self.recycle_event, self._pool, self._refs, self._lock = None, pool, 1, threading.Lock()

    def retain(self):
        with self._lock:
            self._refs += 1
        return self

    def release(self):
        with self._lock:
            self._refs -= 1
            done = self._refs == 0
        if done and self._pool is not None:
            self._pool.put(self.tensor, self.recycle_event)
            self._pool = None


class _PinnedPool:
    """Reuses pinned host tensors so ffmpeg pipe I/O avoids per-frame allocations and blocking copies."""

    def __init__(self, elems, torch_dtype, max_cached=16):
        self._elems, self._dtype, self._max = elems, torch_dtype, max_cached
        self._free, self._lock, self._closed = deque(), threading.Lock(), False

    def acquire(self):
        import torch
        with self._lock:
            item = self._free.popleft() if self._free else None
        if item is not None:
            tensor, ev = item
            if ev is not None:
                ev.synchronize()
            return _PinnedBuf(tensor, self)
        return _PinnedBuf(torch.empty(self._elems, dtype=self._dtype, pin_memory=True), self)

    def put(self, tensor, ev):
        drop = False
        with self._lock:
            if not self._closed and len(self._free) < self._max:
                self._free.append((tensor, ev))
            else:
                drop = True
        if drop and ev is not None:
            ev.synchronize()  # never free pinned memory while async DMA still references it

    def close(self):
        with self._lock:
            self._closed = True
            self._free.clear()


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
        "hw_av1": v.get("codec_name") == "av1" and v.get("pix_fmt") in ("yuv420p", "yuv420p10le") and max(w, h) <= 8192,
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

    `wanted` may hold fps (0 keeps the frame rate), quality ("high", "auto" or "medium"), size (0 keeps it, or a key of
    SIZES), clean (0-3), codec, and start and end in seconds. Returns it with the output's rate, picture and name.
    """
    p = {"fps": 0, "quality": "high", "size": 0, "clean": 0, "codec": "av1", "start": 0, "end": 0, **wanted}
    if p["codec"] not in CODECS or p["quality"] not in QUALITIES or p["size"] not in (0, *SIZES) or p["clean"] not in range(len(CLEAN)):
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
    hw = ["-hwaccel", "cuda"] if info.get("hw_av1") else []
    return [FFMPEG, "-v", "error", *cut, *hw, *ONLY, "-i", info["path"], "-map", "0:V:0", "-an", "-sn",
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
        self.ten_bit = bool(info["ten_bit"])
        self.dtype, self.unit = ("uint16", 4) if self.ten_bit else ("uint8", 1)
        self.elems = self.w * self.h * 3 // 2
        self.size = self.elems * (2 if self.ten_bit else 1)

    @property
    def torch_dtype(self):
        import torch
        return getattr(torch, self.dtype)

    def load_raw(self, raw):
        """A raw frame on the GPU in native uint8/uint16 (async when `raw` is pinned)."""
        import numpy as np
        import torch
        if isinstance(raw, _PinnedBuf):
            return raw.tensor.to("cuda", non_blocking=True)
        if isinstance(raw, torch.Tensor):
            return raw.to("cuda", non_blocking=raw.is_pinned())
        return torch.from_numpy(np.frombuffer(raw, self.dtype)).cuda()

    def load(self, raw):
        """A raw frame as numbers on the GPU. `raw` has to be writable, or torch complains."""
        return self.load_raw(raw).float()

    def dump(self, x):
        out = x if x.dtype == self.torch_dtype else x.round().to(self.torch_dtype)
        return memoryview(out.cpu().numpy()).cast("B")

    def frame(self, raw):
        yuv = self.load_raw(raw)
        return Frame(raw, yuv, self.to_rgb(yuv), *self.brightness(yuv))

    def brightness(self, x):
        """The frame's brightness (16-235), shrunk to a short side of 90 and of at most 720 pixels.

        Levels outside 16-235 look the same as the limit, so an empty frame has to come out as one flat level.
        """
        import torch
        import torch.nn.functional as F
        y_raw = x[:self.w * self.h].view(1, 1, self.h, self.w)
        if x.dtype == torch.uint8:
            y = y_raw.clamp(16, 235).float()
        else:
            y = (y_raw.float() * (1.0 / self.unit) if self.unit != 1 else y_raw.float()).clamp_(16, 235)
        short = min(self.w, self.h)
        th, tw = max(1, round(self.h * 90 / short)), max(1, round(self.w * 90 / short))
        ds = min(720, short) / short
        dh, dw = max(1, round(self.h * ds)), max(1, round(self.w * ds))
        detail = y if (dh == self.h and dw == self.w) else F.interpolate(y, (dh, dw), mode="area")
        thumb = (F.avg_pool2d(detail, (dh // th, dw // tw))
                 if (self.h % dh == 0 and self.w % dw == 0 and dh % th == 0 and dw % tw == 0)
                 else F.interpolate(y, (th, tw), mode="area"))
        return [thumb, detail]

    def to_rgb(self, x):
        import torch
        import torch.nn.functional as F
        w, h, n = self.w, self.h, self.w * self.h
        k = kernels.get()
        if k is not None and x.dtype == self.torch_dtype and x.is_contiguous():
            out = torch.empty((h, w), dtype=torch.uint32, device=x.device)
            k.to_rgb(x, out, w, h, 1 if self.ten_bit else 0, self.kr, self.kb)
            return out
        xf = x.float() / self.unit if self.unit != 1 else x.float()
        y = (xf[:n].view(h, w) - 16) / 219
        c = (xf[n:].view(1, 2, h // 2, w // 2) - 128) / 224
        cb, cr = F.interpolate(c, scale_factor=2, mode="bilinear")[0]
        r, b = y + 2 * (1 - self.kr) * cr, y + 2 * (1 - self.kb) * cb
        g = (y - self.kr * r - self.kb * b) / (1 - self.kr - self.kb)
        return pack((torch.stack((r, g, b)).clamp(0, 1) * 1023).round().int())

    def to_yuv_raw(self, packed, orig=None, masks=(), out=None):
        """Packed RGB10A2 to native uint8/uint16 YUV 4:2:0 on GPU, optionally keeping original pixels under `masks`."""
        import torch
        k = kernels.get()
        if k is not None and len(masks) <= 2 and (orig is None or orig.dtype == self.torch_dtype):
            if out is None:
                out = torch.empty(self.elems, dtype=self.torch_dtype, device=packed.device)
            k.to_yuv(packed, out, self.w, self.h, 1 if self.ten_bit else 0,
                     self.kr, self.kb, orig=orig if masks else None, masks=masks)
            return out
        frame = self.to_yuv(packed.contiguous())
        if masks:
            frame = self.keep(orig, frame, *masks)
        res = frame.round().clamp_(0, 1023 if self.ten_bit else 255).to(self.torch_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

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
        a = original.float() if isinstance(original, torch.Tensor) and original.is_cuda else self.load(original)
        y, c = (torch.stack([F.interpolate(m, size, mode="bilinear").flatten() for m in masks]).amax(0)
                for size in ((self.h, self.w), (self.h // 2, self.w // 2)))
        m = torch.cat((y, c, c))
        return a * m + generated * (1 - m)


# NVIDIA's runtime unloads with its last effect and is slow to load again, so one small effect stays.
_keeper, _keeper_lock = None, threading.Lock()


def _keep_loaded():
    global _keeper
    from nvvfx import ImageEncoding, QualityLevel, VideoSuperRes
    with _keeper_lock:
        if _keeper is not None:
            return
        fx = None
        try:
            fx = VideoSuperRes(quality=QualityLevel.HIGHBITRATE_ULTRA, image_encoding=ImageEncoding.RGB10A2)
            fx.output_width, fx.output_height = 640, 360
            fx.load()
            _keeper = fx
        except Exception:  # only speed is lost
            with contextlib.suppress(Exception):
                if fx is not None:
                    fx.close()


def preload():
    """Loads NVIDIA's runtime before it is needed. Only speed depends on it, so nothing is reported."""
    # Do not import torch here first: a preview asked for during loading would then wait longer than without this.
    with contextlib.suppress(Exception):
        _keep_loaded()


def drop_keeper():
    """Called after a failure, so that the next attempt can load NVIDIA's runtime from scratch."""
    global _keeper
    with _keeper_lock:
        fx, _keeper = _keeper, None
        if fx is not None:
            with contextlib.suppress(Exception):
                fx.close()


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
        if self.effects:
            _keep_loaded()

    def run_gpu(self, raw_gpu, copy_rgb=False):
        import torch
        x = self.source.to_rgb(raw_gpu)
        for i, fx in enumerate(self.effects):
            x = torch.from_dlpack(fx.run(x, non_blocking=True).image)
            if i < len(self.effects) - 1 and not x.is_contiguous():
                x = x.contiguous()
        return (x.clone() if x.is_contiguous() else x.contiguous()) if copy_rgb else x

    def rgb(self, raw):
        return self.run_gpu(self.source.load_raw(raw), copy_rgb=True)

    def __call__(self, raw):
        return self.target.dump(self.target.to_yuv_raw(self.run_gpu(self.source.load_raw(raw))))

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
    raw_gpu = enhancer.source.load_raw(raw)
    after = enhancer.run_gpu(raw_gpu, copy_rgb=True)
    x = unpack(enhancer.source.to_rgb(raw_gpu))[None].float()
    x = F.interpolate(x, after.shape, mode="bicubic").clamp(0, 1023).round().int()[0]
    # Averaged over blocks, so that a single bright edge does not win over an area of noise.
    h, w = after.shape
    side = min(256, h, w)
    step = max(1, side // 4)
    blocks = F.avg_pool2d((unpack(after) - x).abs().float().mean(0)[None, None], side, step)[0, 0]
    top, left = divmod(blocks.argmax().item(), blocks.shape[1])
    spot = [(left * step + side / 2) / w, (top * step + side / 2) / h]
    return [png(p, width, height, center) for p in (pack(x), after)], spot


def _drain(q, on_item):
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return
        if item is not None:
            on_item(item)


class Job:
    """One conversion running in its own thread; read `status()` for progress."""

    def __init__(self, info, wanted):
        self.info, self.plan = info, make_plan(info, wanted)
        self.state, self.message, self.output = "running", "", None
        self.done_frames, self.started = 0, None
        self.generated, self.generated_high, self.held, self.flashes, self.log, self.part = 0, 0, 0, [], [], None
        self.picture, self.rate, self.last = self.plan["picture"], self.plan["rate"], None
        self.total = max(1, math.ceil(self.picture["duration"] * self.rate))
        self._stop, self._last_lock = threading.Event(), threading.Lock()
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

    def _set_last(self, buf):
        buf.retain()
        with self._last_lock:
            old, self.last = self.last, buf
        if isinstance(old, _PinnedBuf):
            old.release()

    def snapshot(self, width, height):
        """The newest finished frame as a small PNG."""
        with self._last_lock:
            last = self.last
            if isinstance(last, _PinnedBuf):
                last.retain()
        if last is None:
            return None
        try:
            colors = Colors(self.picture)
            return png(colors.to_rgb(colors.load_raw(last)), width, height)
        finally:
            if isinstance(last, _PinnedBuf):
                last.release()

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
                "frames": self.done_frames, "total": self.total, "generated": self.generated,
                "high_frames": self.generated_high, "held": self.held,
                "flashes": [t / self.picture["duration"] for t in self.flashes], "log": self.log[seen:]}

    def _guarded(self):
        out = output_path(self.info["path"], self.plan["name"])
        part = self.part = part_path(out)
        try:
            self._convert(part)
            os.replace(part, out)
            took = time.monotonic() - self.started
            split = (f" ({self.generated_high} high, {self.generated - self.generated_high} medium)"
                     if self.plan["quality"] == "auto" and self.generated else "")
            self.note(f"done in {took:.1f} s, {self.done_frames / took:.1f} fps, "
                      f"{self.generated} generated{split}, {self.held} held, {os.path.getsize(out) / 1e6:.1f} MB")
            self.output, self.state = out, "done"
        except Cancelled:
            self.note("cancelled")
            self.state = "cancelled"
        except Failed as e:
            drop_keeper()
            self.note(f"error: {e}")
            self.state, self.message = "error", str(e)
        except Exception as e:  # anything unexpected still has to reach the window
            drop_keeper()
            self.note(f"error: {e!r}")
            self.state, self.message = "error", f"Conversion failed: {e}"
        finally:
            if self.state != "done":
                part.unlink(missing_ok=True)

    def _convert(self, part):
        import flashes
        import torch
        from nvvfx import VideoFrameGeneration as VFG

        def load_vfg(mode):
            model = VFG(mode, image_encoding=VFG.ImageEncoding.RGB10A2)
            model.input_width, model.input_height = w, h
            model.automatic_shot_change_detection_enabled = True
            try:
                model.load()
            except Exception:
                model.close()
                raise
            return model

        w, h, src = self.picture["width"], self.picture["height"], self.info["fps"]
        fx = fx_med = enhance = None
        if self.rate != src:
            try:
                fx = load_vfg(VFG.Mode.MEDIUM if self.plan["quality"] == "medium" else VFG.Mode.HIGH)
            except Exception as e:
                raise Failed(f"The graphics card could not start the model. It needs a GeForce RTX 40 or 50. ({e})") from e
        if self.plan["size"] or self.plan["clean"]:
            try:
                enhance = Enhancer(self.info, self.plan)
            except Exception:
                if fx:
                    fx.close()
                raise
        if fx and self.plan["quality"] == "auto":
            if h > w and h > 1280:
                self.note("auto: using high quality for portrait video")
            else:
                try:
                    fx_med = load_vfg(VFG.Mode.MEDIUM)
                except Exception:
                    self.note("auto: not enough video memory for second model, using high quality")

        LOG.parent.mkdir(exist_ok=True)
        colors, step, k, n = Colors(self.picture), src / self.rate, 0, 0
        source = enhance.source if enhance else colors
        part_of = cut(self.plan) if self.picture["duration"] < self.info["duration"] else []
        decode = decode_command(self.info, *part_of)
        encode = encode_command(self.picture, self.rate, part, self.plan["codec"], *part_of)
        quality_note = f", {self.plan['quality']} quality" if fx else ""
        self.note(f"model ready, {w}x{h}, {float(src):.3f} -> {float(self.rate):.3f} fps{quality_note}, {self.total} frames")
        for name, command in (("decode", decode), ("encode", encode)):
            self.note(f"{name}: {subprocess.list2cmdline(['ffmpeg', *command[1:]])}")

        # Batch a few input frames at once to cut per-frame GPU syncs while keeping VRAM bounded.
        batch_n = 4 if w * h > 2_500_000 else 8
        src_pool = _PinnedPool(source.elems, source.torch_dtype, max_cached=batch_n + 6)
        out_pool = _PinnedPool(colors.elems, colors.torch_dtype, max_cached=14) if (fx or enhance) else src_pool
        gpu_out = torch.empty(colors.elems, dtype=colors.torch_dtype, device="cuda") if (fx or enhance) else None
        read_q, write_q = queue.Queue(maxsize=batch_n + 2), queue.Queue(maxsize=8)
        stop_io, write_err = threading.Event(), [None]

        with open(LOG, "wb") as log:
            dec = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=log, bufsize=1024 * 1024, creationflags=NO_WINDOW)
            enc = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=log, bufsize=1024 * 1024, creationflags=NO_WINDOW)

            def put_stopping(q, item):
                while not stop_io.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        pass
                return False

            def reader_loop():
                try:
                    while not stop_io.is_set():
                        buf = src_pool.acquire()
                        if dec.stdout.readinto(buf.view) != source.size:
                            buf.release()
                            break
                        if not put_stopping(read_q, buf):
                            buf.release()
                            break
                finally:
                    put_stopping(read_q, None)

            def writer_loop():
                written_n = 0
                try:
                    while (item := write_q.get()) is not None:
                        buf, ev = item
                        try:
                            if stop_io.is_set() or write_err[0] is not None:
                                continue
                            if ev is not None:
                                ev.synchronize()
                            enc.stdin.write(buf.view)
                            written_n += 1
                            self.done_frames = written_n
                            self._set_last(buf)
                        except OSError as e:
                            write_err[0] = e
                            stop_io.set()
                        finally:
                            buf.release()
                finally:
                    _drain(write_q, lambda item: item[0].release())

            reader_t = threading.Thread(target=reader_loop, daemon=True)
            writer_t = threading.Thread(target=writer_loop, daemon=True)
            reader_t.start()
            writer_t.start()

            def check_ok():
                if self._stop.is_set():
                    raise Cancelled
                if write_err[0] is not None:
                    raise write_err[0]

            def read_next():
                while True:
                    check_ok()
                    try:
                        return read_q.get(timeout=0.05)
                    except queue.Empty:
                        continue

            def enqueue_write(buf, ev=None):
                nonlocal k
                while True:
                    try:
                        check_ok()
                        write_q.put((buf, ev), timeout=0.05)
                        k += 1
                        return
                    except queue.Full:
                        continue
                    except BaseException:
                        buf.release()
                        raise

            def upload(src_buf, release=False):
                gpu = source.load_raw(src_buf.tensor)
                ev = torch.cuda.Event()
                ev.record()
                src_buf.recycle_event = ev
                if release:
                    src_buf.release()
                return gpu

            def copy_d2h(gpu_tensor):
                out_buf = out_pool.acquire()
                out_buf.tensor.copy_(gpu_tensor, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                out_buf.recycle_event = ev
                return out_buf, ev

            def write_original(frame):
                enqueue_write(frame.raw.retain()) if frame.raw is not None else enqueue_write(*copy_d2h(frame.yuv))

            detector = flashes.Detector(track_motion=fx_med is not None) if fx else None
            prev3, live_bufs, high_hold = [None, None, None], set(), 0

            try:
                self.started = time.monotonic()
                if not fx:  # the frame rate stays, so there is nothing to look for between the frames
                    while (src_buf := read_next()) is not None:
                        if not enhance:
                            enqueue_write(src_buf)
                            continue
                        colors.to_yuv_raw(enhance.run_gpu(upload(src_buf, release=True)), out=gpu_out)
                        enqueue_write(*copy_d2h(gpu_out))
                else:
                    eof = False
                    while not eof:
                        batch = []
                        for _ in range(batch_n):
                            src_buf = read_next()
                            if src_buf is None:
                                eof = True
                                break
                            if enhance:
                                rgb = enhance.run_gpu(upload(src_buf, release=True), copy_rgb=True)
                                yuv = colors.to_yuv_raw(rgb)
                                batch.append(Frame(None, yuv, rgb, *colors.brightness(yuv)))
                            else:
                                yuv = upload(src_buf)
                                live_bufs.add(src_buf)
                                batch.append(Frame(src_buf, yuv, colors.to_rgb(yuv), *colors.brightness(yuv)))

                        ready, evicted = [], []
                        for new in (*batch, *([None] if eof else [])):
                            before, a, b = prev3
                            if a is not None:
                                ready.append((before, a, b, new, n))
                            if new is None:
                                break
                            if before is not None and before.raw is not None:
                                evicted.append(before.raw)
                            prev3 = [a, b, new]
                            n = n + 1 if b is not None else 0

                        analyses = detector.analyze_batch([(bf, a, b, af) for bf, a, b, af, _ in ready])
                        for (before, a, b, after, pair_n), (flash, back, switch, sources, fast_motion) in zip(ready, analyses):
                            held_pair = flash and sources == (None, None)
                            if flash:
                                at = float((pair_n - 1) / src)
                                is_cut = held_pair and bool(before and after) and not back
                                if not is_cut:
                                    self.flashes.append(at)
                                self.note(f"{'cut' if is_cut else 'flash'} at {int(at // 60)}:{at % 60:06.3f}, "
                                          + ("holding original frames" if held_pair else "keeping the motion"))
                            if fx_med is not None:
                                if held_pair:
                                    high_hold = 0
                                elif fast_motion or flash:
                                    high_hold = 2  # keep High for one trailing pair to avoid mid-motion flicker
                                elif high_hold:
                                    high_hold -= 1
                            active_fx = fx if (fx_med is None or high_hold > 0) else fx_med
                            while (t := float(k * step - (pair_n - 1))) < 1 - SNAP:
                                if t < SNAP:
                                    write_original(a)
                                    continue
                                near, src_pair = (a, (b, None)) if t < 0.5 else (b, (a, None))
                                if flash:
                                    src_pair = sources[0] if near is a else sources[1]
                                if not src_pair:
                                    self.held += 1
                                    write_original(near)
                                    continue
                                other, *masks = src_pair
                                masks = tuple(m for m in (*masks, switch) if m is not None)
                                p1, p2, tt = ((a, other, t if other is b else t / 2) if near is a
                                              else (other, b, t if other is a else (1 + t) / 2))
                                self.generated += 1
                                if active_fx is fx and self.plan["quality"] != "medium":
                                    self.generated_high += 1
                                packed = torch.from_dlpack(active_fx.run_at_timestep(p1.rgb, p2.rgb, tt, non_blocking=True).image)
                                colors.to_yuv_raw(packed, orig=near.yuv if masks else None, masks=masks, out=gpu_out)
                                enqueue_write(*copy_d2h(gpu_out))

                        for buf in evicted:
                            live_bufs.discard(buf)
                            buf.release()

                b = prev3[2]
                if not k and b is None:
                    raise Failed("No frames could be read from this video.")
                while b is not None and k * step < n + 1:
                    write_original(b)

                write_q.put(None)
                writer_t.join()
                if write_err[0] is not None:
                    raise write_err[0]
                enc.stdin.close()
                if dec.wait() or enc.wait():
                    raise OSError
            except OSError as e:
                enc.wait(10)
                log.flush()
                lines = LOG.read_text("utf-8", "replace").strip().splitlines()
                raise Failed("The video could not be written: " + (lines[0] if lines else "unknown ffmpeg error")) from e
            finally:
                stop_io.set()
                for p in (dec, enc):
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                _drain(read_q, lambda buf: buf.release())
                if writer_t.is_alive():
                    _drain(write_q, lambda item: item[0].release())
                    try:
                        write_q.put_nowait(None)
                    except queue.Full:
                        pass
                reader_t.join()
                writer_t.join()
                torch.cuda.synchronize()
                for buf in live_bufs:
                    buf.release()
                for effect in filter(None, (fx, fx_med, enhance)):
                    effect.close()
                prev3 = live_bufs = gpu_out = None
                src_pool.close()
                out_pool.close()
                torch.cuda.empty_cache()
