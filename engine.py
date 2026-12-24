"""Raises the frame rate of a video with NVIDIA Video Frame Generation (RTX 40/50)."""
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections import namedtuple
from fractions import Fraction
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOG = Path.home() / ".moreframes" / "ffmpeg.log"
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
CODECS = ("av1", "h264")
# bytes from ffmpeg, the model's input, and its brightness at a short side of 90 and 720 pixels
Frame = namedtuple("Frame", "raw rgb thumb detail")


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
    fmt = data.get("format", {})
    return {
        "codec": v.get("codec_name", "?"), "pix_fmt": v.get("pix_fmt", "?"), "size": int(fmt.get("size", 0)),
        "bit_rate": int(v.get("bit_rate") or fmt.get("bit_rate") or 0),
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


def output_codec(info, rate, codec):
    """H.264 plays everywhere, but stops at 8 bits and about 4K60. Past that, HEVC takes its place."""
    big = max(info["width"], info["height"]) > 4096 or info["width"] * info["height"] * rate > 4096 * 2176 * 60
    return "hevc" if codec == "h264" and (info["ten_bit"] or big) else codec


def pixel_format(info):
    return "yuv420p10le" if info["ten_bit"] else "yuv420p"


def decode_command(info):
    vf = f"fps={info['fps']}:start_time=0,crop=trunc(iw/2)*2:trunc(ih/2)*2"
    if info["range"] == "pc":
        vf += ",scale=in_range=pc:out_range=tv"
    return [FFMPEG, "-v", "error", "-i", info["path"], "-map", "0:V:0", "-an", "-sn",
            "-vf", f"{vf},format={pixel_format(info)}", "-f", "rawvideo", "-"]


def encode_command(info, rate, out, codec="av1"):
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
            "-r", str(rate), "-i", "-", "-i", info["path"], "-map", "0:v", "-map", "1:a?", "-map_metadata", "1",
            "-vf", vf, *video, "-preset", "p6", "-rc", "vbr", "-b:v", "0", "-spatial-aq", "1",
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

    def frame(self, raw):
        return Frame(raw, self.to_rgb(raw), *self.brightness(raw))

    def brightness(self, raw):
        """The frame's brightness (16-235), shrunk to a short side of 90 and of at most 720 pixels.

        Levels outside 16-235 look the same as the limit, so an empty frame has to come out as one flat level.
        """
        import numpy as np
        import torch
        import torch.nn.functional as F
        y = torch.from_numpy(np.frombuffer(raw, self.dtype, self.w * self.h).astype(self.dtype)).cuda().float()
        y = (y.view(1, 1, self.h, self.w) / self.unit).clamp(16, 235)
        scales = (side / min(self.w, self.h) for side in (90, min(720, self.w, self.h)))
        return [F.interpolate(y, (max(1, round(self.h * s)), max(1, round(self.w * s))), mode="area") for s in scales]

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
        return (flat * self.unit).round().to(getattr(torch, self.dtype)).cpu().numpy().tobytes()

    def keep(self, original, generated, *masks):
        """The generated frame with the original pixels where any of the masks is 1."""
        import numpy as np
        import torch
        import torch.nn.functional as F
        a, b = (torch.from_numpy(np.frombuffer(x, self.dtype).astype(self.dtype)).cuda().float() for x in (original, generated))
        y, c = (torch.stack([F.interpolate(m, size, mode="bilinear").flatten() for m in masks]).amax(0)
                for size in ((self.h, self.w), (self.h // 2, self.w // 2)))
        m = torch.cat((y, c, c))
        return (a * m + b * (1 - m)).round().to(getattr(torch, self.dtype)).cpu().numpy().tobytes()


def is_empty(thumb):
    """True for a frame of one flat level, such as black. There is no motion to generate from it."""
    return (thumb.max() - thumb.min()).item() < 12


def camera_shift(a, b):
    """How far the whole picture moved between two thumbs, in pixels (down, right)."""
    import torch
    h, w = a.shape[-2:]
    spectrum = torch.fft.rfft2(b - b.mean()) * torch.fft.rfft2(a - a.mean()).conj()
    peak = torch.fft.irfft2(spectrum / (spectrum.abs() + 1e-6), (h, w)).flatten().argmax().item()
    dy, dx = divmod(peak, w)
    return (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)


def is_flash(a, b):
    """True when the picture jumps between dark and light in a way that movement cannot explain.

    The model turns a blinking title or a strobe into a half-visible smear, and its own cut detection
    misses many of them. A pixel counts as jumping when it is brighter or darker than everything near
    the same place in the other frame. A fast pan would look the same, so a hit is checked once more
    with the frames lined up. Takes two `Frame.thumb` pictures.
    """
    if not jumps(a, b):
        return False
    h, w = a.shape[-2:]
    dy, dx = camera_shift(a, b)
    if not (dy or dx) or abs(dy) > h * 0.4 or abs(dx) > w * 0.4:
        return True
    return jumps(a[..., max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)],
                 b[..., max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)])


def jump_maps(a, b):
    """How much brighter or darker each pixel is than everything near it in the other thumb, both ways."""
    import torch
    import torch.nn.functional as F
    near = {"kernel_size": 11, "stride": 1, "padding": 5}

    def jump(x, y):
        return torch.maximum(y - F.max_pool2d(x, **near), -F.max_pool2d(-x, **near) - y)

    return jump(a, b), jump(b, a)


def jumps(a, b):
    both = jump_maps(a, b)
    if is_empty(a) or is_empty(b):  # any title stands out against nothing, even a dark one
        return max((j > 12).float().mean().item() for j in both) > 0.01
    hard = max((j > 90).float().mean().item() for j in both)  # a small area, strongly: a title
    soft = max((j > 30).float().mean().item() for j in both)  # a large area, less strongly: a strobe
    return hard > 0.008 or soft > 0.1


def flash_mask(a, b):
    """The area that jumps between two thumbs, grown so that whole words are inside, and how much the rest differs."""
    import torch
    import torch.nn.functional as F
    close = {"kernel_size": (9, 31), "stride": 1}
    # One word replacing another puts white letters next to white letters, which does not count as a jump.
    swap = ((a - b).abs() > 90) & (torch.maximum(a, b) > 220)
    m = F.max_pool2d(((torch.maximum(*jump_maps(a, b)) > 20) | swap).float(), padding=(4, 15), **close)
    m = -F.max_pool2d(-F.pad(m, (15, 15, 4, 4), value=1.0), **close)
    m = F.max_pool2d(m, 7, 1, 3)
    rest = ((a - b).abs() * (1 - m)).sum() / (1 - m).sum().clamp(min=1)
    return F.avg_pool2d(m, 5, 1, 2), rest.item()


def calm_only(mask, changed):
    """The spots of `mask` that switch on their own, while the picture right around them stays the same.

    A video that shows every picture twice stands still before and after each change, so there everything that
    moves looks like a switch. A letter changes alone, an arm changes together with what is next to it.
    """
    import torch
    import torch.nn.functional as F
    # Number the spots on a grid of 4 pixels: every cell takes the highest number among its neighbours.
    spots = F.max_pool2d(mask, 4)
    number = (torch.arange(spots.numel(), device=mask.device).reshape(spots.shape) + 1) * spots
    while True:
        spread = F.max_pool2d(number, 3, 1, 1) * spots
        if torch.equal(spread, number):
            break
        number = spread
    around = (F.max_pool2d(number, 9, 1, 4) * (1 - spots)).long().flatten()
    share = F.avg_pool2d(changed.float(), 4).flatten()
    total = torch.bincount(around, share, spots.numel() + 1) / torch.bincount(around, minlength=spots.numel() + 1)
    calm = (total < 0.1)[number.long()] * spots
    return F.interpolate(calm, mask.shape[-2:])


def switch_mask(before, a, b, after):
    """The area that switches between a and b instead of moving, or None: a typed letter, a word replaced by another.

    These are too small for `is_flash` or sit next to letters that are just as bright. What gives them away is
    that the same spot stands still on both sides of the change, or blinks back. Something that moves keeps
    changing. Takes four `Frame.detail` pictures.
    """
    import torch
    import torch.nn.functional as F
    bright = (((a - b).abs() > 77) & (torch.maximum(a, b) > 188)).float()
    if not bright.any():
        return None

    def differ(x, y):
        """In windows of 16 pixels, 4 apart."""
        return F.avg_pool2d((x - y) ** 2, 16, 4, 8).sqrt()

    change = differ(a, b)
    still = torch.minimum(torch.maximum(differ(before, a), differ(b, after)),
                          torch.maximum(differ(before, b), differ(a, after)))
    hit = (change > 25) & (still < 9) & (still < change / 4) & (F.avg_pool2d(bright, 16, 4, 8) > 0.15)
    if not hit.any():
        return None
    # Everything those windows cover, in cells of 4 pixels.
    mask = F.max_pool2d(F.pad(hit.float(), (1, 2, 1, 2)), 4, 1)[..., :-1, :-1]
    mask = F.interpolate(mask, a.shape[-2:])
    # A window that also holds the letter typed just before does not stand still, so add what is left of this one,
    # and whatever stays the same around it, because the model smears that too.
    stays = (a - b).abs() < 10
    mask = calm_only(mask, (a - b).abs() > 20)
    nearby = F.max_pool2d(mask, 41, 1, 20)
    return torch.maximum(mask, F.max_pool2d((bright + stays) * nearby, 9, 1, 4))


def flash_source(near, partner, across):
    """What to generate from next to a flash, so that the picture keeps moving and only the flash switches.

    `near` is the closest original frame, `partner` the frame beyond the flash and `across` the frame on the
    other side of it. Returns the frame to pair with `near` and the area where `near` has to stay, or None
    when nothing fits, as at a cut.
    """
    if is_empty(near.thumb):
        return None
    if partner and not is_flash(near.thumb, partner.thumb):
        mask, _ = flash_mask(near.thumb, partner.thumb)
        if mask.mean().item() < 0.35:
            return partner, mask
    if is_empty(across.thumb):
        return None
    mask, rest = flash_mask(near.thumb, across.thumb)
    return (across, mask) if mask.mean().item() < 0.35 and rest < 3 else None


class Job:
    """One conversion running in its own thread; read `status()` for progress."""

    def __init__(self, info, wanted, codec="av1"):
        self.info, self.wanted, self.codec = info, wanted, codec
        self.state, self.message, self.output = "running", "", None
        self.done_frames, self.started = 0, None
        self.generated, self.held, self.flashes, self.log, self.part = 0, 0, [], [], None
        self.rate = target_rate(info["fps"], wanted)
        self.total = max(1, math.ceil(info["duration"] * self.rate))
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._guarded, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self._stop.set()

    def note(self, text):
        text = text.replace(str(Path.home()), "%USERPROFILE%")  # logs get pasted into public bug reports
        self.log.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def status(self, seen=0):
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
                "flashes": [t / self.info["duration"] for t in self.flashes], "log": self.log[seen:]}

    def _guarded(self):
        out = output_path(self.info["path"], self.wanted)
        part = self.part = out.with_name(out.stem + ".part")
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
        import torch
        from nvvfx import VideoFrameGeneration as VFG

        w, h, src = self.info["width"], self.info["height"], self.info["fps"]
        try:
            fx = VFG(VFG.Mode.HIGH, image_encoding=VFG.ImageEncoding.RGB10A2)
            fx.input_width, fx.input_height = w, h
            fx.automatic_shot_change_detection_enabled = True
            fx.load()
        except Exception as e:
            raise Failed(f"The graphics card could not start the model. It needs a GeForce RTX 40 or 50. ({e})") from e

        LOG.parent.mkdir(exist_ok=True)
        colors, step, k, n = Colors(self.info), src / self.rate, 0, 0
        decode, encode = decode_command(self.info), encode_command(self.info, self.rate, part, self.codec)
        self.note(f"model ready, {w}x{h}, {float(src):.3f} -> {float(self.rate):.3f} fps, {self.total} frames")
        for name, command in (("decode", decode), ("encode", encode)):
            self.note(f"{name}: {subprocess.list2cmdline(['ffmpeg', *command[1:]])}")
        with open(LOG, "wb") as log:
            dec = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=log, creationflags=NO_WINDOW)
            enc = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=log, creationflags=NO_WINDOW)

            def write(frame):
                nonlocal k
                if self._stop.is_set():
                    raise Cancelled
                enc.stdin.write(frame)
                k += 1
                self.done_frames = k

            def generate(a, b, t):
                self.generated += 1
                return colors.to_yuv(torch.from_dlpack(fx.run_at_timestep(a.rgb, b.rgb, t).image))

            def fill(before, a, b, after):
                """Write everything from frame a up to frame b, the newest pair but one."""
                flash, sources = is_flash(a.thumb, b.thumb), None
                switch = switch_mask(before.detail, a.detail, b.detail, after.detail) if before and after else None
                if flash:
                    sources = flash_source(a, after, b), flash_source(b, before, a)
                    at = float((n - 1) / src)
                    self.flashes.append(at)
                    self.note(f"flash at {int(at // 60)}:{at % 60:06.3f}, "
                              + ("holding original frames" if sources == (None, None) else "keeping the motion"))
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
                    write(colors.keep(near.raw, frame, *masks) if masks else frame)

            try:
                self.started = time.monotonic()
                before = a = b = None  # the newest frame waits one round, so that a flash can look past itself
                while True:
                    raw = dec.stdout.read(colors.size)
                    new = colors.frame(raw) if len(raw) == colors.size else None
                    if a:
                        fill(before, a, b, new)
                    if not new:
                        break
                    before, a, b, n = a, b, new, n + 1 if b else 0
                if not b:
                    raise Failed("No frames could be read from this video.")
                while k * step < n + 1:
                    write(b.raw)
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
                fx.close()
                before = a = b = new = None
                torch.cuda.empty_cache()
