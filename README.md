# MoreFrames

Makes any video smoother by adding new frames between the original ones. Drop in a clip, pick the fps, done.

It runs on your own PC and uses NVIDIA Video Frame Generation, an AI model from NVIDIA's Video Effects SDK that works on ordinary video files such as MP4, MOV, MKV and WebM.

![MoreFrames with a clip loaded, set to 60 fps](docs/screenshot.png)

## Download and run

You need Windows 10 or 11, a **GeForce RTX 40 or 50** and a current [NVIDIA driver](https://www.nvidia.com/drivers).

1. Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html). In a terminal:

   ```powershell
   winget install astral-sh.uv
   ```

   ```powershell
   winget install Gyan.FFmpeg
   ```

2. Download `MoreFrames.zip` from [Releases](https://github.com/polednik-xyz/moreframes/releases/latest) and unzip it.
3. Run `MoreFrames.bat`. You can also drag a video onto it.

The first launch downloads about 3 GB of libraries into `%USERPROFILE%\.moreframes`. NVIDIA's package comes straight from NVIDIA (`pypi.nvidia.com`), PyTorch from `download.pytorch.org` and the rest from PyPI. After that the app opens right away.

Windows may warn about an unknown publisher, because the app is not signed. The whole source is in this repository.

## What it does

- Targets 48, 60, 90, 120, 144, 240 fps or any number from 25 to 240.
- Writes AV1 by default, for a small file. Pick H.264 if an older phone, TV or video editor has to open it; the file is then about 2 to 2.5 times larger.
- Saves the result next to the original as `name - 60fps.mp4`. The original file is never changed.
- Passes original frames to the encoder unchanged and generates only the new ones.
- Separates flashes and blinking titles from the picture: the flash stays sharp while the motion under it continues. At cuts it shows an original frame, so two shots do not melt together.
- Shows speed, estimated file size, every detected flash, the exact ffmpeg commands and live GPU load, VRAM, temperature and power.
- Keeps the sound, HDR and phone-clip rotation.

It does not remove noise or compression that is already in the source video.

## How long it takes

Measured on a GeForce RTX 5060 Ti in a PC that was also running other programs.

| Clip | Result | Time | File size (AV1) |
|---|---|---|---|
| 1920 × 1080, 23.976 fps, 0:51 | 60 fps | 1 min 12 s | 34 MB |
| 1920 × 1080, 23.976 fps, 0:51 | 120 fps | 2 min 11 s | 52 MB |
| 2842 × 2160, 23.976 fps, 3:43 (WebM) | 60 fps | 8 min 12 s | 372 MB |

Both are music videos with many flashes. Held frames take less time than generated ones (14 % of the new frames in the first clip, 6 % in the second), so calmer footage takes longer.

## Compared with Flowframes and RIFE

I hid every second frame of a dark 1080p music video, let each method recreate the 608 missing frames, and compared them with the real ones.

| Method | Match with the real frames (PSNR, higher is better) |
|---|---|
| **MoreFrames** (NVIDIA Video Frame Generation, High) | **25.80 dB** |
| RIFE 4.26 | 25.33 dB |
| RIFE 3.1 (Flowframes) | 24.88 dB |
| Simple blend of the two neighbouring frames | 24.40 dB |

Dark scenes also stay cleaner. This is the noise added to original frames in flat dark areas, in brightness levels from 0 to 255:

| Video | Noise |
|---|---|
| Source | 0.006 |
| **MoreFrames**, AV1 | **0.018** |
| Flowframes export, RIFE 3.1 | 0.059 |

MoreFrames passes original frames to the encoder unchanged, so only the compression adds a little. The Flowframes number also depends on its export settings.

This is one clip, and the differences are small: MoreFrames was closer than RIFE 3.1 on 65 % of the frames, not on all of them. Other footage can turn out differently.

## Why these choices

See [docs/decisions.md](docs/decisions.md).

## Licence

The code in this repository is under the [MIT licence](LICENSE).

`nvidia-vfx`, which generates the frames, is **not** part of this repository and is not open source. It is NVIDIA's proprietary software. Your computer downloads it from NVIDIA, and [its own licence](https://pypi.org/project/nvidia-vfx/) applies to it. This project is not affiliated with or endorsed by NVIDIA.
