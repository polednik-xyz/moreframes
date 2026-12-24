# Plynule

Makes any video smoother by adding new frames between the original ones. Drop in a clip, pick the fps, done.

It runs on your own PC and uses NVIDIA Video Frame Generation, an AI model from NVIDIA's Video Effects SDK that works on ordinary video files such as MP4, MOV, MKV and WebM. The interface is in Czech for now.

![Plynule with a clip loaded, set to 60 fps](docs/screenshot.png)

## Download and run

You need Windows 10 or 11, a **GeForce RTX 40 or 50** and a current [NVIDIA driver](https://www.nvidia.com/drivers).

1. Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html). In a terminal:

   ```powershell
   winget install astral-sh.uv
   ```

   ```powershell
   winget install Gyan.FFmpeg
   ```

2. Download `Plynule.zip` from [Releases](https://github.com/polednik-xyz/plynule/releases/latest) and unzip it.
3. Run `Plynule.bat`. You can also drag a video onto it.

The first launch downloads about 3 GB of libraries into `%USERPROFILE%\.plynule`. NVIDIA's package comes straight from NVIDIA (`pypi.nvidia.com`), PyTorch from `download.pytorch.org` and the rest from PyPI. After that the app opens right away.

Windows may warn about an unknown publisher, because the app is not signed. The whole source is in this repository.

## What it does

- Targets 48, 60, 90, 120, 144, 240 fps or any number from 25 to 240.
- Saves the result next to the original as `name - 60fps.mp4`. The original file is never changed.
- Passes original frames to the encoder unchanged and generates only the new ones.
- Detects cuts, so two shots do not melt together.
- Keeps the sound, HDR and phone-clip rotation.

It does not remove noise or compression that is already in the source video.

## Why these choices

See [docs/decisions.md](docs/decisions.md).

## Licence

The code in this repository is under the [MIT licence](LICENSE).

`nvidia-vfx`, which generates the frames, is **not** part of this repository and is not open source. It is NVIDIA's proprietary software. Your computer downloads it from NVIDIA, and [its own licence](https://pypi.org/project/nvidia-vfx/) applies to it. This project is not affiliated with or endorsed by NVIDIA.
