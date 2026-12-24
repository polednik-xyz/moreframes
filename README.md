<div align="center">

# MoreFrames

**Turn 24 fps video into smooth 60, 120 or 240 fps on your own graphics card.**

![Windows 10 and 11](https://img.shields.io/badge/Windows-10%20%7C%2011-1c1b19?style=flat-square) ![GeForce RTX 40 and 50](https://img.shields.io/badge/GeForce-RTX%2040%20%7C%2050-1c1b19?style=flat-square) ![Output AV1 or H.264](https://img.shields.io/badge/output-AV1%20%7C%20H.264-1c1b19?style=flat-square) [![MIT licence](https://img.shields.io/badge/licence-MIT-ffb01f?style=flat-square)](LICENSE)

[Download](https://github.com/polednik-xyz/moreframes/releases/latest) · [Install](#install) · [Limits](#limits)

<img src="docs/screenshot.png" width="760" alt="MoreFrames converting a clip to 60 fps, with progress, detected flashes, a log and live GPU load">

</div>

Drop in a video, pick the frame rate, press Convert. MoreFrames generates the missing frames with NVIDIA Video Frame Generation, an AI model from NVIDIA's Video Effects SDK, and works on ordinary files such as MP4, MOV, MKV and WebM. Nothing is uploaded.

## Flashes stay sharp

Blinking titles and flashes usually confuse frame generation: it fades them in and leaves half-visible letters. MoreFrames separates the flash from the picture, so the title stays sharp while the scene behind it keeps moving. The same goes for text that types itself out letter by letter.

![The same generated frame twice: a half-visible title from the model on its own, and a sharp title from MoreFrames](docs/flash.png)

## Features

- **Any target** from 25 to 240 fps, with buttons for 48, 60, 90, 120, 144 and 240.
- **Small files.** AV1 by default. H.264 is there for older phones, TVs and video editors, at about 2 to 2.5 times the size.
- **Original frames are kept.** They go to the encoder unchanged; only the frames between them are new.
- **Clean cuts.** At a cut it shows an original frame, so two shots do not melt together.
- **Everything visible.** Speed, estimated size, every detected flash, the exact ffmpeg commands, and live GPU load, VRAM, temperature and power.
- **Sound, HDR and phone-clip rotation** are kept.
- **Your file is safe.** The result is saved next to it as `name - 60fps.mp4`.

## Install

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

## Limits

- It does not remove noise or compression that is already in the source video.
- A letter that appears right after a cut, or a word that changes in front of a moving picture, can be smeared for one or two frames.
- Very fast motion can still smear, as with every frame generation method.

The reasons behind the technical choices are in [docs/decisions.md](docs/decisions.md).

## Licence

The code in this repository is under the [MIT licence](LICENSE).

`nvidia-vfx`, which generates the frames, is **not** part of this repository and is not open source. It is NVIDIA's proprietary software. Your computer downloads it from NVIDIA, and [its own licence](https://pypi.org/project/nvidia-vfx/) applies to it. This project is not affiliated with or endorsed by NVIDIA.
