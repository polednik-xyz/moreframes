<div align="center">

# MoreFrames

**Smoother, cleaner and larger video on your own graphics card.**

![Windows 10 and 11](https://img.shields.io/badge/Windows-10%20%7C%2011-1c1b19?style=flat-square) ![GeForce RTX 40 and 50](https://img.shields.io/badge/GeForce-RTX%2040%20%7C%2050-1c1b19?style=flat-square) ![Output AV1 or H.264](https://img.shields.io/badge/output-AV1%20%7C%20H.264-1c1b19?style=flat-square) [![MIT licence](https://img.shields.io/badge/licence-MIT-ffb01f?style=flat-square)](LICENSE)

[Download](https://github.com/polednik-xyz/moreframes/releases/latest) · [How it works](#how-it-works) · [Install](#install) · [Limits](#limits)

<img src="docs/screenshot.png" width="860" alt="MoreFrames with three videos in a queue: a before and after preview, and settings for frame rate, clean-up, size and format">

</div>

https://github.com/user-attachments/assets/7b0a0db5-4b72-42bc-b442-232108ce277f

Drop in your videos, choose what to do and press Convert. MoreFrames draws new frames for up to 240 fps, removes noise and compression blocks, and enlarges the picture up to 4K. It uses the AI models from NVIDIA's Video Effects SDK and works on ordinary files such as MP4, MOV, MKV and WebM. Nothing is uploaded.

## Flashes stay sharp

Blinking titles and flashes usually confuse frame generation: it fades them in and leaves half-visible letters. MoreFrames separates the flash from the picture, so the title stays sharp while the scene behind it keeps moving. The same goes for text that types itself out letter by letter.

![The same generated frame twice: a half-visible title from the model on its own, and a sharp title from MoreFrames](docs/flash.png)

## How it works

Going from 24 to 60 fps means that four of every five frames you see are new. For ordinary movement the model compares two neighbouring frames and draws what lies between them. That only works when the difference really is movement. A flash or a typed letter does not move, it switches, so MoreFrames looks for switches first and handles them separately.

![A title that is on for one frame, step by step: MoreFrames marks the title, makes the first new frame from the frames before and after it, makes the second from the frames next to it, and copies the title from the original](docs/how-it-works.gif)

1. **Is it a flash?** A spot counts as a jump when it is much brighter or darker than everything near it in the other frame. The frames are then lined up and compared again, so that a fast camera pan does not count. Fades and fast hands are sorted out too: a fade keeps going the same way for several frames, and a hand can be found again a little further on.
2. **Where does the movement come from?** From the frame beyond the flash, if it looks the same without it. Otherwise from the frame next to it, and the flashing area is not taken from the model.
3. **What happens to the title?** Its pixels are copied from the original frame. It switches on in a single step, as it does in the source, instead of fading in.
4. **And typed letters?** They are too small for the flash check. They show up because their spot stands still before and after the change, while anything that moves keeps changing.

What was tried and dropped, and why, is in [docs/decisions.md](docs/decisions.md).

## Clean-up and larger sizes

Clean-up and enlarging use RTX Video Super Resolution, NVIDIA's model for finished video. DLSS in games does a similar job, but it also gets exact motion from the game, which a video does not have. So the model can remove noise and blocks and sharpen edges, but it cannot bring back detail that the file no longer contains. The preview shows any frame before and after, so you can judge it on your own video first.

Frames are cleaned and enlarged first and the new ones are drawn after that, so they come from the better picture.

## Features

- **Several videos in a row.** Add as many as you like, they convert one after another.
- **Trim.** Convert only the part you need.
- **Any target** from 25 to 240 fps, with buttons for 48, 60, 90, 120, 144 and 240.
- **Medium, Auto or High frame quality.** High is the default for the sharpest fast motion and moving text; Auto switches between Medium on steady scenes and High on fast motion; Medium converts faster throughout.
- **Small files.** AV1 by default. H.264 is there for older phones, TVs and video editors, at about 2 to 2.5 times the size.
- **Original frames are not altered** when clean-up and size are off. Every original frame that falls exactly on a step of the new frame rate goes to the encoder unchanged. From 24 fps that is all of them at 48, 120 and 240, and every second one at 60.
- **Clean cuts.** At a cut it shows an original frame, so two shots do not melt together.
- **Everything visible.** Speed, estimated size, every detected flash, the exact ffmpeg commands, and live GPU load, VRAM, temperature and power.
- **Sound, HDR and phone-clip rotation** are kept.
- **Your file is safe.** The result is saved next to it, for example as `name - 60fps 4K.mp4`.
- **Tells you about new versions.** At start the app asks GitHub whether a newer one is out. It sends nothing about you or your videos and never installs anything on its own.

## Install

You need Windows 10 or 11, a **GeForce RTX 40 or 50** and a current [NVIDIA driver](https://www.nvidia.com/drivers).

1. Download the file ending in `setup.exe` from [Releases](https://github.com/polednik-xyz/moreframes/releases/latest) and run it. It is not signed, so Windows may warn you. Choose "More info", then "Run anyway".
2. On first start, press **Download and install**. MoreFrames fetches everything it needs, about 3.4 GB, and shows each part and where it comes from: NVIDIA's models from `pypi.nvidia.com`, PyTorch from `download.pytorch.org`, FFmpeg and Python from GitHub, and small libraries from PyPI. Every file has to match a checksum that is part of the app.

Everything goes into `%USERPROFILE%\.moreframes`, about 5 GB. To remove it as well when you uninstall, tick "Delete the application data".

If you used version 1, you can delete its folder and `%USERPROFILE%\.moreframes\venv`.

## Build it yourself

You need [Rust](https://rustup.rs), Microsoft's C++ build tools and [Node.js](https://nodejs.org).

```powershell
npx @tauri-apps/cli@2.13.1 build
```

| Part | What it does |
|---|---|
| `src-tauri/` | the desktop window, the first-run download and the installer, in Rust with Tauri |
| `ui/` | the interface, plain HTML, CSS and JavaScript |
| `engine.py` | all video work |
| `flashes.py` | tells flashes and switching letters from movement |
| `kernels.py` | single-pass CUDA kernels for colour conversion, masking and flash checks |
| `worker.py` | connects the two |
| `runtime.json` | every file downloaded on first start, with its checksum, written by `tools/lock.py` |

## Limits

- Clean-up and enlarging work only with SDR video, not HDR.
- A letter that appears right after a cut, or a word that changes in front of a moving picture, can be smeared for one or two frames.
- Very fast motion can still smear, as with every frame generation method.
- Fast bright lights on a dark background can be mistaken for flashes. There the original frames repeat instead of new ones being drawn.

The reasons behind the technical choices are in [docs/decisions.md](docs/decisions.md).

## Licence

The code in this repository is under the [MIT licence](LICENSE).

`nvidia-vfx`, which generates the frames, is **not** part of this repository and is not open source. It is NVIDIA's proprietary software. Your computer downloads it from NVIDIA, and [its own licence](https://pypi.org/project/nvidia-vfx/) applies to it. This project is not affiliated with or endorsed by NVIDIA.
