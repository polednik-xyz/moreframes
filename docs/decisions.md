# Decisions and limits

- **No NVIDIA files in this repository or in the release zip.** `nvidia-vfx` is proprietary and its licence does not allow copying it into public repositories. The first launch downloads it from NVIDIA's own package server. For the same reason there is no single `.exe` with everything inside.
- **MIT, not GPL.** NVIDIA's licence forbids using the package in a way that would put it under an open-source licence. A permissive licence for our code avoids that question.
- **ffmpeg is a separate program** that the user installs. It is not bundled.
- **`nvidia-vfx` is pinned to 0.2.1.0**, the version that was tested. It is an alpha release, so test before raising it.
- **The runtime lives in `%USERPROFILE%\.moreframes`.** PyTorch fails to load from very long Windows paths.
- **Original frames go to the encoder unchanged.** Only generated frames pass through colour conversion, and that runs on the GPU. An earlier version let ffmpeg convert every frame, and its dithering left a dotted pattern in dark scenes.
- **At a flash the picture keeps moving and only the flash switches.** The model smears a light and a dark frame together, and NVIDIA's own cut detection misses many short flashes and blinking titles, so `is_flash` in `engine.py` looks for areas whose brightness jumps with nothing similar nearby. It compares the frames again after lining them up, so a fast camera pan does not count. `flash_source` then generates from the frame beyond the flash that looks the same, or from the flash frame itself, and keeps the original pixels wherever the brightness jumps. The switch comes halfway between the two source frames. Real cuts still hold the nearest original frame.
- **Evening out the lighting before generating was tried and dropped.** It scored best on artificial flashes, but on real footage it damaged letters when one word replaced another. The method above was checked by hiding real frames next to 142 flashes in two music videos: it came closer to the hidden frame than holding in 95 % of them, and at worst 0.6 dB (PSNR) further away.
- **For 23.976 and 29.97 fps clips, 60 means exactly 59.94**, so new frames land evenly between the real ones.
- **AV1 is the default output, H.264 is the option for compatibility.** Every card that can run the model (RTX 40 and 50) can encode AV1, and the file is about half the size or less. The quality settings are 30 for AV1 and 23 for H.264. H.264 stops at 4K60 in 8 bits, so above that and for HDR the option writes HEVC.
- **The app is Python, not Rust.** Per output frame, Python itself takes about 0.5 % of the time. The rest is the NVIDIA model, the video encoder and copying frames, which a rewrite would not speed up.
- **GPU numbers come from one short `nvidia-smi` call per second.** A single looping call keeps running if the app is killed, and its output arrives late.
- **The log shows `%USERPROFILE%` instead of the real folder**, because people paste logs into public bug reports.
- **Every library is locked to its checksum** in `requirements.txt`, because packages come from three servers and a file swapped on any of them must not install. To change a version, edit `requirements.in`, run the command below and test again:

  ```powershell
  uv pip compile requirements.in -o requirements.txt --python-version 3.12 --python-platform windows --index-strategy unsafe-best-match --generate-hashes --emit-index-url --only-binary nvidia-vfx
  ```
