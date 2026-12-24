# Decisions and limits

- **No NVIDIA files in this repository or in the release zip.** `nvidia-vfx` is proprietary and its licence does not allow copying it into public repositories. The first launch downloads it from NVIDIA's own package server. For the same reason there is no single `.exe` with everything inside.
- **MIT, not GPL.** NVIDIA's licence forbids using the package in a way that would put it under an open-source licence. A permissive licence for our code avoids that question.
- **ffmpeg is a separate program** that the user installs. It is not bundled.
- **`nvidia-vfx` is pinned to 0.2.1.0**, the version that was tested. It is an alpha release, so test before raising it.
- **The runtime lives in `%USERPROFILE%\.plynule`.** PyTorch fails to load from very long Windows paths.
- **Original frames go to the encoder unchanged.** Only generated frames pass through colour conversion, and that runs on the GPU. An earlier version let ffmpeg convert every frame, and its dithering left a dotted pattern in dark scenes.
- **At cuts and flashes the previous frame is held**, otherwise two shots would melt together.
- **For 23.976 and 29.97 fps clips, 60 means exactly 59.94**, so new frames land evenly between the real ones.
- **Output is H.264 up to 4K60 in 8 bits, otherwise HEVC.** H.264 plays everywhere but stops there.
- **Every library is locked to its checksum** in `requirements.txt`, because packages come from three servers and a file swapped on any of them must not install. To change a version, edit `requirements.in`, run the command below and test again:

  ```powershell
  uv pip compile requirements.in -o requirements.txt --python-version 3.12 --python-platform windows --index-strategy unsafe-best-match --generate-hashes --emit-index-url --only-binary nvidia-vfx
  ```
