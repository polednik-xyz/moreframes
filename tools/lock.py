"""Writes runtime.json: every file the app downloads on first start, with its address, size and checksum.

Run after changing requirements.in or a version below:  uv run tools/lock.py
"""
import json
import subprocess
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
PYTHON = ("astral-sh/python-build-standalone", "20261215",
          "cpython-3.12.16+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")
UV = ("astral-sh/uv", "0.14.0", "uv-x86_64-pc-windows-msvc.zip")
FFMPEG = ("GyanD/codexffmpeg", "8.1.1", "ffmpeg-8.1.1-essentials_build.zip")
OWN = {"nvidia-vfx": "nvidia", "torch": "torch"}  # packages with a row of their own on the setup screen


def release(repo, tag, name):
    with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/releases/tags/{tag}") as r:
        asset = next(a for a in json.load(r)["assets"] if a["name"] == name)
    return {"name": name, "url": asset["browser_download_url"], "size": asset["size"],
            "sha256": asset["digest"].removeprefix("sha256:")}


def wheels():
    with tempfile.TemporaryDirectory() as tmp:
        lock = Path(tmp) / "pylock.toml"
        subprocess.run(["uv", "pip", "compile", "-q", str(ROOT / "requirements.in"), "-o", str(lock),
                        "--python-version", "3.12", "--python-platform", "windows",
                        "--index-strategy", "unsafe-best-match", "--only-binary", ":all:"], check=True)
        packages = tomllib.loads(lock.read_text("utf-8"))["packages"]
    for p in packages:
        wheel, = p["wheels"]
        request = urllib.request.Request(wheel["url"], method="HEAD")
        with urllib.request.urlopen(request) as r:
            size = int(r.headers["Content-Length"])
        name = urllib.request.unquote(wheel["url"].rsplit("/", 1)[1])
        yield p["name"], {"name": name, "url": wheel["url"], "size": size, "sha256": wheel["hashes"]["sha256"]}


parts = {
    "nvidia": {"title": "NVIDIA video models", "host": "pypi.nvidia.com", "files": []},
    "torch": {"title": "PyTorch", "host": "download.pytorch.org", "files": []},
    "ffmpeg": {"title": "FFmpeg", "host": "github.com", "files": [release(*FFMPEG)]},
    "python": {"title": "Python and small libraries", "host": "github.com and pypi.org", "files": [release(*PYTHON), release(*UV)]},
}
for package, file in wheels():
    parts[OWN.get(package, "python")]["files"].append(file)
(ROOT / "runtime.json").write_text(json.dumps([{"id": k, **v} for k, v in parts.items()], indent=1) + "\n", "utf-8")
for part in parts.values():
    print(f"{sum(f['size'] for f in part['files']) / 1e6:8.1f} MB  {part['title']}, {len(part['files'])} files")
