"""MoreFrames: the window. All video work is in engine.py."""
import base64
import os
import subprocess
import sys
import threading
from importlib.metadata import version
from pathlib import Path

import webview
from webview.dom import DOMEventHandler

import engine

HERE = Path(__file__).parent
FILTER = "Video (*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v)"


class Api:
    """Methods the page can call. Names starting with _ stay private."""

    def __init__(self):
        self._info, self._job, self._window, self._title = None, None, None, "MoreFrames"
        self._gpu, self._closing = None, threading.Event()

    def pick(self):
        found = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=(FILTER, "All files (*.*)"))
        return found[0] if found else None

    def initial(self):
        return sys.argv[1] if len(sys.argv) > 1 else None

    def open(self, path):
        try:
            info = engine.probe(path)
        except engine.Failed as e:
            return {"error": str(e)}
        self._info = info
        return {
            "name": Path(path).name, "width": info["width"], "height": info["height"],
            "fps": float(info["fps"]), "duration": info["duration"], "codec": info["codec"], "pix_fmt": info["pix_fmt"],
            "bit_rate": info["bit_rate"], "size": info["size"], "audio": info["audio"],
            "color": info["tags"].get("color_space"), "transfer": info["tags"].get("color_transfer"),
            "poster": "data:image/jpeg;base64," + base64.b64encode(engine.poster(info)).decode(),
        }

    def system(self):
        """Versions for the status bar."""
        def run(*command):
            try:
                return subprocess.run(command, capture_output=True, text=True, creationflags=engine.NO_WINDOW).stdout
            except OSError:
                return ""
        gpu = run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").strip().splitlines()
        name, driver = gpu[0].split(", ") if gpu else ("GPU not found", "?")
        ffmpeg = run(engine.FFMPEG, "-version").split()
        return [name.replace("NVIDIA GeForce ", ""), f"driver {driver}", f"nvidia-vfx {version('nvidia-vfx')}",
                f"ffmpeg {ffmpeg[2].split('-')[0] if len(ffmpeg) > 2 else '?'}"]

    def gpu(self):
        """Latest nvidia-smi reading: load %, encoder %, VRAM used and total in MiB, temperature in C, power in W."""
        return self._gpu

    def _watch_gpu(self):
        # One short call per second. A single looping nvidia-smi keeps running if the app is killed, and its output lags.
        command = ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.encoder,memory.used,memory.total,"
                   "temperature.gpu,power.draw", "--format=csv,noheader,nounits", "-i", "0"]
        while not self._closing.wait(1):
            try:
                line = subprocess.run(command, capture_output=True, text=True, timeout=10,
                                      creationflags=engine.NO_WINDOW).stdout
            except (OSError, subprocess.TimeoutExpired):
                line = ""
            values = [float(x) if x.replace(".", "", 1).isdigit() else None for x in line.strip().split(", ")]
            self._gpu = values if len(values) == 6 else None

    def plan(self, fps, codec):
        """What `start` would write, for the settings on screen."""
        rate = engine.target_rate(self._info["fps"], int(fps))
        return {"codec": engine.output_codec(self._info, rate, codec), "rate": float(rate),
                "file": engine.output_path(self._info["path"], int(fps)).name}

    def start(self, fps, codec):
        if self._job and self._job.thread.is_alive():
            return
        self._job = engine.Job(self._info, int(fps), codec).start()

    def status(self, seen):
        s = self._job.status(seen)
        title = {"running": f"{int(s['progress'] * 100)} % - MoreFrames", "done": "Done - MoreFrames"}.get(s["state"], "MoreFrames")
        if title != self._title:  # the taskbar shows it while the window is in the background
            self._title = title
            self._window.set_title(title)
        return s

    def cancel(self):
        self._job.cancel()

    def play(self):
        os.startfile(self._job.output)

    def reveal(self):
        subprocess.Popen(f'explorer /select,"{self._job.output}"')

    def _close(self):
        self._closing.set()
        if self._job and self._job.thread.is_alive():
            self._job.cancel()
            self._job.thread.join(10)


def main():
    api = Api()
    window = api._window = webview.create_window(
        "MoreFrames", str(HERE / "ui" / "index.html"), js_api=api, width=900, height=820, min_size=(720, 680),
        background_color="#161514")

    def on_drop(event):
        files = event["dataTransfer"]["files"]
        if files and files[0].get("pywebviewFullPath"):
            window.run_js(f"openClip({engine.json.dumps(files[0]['pywebviewFullPath'])})")

    def loaded():
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)

    def warm_up():
        import torch  # noqa: F401  slow first import, done while the user picks a clip

    window.events.loaded += loaded
    window.events.closing += api._close
    threading.Thread(target=warm_up, daemon=True).start()
    threading.Thread(target=api._watch_gpu, daemon=True).start()
    webview.start(icon=str(HERE / "ui" / "icon.ico"))


if __name__ == "__main__":
    main()
