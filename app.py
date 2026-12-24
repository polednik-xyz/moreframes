"""Plynule: the window. All video work is in engine.py."""
import base64
import os
import subprocess
import sys
import threading
from pathlib import Path

import webview
from webview.dom import DOMEventHandler

import engine

HERE = Path(__file__).parent
FILTER = "Video (*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v)"


class Api:
    """Methods the page can call. Names starting with _ stay private."""

    def __init__(self):
        self._info, self._job, self._window = None, None, None

    def pick(self):
        found = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=(FILTER, "Vše (*.*)"))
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
            "fps": float(info["fps"]), "duration": info["duration"],
            "poster": "data:image/jpeg;base64," + base64.b64encode(engine.poster(info)).decode(),
        }

    def start(self, fps):
        if self._job and self._job.thread.is_alive():
            return
        self._job = engine.Job(self._info, int(fps)).start()

    def status(self):
        return self._job.status()

    def cancel(self):
        self._job.cancel()

    def play(self):
        os.startfile(self._job.output)

    def reveal(self):
        subprocess.Popen(f'explorer /select,"{self._job.output}"')

    def _close(self):
        if self._job and self._job.thread.is_alive():
            self._job.cancel()
            self._job.thread.join(10)


def main():
    api = Api()
    window = api._window = webview.create_window(
        "Plynule", str(HERE / "ui" / "index.html"), js_api=api, width=780, height=800, min_size=(560, 680),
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
    webview.start(icon=str(HERE / "ui" / "icon.ico"))


if __name__ == "__main__":
    main()
