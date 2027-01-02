"""Runs engine.py for the desktop app: one JSON request per line on stdin, one JSON answer per line on stdout."""
import base64
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import engine

GPU = ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.encoder,memory.used,memory.total,temperature.gpu,"
       "power.draw", "--format=csv,noheader,nounits", "-i", "0"]


def data_url(data, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode() if data else None


class Worker:
    """Every method without an underscore can be called by the app."""

    def __init__(self):
        self._clips, self._job, self._gpu, self._closing = {}, None, None, threading.Event()
        self._enhancer, self._enhancer_for = None, None  # loading takes a second or two, so the last one is kept
        self._model = threading.Lock()

    def _info(self, path):
        if path not in self._clips:
            self._clips[path] = engine.probe(path)
        return self._clips[path]

    def _busy(self):
        return bool(self._job and self._job.thread.is_alive())

    def open(self, path):
        self._clips.pop(path, None)
        info = self._info(path)
        return {
            **{k: info[k] for k in ("width", "height", "duration", "codec", "size", "hdr")},
            "path": path, "name": Path(path).name, "fps": float(info["fps"]),
            "poster": data_url(engine.poster(info, info["duration"] * 0.3, 960, 960), "jpeg"),
        }

    def plan(self, path, settings):
        """What `start` would write, for the settings on screen."""
        info = self._info(path)
        p = engine.make_plan(info, settings)
        return {"codec": engine.output_codec(p["picture"], p["rate"], p["codec"]), "rate": float(p["rate"]),
                "width": p["picture"]["width"], "height": p["picture"]["height"],
                "file": engine.output_path(path, p["name"]).name}

    def frame(self, path, at, width, height):
        return data_url(engine.poster(self._info(path), at, width, height), "jpeg")

    def compare(self, path, settings, at, width, height, center):
        info = self._info(path)
        plan = engine.make_plan(info, settings)
        key = path, plan["size"], plan["clean"]
        with self._model:
            if self._busy():
                raise engine.Failed("A conversion is running.")
            try:
                if key != self._enhancer_for:
                    self._forget()
                    self._enhancer, self._enhancer_for = engine.Enhancer(info, plan), key
                pictures, spot = engine.compare(info, self._enhancer, at, width, height, center)
            except Exception:
                engine.drop_keeper()
                raise
            return {"pictures": [data_url(p) for p in pictures], "spot": spot}

    def preload(self):
        """The window calls this when clean-up or a larger size is switched on."""
        # Never waits, so calls cannot pile up and take every thread. Whoever has the lock loads the model itself.
        if self._model.acquire(blocking=False):
            try:
                if not self._busy():
                    engine.preload()
            finally:
                self._model.release()

    def _forget(self):
        if self._enhancer:
            self._enhancer.close()
        self._enhancer = self._enhancer_for = None

    def start(self, path, settings):
        with self._model:
            if self._busy():
                raise engine.Failed("A conversion is already running.")
            self._forget()  # its video memory is needed now
            self._job = engine.Job(self._info(path), settings).start()

    def status(self, seen):
        return self._job.status(seen)

    def snapshot(self, width, height):
        return data_url(self._job.snapshot(width, height))

    def cancel(self):
        self._job.cancel()

    def gpu(self):
        """Latest nvidia-smi reading: load %, encoder %, VRAM used and total in MiB, temperature in C, power in W."""
        return self._gpu

    def system(self):
        def run(*command):
            try:
                return engine.run(*command, text=True)
            except OSError:
                return ""
        gpu = run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").strip().splitlines()
        name, driver = gpu[0].split(", ") if gpu else ("GPU not found", "?")
        ffmpeg = run(engine.FFMPEG, "-version").split()
        return [name.replace("NVIDIA GeForce ", ""), f"driver {driver}", f"nvidia-vfx {version('nvidia-vfx')}",
                f"ffmpeg {ffmpeg[2].split('-')[0] if len(ffmpeg) > 2 else '?'}"]

    def _watch_gpu(self):
        # One short call per second. A single looping nvidia-smi keeps running if the app is killed, and its output lags.
        while not self._closing.wait(1):
            try:
                line = engine.run(*GPU, text=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                line = ""
            values = [float(x) if x.replace(".", "", 1).isdigit() else None for x in line.strip().split(", ")]
            self._gpu = values if len(values) == 6 else None

    def _close(self):
        self._closing.set()
        if self._busy():
            self._job.cancel()
            self._job.thread.join(10)


def warm_up():
    import torch  # noqa: F401  slow first import, done while the user picks a clip


def main():
    # Libraries print to stdout too, which would end up between the answers. They get stderr instead.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    # Some libraries (numpy's) look at stdin while they load, and Windows makes them wait until our read on it ends.
    # Meanwhile no thread can start, so everything hangs. They get an empty stdin.
    requests = os.fdopen(os.dup(0), "rb")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    worker, lock = Worker(), threading.Lock()

    def answer(request):
        reply = {"id": request["id"]}
        try:
            if request["method"].startswith("_"):
                raise AttributeError(request["method"])
            reply["result"] = getattr(worker, request["method"])(*request["args"])
        except engine.Failed as e:
            reply["error"] = str(e)
        except Exception as e:  # anything unexpected still has to reach the window
            reply["error"] = f"Something went wrong: {e!r}"
        with lock:
            answers.write(json.dumps(reply) + "\n")
            answers.flush()

    threading.Thread(target=warm_up, daemon=True).start()
    threading.Thread(target=worker._watch_gpu, daemon=True).start()
    with ThreadPoolExecutor(6) as pool:
        for line in requests:  # ends when the app closes, even if it crashed
            pool.submit(answer, json.loads(line))
        worker._close()


if __name__ == "__main__":
    main()
