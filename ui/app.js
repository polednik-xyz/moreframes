/* Starts the app: the setup screen on first run, then the workspace. */
import { $, appWindow, emit, engine, fileName, invoke, listen, preload, show, state, toast } from "./core.js";
import * as shell from "./shell.js";
import * as setup from "./setup.js";
import * as stage from "./stage.js";
import * as settings from "./settings.js";
import * as queue from "./queue.js";
import * as run from "./run.js";

export async function add(paths) {
  if (state.running) return toast("Wait until the conversion ends, or cancel it, then add more videos.");
  for (const path of paths) {
    if (state.clips.some(c => c.path === path)) continue;
    const clip = { path, name: fileName(path), state: "loading", start: 0, end: 0, at: 0 };
    state.clips.push(clip); emit("clips");
    try {
      Object.assign(clip, await engine("open", path));
      Object.assign(clip, { state: "ready", end: clip.duration, at: clip.duration * .3 });
      if (!state.current) show(clip);
    } catch (e) {
      state.clips.splice(state.clips.indexOf(clip), 1); toast(`${clip.name}: ${e}`);
    }
    emit("clips");
  }
}
export const pick = async () => add(await invoke("pick"));

async function work(files) {
  const open = () => { $("setup").hidden = true; $("work").hidden = false; emit("clips"); emit("current"); };
  if (!$("setup").hidden) await document.startViewTransition(open).updateCallbackDone; else open();
  shell.system(); preload(); add(files); // only now: during setup the engine must not run
}

const hello = await invoke("hello");
document.body.classList.toggle("glass", hello.glass);
for (const part of [shell, stage, settings, queue, run]) part.init({ add, pick });
listen("tauri://drag-enter", () => $("drop").hidden = $("work").hidden || state.running);
listen("tauri://drag-leave", () => $("drop").hidden = true);
listen("tauri://drag-drop", e => { $("drop").hidden = true; if (!$("work").hidden) add(e.payload.paths); });
if (hello.ready) work(hello.files);
else { $("setup").hidden = false; setup.init(hello, () => work(hello.files)); }
appWindow.show().then(shell.update);
