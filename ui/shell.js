/* The window's frame: title bar with the GPU readout, the empty workspace and the drop overlay. */
import { $, appWindow, el, engine, icon, invoke, on, say, state } from "./core.js";
import { flight } from "./setup.js";

const TYPES = "mp4, mov, mkv, webm, avi, m4v";
const gpu = el("div", { id: "gpu", hidden: true });
gpu.setAttribute("data-tauri-drag-region", "");
/* [label, width in characters, which values, their text] from [load %, encoder %, VRAM used, VRAM total, temperature, power] */
const READOUT = [
  ["GPU", 4, [0], load => `${Math.round(load)}%`],
  ["Encoder", 4, [1], load => `${Math.round(load)}%`],
  ["Memory", 10, [2, 3], (used, total) => `${(used / 1024).toFixed(1)}/${(total / 1024).toFixed(0)} GB`],
  ["", 5, [4], degrees => `${Math.round(degrees)} °C`],
  ["", 5, [5], watts => `${Math.round(watts)} W`],
].map(([label, width, which, text]) => {
  const value = el("span", { className: "mono" }); value.style.width = `${width}ch`;
  gpu.append(el("span", {}, label, value));
  return reading => { const values = which.map(i => reading[i]); value.textContent = values.includes(null) ? "–" : text(...values); };
});

export function init({ pick }) {
  const caption = (name, label, run) => el("button", { title: label, onclick: run, aria: { label } }, icon(name));
  const size = caption("maximize", "Maximize", () => appWindow.toggleMaximize());
  const resized = async () => {
    const full = await appWindow.isMaximized(), label = full ? "Restore" : "Maximize";
    size.replaceChildren(icon(full ? "restore" : "maximize")); size.title = label; size.setAttribute("aria-label", label);
  };
  $("titlebar").append(el("img", { src: "icon.ico", alt: "" }), el("span", { className: "name" }, "MoreFrames"), gpu,
    el("div", { className: "caption" }, caption("minimize", "Minimize", () => appWindow.minimize()), size, caption("close", "Close", () => appWindow.close())));
  appWindow.onResized(resized); resized();

  const picture = flight(""); picture.set(1); picture.removeAttribute("role"); picture.setAttribute("aria-hidden", "true");
  $("work").append(el("section", { id: "empty", aria: { label: "Add videos" } }, picture, el("h1", {}, "Drop videos here"),
    el("p", { className: "muted" }, "Then choose the frame rate, noise removal and size."),
    el("button", { className: "primary", onclick: pick }, "Choose videos"), el("p", { className: "muted types" }, TYPES)));
  const empty = () => $("work").classList.toggle("empty", !state.clips.length);
  on("clips", empty); empty();

  $("drop").append(el("div", {}, el("h1", {}, "Drop to add"), el("p", { className: "muted" }, TYPES)));
}

/* A newer release is only announced, next to the name. The button opens the download page. */
export async function update() {
  const version = await invoke("newer_version");
  if (!version) return;
  const text = `Version ${version} is available`;
  $("titlebar").querySelector(".name").after(el("button", { className: "update", onclick: () => invoke("releases") }, text));
  say(text);
}

export async function system() {
  engine("system").then(versions => gpu.title = versions.join("\n"), () => {});
  for (;;) {
    const reading = await engine("gpu").catch(() => null);
    gpu.hidden = !reading;
    if (reading) READOUT.forEach(write => write(reading));
    await new Promise(next => setTimeout(next, 1000));
  }
}
