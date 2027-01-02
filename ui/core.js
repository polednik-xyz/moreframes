/* Shared by all parts of the page: calls to Rust and to the video engine, the app's state, events and small helpers. */
const { invoke } = window.__TAURI__.core;
export { invoke };
export const appWindow = window.__TAURI__.window.getCurrentWindow();
export const listen = window.__TAURI__.event.listen;
/** Calls a method of worker.py. Rejects with a message that can be shown as it is. */
export const engine = (method, ...args) => invoke("call", { method, args });

/* clips: [{ ...what worker.open returned, start, end, at, state: "ready"|"running"|"done"|"error", output, message }]
   settings: { fps: 0 = keep, quality: "high"|"auto"|"medium", clean: 0-3, size: 0 = keep | 1080 | 1440 | 2160, codec: "av1"|"h264" }, for all clips */
export const state = {
  clips: [], current: null, running: false,
  settings: { fps: 60, quality: "high", clean: 0, size: 0, codec: "av1", ...JSON.parse(localStorage.getItem("settings") ?? "{}") },
};
/** What the engine needs for one clip. */
export const wanted = clip => ({ ...state.settings, ...(clip.hdr && { clean: 0, size: 0 }), start: clip.start, end: clip.end });

/* Events: "clips" (list or a clip's state changed), "current" (another clip on screen), "at" (the playhead moved),
   "settings", "cut" (start or end moved), "running" (a conversion started or ended). */
const bus = new EventTarget();
export const on = (names, run) => names.split(" ").forEach(name => bus.addEventListener(name, e => run(e.detail)));
export const emit = (name, detail) => bus.dispatchEvent(new CustomEvent(name, { detail }));
export function set(change) {
  Object.assign(state.settings, change);
  localStorage.setItem("settings", JSON.stringify(state.settings));
  emit("settings");
}
/** NVIDIA's runtime is slow to load, so that starts as soon as clean-up or a larger size is switched on. */
let enhancing = false;
export function preload() {
  const wanted = !!(state.settings.clean || state.settings.size);
  if (wanted && !enhancing) engine("preload").catch(() => {}); // the first preview says what is wrong
  enhancing = wanted;
}
on("settings", preload);
export function show(clip) { state.current = clip; emit("current"); }

export const $ = id => document.getElementById(id);
export const num = (n, digits = 0) => n.toLocaleString("en-US", { maximumFractionDigits: digits });
export const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
export const bytes = n => n >= 1e9 ? `${num(n / 1e9, 2)} GB` : `${num(n / 1e6, n < 1e8 ? 1 : 0)} MB`;
/** el("button", { className: "primary", onclick }, "Convert", otherNode) */
export function el(tag, props = {}, ...children) {
  const { aria = {}, ...rest } = props, node = Object.assign(document.createElement(tag), rest);
  for (const [name, value] of Object.entries(aria)) node.setAttribute(name === "role" ? name : `aria-${name}`, value);
  node.append(...children.filter(c => c != null));
  return node;
}
const ICONS = {
  add: "M8 3v10M3 8h10", close: "M4 4l8 8M12 4l-8 8", check: "M3.5 8.5l3 3 6-7", play: "M5 3.5v9l7-4.5z",
  folder: "M2 4.5A1.5 1.5 0 0 1 3.5 3h2.6l1.6 1.8h4.8A1.5 1.5 0 0 1 14 6.3v5.2a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5z",
  minimize: "M3 8h10", maximize: "M3.5 3.5h9v9h-9z", restore: "M5.5 5.5v-2h7v7h-2M3.5 5.5h7v7h-7z",
  warn: "M8 2.5l6 10.5H2zM8 6.5v3M8 11.3v.1", copy: "M5.5 5.5h8v8h-8zM3.5 10.5h-1v-8h8v1", zoom: "M7 2.5a4.5 4.5 0 1 1 0 9 4.5 4.5 0 0 1 0-9zM10.3 10.3L14 14",
  arrows: "M5.5 4.5L2 8l3.5 3.5M10.5 4.5L14 8l-3.5 3.5",
};
export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = svg.appendChild(document.createElementNS(svg.namespaceURI, "path"));
  svg.setAttribute("viewBox", "0 0 16 16"); svg.setAttribute("class", "icon"); svg.setAttribute("aria-hidden", "true"); path.setAttribute("d", ICONS[name]);
  return svg;
}
export function toast(text) {
  $("toast").textContent = text; $("toast").hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => $("toast").hidden = true, 6000);
}
/** Animations and smooth moves are off in Windows. */
export const calm = matchMedia("(prefers-reduced-motion: reduce)");
/** The side that sizes like 1080p are measured by. */
export const shortSide = clip => Math.min(clip.width, clip.height);
export const fileName = path => path.split(/[\\/]/).pop();
export const reason = e => String(e?.message ?? e);
export const say = text => $("live").textContent = text;

/** A <fieldset class="choice">. options: [{ value, label, disabled }]. Returns the element with .update(options, value). */
export function choice(legend, name, onpick) {
  const box = el("fieldset", { className: "choice" }, el("legend", { className: "sr" }, legend)), pill = box.appendChild(el("div", { className: "pill", hidden: true }));
  const move = () => {
    const at = box.querySelector(":checked")?.nextSibling;
    pill.hidden = !at;
    if (at) { const a = at.getBoundingClientRect(), b = box.getBoundingClientRect(); Object.assign(pill.style, { width: `${a.width}px`, height: `${a.height}px`, transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }); }
  };
  let key = "";
  box.update = (options, value) => {
    const next = JSON.stringify(options);
    if (next !== key) {
      key = next;
      box.querySelectorAll("label").forEach(l => l.remove());
      box.append(...options.map(o => el("label", {}, el("input", { type: "radio", name, value: o.value, disabled: !!o.disabled, className: "sr", onchange: () => { move(); onpick(o.value); } }), el("span", {}, o.label))));
    }
    box.querySelectorAll("input").forEach((input, i) => input.checked = options[i].value === value);
    move();
  };
  new ResizeObserver(move).observe(box);
  return box;
}
/** Which output frames are original ones? Same rule as SNAP in engine.py. */
export function pattern(src, dst, count) {
  const ntsc = Math.abs(src - Math.round(src)) > 0.01 ? 1000 / 1001 : 1;
  return Array.from({ length: count }, (_, k) => { const t = (k * src / (dst * ntsc)) % 1; return t < 0.02 || t > 0.98; });
}
/** Progress drawn as frames. marks: positions 0-1 that stand tall. Returns the element with .set(progress, marks). */
export function ticks(count = 96) {
  const box = el("div", { className: "ticks", aria: { hidden: true } }, ...Array.from({ length: count }, () => el("i")));
  box.set = (progress, marks = []) => {
    const tall = new Set(marks.map(m => Math.min(count - 1, Math.floor(m * count))));
    [...box.children].forEach((tick, i) => { tick.classList.toggle("on", i < progress * count); tick.classList.toggle("real", tall.has(i)); });
  };
  return box;
}
