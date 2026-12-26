/* The preview (#stage): the frame at the playhead, before and after. Below it the clip bar (#cut) with the timeline. */
import { $, bytes, choice, clock, el, emit, engine, icon, num, on, say, state, wanted } from "./core.js";

const calm = matchMedia("(prefers-reduced-motion: reduce)"), ease = "cubic-bezier(.16, 1, .3, 1)";
const clamp = (n, low, high) => Math.min(high, Math.max(low, n));
const stage = $("stage"), before = layer("Before"), after = layer("After");
const slider = el("input", { type: "range", min: 0, max: 100, step: 1, value: 50, className: "slider", aria: { label: "Divider between before and after" } });
const knob = el("div", { className: "divider" }, el("div", { className: "knob" }, icon("arrows")));
const note = el("p", { className: "note" }), zoomer = choice("Preview size", "zoom", v => choose(v ? [.5, .5] : null));
let split = .5, box = {}, swept = false;
let zoom = null;    // null = the whole picture, [x, y] = real output pixels around this point
let stay = false;   // the user chose "Fit", so the preview does not zoom in by itself
let paired = null;  // the look() of the comparison on screen, null for a plain frame
let whole = null;   // the last comparison of a whole picture, to return to it without waiting
let lively = false, shot = 0; // frames of the running conversion are on screen
let look0, timer;

function layer(name) { return el("div", { className: `layer ${name.toLowerCase()}` }, el("div", { className: "pics" }), el("span", { className: "tag" }, name)); }

/* What the engine would make */
const grow = clip => Math.max(1, state.settings.size / Math.min(clip.width, clip.height));
const effect = clip => clip.hdr ? "" : [state.settings.clean, grow(clip)].join();
const comparing = clip => !!clip && !state.running && !["", "0,1"].includes(effect(clip));
const look = clip => [clip.path, clip.at, effect(clip)].join("|");
const moment = clip => clamp(clip.at, 0, Math.max(0, clip.duration - 2 / clip.fps)); // there is no frame at the very end
const pixels = () => [stage.clientWidth, stage.clientHeight].map(n => Math.floor(n * devicePixelRatio));

/** One call at a time. A call made meanwhile runs right after it, with the newest values. */
function lane(job) {
  let busy = false, again = false;
  return async () => {
    if (busy) return again = true;
    busy = true;
    do { again = false; await job(); } while (again);
    busy = false;
  };
}
async function picture(url, crop) {
  const img = Object.assign(new Image(), { src: url, alt: "", draggable: false, className: crop ? "crop" : "" });
  await img.decode();
  return img;
}
function lay(where, img, fade) {
  const pics = where.firstChild, old = [...pics.children];
  pics.append(img);
  if (fade) img.animate([{ opacity: 0 }, { opacity: 1 }], { duration: calm.matches ? 0 : 200, easing: "ease-out" });
  const last = fade && old.pop();
  old.forEach(o => o.remove());
  if (last) last.animate([{ opacity: 1 }, { opacity: 0 }], { duration: calm.matches ? 0 : 200, delay: calm.matches ? 0 : 100, fill: "forwards" }).finished.then(() => last.remove());
}

/** Where the picture lies on the stage, and the divider on it. */
function layout() {
  const clip = state.current, W = stage.clientWidth, H = stage.clientHeight, dpr = devicePixelRatio;
  if (!clip || !W || !H) return;
  const g = lively ? 1 : grow(clip), real = [clip.width, clip.height].map(n => Math.round(n * g / 2) * 2 / dpr), fit = Math.min(W / real[0], H / real[1]);
  const snap = n => Math.floor(n * dpr + 1e-6) / dpr; // to whole pixels of the screen, so 100% stays sharp
  const [w, h] = real.map((n, i) => zoom ? snap(Math.min(n, [W, H][i])) : n * fit);
  box = { W, H, real, fit, w, h, x: snap((W - w) / 2), y: snap((H - h) / 2) };
  for (const name of ["x", "y", "w", "h"]) stage.style.setProperty(`--${name}`, `${box[name]}px`);
  const magnifies = fit < .95 && comparing(clip);
  if (zoom && !magnifies) { zoom = null; return layout(); }
  zoomer.hidden = !magnifies; stage.classList.toggle("magnifies", magnifies); stage.classList.toggle("zoomed", !!zoom);
  zoomer.update([{ value: 0, label: "Fit" }, { value: 1, label: "100%" }], zoom ? 1 : 0);
  divide();
}
function divide(to = split) {
  split = to;
  stage.style.setProperty("--split", `${box.x + box.w * split}px`);
  slider.value = Math.round(split * 100); slider.setAttribute("aria-valuetext", `${slider.value}% before, ${100 - slider.value}% after`);
}
function pair(is, closer) {
  paired = is; stage.classList.toggle("paired", !!is); slider.disabled = !is;
  if (is && !swept && !closer) { // before a zoom the sweep waits, so that it is seen on the real pixels
    swept = true;
    if (!calm.matches) stage.animate([{ "--split": `${box.x + box.w}px` }, { "--split": `${box.x + box.w * split}px` }], { duration: 800, delay: 150, fill: "backwards", easing: ease });
  }
}
const busy = is => stage.classList.toggle("busy", is);
function tell(text, bad) { note.textContent = text; note.classList.toggle("bad", !!bad); if (bad) say(text); }
function failed(e) { busy(false); tell(String(e.message ?? e), true); }

const frames = lane(async () => {
  const clip = state.current;
  if (!clip || zoom || lively) return;
  try {
    const url = await engine("frame", clip.path, moment(clip), ...pixels()), img = url && await picture(url);
    if (!img || clip !== state.current || zoom || lively || paired === look(clip)) return;
    pair(null); lay(before, img);
    if (!comparing(clip)) tell("");
  } catch (e) { if (clip === state.current && !lively) failed(e); }
});
const compare = lane(async () => {
  const clip = state.current, at = zoom;
  if (!comparing(clip)) return;
  const now = look(clip), late = () => clip !== state.current || at !== zoom || !comparing(clip) || now !== look(clip);
  try {
    // the frame rate doesn't matter here, so a wrong one must not stop the comparison
    const { pictures: urls, spot } = await engine("compare", clip.path, { ...wanted(clip), fps: 0 }, moment(clip), ...pixels(), at);
    const imgs = await Promise.all(urls.map(url => picture(url, at)));
    if (late()) return;
    if (!at) whole = { look: now, urls };
    busy(false); tell("");
    [before, after].forEach((where, i) => lay(where, imgs[i], !!paired || i));
    // a shrunk picture hides what changed, so go to the real pixels where it changed most
    const closer = !at && !stay && stage.classList.contains("magnifies");
    pair(now, closer);
    if (closer) zoomTo(spot);
  } catch (e) { if (!late()) { if (!at) pair(null); failed(e); } }
});
function ask(delay) {
  clearTimeout(timer);
  if (!comparing(state.current)) { busy(false); return pair(null); }
  busy(true); tell("Preparing the preview");
  timer = setTimeout(compare, delay);
}

/** Moves the whole picture to where the real pixels will appear, so the zoom answers at once. */
function magnified([x, y]) {
  const { W, H, real, fit } = box, middle = (at, n, room) => { const half = Math.min(room / n, 1) / 2; return clamp(at, half, 1 - half); };
  const dx = (.5 - middle(x, real[0], W)) * real[0], dy = (.5 - middle(y, real[1], H)) * real[1];
  return `translate(${dx}px, ${dy}px) scale(${1 / fit})`;
}
const glide = (img, from, to) => img.animate([{ transform: from }, { transform: to }], { duration: calm.matches ? 0 : 250, easing: ease, fill: "forwards" });
const choose = point => { stay = !point; zoomTo(point); };
async function zoomTo(point) {
  const clip = state.current, from = zoom;
  zoom = point; layout();
  if (!zoom && from && whole?.look === look(clip)) {
    clearTimeout(timer); busy(false); tell("");
    const imgs = await Promise.all(whole.urls.map(url => picture(url)));
    if (zoom || clip !== state.current || whole?.look !== look(clip)) return;
    [before, after].forEach((where, i) => { lay(where, imgs[i]); glide(imgs[i], magnified(from), "none"); });
    return pair(whole.look);
  }
  if (zoom && !from) stage.querySelectorAll(".pics img:last-child").forEach(img => glide(img, "none", magnified(zoom)));
  if (!zoom) frames();
  ask(0);
}

/** Shows frames of the running conversion instead of the preview. null ends it. */
export async function live(url) {
  const turn = ++shot;
  if (!url) { lively = false; return restore(); }
  if (!lively) { lively = true; plain(); layout(); }
  try {
    const img = await picture(url);
    if (shot === turn) lay(before, img);
  } catch { /* the next one comes soon */ }
}
function plain() { zoom = null; clearTimeout(timer); busy(false); pair(null); tell(""); }
function restore() {
  if (lively) return;
  layout(); frames(); ask(100);
}
async function open() {
  const clip = state.current;
  lively = false; shot++; whole = null; plain(); layout(); look0 = clip && effect(clip);
  if (!clip) return stage.querySelectorAll(".pics").forEach(p => p.replaceChildren());
  try {
    const img = await picture(clip.poster);
    if (clip !== state.current || paired || lively) return;
    lay(before, img, true);
  } catch { /* the frame below replaces it */ }
  restore();
}

/* The clip bar */
const name = el("b", { className: "cutoff" }), facts = el("span", { className: "muted mono" }), reading = el("span", { className: "mono" }), part = el("span", { className: "muted" });
const reset = el("button", { className: "quiet", onclick: () => { const c = state.current; Object.assign(c, { start: 0, end: c.duration }); emit("cut"); knobs.end.focus(); } }, "Whole clip");
const track = el("div", { className: "track" }, el("div", { className: "kept" }));
const knobs = Object.fromEntries([["at", "Playhead"], ["start", "Start of the clip"], ["end", "End of the clip"]].map(([key, label]) => {
  const input = el("input", { type: "range", min: 0, step: "any", className: key, aria: { label } });
  input.oninput = () => drag(key, +input.value);
  input.onkeydown = e => {
    const way = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (way) { e.preventDefault(); drag(key, state.current[key] + way * (e.shiftKey ? 1 : .1)); }
  };
  return [key, input];
}));
const exact = s => { const t = Math.round(s * 10); return `${clock(t / 10)}.${t % 10}`; };

function drag(key, to) {
  const c = state.current, gap = Math.min(.5, c.duration);
  if (key === "start") c.start = clamp(to, 0, c.end - gap);
  else if (key === "end") c.end = clamp(to, c.start + gap, c.duration);
  c.at = key === "at" ? clamp(to, 0, c.duration) : c[key]; // the preview shows the frame at the cut
  emit("at"); if (key !== "at") emit("cut");
}
function bar() {
  const c = state.current;
  $("cut").hidden = !c;
  if (!c) return;
  name.textContent = name.title = c.name;
  facts.textContent = [`${c.width} × ${c.height}`, `${num(c.fps, 3)} fps`, c.codec, c.hdr && "HDR", clock(c.duration), bytes(c.size)].filter(Boolean).join(" · ");
  for (const [key, input] of Object.entries(knobs)) {
    input.max = c.duration; input.value = c[key]; input.disabled = state.running;
    input.setAttribute("aria-valuetext", exact(c[key])); $("cut").style.setProperty(`--${key}`, c[key] / c.duration);
  }
  const cut = c.start > 0 || c.end < c.duration;
  $("cut").classList.toggle("off", state.running);
  reading.textContent = exact(c.at);
  part.textContent = cut ? `Keeps ${exact(c.start)} to ${exact(c.end)}, ${exact(c.end - c.start)} long` : "Drag the ends to keep only a part";
  part.classList.toggle("mono", cut); part.style.visibility = state.running && !cut ? "hidden" : ""; reset.hidden = !cut || state.running;
}

export function init() {
  const opening = el("p", { className: "opening muted" });
  stage.append(opening, before, after, slider, knob, zoomer, note);
  $("cut").append(el("div", { className: "row" }, name, facts), el("div", { className: "time" }, track, ...Object.values(knobs)), el("div", { className: "row" }, reading, part, reset));
  pair(null); bar();

  slider.oninput = () => divide(slider.value / 100);
  knob.onpointerdown = e => { knob.setPointerCapture(e.pointerId); e.preventDefault(); slider.focus({ focusVisible: false }); };
  knob.onpointermove = e => { if (knob.hasPointerCapture(e.pointerId)) divide(clamp((e.clientX - stage.getBoundingClientRect().left - stage.clientLeft - box.x) / box.w, 0, 1)); };
  for (const where of [before, after]) where.onclick = e => {
    if (!stage.classList.contains("magnifies")) return;
    const at = stage.getBoundingClientRect(), x = (e.clientX - at.left - stage.clientLeft - box.x) / box.w, y = (e.clientY - at.top - stage.clientTop - box.y) / box.h;
    if (zoom) choose(null); else if (x >= 0 && x <= 1 && y >= 0 && y <= 1) choose([x, y]);
  };
  new ResizeObserver(() => { layout(); if (state.current && !lively) { if (!comparing(state.current)) frames(); whole = null; ask(300); } }).observe(stage);

  on("current", open);
  on("at", () => { if (lively) return; frames(); ask(250); });
  on("settings", () => {
    const clip = state.current;
    if (!state.settings.clean && !state.settings.size) stay = false;
    if (!clip || lively || look0 === (look0 = effect(clip))) return;
    const zoomed = zoom; layout();
    if (zoomed && !zoom) frames();
    if (comparing(clip)) ask(150); else { ask(); tell(""); }
  });
  on("running", () => { if (state.running) plain(); restore(); });
  on("current at cut running clips", bar);
  on("clips current", () => { const next = state.clips.find(c => c.state === "loading"); opening.textContent = next && !state.current ? `Opening ${next.name}` : ""; });
}
