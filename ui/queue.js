/* The opened videos under the preview: one tile each, a click puts it on screen. */
import { $, clock, el, emit, icon, on, show, state, ticks, toast } from "./core.js";

const tiles = new Map();
let strip, add, problem;

export function init({ pick }) {
  strip = el("ul", { className: "strip", onwheel: e => { if (!e.shiftKey) strip.scrollLeft += e.deltaY; } });
  add = el("button", { className: "quiet", onclick: () => pick().catch(toast) }, icon("add"), "Add videos");
  problem = el("p", { className: "problem" });
  $("queue").append(strip, add, problem);
  on("clips current running", draw);
  on("current", () => tiles.get(state.current)?.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" }));
}

function draw() {
  for (const [clip, tile] of tiles) if (!state.clips.includes(clip)) { tile.remove(); tiles.delete(clip); }
  for (const clip of state.clips) {
    if (!tiles.has(clip)) tiles.set(clip, strip.appendChild(make(clip)));
    tiles.get(clip).update();
  }
  $("queue").hidden = !state.clips.length; // the empty preview has its own button
  $("queue").classList.toggle("one", state.clips.length === 1);
  add.disabled = state.running;
  const failed = state.current?.state === "error" && !state.running;
  problem.hidden = !failed;
  problem.textContent = failed ? state.current.message : "";
}

function make(clip) {
  const id = `clip${make.count = (make.count ?? 0) + 1}`, bar = ticks(14);
  const poster = el("div", { className: "poster" }), meta = el("span", { id, className: "meta" });
  const open = el("button", { className: "open cutoff", title: clip.path, onclick: () => show(clip) }, clip.name);
  const again = el("button", { className: "quiet again", title: "Put it back in line, with the settings as they are now", onclick: () => { clip.state = "ready"; open.focus(); emit("clips"); } }, "Convert again");
  const close = el("button", { className: "quiet close", title: "Remove from the list", aria: { label: `Remove ${clip.name}` }, onclick: () => remove(clip) }, icon("close"));
  open.setAttribute("aria-describedby", id);
  const tile = el("li", { className: "clip", onkeydown: e => { if (e.key === "Delete" && !close.hidden) remove(clip); } }, poster, open, meta, again, close);
  let drawn;
  tile.update = () => {
    const { state: now, progress = 0 } = clip, length = clock(clip.end - clip.start);
    if (clip.poster && !poster.firstChild) poster.append(el("img", { src: clip.poster, alt: "", draggable: false }));
    tile.className = `clip ${now}`;
    open.disabled = close.hidden = now === "loading";
    close.hidden ||= state.running;
    again.hidden = now !== "done" || state.running;
    open.setAttribute("aria-current", clip === state.current);
    tile.title = now === "error" ? clip.message : "";
    const text = { loading: "Opening", ready: state.running ? `${length}, waiting` : length, running: `${Math.floor(progress * 100)} %`, done: "Done", error: "Failed" }[now];
    if (text !== drawn) meta.replaceChildren(...{ done: [icon("check")], error: [icon("warn")] }[now] ?? [], el("span", {}, drawn = text), ...now === "running" ? [bar] : []);
    if (now === "running") bar.set(progress);
  };
  return tile;
}

function remove(clip) {
  const at = state.clips.indexOf(clip);
  state.clips.splice(at, 1);
  const next = state.clips[at] ?? state.clips[at - 1] ?? null, current = clip === state.current;
  if (current) state.current = next?.state === "loading" ? null : next;
  emit("clips");
  if (current) emit("current");
  (tiles.get(next)?.querySelector(".open") ?? $("empty")?.querySelector("button") ?? add).focus();
}
