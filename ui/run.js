/* The conversion: all waiting videos one after another, the panel that shows it, and what came out. */
import { $, appWindow, bytes, calm, clock, el, emit, engine, fileName, icon, invoke, num, on, reason, say, show, state, ticks, toast, wanted } from "./core.js";
import { live } from "./stage.js";

const wait = ms => new Promise(r => setTimeout(r, ms)), quiet = promise => Promise.resolve(promise).catch(() => {});
const time = s => s < 3600 ? clock(s) : `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min`;
const videos = n => `${n} video${n === 1 ? "" : "s"}`;
const panel = $("run"), ui = {};
/* jobs: [{ clip, wanted, weight, last: newest status }], done: the weight of those behind us, pace: seconds per weight */
let jobs = [], job = null, all, done, pace, marks, stopped, began, over = false, waiting;

export function init() {
  ui.title = el("h2"); ui.sub = el("p", { className: "cutoff muted" });
  ui.percent = el("span", { className: "percent" }); ui.left = el("span");
  ui.ticks = ticks(61);
  ui.bar = el("div", { aria: { role: "progressbar", label: "Conversion", valuemin: 0, valuemax: 100 } }, ui.ticks);
  ui.legend = el("p", { className: "legend muted" }, "Tall lines are flashes of light in the video.");
  ui.facts = el("dl"); ui.list = el("ul", { className: "results" });
  ui.lines = el("div", { className: "lines mono", tabIndex: 0, aria: { role: "group", label: "Technical log" } });
  const copy = el("button", { className: "quiet", onclick: async () => {
    try { await navigator.clipboard.writeText([...ui.lines.children].map(l => l.textContent).join("\n")); toast("Log copied."); } catch (e) { toast(`The log could not be copied: ${e.message}`); }
  } }, icon("copy"), "Copy");
  ui.log = el("details", { ontoggle: () => ui.lines.scrollTop = ui.lines.scrollHeight }, el("summary", {}, "Technical log"), copy, ui.lines);
  ui.cancel = el("button", { onclick: cancel });
  ui.back = el("button", { onclick: back }, "Back to settings");
  panel.append(el("header", {}, ui.title, ui.sub), el("div", { className: "now" }, ui.percent, ui.left), ui.bar, ui.legend, ui.facts, ui.list, ui.log, ui.cancel, ui.back);
  /* A video added or put back in line while the results are on screen: the settings are what the user needs next. */
  on("clips", () => { if (!over) return; const n = inLine(); if (n > waiting) back(); waiting = n; });
  /* Another video on screen must not show the pictures of the one being converted. */
  on("current", () => { if (state.running && state.current !== job?.clip) live(null); });
}
/** What Convert would convert. A failed video is tried again. */
export const convertible = () => state.clips.filter(c => c.state === "ready" || c.state === "error");
const inLine = () => state.clips.filter(c => c.state === "ready" || c.state === "loading").length;

function swap(change) {
  const move = document.startViewTransition(change);
  quiet(move.ready); quiet(move.finished); // both reject when the window is minimized, the change still happens
  return move.updateCallbackDone;
}

export async function start() {
  if (state.running) return;
  const clips = convertible();
  if (!clips.length) return toast("No video is waiting. Add one, or choose Convert again under a finished one.");
  /* The work grows with the number of frames and their size. That makes one percentage and one time out of several videos. */
  jobs = clips.map(clip => ({ clip, wanted: wanted(clip), weight: (clip.end - clip.start) * (state.settings.fps || clip.fps) * clip.width * clip.height }));
  all = jobs.reduce((sum, j) => sum + j.weight, 0); done = 0; pace = null; marks = []; stopped = over = false; began = performance.now();
  state.running = true;
  try {
    await swap(() => {
      $("settings").hidden = true; panel.hidden = false;
      ui.lines.replaceChildren(); ui.list.hidden = ui.back.hidden = true; ui.facts.hidden = ui.cancel.hidden = ui.cancel.disabled = false;
      ui.cancel.textContent = "Cancel"; ui.legend.hidden = !state.settings.fps;
      progress(0); emit("running");
      panel.focus(); // not Cancel: a held Enter would stop the conversion
    });
    say(`Converting ${videos(jobs.length)}.`);
    pictures();
    for (job of jobs) {
      if (stopped) break;
      await convert();
      done += job.weight;
    }
  } finally { finish(); }
}

async function convert() {
  const { clip } = job;
  let seen = 0;
  Object.assign(clip, { state: "running", progress: 0, message: "", output: null });
  ui.title.textContent = jobs.length > 1 ? `Converting ${jobs.indexOf(job) + 1} of ${jobs.length}` : "Converting";
  ui.sub.textContent = ui.sub.title = clip.name;
  facts({ frames: 0, total: 0, generated: 0, high_frames: 0, held: 0, flashes: [], size: 0, progress: 0 });
  if (jobs.length > 1) write(clip.name);
  emit("clips"); show(clip);
  try {
    await engine("start", clip.path, job.wanted);
    job.going = true;
    if (stopped) await engine("cancel");
    for (;;) {
      const s = job.last = await engine("status", seen);
      seen += s.log.length; write(...s.log);
      clip.progress = s.progress;
      if (s.eta !== null && s.progress < .99) pace = s.eta / (job.weight * (1 - s.progress));
      marks[jobs.indexOf(job)] = s.flashes.map(at => (done + at * job.weight) / all);
      progress((done + s.progress * job.weight) / all); facts(s);
      if (s.state === "cancelled") stopped = true;
      if (s.state !== "running") { Object.assign(clip, { state: s.state === "cancelled" ? "ready" : s.state, message: s.message, output: s.output }); break; }
      emit("clips");
      await wait(250);
    }
  } catch (e) {
    Object.assign(clip, { state: "error", message: reason(e) }); write(clip.message);
    quiet(engine("cancel"));
  }
  emit("clips");
  if (!stopped && job !== jobs.at(-1)) await wait(250); // the engine needs a moment to put the last one away
}

async function cancel() {
  stopped = true; ui.cancel.disabled = true; ui.cancel.textContent = "Cancelling"; panel.focus();
  if (!job?.going) return; // nothing to stop yet, convert() does it as soon as there is
  try { await engine("cancel"); } catch (e) {
    if (!state.running) return;
    stopped = false; ui.cancel.disabled = false; ui.cancel.textContent = "Cancel"; toast(`It could not be cancelled: ${reason(e)}`);
  }
}

async function pictures() {
  while (state.running) {
    const clip = job?.clip, { clientWidth: w, clientHeight: h } = $("stage"), ratio = devicePixelRatio;
    if (clip && clip === state.current && !document.hidden) try {
      const url = await engine("snapshot", Math.round(w * ratio), Math.round(h * ratio));
      if (url && state.running && clip === state.current && clip === job.clip) live(url);
    } catch { /* the next one may work */ }
    await wait(700);
  }
}

function progress(part) {
  const percent = Math.floor(part * 100 + 1e-6), left = pace === null ? null : Math.ceil(pace * all * (1 - part));
  ui.left.textContent = left === null ? "Starting" : `${time(left)} left`;
  ui.ticks.set(part, marks.flat());
  if (ui.percent.textContent === `${percent} %`) return;
  ui.percent.textContent = `${percent} %`; ui.bar.setAttribute("aria-valuenow", percent);
  quiet(appWindow.setTitle(`${percent} % - MoreFrames`)); quiet(appWindow.setProgressBar({ status: "normal", progress: percent }));
}

function facts(s, end) {
  const length = job.wanted.end - job.wanted.start, flashes = s.flashes.length;
  const mode = job.wanted.quality === "medium" ? " · Medium"
    : job.wanted.quality === "auto" ? (s.generated ? ` · ${Math.round((s.high_frames ?? 0) * 100 / s.generated)}% High` : " · Auto")
    : "";
  const rows = [
    ["Frames", end ? num(s.frames) : `${num(s.frames)} / ${s.total ? num(s.total) : "–"}`],
    ["Speed", s.speed ? `${s.speed.toFixed(1)} fps, ${(s.speed * length / s.total).toFixed(1)}× playback` : "–"],
    ["New frames", job.wanted.fps ? `${num(s.generated)}${mode}` : "none, same frame rate"],
    job.wanted.fps && ["Held", `${num(s.held)} frame${s.held === 1 ? "" : "s"}, ${flashes} flash${flashes === 1 ? "" : "es"}`],
    [end ? "Size" : "Size so far", bytes(s.size)],
    end ? ["Bit rate", `${num(s.size * 8 / length / 1e6, 1)} Mb/s`] : ["Estimated size", s.progress > .03 ? `~${bytes(s.size / s.progress)}` : "–"],
  ].filter(Boolean);
  if (ui.facts.children.length !== rows.length) ui.facts.replaceChildren(...rows.map(() => el("div", {}, el("dt"), el("dd", { className: "mono" }))));
  rows.forEach(([name, value], i) => { const [dt, dd] = ui.facts.children[i].children; dt.textContent = name; dd.textContent = value; });
}

function write(...lines) {
  const end = ui.lines.scrollHeight - ui.lines.scrollTop - ui.lines.clientHeight < 4;
  ui.lines.append(...lines.map(line => el("p", {}, line)));
  if (end) ui.lines.scrollTop = ui.lines.scrollHeight;
}

async function finish() {
  state.running = false; job = null;
  live(null);
  quiet(appWindow.setTitle("MoreFrames")); quiet(appWindow.setProgressBar({ status: "none" }));
  const good = jobs.filter(j => j.clip.state === "done").length, bad = jobs.filter(j => j.clip.state === "error").length, took = time(Math.round((performance.now() - began) / 1000));
  emit("clips"); emit("running");
  if (!good && !bad) { say("Conversion cancelled."); return back(); }
  const early = stopped && good + bad < jobs.length, title = early ? "Cancelled" : !good ? "Not converted" : bad ? "Done, with errors" : "Done", alone = jobs.length === 1;
  waiting = inLine();
  await swap(() => {
    over = true;
    const inside = panel.contains(document.activeElement) || document.activeElement === document.body;
    ui.title.textContent = title;
    ui.sub.textContent = alone ? fileName(jobs[0].clip.output ?? jobs[0].clip.path) : `${good} of ${videos(jobs.length)} converted`;
    ui.sub.title = alone ? jobs[0].clip.output ?? "" : "";
    if (good && !early) ui.percent.textContent = "100 %";
    ui.left.textContent = `${early || !good ? "stopped after" : "took"} ${took}`;
    ui.facts.hidden = !(alone && good);
    if (alone && good) { job = jobs[0]; facts(job.last, true); job = null; }
    ui.list.replaceChildren(...jobs.map(j => result(j, alone))); ui.list.hidden = false;
    ui.cancel.hidden = true; ui.back.hidden = false;
    if (inside) panel.focus();
  });
  say(alone ? `${title}.` : `${title}. ${good} of ${videos(jobs.length)} converted.`);
  if (good && !early) wave();
}

function result({ clip, last }, alone) {
  if (clip.state !== "done") return el("li", {}, alone ? null : el("h3", { className: "cutoff", title: clip.path }, clip.name),
    clip.state === "error" ? el("p", { className: "bad" }, clip.message) : el("p", { className: "muted" }, "Not converted yet."));
  const does = (command, label, sign, className) => el("button", { className, aria: alone ? {} : { label: `${label}: ${clip.name}` }, onclick: () => invoke(command, { path: clip.output }).catch(toast) }, icon(sign), label);
  const name = fileName(clip.output);
  return el("li", {},
    alone ? null : el("h3", { className: "cutoff", title: clip.output }, name),
    alone ? null : el("p", { className: "mono muted" }, `${num(last.frames)} frames, ${num(last.generated)} new, ${bytes(last.size)}`),
    el("div", {}, does("play", "Play", "play", alone ? "primary" : ""), does("reveal", "Show in folder", "folder", "")));
}

function wave() {
  if (calm.matches) return;
  [...ui.ticks.children].forEach((tick, i) => tick.animate({ scale: ["1 1", tick.classList.contains("real") ? "1 .5" : "1 1.9", "1 1"] }, { duration: 380, delay: 150 + i * 14, easing: "ease-in-out" }));
}

function back() {
  over = false;
  swap(() => { panel.hidden = true; $("settings").hidden = false; $("settings").querySelector("input:checked:enabled, button:enabled")?.focus(); });
}
