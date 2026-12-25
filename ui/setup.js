/* First run: downloads and installs everything the engine needs. Rust does the work and reports with "setup" events. */
import { $, el, icon, invoke, listen, pattern, say, ticks } from "./core.js";

const size = n => n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${Math.round(n / 1e6)} MB`;
const bar = (label, ...inside) => {
  const node = el("div", { aria: { role: "progressbar", label, valuemin: 0, valuemax: 100 } }, ...inside);
  node.at = p => node.setAttribute("aria-valuenow", Math.floor(p * 100));
  return node;
};

/** A ball in flight, frame by frame. The frames between the originals appear as the NVIDIA download proceeds. */
export function flight(label, count = 7, every = 3) {
  const made = [], box = bar(label, ...Array.from({ length: count }, (_, i) => {
    const x = i / (count - 1), ball = el("b");
    Object.assign(ball.style, { left: `${14 + 72 * x}%`, top: `${22 + 224 * (x - .5) ** 2}%` });
    const picture = el("i", {}, ball);
    picture.style.setProperty("--i", i);
    if (i % every) made.push(picture);
    return el("span", { className: i % every ? "new" : "" }, picture);
  }));
  box.className = "flight";
  box.set = p => { box.at(p); made.forEach((m, i) => m.style.clipPath = `inset(0 ${100 - 100 * Math.min(1, Math.max(0, p * made.length - i))}% 0 0)`); };
  box.set(0);
  return box;
}

export function init({ parts, home }, done) {
  const total = parts.reduce((sum, p) => sum + p.size, 0), sum = list => list.reduce((a, b) => a + b, 0);
  const rows = parts.map(part => {
    const star = part.id === "nvidia", state = el("span", { className: "state" });
    const line = star ? flight(part.title) : bar(part.title, el("i"));
    if (!star) { line.className = "line"; line.set = p => { line.at(p); line.firstChild.style.transform = `scaleX(${p})`; }; line.set(0); }
    const node = el("li", { className: star ? "star" : "" },
      el("h2", {}, part.title), el("span", { className: "host" }, "from ", el("span", { className: "mono" }, part.host)), state,
      star ? el("p", { className: "muted" }, "They draw the new frames, remove noise and enlarge the picture.", el("br"), "This part is NVIDIA's own software, under its own licence. ",
        el("button", { className: "link", onclick: () => invoke("licence") }, "Read the licence")) : null, line);
    return { ...part, node, line, state };
  });
  const film = ticks(120), marks = pattern(24, 60, 120).flatMap((real, i) => real ? [(i + .5) / 120] : []);
  [...film.children].forEach((tick, i) => tick.style.setProperty("--i", i));
  const overall = bar("Whole download", film), title = el("h1"), lead = el("p", { className: "muted" });
  const first = el("p"), second = el("p", { className: "muted" }), button = el("button", { onclick: e => e.detail < 2 && act() }); // a double click must not start and cancel
  $("setup").replaceChildren(el("div", { className: "setup" }, el("header", {}, title, lead), el("ul", {}, ...rows.map(r => r.node)), overall, el("footer", {}, el("div", {}, first, second), button)));

  let phase, act, shown = parts.map(() => 0), samples = [], rateAt = 0;

  /** Speed over the last seconds. A drop or a leap in the numbers is a file being picked up again, not speed. */
  function rate(got) {
    const now = performance.now(), last = samples.at(-1);
    if (last && (got < last.got || got - last.got > 1e8)) samples = [];
    samples.push({ now, got });
    while (now - samples[0].now > 6000) samples.shift();
    if (now - rateAt < 1000) return;
    rateAt = now;
    const time = (now - samples[0].now) / 1000, speed = time < 1 ? 0 : (got - samples[0].got) / time;
    if (!speed) return second.textContent = "Measuring the speed";
    const left = (total - sum(shown)) / speed;
    second.textContent = `${(speed / 1e6).toFixed(speed < 1e7 ? 1 : 0)} MB/s, ${left < 60 ? "less than a minute" : `about ${Math.round(left / 60)} min`} left`;
  }

  const words = {
    ready: ["Set up MoreFrames", "MoreFrames downloads these four parts from the internet and installs them for you. You only do this once.", "Download and install", start],
    download: ["Downloading", "You can minimize the window and do something else.", "Cancel", cancel],
    install: ["Installing", "Everything is downloaded. The last step takes up to a minute, keep the window open.", "", () => {}],
    stopped: ["Setup is paused", "What is already downloaded stays on your disk.", "Continue", start],
    error: ["Setup could not finish", "What is already downloaded stays on your disk.", "Try again", start],
    done: ["MoreFrames is ready", "Everything is installed.", "", () => {}],
  };
  function enter(next, error) {
    phase = next;
    [title.textContent, lead.textContent, button.textContent, act] = words[phase];
    button.classList.toggle("primary", act === start);
    button.style.visibility = words[phase][2] ? "" : "hidden";
    $("setup").firstChild.dataset.phase = phase;
    second.textContent = "";
    if (phase === "ready") {
      first.textContent = `${size(total)} to download. Setup needs 10 GB of free space and keeps about 5 GB.`;
      second.replaceChildren("Folder: ", el("span", { className: "mono" }, home));
    } else if (phase === "download") {
      samples = []; rateAt = 0;
    } else if (phase === "install") first.textContent = "Unpacking and checking the parts";
    else if (phase === "stopped") first.textContent = "It continues where it stopped.";
    else if (phase === "error") first.replaceChildren(icon("warn"), error);
    else first.textContent = "";
    if (phase !== "ready") say(phase === "error" ? `${title.textContent}. ${error}` : title.textContent);
  }
  function draw(stage) {
    rows.forEach((row, i) => {
      const now = stage[i], busy = phase === "download" && (now === 1 || now === 2);
      row.line.set(shown[i] / row.size);
      row.node.classList.toggle("busy", busy); row.node.classList.toggle("got", now === 3);
      if (now === 3) row.state.replaceChildren(icon("check"), "Downloaded");
      else row.state.textContent = busy && now === 2 ? "Checking" : shown[i] ? `${size(shown[i])} of ${size(row.size)}` : phase === "download" ? "Waiting" : size(row.size);
    });
    const p = sum(shown) / total;
    overall.at(p); film.set(p, marks);
    if (phase === "download") first.textContent = `${size(sum(shown))} of ${size(total)}`;
  }
  function start() { enter("download"); draw(parts.map(() => 0)); invoke("install"); }
  function cancel() { act = () => {}; button.textContent = "Stopping"; invoke("cancel_install"); }

  listen("setup", ({ payload }) => {
    if (phase === "done") return;
    if (payload.phase !== phase) enter(payload.phase, payload.error);
    shown = shown.map((n, i) => Math.max(n, payload.got[i])); // files that are picked up again count from zero for a moment
    draw(payload.stage);
    if (phase === "download") rate(sum(payload.got));
    if (phase === "done") setTimeout(done, 700);
  });
  enter("ready"); draw(parts.map(() => 0));
}
