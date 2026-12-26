/* What to make (#settings): frame rate, clean-up, size and format for all clips, and the button that starts it. */
import { $, choice, el, engine, num, on, pattern, set, state, wanted } from "./core.js";
import * as run from "./run.js";

const RATES = [48, 60, 90, 120, 144, 240], MAX = 240, SIZES = [[1080, "1080p"], [1440, "1440p"], [2160, "4K"]];
const NOTES = {
  av1: "Small file. Older phones, TVs and video editors may not open it.",
  h264: "Plays almost everywhere. Expect a file about 2 to 2.5× larger than AV1.",
  hevc: "H.264 can't hold this output, so HEVC is used. Expect a file about 2× larger than AV1.",
};

export function init() {
  const custom = el("input", { className: "custom", inputMode: "numeric", maxLength: 3, placeholder: "Custom", autocomplete: "off", aria: { label: "Custom frames per second" } });
  const rates = choice("Frame rate", "fps", fps => { custom.value = ""; set({ fps }); });
  const clean = choice("Clean-up", "clean", clean => set({ clean })), size = choice("Size", "size", size => set({ size })), codec = choice("Format", "codec", codec => set({ codec }));
  const ticks = el("div", { className: "ticks", aria: { hidden: true } }), mix = el("p", { className: "mono muted" });
  const cleanNote = el("p", { className: "muted" }), format = el("p", { className: "muted" });
  const file = el("p", { className: "file mono" }), result = el("p", { className: "mono muted" }), message = el("p", { className: "message" });
  const go = el("button", { className: "primary", onclick: () => run.start() }, "Convert");
  const group = (title, ...parts) => el("div", { className: "group" }, el("div", { className: "title", aria: { hidden: true } }, title), ...parts);
  $("settings").append(
    el("div", { className: "options" },
      group("Frame rate", el("div", { className: "rates" }, rates, custom), ticks, mix),
      group("Clean-up", clean, cleanNote), group("Size", size), group("Format", codec, format)),
    el("div", { className: "go" }, el("div", { className: "result", aria: { role: "status" } }, file, result, message), go));

  custom.oninput = () => { custom.value = custom.value.replace(/\D/g, ""); set({ fps: +custom.value }); };
  custom.onblur = () => { if ([0, ...RATES].includes(state.settings.fps)) custom.value = ""; };

  let turn = 0, timer;
  /** ok: null = still asking the engine */
  function answer(ok, text = "", plan) {
    if (ok !== null) go.disabled = !ok;
    message.textContent = text; message.hidden = !text; file.hidden = result.hidden = !!text;
    message.classList.toggle("bad", !!text && ok === false && ![NOTHING, DONE].includes(text));
    if (!plan) return;
    const cut = plan.file.lastIndexOf(" - "); // the end of the name says what was made, so only the start is shortened
    file.replaceChildren(el("span", { className: "cutoff" }, plan.file.slice(0, cut)), el("span", {}, plan.file.slice(cut))); file.title = `${plan.file}, next to the original`;
    result.textContent = `${plan.width} × ${plan.height} · ${num(plan.rate, 3)} fps`;
    format.textContent = NOTES[plan.codec];
  }
  const NOTHING = "Nothing to do yet. Choose a frame rate, clean-up or size, or trim the clip.";
  const DONE = "This video is done. Choose Convert again under the preview to make another one.";

  function check() {
    const clip = state.current, s = state.settings, now = ++turn;
    clearTimeout(timer);
    const ready = state.clips.filter(c => c.state === "ready" || c.state === "error").length;
    go.textContent = ready > 1 ? `Convert ${ready} videos` : "Convert";
    if (!clip) return answer(false);
    if (!ready) return answer(false, clip.state === "done" ? DONE : "");
    const low = Math.ceil(clip.fps + 1);
    if (s.fps && !(s.fps >= low && s.fps <= MAX)) return answer(false, low > MAX ? `This clip already has ${num(clip.fps, 3)} fps, the most there is.` : RATES.includes(s.fps) ? `This clip already has ${num(clip.fps, 3)} fps. Choose a higher rate or Keep.` : `Enter a whole number from ${low} to ${MAX}.`);
    if (!s.fps && !(s.clean && !clip.hdr) && !(s.size > Math.min(clip.width, clip.height) && !clip.hdr) && !clip.start && clip.end >= clip.duration) return answer(false, NOTHING);
    timer = setTimeout(async () => {
      try {
        const plan = await engine("plan", clip.path, wanted(clip));
        if (now === turn) answer(true, "", plan);
      } catch (e) { if (now === turn) answer(false, String(e.message ?? e)); }
    }, 120);
  }
  function draw() {
    const clip = state.current, s = state.settings, short = clip ? Math.min(clip.width, clip.height) : 0, src = clip?.fps ?? 24, fps = s.fps || src;
    rates.update([{ value: 0, label: "Keep" }, ...RATES.map(r => ({ value: r, label: r, disabled: r < src + 1 }))], s.fps);
    const own = ![0, ...RATES].includes(s.fps);
    custom.classList.toggle("on", own); custom.setAttribute("aria-invalid", own && (s.fps < src + 1 || s.fps > MAX));
    if (document.activeElement !== custom) custom.value = own ? s.fps : "";
    clean.update(["Off", "Light", "Medium", "Strong"].map((label, value) => ({ value, label, disabled: !!clip?.hdr })), clip?.hdr ? 0 : s.clean);
    size.update([{ value: 0, label: "Original", disabled: !!clip?.hdr }, ...SIZES.map(([value, label]) => ({ value, label, disabled: !!clip && (clip.hdr || value <= short) }))], clip?.hdr || s.size <= short ? 0 : s.size);
    codec.update([{ value: "av1", label: "AV1" }, { value: "h264", label: "H.264" }], s.codec);
    cleanNote.textContent = clip?.hdr ? "This clip is HDR. Clean-up and a larger size work only with SDR video." : "Removes noise and compression blocks. Easiest to judge at 100%.";
    format.textContent = NOTES[s.codec];
    const valid = !s.fps || (fps >= src + 1 && fps <= MAX);
    ticks.classList.toggle("off", !valid);
    if (!valid) return mix.textContent = "\u00a0";
    // half a second of video: tall = original frame, short = new
    const real = pattern(s.fps ? src : 1, s.fps || 1, Math.round(fps / 2) + 1), kept = pattern(s.fps ? src : 1, s.fps || 1, Math.round(fps)).filter(Boolean).length;
    while (ticks.children.length > real.length) ticks.lastChild.remove();
    while (ticks.children.length < real.length) ticks.append(el("i"));
    real.forEach((is, i) => ticks.children[i].className = is ? "on real" : "on");
    ticks.style.setProperty("--tick", real.length > 100 ? "1px" : real.length > 61 ? "2px" : "3px");
    mix.textContent = s.fps ? `${Math.round(fps) - kept} new / ${kept} original per s` : `${num(src, 3)} original per s, none new`;
  }
  on("settings current", draw); on("settings current cut clips", check);
  draw(); check();
}
