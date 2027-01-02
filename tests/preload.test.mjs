// The window asks the engine to load NVIDIA's runtime only when it will be used. Run with: node --test tests/*.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

const calls = [];
globalThis.window = { __TAURI__: {
  core: { invoke: async (_, { method }) => calls.push(method) },
  window: { getCurrentWindow: () => null }, event: { listen: () => {} },
} };
globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.matchMedia = () => ({ matches: false });
const { preload, set } = await import("../ui/core.js");

test("off loads nothing", () => {
  preload();
  set({ fps: 120, quality: "auto" });
  assert.deepEqual(calls, []);
});

test("asks once each time clean-up or size is switched on", () => {
  set({ clean: 1 });
  set({ clean: 2, size: 1440 });
  assert.deepEqual(calls, ["preload"]);
  set({ clean: 0, size: 0 });
  set({ size: 2160 });
  assert.deepEqual(calls, ["preload", "preload"]);
});
