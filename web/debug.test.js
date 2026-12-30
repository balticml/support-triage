import assert from "node:assert/strict";
import { test } from "node:test";

import { createDebugLog, logIdleSeconds } from "./debug.js";

function memoryStore(initial = {}) {
  const data = new Map(Object.entries(initial));
  return { getItem: (k) => data.get(k) ?? null, setItem: (k, v) => data.set(k, v), data };
}

const LINE = /^\d+\.\ds /;

test("each line carries the seconds since start, and is shown and saved", () => {
  const box = { textContent: "" };
  const store = memoryStore();
  const log = createDebugLog(box, store);
  log("model ready on wasm");
  const [line] = box.textContent.split("\n");
  assert.match(line, LINE);
  assert.ok(line.includes("model ready on wasm"));
  assert.deepEqual(JSON.parse(store.data.get("triage-widget-debug")), [line]);
});

test("after a reload the box first shows where the previous run stopped", () => {
  const box = { textContent: "" };
  const previous = Array.from({ length: 30 }, (_, i) => `${i}.0s step ${i}`);
  const log = createDebugLog(box, memoryStore({ "triage-widget-debug": JSON.stringify(previous) }));
  log("start");
  const shown = box.textContent.split("\n");
  assert.deepEqual(shown.slice(0, 21), ["previous run stopped after:", ...previous.slice(-20)]);
  assert.deepEqual(shown.slice(21, 23), ["", "this run:"]);
  assert.match(shown[23], LINE);
});

test("only the last 60 lines are kept for the next run", () => {
  const store = memoryStore();
  const log = createDebugLog({ textContent: "" }, store);
  for (let i = 0; i < 70; i++) log(`line ${i}`);
  const saved = JSON.parse(store.data.get("triage-widget-debug"));
  assert.equal(saved.length, 60);
  assert.ok(saved[0].endsWith("line 10"));
});

test("blocked or corrupt storage costs the history, not the log", () => {
  const blocked = {
    getItem() {
      throw new Error("SecurityError");
    },
    setItem() {
      throw new Error("QuotaExceededError");
    },
  };
  const box = { textContent: "" };
  createDebugLog(box, blocked)("still logging");
  assert.ok(box.textContent.endsWith("still logging"));
  const corrupt = { textContent: "" };
  createDebugLog(corrupt, memoryStore({ "triage-widget-debug": "{not json" }))("fine");
  assert.ok(!corrupt.textContent.includes("previous run"));
});

test("after the model is ready, one idle line a second for 15 seconds, then silence", (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const lines = [];
  logIdleSeconds((l) => lines.push(l));
  t.mock.timers.tick(20_000);
  assert.equal(lines.length, 15);
  assert.equal(lines[0], "idle 1s");
  assert.equal(lines.at(-1), "idle 15s");
});
