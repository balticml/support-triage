import assert from "node:assert/strict";
import { test } from "node:test";

import {
  DEFAULTS,
  DEPARTMENTS,
  DEPARTMENT_NAMES,
  LABELS,
  OUT_OF_SCOPE,
  TONE_LABELS,
  readUrlOptions,
} from "./config.js";

test("every intent has a department, a department name and plain words", () => {
  assert.equal(Object.keys(DEPARTMENTS).length, 27);
  assert.deepEqual(Object.keys(LABELS).sort(), [...Object.keys(DEPARTMENTS), OUT_OF_SCOPE].sort());
  for (const dep of Object.values(DEPARTMENTS)) assert.ok(dep in DEPARTMENT_NAMES, dep);
  assert.equal(Object.keys(DEPARTMENT_NAMES).length, 11);
  assert.ok(TONE_LABELS.negative && TONE_LABELS.positive);
});

test("the sample inbox is multilingual and ends with a message that is not a request", () => {
  assert.ok(DEFAULTS.messages.length >= 6);
  for (const m of DEFAULTS.messages) assert.ok(m.from && m.text.length > 20, m.from);
  assert.equal(DEFAULTS.messages.at(-1)?.from, "Newsletter Weekly");
});

test("the models are pinned to Hub tags, and the extra-light note gives the extra-light model's numbers", () => {
  for (const tag of [DEFAULTS.revision, DEFAULTS.fallbackRevision, DEFAULTS.extraLightRevision]) {
    assert.match(tag, /^v\d+\.\d+\.\d+$/);
  }
  assert.match(DEFAULTS.extraLightModelId, /^balticml\/.+-extra-light$/);
  assert.match(DEFAULTS.extraLightNote, /12 layers, \d+ MB, [\d.]+% .*: [\d.]+%\)\.$/);
});

test("the device decides by default: model, memory mode and cache", () => {
  assert.equal(DEFAULTS.device, "auto");
  assert.equal(DEFAULTS.lowMemory, "auto");
  assert.equal(DEFAULTS.cache, "auto");
  assert.equal(DEFAULTS.model, null);
  assert.equal(DEFAULTS.threads, null);
});

test("support switches are read from the URL, and only valid ones", () => {
  assert.deepEqual(readUrlOptions(""), {});
  assert.deepEqual(readUrlOptions("?debug&device=wasm&model=extra-light&cache=0&threads=2"), {
    debug: true,
    device: "wasm",
    model: "extra-light",
    cache: false,
    threads: 2,
  });
  assert.deepEqual(readUrlOptions("?device=webgpu&model=full&cache=1&threads=8"), {
    device: "webgpu",
    model: "full",
    cache: true,
    threads: 8,
  });
  assert.deepEqual(readUrlOptions("?device=gpu&model=big&cache=yes&threads=99"), {});
  assert.deepEqual(readUrlOptions("?threads=0&threads=3"), {}, "the first value counts");
});
