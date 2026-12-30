import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { DEFAULTS } from "./config.js";
import {
  isConstrained,
  isWebKit,
  isIOS,
  isModelFileProgress,
  loadClassifier,
  modelCandidates,
  pickDevice,
  useLowMemory,
} from "./model.js";

const IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148";
const ANDROID = "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 Chrome/130 Mobile Safari/537.36";
const DESKTOP = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36";
const IPAD = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15";

test("phones are constrained, computers are not, whatever memory they report", () => {
  assert.equal(isConstrained({ userAgentData: { mobile: true } }), true);
  assert.equal(isConstrained({ userAgent: ANDROID }), true);
  assert.equal(isConstrained({ userAgent: IPHONE }), true);
  assert.equal(isConstrained({ userAgent: DESKTOP, deviceMemory: 4 }), false);
  assert.equal(isConstrained({ userAgent: DESKTOP, deviceMemory: 8 }), false);
  assert.equal(isConstrained({ userAgent: DESKTOP }), false);
  assert.equal(isConstrained({}), false);
});

test("userAgentData wins over the user-agent string", () => {
  assert.equal(isConstrained({ userAgentData: { mobile: false }, userAgent: ANDROID }), false);
});

test("WebKit is iOS in any browser and Safari on the Mac, not Chrome", () => {
  const SAFARI = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/26.1 Safari/605.1.15";
  assert.equal(isWebKit({ userAgent: IPHONE }), true);
  assert.equal(isWebKit({ userAgent: SAFARI }), true);
  assert.equal(isWebKit({ userAgent: DESKTOP }), false);
  assert.equal(isWebKit({ userAgent: ANDROID }), false);
});

test("iOS is recognised, including iPads that say Macintosh", () => {
  assert.equal(isIOS({ userAgent: IPHONE }), true);
  assert.equal(isIOS({ userAgent: IPAD, maxTouchPoints: 5 }), true);
  assert.equal(isIOS({ userAgent: IPAD, maxTouchPoints: 0 }), false);
  assert.equal(isIOS({ userAgent: ANDROID }), false);
  assert.equal(isIOS({}), false);
});

test("WebGPU is used when present, except on constrained devices, unless forced", () => {
  assert.equal(pickDevice("auto", true), "webgpu");
  assert.equal(pickDevice("auto", false), "wasm");
  assert.equal(pickDevice("auto", true, { constrained: true }), "wasm");
  assert.equal(pickDevice("auto", true, { webkit: true }), "wasm");
  assert.equal(pickDevice("wasm", true), "wasm");
  assert.equal(pickDevice("webgpu", false), "webgpu");
});

test("low-memory mode follows the device unless forced", () => {
  assert.equal(useLowMemory("auto", true), true);
  assert.equal(useLowMemory("auto", false), false);
  assert.equal(useLowMemory(true, false), true);
  assert.equal(useLowMemory(false, true), false);
});

test("models are tried from the newest to the last one known to exist", () => {
  const ids = (list) => list.map((c) => `${c.id}@${c.revision}`);
  const full = [`${DEFAULTS.modelId}@${DEFAULTS.revision}`, `${DEFAULTS.modelId}@${DEFAULTS.fallbackRevision}`];
  const extraLight = [`${DEFAULTS.extraLightModelId}@${DEFAULTS.extraLightRevision}`, ...full];
  assert.deepEqual(ids(modelCandidates(DEFAULTS, false)), full);
  assert.deepEqual(ids(modelCandidates(DEFAULTS, true)), extraLight);
  assert.deepEqual(ids(modelCandidates({ ...DEFAULTS, model: "full" }, true)), full);
  assert.deepEqual(ids(modelCandidates({ ...DEFAULTS, model: "extra-light" }, false)), extraLight);
  assert.equal(modelCandidates({ ...DEFAULTS, fallbackRevision: DEFAULTS.revision }, false).length, 1);
});

test("only progress events of model files count toward the download", () => {
  assert.equal(isModelFileProgress({ status: "progress", file: "onnx/model_quantized.onnx" }), true);
  assert.equal(isModelFileProgress({ status: "progress", file: "tokenizer.json" }), true);
  assert.equal(isModelFileProgress({ status: "done", file: "tokenizer.json" }), false);
  assert.equal(isModelFileProgress({ status: "progress", file: "ort-wasm-simd-threaded.wasm" }), false);
  assert.equal(isModelFileProgress({ status: "progress" }), false);
});

// loadClassifier against a stand-in for transformers.js: `pipeline` resolves or rejects per
// call as the test says, and every call and setting is recorded.

const realNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
let fakes = 0;

afterEach(() => {
  if (realNavigator) Object.defineProperty(globalThis, "navigator", realNavigator);
  else delete globalThis.navigator;
  delete globalThis.fakeTransformers;
});

/** A fake transformers.js; `outcome(id, revision, device)` returns an Error to reject with. */
function fakeTransformers(outcome) {
  const fake = {
    env: { backends: { onnx: { wasm: {} } } },
    calls: [],
    async pipeline(task, id, options) {
      fake.calls.push({ task, id, ...options });
      const file = "onnx/model_quantized.onnx";
      options.progress_callback({ status: "initiate", file });
      options.progress_callback({ status: "progress", file, loaded: 10, total: 52e6 });
      options.progress_callback({ status: "progress", file: "ort-wasm.wasm", loaded: 1, total: 9e6 });
      options.progress_callback({ status: "done", file });
      const err = outcome(id, options.revision, options.device);
      if (err) throw err;
      return `classifier ${id}@${options.revision} on ${options.device}`;
    },
  };
  globalThis.fakeTransformers = fake;
  // A distinct URL per fake, so that every test imports a fresh module.
  const source = [
    "export const env = globalThis.fakeTransformers.env;",
    "export const pipeline = (...a) => globalThis.fakeTransformers.pipeline(...a);",
    `// ${++fakes}`,
  ].join("\n");
  return { fake, url: `data:text/javascript,${encodeURIComponent(source)}` };
}

async function load(nav, options = {}, outcome = () => null) {
  Object.defineProperty(globalThis, "navigator", { value: nav, configurable: true, writable: true });
  const { fake, url } = fakeTransformers(outcome);
  const progress = [];
  const lines = [];
  const opts = { transformersUrl: url, ...options };
  const result = await loadClassifier(
    opts,
    (p) => progress.push(p),
    (line) => lines.push(line),
  );
  return { fake, result, progress, lines };
}

const attempts = (fake) => fake.calls.map((c) => `${c.id}@${c.revision} ${c.device}`);
const FULL = `${DEFAULTS.modelId}@${DEFAULTS.revision}`;
const FALLBACK = `${DEFAULTS.modelId}@${DEFAULTS.fallbackRevision}`;
const EXTRA_LIGHT = `${DEFAULTS.extraLightModelId}@${DEFAULTS.extraLightRevision}`;

test("a computer without WebGPU loads the full model on WASM with the defaults", async () => {
  const { fake, result, progress, lines } = await load({ userAgent: DESKTOP });
  assert.equal(result.classifier, `classifier ${FULL} on wasm`);
  assert.equal(result.device, "wasm");
  assert.equal(result.low, false);
  assert.deepEqual(result.model, { id: DEFAULTS.modelId, revision: DEFAULTS.revision, extraLight: false });
  assert.deepEqual(result.sizes, { "onnx/model_quantized.onnx": 52e6 });
  assert.equal(progress.length, 4, "every event reaches onProgress");
  assert.deepEqual(attempts(fake), [`${FULL} wasm`]);
  assert.equal(fake.calls[0].task, "text-classification");
  assert.equal(fake.calls[0].dtype, "q8");
  assert.equal(fake.calls[0].session_options, undefined);
  assert.equal(fake.env.useBrowserCache, true);
  assert.equal(fake.env.useWasmCache, true);
  assert.equal(fake.env.backends.onnx.wasm.numThreads, undefined);
  assert.deepEqual(fake.env.backends.onnx.wasm.wasmPaths, {
    mjs: `${DEFAULTS.ortWasmUrl}.mjs`,
    wasm: `${DEFAULTS.ortWasmUrl}.wasm`,
  });
  assert.deepEqual(lines, [
    "importing transformers.js",
    "low-memory false, cache true, threads default, WebGPU false, ONNX Runtime plain",
    `loading ${FULL} on wasm`,
    "initiate onnx/model_quantized.onnx",
    "done onnx/model_quantized.onnx",
    "model ready on wasm",
  ]);
});

test("a computer with WebGPU uses it, on the bundled ONNX Runtime", async () => {
  const { fake, result } = await load({ userAgent: DESKTOP, gpu: {} });
  assert.equal(result.device, "webgpu");
  assert.equal(fake.env.backends.onnx.wasm.wasmPaths, undefined);
});

test("Safari runs on WASM with the plain ONNX Runtime even when it has WebGPU", async () => {
  const SAFARI = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/26.1 Safari/605.1.15";
  const { fake, result } = await load({ userAgent: SAFARI, gpu: {} });
  assert.equal(result.device, "wasm");
  assert.equal(fake.env.backends.onnx.wasm.wasmPaths.wasm, `${DEFAULTS.ortWasmUrl}.wasm`);
});

test("when WebGPU fails, the same model loads on WASM", async () => {
  const gpuBroken = (_id, _rev, device) => (device === "webgpu" ? new Error("no adapter") : null);
  const { fake, result, lines } = await load({ userAgent: DESKTOP, gpu: {} }, {}, gpuBroken);
  assert.equal(result.device, "wasm");
  assert.deepEqual(attempts(fake), [`${FULL} webgpu`, `${FULL} wasm`]);
  assert.ok(lines.includes("WebGPU failed: no adapter"));
});

test("when a pinned tag is missing, the next model in the chain loads", async () => {
  const missing = (_id, rev) => (rev === DEFAULTS.revision ? new Error("404") : null);
  const { result, lines } = await load({ userAgent: DESKTOP }, {}, missing);
  assert.equal(result.model.revision, DEFAULTS.fallbackRevision);
  assert.ok(lines.includes(`could not load ${FULL}: 404`));
});

test("each model in the chain gets WebGPU first and WASM second", async () => {
  const outcome = (_id, rev, device) => (device === "webgpu" || rev === DEFAULTS.revision ? new Error("x") : null);
  const { fake, result } = await load({ userAgent: DESKTOP, gpu: {} }, {}, outcome);
  assert.deepEqual(attempts(fake), [`${FULL} webgpu`, `${FULL} wasm`, `${FALLBACK} webgpu`, `${FALLBACK} wasm`]);
  assert.equal(result.device, "wasm");
});

test("when every model fails, the last error is thrown", async () => {
  let n = 0;
  const failing = () => new Error(`failure ${++n}`);
  await assert.rejects(load({ userAgent: DESKTOP }, {}, failing), /failure 2/);
});

test("a phone gets the extra-light model, one thread and no memory arena, and falls back to the full one", async () => {
  const extraLightMissing = (id) => (id === DEFAULTS.extraLightModelId ? new Error("404") : null);
  const { fake, result } = await load({ userAgent: ANDROID, gpu: {} }, {}, extraLightMissing);
  assert.equal(result.low, true);
  assert.equal(result.model.extraLight, false);
  assert.deepEqual(attempts(fake), [`${EXTRA_LIGHT} wasm`, `${FULL} wasm`]);
  assert.deepEqual(fake.calls[0].session_options, { enableCpuMemArena: false, enableMemPattern: false });
  assert.equal(fake.env.backends.onnx.wasm.numThreads, 1);
});

test("iOS keeps the model files out of Cache Storage unless told otherwise", async () => {
  const ios = await load({ userAgent: IPHONE });
  assert.equal(ios.fake.env.useBrowserCache, false);
  assert.equal(ios.fake.env.useWasmCache, false);
  const ipad = await load({ userAgent: IPAD, maxTouchPoints: 5 });
  assert.equal(ipad.fake.env.useBrowserCache, false);
  const forced = await load({ userAgent: IPHONE }, { cache: true });
  assert.equal(forced.fake.env.useBrowserCache, true);
  const off = await load({ userAgent: DESKTOP }, { cache: false });
  assert.equal(off.fake.env.useWasmCache, false);
});

test("the support switches override what the device suggests", async () => {
  const switches = { model: "full", threads: 4, lowMemory: false, device: "wasm" };
  const { fake, result } = await load({ userAgent: ANDROID, gpu: {} }, switches);
  assert.equal(result.low, false);
  assert.deepEqual(attempts(fake), [`${FULL} wasm`]);
  assert.equal(fake.env.backends.onnx.wasm.numThreads, 4);
  assert.equal(fake.calls[0].session_options, undefined);
});

test("a local model path loads from the page's server, at revision main", async () => {
  const { fake } = await load({ userAgent: DESKTOP }, { localModelPath: "/artifacts/" });
  assert.equal(fake.env.allowLocalModels, true);
  assert.equal(fake.env.allowRemoteModels, false);
  assert.equal(fake.env.localModelPath, "/artifacts/");
  assert.equal(fake.calls[0].revision, "main");
});
