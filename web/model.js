/* Which model to load on this device, and loading it with transformers.js. */

import { DEFAULTS } from "./config.js";

/**
 * The parts of `navigator` the device checks read; every one may be missing.
 * @typedef {{ userAgent?: string, userAgentData?: { mobile?: boolean }, deviceMemory?: number,
 *   maxTouchPoints?: number }} DeviceInfo
 * @typedef {{ id: string, revision: string, extraLight: boolean }} Candidate
 * @typedef {{ status: string, file?: string, loaded?: number, total?: number }} ProgressEvent
 * @typedef {(line: string) => void} Log
 */

/** @returns {DeviceInfo} */
const thisDevice = () => (typeof navigator === "undefined" ? {} : navigator);

/**
 * Phones and tablets. `deviceMemory` is not used: Brave reports a random value on computers.
 * @param {DeviceInfo} [nav]
 * @returns {boolean}
 */
export function isConstrained(nav = thisDevice()) {
  return Boolean(nav.userAgentData?.mobile ?? /Mobi|Android|iPhone|iPad/i.test(nav.userAgent ?? ""));
}

/**
 * iPhone and iPad: every browser there is WebKit, whatever its name.
 * @param {DeviceInfo} [nav]
 * @returns {boolean}
 */
export function isIOS(nav = thisDevice()) {
  const ua = nav.userAgent ?? "";
  return /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && (nav.maxTouchPoints ?? 0) > 1);
}

/**
 * Safari and every browser on iOS.
 * @param {DeviceInfo} [nav]
 * @returns {boolean}
 */
export function isWebKit(nav = thisDevice()) {
  const ua = nav.userAgent ?? "";
  return isIOS(nav) || (/AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg|OPR|Android/.test(ua));
}

/**
 * WebGPU keeps the weights in fp32 on the GPU (about 200 MB); phones run out of memory and the
 * tab reloads, so they get WASM (int8 in place) even when WebGPU exists. WebKit gets WASM too:
 * the ONNX Runtime build with WebGPU keeps it compiling after inference (see ORT_WASM_URL).
 * @param {"auto" | "webgpu" | "wasm"} preference
 * @param {boolean} hasWebGpu
 * @param {{ constrained?: boolean, webkit?: boolean }} [device]
 * @returns {"webgpu" | "wasm"}
 */
export function pickDevice(preference, hasWebGpu, { constrained = false, webkit = false } = {}) {
  if (preference === "auto") return hasWebGpu && !constrained && !webkit ? "webgpu" : "wasm";
  return preference;
}

/**
 * Low-memory mode: one WASM thread and no ONNX Runtime memory arena.
 * @param {boolean | "auto"} preference "auto" follows `constrained`
 * @param {boolean} constrained
 * @returns {boolean}
 */
export function useLowMemory(preference, constrained) {
  return preference === "auto" ? Boolean(constrained) : Boolean(preference);
}

/**
 * Models to try in order: the one for this device, then the ones that existed before it.
 * @param {Pick<import("./config.js").TriageOptions,
 *   "modelId" | "revision" | "fallbackRevision" | "extraLightModelId" | "extraLightRevision" | "model">} opts
 * @param {boolean} low low-memory mode
 * @returns {Candidate[]} without duplicates
 */
export function modelCandidates(opts, low) {
  const full = [
    { id: opts.modelId, revision: opts.revision, extraLight: false },
    { id: opts.modelId, revision: opts.fallbackRevision, extraLight: false },
  ];
  const extraLight = [{ id: opts.extraLightModelId, revision: opts.extraLightRevision, extraLight: true }, ...full];
  const list = opts.model === "extra-light" || (opts.model !== "full" && low) ? extraLight : full;
  return list.filter((c, i) => list.findIndex((d) => d.id === c.id && d.revision === c.revision) === i);
}

/**
 * A transformers.js progress event for one of the model's files.
 * @param {ProgressEvent} p
 * @returns {boolean}
 */
export function isModelFileProgress(p) {
  return p.status === "progress" && /\.(onnx|json)$/.test(p.file ?? "");
}

/**
 * The text-classification pipeline for this device. Each candidate is tried on the device
 * pickDevice chooses, a WebGPU failure retried on WASM, and the next candidate taken when both
 * fail; the error of the last one is thrown.
 * @param {Partial<import("./config.js").TriageOptions>} options
 * @param {(p: ProgressEvent) => void} [onProgress] every transformers.js progress event
 * @param {Log} [log]
 * @returns {Promise<{ classifier: any, device: "webgpu" | "wasm", sizes: Record<string, number>,
 *   low: boolean, model: Candidate }>} `sizes`: bytes per model file
 */
export async function loadClassifier(options, onProgress, log = () => {}) {
  const opts = { ...DEFAULTS, ...options };
  log("importing transformers.js");
  const tf = await import(opts.transformersUrl);
  if (opts.localModelPath) {
    tf.env.allowLocalModels = true;
    tf.env.allowRemoteModels = false;
    tf.env.localModelPath = opts.localModelPath;
  }
  const hasWebGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  const constrained = isConstrained();
  const low = useLowMemory(opts.lowMemory, constrained);
  // transformers.js keeps a second copy of every model file in Cache Storage. On iOS the browser's
  // HTTP cache already keeps the files, and WebKit has to pass that copy through its storage
  // process, so iOS skips it.
  const cache = opts.cache === "auto" ? !isIOS() : Boolean(opts.cache);
  tf.env.useBrowserCache = cache;
  tf.env.useWasmCache = cache;
  // Measured in Chrome (WASM, cross-origin isolated): the arena keeps freed inference buffers, about
  // 25 MB on top of roughly 280 MB; extra threads add workers and buy speed a phone cannot spare.
  const threads = opts.threads ?? (low ? 1 : null);
  if (threads) tf.env.backends.onnx.wasm.numThreads = threads;
  const firstDevice = pickDevice(opts.device, hasWebGpu, { constrained, webkit: isWebKit() });
  // The runtime is chosen once, before the first session: a WebGPU failure later falls back to
  // WASM on the bundled build.
  const plain = firstDevice === "wasm" && opts.wasmBuild === "plain";
  if (plain) tf.env.backends.onnx.wasm.wasmPaths = { mjs: `${opts.ortWasmUrl}.mjs`, wasm: `${opts.ortWasmUrl}.wasm` };
  log(
    `low-memory ${low}, cache ${cache}, threads ${threads ?? "default"}, WebGPU ${hasWebGpu}, ONNX Runtime ${plain ? "plain" : "bundled"}`,
  );
  /** @type {Record<string, number>} */
  const sizes = {};
  const progressCallback = (p) => {
    if (isModelFileProgress(p)) sizes[p.file] = p.total || 0;
    if (["initiate", "done"].includes(p.status)) log(`${p.status} ${p.file}`);
    onProgress?.(p);
  };
  const load = (c, device) =>
    tf.pipeline("text-classification", c.id, {
      dtype: opts.dtype,
      device,
      revision: opts.localModelPath ? "main" : c.revision,
      progress_callback: progressCallback,
      ...(low ? { session_options: { enableCpuMemArena: false, enableMemPattern: false } } : {}),
    });

  const candidates = modelCandidates(opts, low);
  for (const [k, c] of candidates.entries()) {
    let device = firstDevice;
    log(`loading ${c.id}@${c.revision} on ${device}`);
    try {
      let classifier;
      try {
        classifier = await load(c, device);
      } catch (err) {
        if (device === "wasm") throw err;
        // WebGPU can be present but unusable (blocklisted adapter, driver issue): fall back.
        log(`WebGPU failed: ${err.message}`);
        device = "wasm";
        classifier = await load(c, device);
      }
      log(`model ready on ${device}`);
      return { classifier, device, sizes, low, model: c };
    } catch (err) {
      log(`could not load ${c.id}@${c.revision}: ${err.message}`);
      if (k === candidates.length - 1) throw err;
    }
  }
  throw new Error("no model to load");
}
