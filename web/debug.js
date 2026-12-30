/* The ?debug log: timestamped lines in a box in the widget. Every line is also saved, so that
 * after a crash and reload the box first shows where the previous run stopped. */

const STORAGE_KEY = "triage-widget-debug";
const LINES_SAVED = 60;
const PREVIOUS_LINES_SHOWN = 20;
const IDLE_SECONDS = 15; // ticks after the model is ready: a crash while idle shows when it came

/**
 * @typedef {import("./model.js").Log} Log
 * @typedef {Pick<Storage, "getItem" | "setItem">} LineStore
 */

/**
 * A log that writes into `box`, each line with the seconds since start and, where the
 * browser reports it, the JS heap. Storage that is blocked or full only costs the history.
 * @param {{ textContent: string | null }} box
 * @param {LineStore} [storage] localStorage when left out
 * @returns {Log}
 */
export function createDebugLog(box, storage) {
  /** @type {string[]} */
  let previous = [];
  try {
    previous = JSON.parse((storage ?? localStorage).getItem(STORAGE_KEY) ?? "[]");
  } catch {}
  /** @type {string[]} */
  const lines = [];
  const t0 = performance.now();
  const show = () => {
    const before = previous.length
      ? ["previous run stopped after:", ...previous.slice(-PREVIOUS_LINES_SHOWN), "", "this run:"]
      : [];
    box.textContent = [...before, ...lines].join("\n");
  };
  /** @type {Log} */
  const log = (msg) => {
    const memory = /** @type {{ memory?: { usedJSHeapSize: number } }} */ (performance).memory;
    const heap = memory ? ` · heap ${(memory.usedJSHeapSize / 1e6).toFixed(0)} MB` : "";
    lines.push(`${((performance.now() - t0) / 1000).toFixed(1)}s ${msg}${heap}`);
    try {
      (storage ?? localStorage).setItem(STORAGE_KEY, JSON.stringify(lines.slice(-LINES_SAVED)));
    } catch {}
    show();
  };
  show();
  return log;
}

/**
 * Show the log in `box`, starting with the device, the switches in the URL and, from then
 * on, errors and the page's lifecycle events.
 * @param {HTMLElement} box
 * @param {object} switches the support switches read from the URL
 * @returns {Log}
 */
export function startDebugLog(box, switches) {
  const log = createDebugLog(box);
  box.hidden = false;
  log(`start: ${navigator.userAgent}`);
  log(
    `isolated ${self.crossOriginIsolated}, cores ${navigator.hardwareConcurrency}, memory ${navigator.deviceMemory ?? "?"} GB, switches ${JSON.stringify(switches)}`,
  );
  addEventListener("error", (e) => log(`error: ${e.message}`));
  addEventListener("unhandledrejection", (e) => log(`unhandled: ${e.reason?.message ?? e.reason}`));
  addEventListener("pagehide", () => log("pagehide"));
  document.addEventListener("visibilitychange", () => log(`visibility ${document.visibilityState}`));
  return log;
}

/**
 * One line a second for a while, so that a tab that dies after the model loaded shows when.
 * @param {Log} log
 * @param {number} [seconds]
 */
export function logIdleSeconds(log, seconds = IDLE_SECONDS) {
  let n = 0;
  const tick = setInterval(() => {
    log(`idle ${++n}s`);
    if (n === seconds) clearInterval(tick);
  }, 1000);
}
