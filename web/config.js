/* The label set in plain words, the widget's options and the support switches in the page URL. */

export const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1/dist/transformers.min.js";
// The plain CPU build of the ONNX Runtime that transformers.js 4.3.1 bundles (same version), without
// the WebGPU glue: half the download, and WebKit 26 does not keep compiling it after inference
// until iOS kills the tab, as it does the bundled build (microsoft/onnxruntime#26827).
export const ORT_WASM_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded";

export const OUT_OF_SCOPE = "out_of_scope";

/** Tone is read off the same model: the probability it puts on a complaint or on praise. */
export const TONE_LABELS = { negative: "Upset customer", positive: "Happy customer" };

/** @type {Record<string, string>} intent -> department, as in the Bitext data (data.DEPARTMENTS) */
export const DEPARTMENTS = {
  create_account: "ACCOUNT",
  delete_account: "ACCOUNT",
  edit_account: "ACCOUNT",
  recover_password: "ACCOUNT",
  registration_problems: "ACCOUNT",
  switch_account: "ACCOUNT",
  check_cancellation_fee: "CANCEL",
  contact_customer_service: "CONTACT",
  contact_human_agent: "CONTACT",
  delivery_options: "DELIVERY",
  delivery_period: "DELIVERY",
  complaint: "FEEDBACK",
  review: "FEEDBACK",
  check_invoice: "INVOICE",
  get_invoice: "INVOICE",
  cancel_order: "ORDER",
  change_order: "ORDER",
  place_order: "ORDER",
  track_order: "ORDER",
  check_payment_methods: "PAYMENT",
  payment_issue: "PAYMENT",
  check_refund_policy: "REFUND",
  get_refund: "REFUND",
  track_refund: "REFUND",
  change_shipping_address: "SHIPPING",
  set_up_shipping_address: "SHIPPING",
  newsletter_subscription: "SUBSCRIPTION",
};

/** @type {Record<string, string>} what the visitor reads for each department */
export const DEPARTMENT_NAMES = {
  ACCOUNT: "Accounts",
  CANCEL: "Cancellations",
  CONTACT: "Contact",
  DELIVERY: "Delivery",
  FEEDBACK: "Feedback",
  INVOICE: "Invoices",
  ORDER: "Orders",
  PAYMENT: "Payments",
  REFUND: "Refunds",
  SHIPPING: "Shipping",
  SUBSCRIPTION: "Newsletter",
};

/** @type {Record<string, string>} the 27 requests and out_of_scope in plain words */
export const LABELS = {
  create_account: "Wants to open an account",
  delete_account: "Wants to delete their account",
  edit_account: "Wants to change account details",
  recover_password: "Cannot log in, needs a password reset",
  registration_problems: "Problem while signing up",
  switch_account: "Wants to switch account type",
  check_cancellation_fee: "Asks about cancellation fees",
  contact_customer_service: "Asks how to reach support",
  contact_human_agent: "Wants a human agent",
  delivery_options: "Asks about delivery options",
  delivery_period: "Asks how long delivery takes",
  complaint: "Complaint",
  review: "Wants to leave a review",
  check_invoice: "Question about an invoice",
  get_invoice: "Needs an invoice",
  cancel_order: "Wants to cancel an order",
  change_order: "Wants to change an order",
  place_order: "Wants to place an order",
  track_order: "Where is my order",
  check_payment_methods: "Asks about payment methods",
  payment_issue: "Payment failed",
  check_refund_policy: "Asks about the refund policy",
  get_refund: "Wants a refund",
  track_refund: "Where is my refund",
  change_shipping_address: "Change the shipping address",
  set_up_shipping_address: "Add a shipping address",
  newsletter_subscription: "Newsletter subscription",
  [OUT_OF_SCOPE]: "Unrelated, not a support request",
};

/**
 * The options of createTriageWidget; every one can be overridden, none is required.
 * @typedef {typeof DEFAULTS} TriageOptions
 * @typedef {{ from: string, text: string }} SampleMessage
 */

export const DEFAULTS = {
  modelId: "balticml/mmbert-small-support-triage",
  revision: "v1.3.0", // a tag on the Hub: the browser cache is keyed by URL, so updates must change it
  extraLightModelId: "balticml/mmbert-small-support-triage-extra-light", // the model in low-memory mode
  extraLightRevision: "v1.0.0",
  fallbackRevision: "v1.2.0", // the last tag with the full tokenizer, used when a newer one is missing
  extraLightNote:
    "Lighter version for this device: 12 layers, 47 MB, 91.9% right on our hand-written test messages (the full model on a computer: 96.9%).",
  transformersUrl: TRANSFORMERS_URL,
  ortWasmUrl: ORT_WASM_URL, // without the extension: .mjs and .wasm
  /** @type {"plain" | "bundled"} ONNX Runtime build when the model runs on WASM */
  wasmBuild: "plain",
  dtype: "q8",
  /** @type {"auto" | "webgpu" | "wasm"} */
  device: "auto",
  /** @type {boolean | "auto"} the extra-light model, one WASM thread, no ORT memory arena; "auto": phones and tablets */
  lowMemory: "auto",
  /** @type {boolean | "auto"} keep model files in Cache Storage; "auto": not on iOS (see loadClassifier) */
  cache: "auto",
  /** @type {number | null} WASM threads; null: 1 in low-memory mode, else ONNX Runtime's default */
  threads: null,
  /** @type {"full" | "extra-light" | null} force one model; null: by device */
  model: null,
  debug: false, // a timestamped log in the widget, kept in localStorage across a crash and reload
  urlOptions: true, // read the support switches (see readUrlOptions) from the page URL
  topK: 3, // classes shown under the compose box: the best one plus two alternatives
  toneThreshold: 0.2, // complaint / praise probability that flags the tone of another request
  minScore: 0.5, // below this the widget says it is not sure instead of naming a department
  debounceMs: 200,
  maxChars: 600,
  mapUrl: "./map.json", // request types placed in 2D (intent_map.py); relative to the widget
  explainMs: 600, // typing pause before the words are weighed
  explainWords: 40, // longer messages are not weighed word by word
  explainFloor: 0.1, // a word must move the top probability this much to get the full tint
  mapLinks: 3, // request types linked to the dot on the map: the best ones above 10%
  staggerMs: 70, // delay between inbox rows while sorting, so the visitor sees it happen
  /** @type {string | null} e.g. "/artifacts/" to load an unpublished export during development */
  localModelPath: null,
  /** @type {SampleMessage[]} the inbox */
  messages: [
    {
      from: "Anna Kowalska",
      text: "Dzień dobry, w zeszły wtorek zamówiłam czajnik (nr 48213) i do dziś nie dostałam żadnej informacji o wysyłce. Czy mogą Państwo sprawdzić, co się dzieje? Pozdrawiam",
    },
    {
      from: "Jonas Weber",
      text: "Hallo, ich habe gestern versehentlich zwei Paar Laufschuhe bestellt (Bestellung ORD-77102). Bitte stornieren Sie eins davon, bevor es verschickt wird. Danke!",
    },
    {
      from: "Claire Dubois",
      text: "Bonjour, je n'arrive plus à me connecter à mon compte, le lien de réinitialisation du mot de passe ne m'arrive jamais. Pouvez-vous m'aider ? Merci d'avance",
    },
    {
      from: "Marta Ruiz",
      text: "Hola, me gustaría recibir la factura del pedido 55910 para la contabilidad de mi empresa. Un saludo, Marta",
    },
    {
      from: "Tom Baker",
      text: "hi, returned the headphones 3 weeks ago and still no money back on my card. order #90412. what's going on??",
    },
    {
      from: "Luca Ferrari",
      text: "Buongiorno, il divano è arrivato con un bracciolo graffiato e la scatola mezza aperta. Non è accettabile per il prezzo che ho pagato. Aspetto una risposta.",
    },
    {
      from: "Petra Novák",
      text: "Dobrý den, chtěla bych změnit doručovací adresu u objednávky 61277, stěhuji se příští týden. Nová adresa je v Brně. Děkuji",
    },
    {
      from: "Newsletter Weekly",
      text: "Ten tricks to get more done before lunch, this week's top stories, and the recipe everyone is talking about. Read on!",
    },
  ],
  composePlaceholder: "Write to the shop, in any of the ten languages",
};

/**
 * The support switches in a query string, only the valid ones present:
 * ?debug, ?device=webgpu|wasm, ?model=full|extra-light, ?cache=0|1, ?threads=1..8,
 * ?wasm=plain|bundled.
 * @param {string} search e.g. `location.search`
 * @returns {Partial<TriageOptions>}
 */
export function readUrlOptions(search) {
  const q = new URLSearchParams(search);
  /** @type {Partial<TriageOptions>} */
  const out = {};
  if (q.has("debug")) out.debug = true;
  const device = q.get("device");
  if (device === "webgpu" || device === "wasm") out.device = device;
  const model = q.get("model");
  if (model === "full" || model === "extra-light") out.model = model;
  if (["0", "1"].includes(q.get("cache"))) out.cache = q.get("cache") === "1";
  if (/^[1-8]$/.test(q.get("threads") ?? "")) out.threads = Number(q.get("threads"));
  const wasm = q.get("wasm");
  if (wasm === "plain" || wasm === "bundled") out.wasmBuild = wasm;
  return out;
}
