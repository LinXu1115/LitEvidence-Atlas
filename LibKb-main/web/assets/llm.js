/* ============================================================
   litkb · bring-your-own-model layer  (assets/llm.js)
   ------------------------------------------------------------
   Adds a *real* model behind the reading-room ASK tab, without a
   backend. Everything here runs in the browser:

     window.LLM        – config (localStorage) + OpenAI-compatible
                         streaming chat + a connection test.
     window.PDFLoader  – load a local PDF and pull its text (pdf.js,
                         loaded lazily from a CDN only when used).
     window.EvalLog    – a tiny human-rating log (localStorage) so you
                         can mark answers 👍/👎 and export them.

   Works with any OpenAI-compatible endpoint. Presets ship for
   DeepSeek and Qwen (DashScope "compatible-mode"). Your key is kept
   only in THIS browser (localStorage) and is sent straight to the
   provider you configure — never to litkb or anyone else.

   ⚠ Two honest caveats for a *public* deployment:
     1. CORS — many providers don't allow a web page to call their API
        directly. If a call fails with no HTTP status, that's almost
        always CORS. Fix: point Base URL at your own proxy
        (see deploy/cloudflare-worker-proxy.js).
     2. A key living in front-end JS is readable by anyone who can use
        the site. Fine for personal / local use; for a public site put
        the key in the proxy (provider = "My proxy") instead.
   ============================================================ */
(function () {
  "use strict";

  /* ---------------- storage keys ---------------- */
  var CFG_KEY = "litkb.llm.config.v1";
  var EVAL_KEY = "litkb.eval.log.v1";

  /* ---------------- provider presets ---------------- */
  // baseUrl is the OpenAI-compatible ROOT; we append /chat/completions.
  var PRESETS = {
    deepseek: { label: "DeepSeek",            baseUrl: "https://api.deepseek.com",                              model: "deepseek-chat", noKey: false },
    qwen:     { label: "Qwen · DashScope",    baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",     model: "qwen-plus",     noKey: false },
    custom:   { label: "OpenAI-compatible",   baseUrl: "",                                                      model: "",              noKey: false },
    proxy:    { label: "My proxy (no key)",   baseUrl: "",                                                      model: "deepseek-chat", noKey: true  }
  };

  var DEFAULTS = {
    provider: "deepseek",
    baseUrl: PRESETS.deepseek.baseUrl,
    apiKey: "",
    model: PRESETS.deepseek.model,
    temperature: 0.2,
    maxTokens: 1024,
    grounding: "strict",   // "strict" = answer only from the record; "loose" = may add clearly-marked background
    noKey: false           // true for proxy mode (no Authorization header sent)
  };

  /* ---------------- config get/set ---------------- */
  function getConfig() {
    try { return Object.assign({}, DEFAULTS, JSON.parse(localStorage.getItem(CFG_KEY) || "{}")); }
    catch (e) { return Object.assign({}, DEFAULTS); }
  }
  function setConfig(c) {
    try { localStorage.setItem(CFG_KEY, JSON.stringify(c)); } catch (e) {}
  }
  function clearConfig() {
    try { localStorage.removeItem(CFG_KEY); } catch (e) {}
  }
  function isConfigured() {
    var c = getConfig();
    return !!(c.baseUrl && c.model && (c.apiKey || c.noKey));
  }

  /* ---------------- url helper ---------------- */
  function completionsURL(base) {
    var b = String(base || "").trim().replace(/\/+$/, "");
    if (/\/chat\/completions$/.test(b)) return b;
    return b + "/chat/completions";
  }

  /* ---------------- error helpers ---------------- */
  function httpError(res, bodyText) {
    var msg = bodyText || "";
    try { var j = JSON.parse(bodyText); msg = (j.error && j.error.message) || j.message || bodyText; } catch (e) {}
    var err = new Error(msg || ("HTTP " + res.status));
    err.status = res.status;
    err.body = bodyText;
    return err;
  }

  // A friendly, actionable message (Chinese) for the UI.
  function describeError(err) {
    if (!err) return "未知错误。";
    var s = err.status;
    if (s === 401 || s === 403) return "密钥无效或没有权限(HTTP " + s + ")。请检查 API Key 是否正确、账户是否有余额/额度。";
    if (s === 404) return "找不到接口(HTTP 404)。请检查 Base URL 与 Model 名称是否正确。";
    if (s === 429) return "请求太频繁或额度已用尽(HTTP 429)。稍后再试,或检查配额。";
    if (s && s >= 500) return "服务端错误(HTTP " + s + ")。可能是厂商临时故障,稍后再试。";
    if (s) return "请求失败(HTTP " + s + "):" + (err.message || "");
    // No status → fetch threw → almost always CORS or no network.
    return "请求被浏览器拦截或网络不可达。多数厂商的 API 不允许网页直接调用(CORS)。" +
           "解决办法:把 Base URL 指向你自己的代理(见 deploy/cloudflare-worker-proxy.js),或在本机用代理。" +
           (err.message ? "(" + err.message + ")" : "");
  }

  /* ---------------- streaming chat (SSE) ---------------- */
  // Returns the full text. Calls onToken(delta, soFar) for each chunk.
  async function streamChat(url, headers, payload, onToken, signal) {
    var res;
    res = await fetch(url, { method: "POST", headers: headers, body: JSON.stringify(payload), signal: signal });
    if (!res.ok) {
      var t = "";
      try { t = await res.text(); } catch (e) {}
      throw httpError(res, t);
    }
    // Non-streaming fallback (provider ignored stream:true or returned plain JSON).
    if (!res.body || !res.body.getReader) {
      var data = await res.json();
      var full0 = pickContent(data);
      if (full0 && onToken) onToken(full0, full0);
      return full0;
    }

    var reader = res.body.getReader();
    var dec = new TextDecoder();
    var buf = "", full = "";
    while (true) {
      var step = await reader.read();
      if (step.done) break;
      buf += dec.decode(step.value, { stream: true });
      var idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        var line = buf.slice(0, idx); buf = buf.slice(idx + 1);
        line = line.replace(/\r$/, "").trim();
        if (!line || line.charAt(0) === ":") continue;          // comment / keep-alive
        if (line.indexOf("data:") !== 0) continue;
        var d = line.slice(5).trim();
        if (d === "[DONE]") return full;
        try {
          var j = JSON.parse(d);
          var ch = j.choices && j.choices[0];
          var delta = (ch && ((ch.delta && ch.delta.content) || (ch.message && ch.message.content))) || "";
          if (delta) { full += delta; if (onToken) onToken(delta, full); }
        } catch (e) { /* partial / non-JSON line — ignore */ }
      }
    }
    return full;
  }

  function pickContent(data) {
    try {
      var ch = data.choices && data.choices[0];
      return (ch && ((ch.message && ch.message.content) || ch.text)) || "";
    } catch (e) { return ""; }
  }

  /* ---------------- connection test (non-streaming) ---------------- */
  // Pass an override config (e.g. unsaved form values) to test before saving.
  async function test(override) {
    var cfg = Object.assign({}, getConfig(), override || {});
    var url = completionsURL(cfg.baseUrl);
    var headers = { "Content-Type": "application/json" };
    if (cfg.apiKey && !cfg.noKey) headers["Authorization"] = "Bearer " + cfg.apiKey;
    var payload = { model: cfg.model, messages: [{ role: "user", content: "Reply with the single word: OK" }], stream: false, max_tokens: 8, temperature: 0 };
    var res = await fetch(url, { method: "POST", headers: headers, body: JSON.stringify(payload) });
    if (!res.ok) {
      var t = ""; try { t = await res.text(); } catch (e) {}
      throw httpError(res, t);
    }
    var data = await res.json();
    return { ok: true, content: pickContent(data), model: data.model || cfg.model };
  }

  /* ---------------- the grounded system prompt ---------------- */
  function buildSystem(grounding) {
    var base =
      'You are MARGINALIA, the cited reading assistant inside "litkb", a literature knowledge base. ' +
      "You help a reader understand ONE record/document, given below.";
    var strict = "\n\nRULES:\n" +
      "1. Answer ONLY from the SOURCE TEXT and the CLAIMS listed below. Do not use outside knowledge.\n" +
      "2. If the source does not contain the answer, say plainly that this record's evidence doesn't cover it, then stop. Never speculate or invent citations.\n" +
      "3. Be concise and precise. Prefer locating/quoting the source over loose paraphrase when you state a finding.\n" +
      "4. When you assert a finding, point to where it came from in brackets — a section marker like [\u00a72.1] or a claim id like [C-3] — using the markers shown in the source.\n" +
      "5. Reply in the same language as the user's question.";
    var loose = "\n\nRULES:\n" +
      "1. Prefer the SOURCE TEXT and CLAIMS below. You MAY add widely-accepted background, but you MUST clearly mark anything not in the source as \"(outside this record)\".\n" +
      "2. If the source doesn't cover the core question, say so before adding any outside context. Never invent citations.\n" +
      "3. Be concise. Point to sections [\u00a7x] or claim ids [C-x] for anything taken from the source.\n" +
      "4. Reply in the same language as the user's question.";
    return base + (grounding === "loose" ? loose : strict);
  }

  function clip(s, n) {
    s = String(s == null ? "" : s);
    return s.length > n ? (s.slice(0, n) + "\n…[source truncated for length]…") : s;
  }

  // High-level entry the reader page uses. Streams a grounded answer.
  async function askArticle(opts) {
    var cfg = getConfig();
    var sys = buildSystem(cfg.grounding);
    var ctx =
      "SOURCE TITLE: " + (opts.sourceTitle || "(untitled record)") + "\n\n" +
      "=== SOURCE TEXT ===\n" + clip(opts.sourceText, 12000) + "\n\n" +
      "=== CLAIMS ON FILE (graded evidence) ===\n" + clip(opts.claimsDigest || "(none on file)", 3000);

    var messages = [{ role: "system", content: sys }, { role: "system", content: ctx }];
    if (opts.history && opts.history.length) messages = messages.concat(opts.history);
    messages.push({ role: "user", content: opts.question });

    var url = completionsURL(cfg.baseUrl);
    var headers = { "Content-Type": "application/json" };
    if (cfg.apiKey && !cfg.noKey) headers["Authorization"] = "Bearer " + cfg.apiKey;
    var payload = {
      model: cfg.model,
      messages: messages,
      stream: true,
      temperature: Number(cfg.temperature) || 0,
      max_tokens: Number(cfg.maxTokens) || 1024
    };
    return await streamChat(url, headers, payload, opts.onToken, opts.signal);
  }

  /* ---------------- generic completion (non-streaming) ----------------
     A plain request/response helper for pages that need a single answer
     (e.g. the Relations page). Reuses the saved BYO-model config.

       LLM.complete({
         messages: [{role, content}, ...],   // required
         json: true,                          // ask for a JSON object back
         temperature, maxTokens, signal
       })  ->  { content, json, model, raw }

     When `json:true`, we request response_format=json_object (supported by
     DeepSeek / OpenAI-compatible endpoints) and try to parse the reply;
     `result.json` is the parsed object (or null if parsing failed). We also
     defensively strip ```json fences before parsing.                       */
  function _extractJSON(text) {
    if (text == null) return null;
    var s = String(text).trim();
    // strip code fences if present
    s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
    try { return JSON.parse(s); } catch (e) {}
    // last resort: grab the outermost {...} or [...] block
    var first = s.search(/[\[{]/);
    var lastObj = s.lastIndexOf("}");
    var lastArr = s.lastIndexOf("]");
    var last = Math.max(lastObj, lastArr);
    if (first >= 0 && last > first) {
      try { return JSON.parse(s.slice(first, last + 1)); } catch (e) {}
    }
    return null;
  }

  async function complete(opts) {
    opts = opts || {};
    var cfg = getConfig();
    if (!isConfigured()) {
      var e = new Error("尚未配置模型。请先在 Settings 里填写 Base URL / Model / API Key。");
      e.status = 0;
      throw e;
    }
    var url = completionsURL(cfg.baseUrl);
    var headers = { "Content-Type": "application/json" };
    if (cfg.apiKey && !cfg.noKey) headers["Authorization"] = "Bearer " + cfg.apiKey;

    var payload = {
      model: cfg.model,
      messages: opts.messages || [],
      stream: false,
      temperature: (opts.temperature != null ? Number(opts.temperature) : (Number(cfg.temperature) || 0)),
      max_tokens: Number(opts.maxTokens) || Number(cfg.maxTokens) || 1536
    };
    if (opts.json) payload.response_format = { type: "json_object" };

    var res = await fetch(url, { method: "POST", headers: headers, body: JSON.stringify(payload), signal: opts.signal });
    if (!res.ok) {
      var t = ""; try { t = await res.text(); } catch (e2) {}
      throw httpError(res, t);
    }
    var data = await res.json();
    var content = pickContent(data);
    return {
      content: content,
      json: opts.json ? _extractJSON(content) : null,
      model: data.model || cfg.model,
      raw: data
    };
  }

  /* ============================================================
     PDF loader — pull text from a local PDF (pdf.js via CDN)
     ============================================================ */
  var PDFLoader = {
    _ready: null,
    _ver: "3.11.174",
    _ensure: function () {
      if (this._ready) return this._ready;
      var ver = this._ver;
      this._ready = new Promise(function (resolve, reject) {
        if (window.pdfjsLib) { resolve(window.pdfjsLib); return; }
        var s = document.createElement("script");
        s.src = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/" + ver + "/pdf.min.js";
        s.onload = function () {
          try {
            window.pdfjsLib.GlobalWorkerOptions.workerSrc =
              "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/" + ver + "/pdf.worker.min.js";
            resolve(window.pdfjsLib);
          } catch (e) { reject(e); }
        };
        s.onerror = function () { reject(new Error("无法加载 PDF 解析库(需要联网访问 cdnjs)。")); };
        document.head.appendChild(s);
      });
      return this._ready;
    },
    load: async function (file, onProgress) {
      var pdfjsLib = await this._ensure();
      var buf = await file.arrayBuffer();
      var pdf = await pdfjsLib.getDocument({ data: buf }).promise;
      var pages = [];
      for (var i = 1; i <= pdf.numPages; i++) {
        var page = await pdf.getPage(i);
        var tc = await page.getTextContent();
        var text = tc.items.map(function (it) { return it.str; }).join(" ").replace(/\s+/g, " ").trim();
        pages.push({ n: i, text: text });
        if (onProgress) onProgress(i, pdf.numPages);
      }
      var title = (file.name || "PDF").replace(/\.pdf$/i, "");
      var joined = pages.map(function (p) { return "[p." + p.n + "] " + p.text; }).join("\n\n");
      return { title: title, pages: pages, text: joined };
    }
  };

  /* ============================================================
     EvalLog — lightweight human rating of answers (localStorage)
     ============================================================ */
  var EvalLog = {
    all: function () { try { return JSON.parse(localStorage.getItem(EVAL_KEY) || "[]"); } catch (e) { return []; } },
    add: function (entry) {
      var a = this.all();
      a.push(Object.assign({ ts: new Date().toISOString() }, entry));
      try { localStorage.setItem(EVAL_KEY, JSON.stringify(a)); } catch (e) {}
      return a.length - 1; // index, so callers can update in place
    },
    update: function (i, patch) {
      var a = this.all();
      if (a[i]) { a[i] = Object.assign({}, a[i], patch); try { localStorage.setItem(EVAL_KEY, JSON.stringify(a)); } catch (e) {} }
    },
    clear: function () { try { localStorage.removeItem(EVAL_KEY); } catch (e) {} },
    exportJSONL: function () { return this.all().map(function (o) { return JSON.stringify(o); }).join("\n"); }
  };

  /* ---------------- expose ---------------- */
  window.LLM = {
    PRESETS: PRESETS,
    DEFAULTS: DEFAULTS,
    getConfig: getConfig,
    setConfig: setConfig,
    clearConfig: clearConfig,
    isConfigured: isConfigured,
    completionsURL: completionsURL,
    describeError: describeError,
    test: test,
    complete: complete,
    askArticle: askArticle
  };
  window.PDFLoader = PDFLoader;
  window.EvalLog = EvalLog;
})();
