/* ============================================================
   litkb · shared client helpers
   Domain-agnostic UI plumbing. All literature content lives in
   data/*.js (window.PAPERS / window.CLAIMS / window.GLOSSARY),
   which mirror the shape of a `litkb export` snapshot so the
   demo set can be swapped for a real one without touching pages.
   ============================================================ */

/* The one place to rename the room. */
window.SITE = {
  name: "litkb",
  tagline: "DOMAIN-NEUTRAL EVIDENCE ATLAS",
  // edition stamp shown in footers; bump when you re-export data
  edition: "DEMO SNAPSHOT · w27",
};

/* ---- tiny DOM helpers ---- */
const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const param = (k, d = null) => new URLSearchParams(location.search).get(k) ?? d;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* ---- toast ---- */
(function () {
  const t = document.createElement("div");
  t.id = "toast"; t.setAttribute("role", "status");
  document.addEventListener("DOMContentLoaded", () => document.body.appendChild(t));
  let timer;
  window.toast = (m) => {
    if (!t.isConnected) document.body.appendChild(t);
    t.textContent = m; t.classList.add("show");
    clearTimeout(timer); timer = setTimeout(() => t.classList.remove("show"), 3200);
  };
})();

/* ---- lamplight (dark) mode: press L, or the nav toggle ---- */
function toggleLamp() {
  const on = document.body.classList.toggle("lamplight");
  try { localStorage.setItem("lamplight", on ? "1" : "0"); } catch (e) {}
  toast(on ? "🕯️ After-hours mode." : "☀️ Reading room reopened.");
  return on;
}
(function () {
  try { if (localStorage.getItem("lamplight") === "1") document.documentElement.classList.add("lamplight"); } catch (e) {}
  document.addEventListener("DOMContentLoaded", () => {
    // move the early class from <html> onto <body> where tokens live
    if (document.documentElement.classList.contains("lamplight")) {
      document.documentElement.classList.remove("lamplight");
      document.body.classList.add("lamplight");
    }
    $$(".lamp-toggle").forEach((b) => b.addEventListener("click", toggleLamp));
  });
  addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key.toLowerCase() === "l") toggleLamp();
  });
})();

/* ---- scroll-reveal ---- */
document.addEventListener("DOMContentLoaded", () => {
  const io = new IntersectionObserver(
    (es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }),
    { threshold: 0.12 }
  );
  $$(".reveal").forEach((el) => io.observe(el));
});

/* ============================================================
   data accessors (API first, static globals only as a local fallback)
   ============================================================ */
const DATA = {
  _loaded: false,
  load: async (force = false) => {
    if (DATA._loaded && !force) return;
    const apiFetch = window.authFetch || window.fetch.bind(window);
    try {
      const [docsResp, claimsResp] = await Promise.all([
        apiFetch("/api/documents?limit=500"),
        apiFetch("/api/claims?limit=3000"),
      ]);
      if (docsResp.ok) window.PAPERS = await docsResp.json();
      if (claimsResp.ok) window.CLAIMS = await claimsResp.json();
    } catch (e) {
      console.warn("API data load failed, using static fallback.", e);
    } finally {
      DATA._loaded = true;
    }
  },
  papers: () => window.PAPERS || [],
  claims: () => window.CLAIMS || [],
  glossary: () => window.GLOSSARY || {},
  paper: (id) => (window.PAPERS || []).find((p) => String(p.id) === String(id)) || null,
  claimsFor: (docId) =>
    (window.CLAIMS || []).filter((c) => (c.evidence || []).some((e) => String(e.document_id) === String(docId))),
  claim: (cid) => (window.CLAIMS || []).find((c) => String(c.claim_id) === String(cid)) || null,
};

/* ---- evidence tier helpers ----
   litkb tiers are domain-defined; this demo uses T1 (strongest) >
   T2 > T3 with an explicit "unscored" state. */
function compactTier(t) {
  const raw = String(t || "").trim();
  const s = raw.toLowerCase();
  if (!raw) return "未评";
  if (s.includes("853")) return "853";
  if (/^(t|l)?1\b/.test(s) || s.includes("high") || raw.includes("高") || raw.includes("强")) return "强";
  if (/^(t|l)?2\b/.test(s) || s.includes("medium") || raw.includes("中")) return "中";
  if (/^(t|l)?3\b/.test(s) || s.includes("low") || raw.includes("低") || raw.includes("弱")) return "弱";
  return raw.length <= 2 ? raw.toUpperCase() : "证据";
}
const TIER = {
  label: compactTier,
  cls:   (t) => {
    const lab = compactTier(t);
    if (lab === "强") return "t1";
    if (lab === "中") return "t2";
    if (lab === "弱") return "t3";
    if (lab === "853") return "v853";
    return lab === "未评" ? "unscored" : "scored";
  },
  rank:  (t) => {
    const lab = compactTier(t);
    if (lab === "强") return 3;
    if (lab === "中") return 2;
    if (lab === "弱" || lab === "853" || lab === "证据") return 1;
    const s = String(t || "").toLowerCase();
    const m = s.match(/^[a-z]+(\d+)$/);
    if (m) return 100 - Number(m[1]);
    return s ? 1 : 0;
  },
  order: (mix) => Object.keys(mix || {})
    .filter((k) => Number(mix[k]) > 0)
    .sort((a, b) => TIER.rank(b) - TIER.rank(a) || a.localeCompare(b)),
};

/* claim-type glyph from mechanism axis */
function ctypeGlyph(axis) {
  const a = (axis || "").toLowerCase();
  if (a.includes("therm")) return ["≈", "outcome"];
  if (a.includes("coupl")) return ["⊕", "coupled"];
  return ["⊥", "mechanical"];
}

/* ---- citation formatters (generated from record data) ---- */
function authorsToList(a) {
  if (Array.isArray(a)) return a;
  return String(a || "").split(/;|\band\b/).map((s) => s.trim()).filter(Boolean);
}
function lastNameFirst(name) {
  const parts = name.trim().split(/\s+/);
  if (parts.length === 1) return parts[0];
  return parts[parts.length - 1] + ", " + parts.slice(0, -1).map((x) => x[0] + ".").join(" ");
}
function citeFormats(p) {
  const authors = authorsToList(p.authors);
  const key = (authors[0] || "Anon").split(/\s+/).pop().toLowerCase() + (p.year || "");
  const bibtex =
`@article{${key},
  title   = {${p.title}},
  author  = {${authors.join(" and ")}},
  journal = {${p.venue || ""}},
  year    = {${p.year || ""}},${p.doi ? `\n  doi     = {${p.doi}},` : ""}
}`;
  const apaAuthors = authors.map(lastNameFirst).join(", & ");
  const apa = `${apaAuthors} (${p.year || "n.d."}). ${p.title}. ${p.venue || ""}.${p.doi ? ` https://doi.org/${p.doi}` : ""}`;
  const mlaFirst = authors[0] ? lastNameFirst(authors[0]) : "Anon";
  const mla = `${mlaFirst}${authors.length > 1 ? ", et al" : ""}. "${p.title}." ${p.venue || ""}, ${p.year || ""}.`;
  return { bibtex, apa, mla };
}

/* count-up animation for big numbers (used on record metrics) */
function countUp(el) {
  const target = +el.dataset.count || 0, t0 = performance.now(), dur = 900;
  function tick(now) {
    const k = Math.min(1, (now - t0) / dur);
    el.textContent = Math.round(target * (1 - Math.pow(1 - k, 3)));
    if (k < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
