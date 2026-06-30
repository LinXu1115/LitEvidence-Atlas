(function () {
  const oldDATA = window.DATA || {};
  let papers = [];
  let claims = [];

  async function apiGet(url) {
    try {
      const auth = await import("/auth-guard.js");
      if (auth.authFetch) {
        const r = await auth.authFetch(url);
        if (!r.ok) throw new Error(`${url} ${r.status}`);
        return await r.json();
      }
    } catch (_) {
      // fallback to normal fetch
    }

    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} ${r.status}`);
    return await r.json();
  }

  function arr(x) {
    if (Array.isArray(x)) return x;
    if (Array.isArray(x.items)) return x.items;
    if (Array.isArray(x.documents)) return x.documents;
    if (Array.isArray(x.data)) return x.data;
    if (Array.isArray(x.results)) return x.results;
    return [];
  }

  function normPaper(d, i) {
    const id = d.id ?? d.document_id ?? i + 1;

    return {
      id,
      call: d.call || d.call_no || `PDF ${String(id).padStart(3, "0")}`,
      title: d.title || "Untitled",
      authors: d.authors || [],
      year: Number(d.year || d.publication_year || 2026),
      venue: d.venue || d.source || "",
      doi: d.doi || "",
      abstract: d.abstract || d.summary || "",
      summary: d.summary || d.abstract || "",
      keywords: d.keywords || [],
      axis: d.axis || "mechanical",
      method: d.method || d.approach || "unknown",
      oa: Boolean(d.oa || d.open_access),
      has_dataset: Boolean(d.has_dataset || d.dataset),
      cited_by: Number(d.cited_by || d.citations || 0),
      tier_mix: d.tier_mix || { t1: 0, t2: 1, t3: 0 },
      pdf_url: d.pdf_url || `/api/document/${id}/pdf`,
      pdf_available: d.pdf_available !== false
    };
  }

  function normClaim(c, i) {
    return {
      claim_id: c.claim_id || c.id || `C${i + 1}`,
      statement: c.statement || "",
      subject: c.subject || "",
      outcome: c.outcome || "",
      direction: c.direction || "",
      direction_raw: c.direction_raw || null,
      axis: c.axis || "mechanical",
      aggregate_tier: c.aggregate_tier || c.tier || "t2",
      conflicted: Boolean(c.conflicted),
      // EvidenceNet 证据类型信号:关系页用它区分机制性 / 描述性(方法定义类)claim。
      evidence_kinds: Array.isArray(c.evidence_kinds) ? c.evidence_kinds : [],
      mechanistic: (typeof c.mechanistic === "boolean") ? c.mechanistic : null,
      evidence: c.evidence || c.evidence_links || []
    };
  }

  window.DATA = {
    ...oldDATA,

    async load() {
      const docsJson = await apiGet("/api/documents");
      papers = arr(docsJson).map(normPaper);

      try {
        const claimsJson = await apiGet("/api/claims");
        claims = arr(claimsJson).map(normClaim);
      } catch (_) {
        claims = [];
      }

      console.log("[litkb] loaded from API:", papers.length, "papers,", claims.length, "claims");
      return true;
    },

    papers() {
      return papers;
    },

    claims() {
      return claims;
    },

    paper(id) {
      return papers.find(p => String(p.id) === String(id));
    },

    claimsFor(id) {
      return claims.filter(c =>
        (c.evidence || []).some(e => String(e.document_id) === String(id))
      );
    }
  };
})();