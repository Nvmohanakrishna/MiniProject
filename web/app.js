(() => {
  "use strict";

  const SESSION_KEY = "idr_logged_in_user";
  const NODE_COLORS = {
    blue: "#2563eb",
    red: "#e11d48",
    green: "#16a34a",
    purple: "#9333ea",
  };

  const state = {
    selectedDrug: null,
    displayDrugName: "",
    lastDrugResponse: null,
    lastCounterfactual: null,
    currentKg: null,
    kgZoom: 1,
    kgPanX: 0,
    kgPanY: 0,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
  };

  const el = (id) => document.getElementById(id);

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function titleCase(str) {
    const s = String(str ?? "").trim();
    return s ? s.charAt(0).toUpperCase() + s.slice(1) : "";
  }

  function shortLabel(str, maxLen = 22) {
    const s = String(str ?? "").trim();
    return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
  }

  function wrapLines(text, maxChars = 16, maxLines = 2) {
    const words = String(text ?? "").trim().split(/\s+/);
    const lines = [];
    let current = "";
    for (const w of words) {
      if (!current) {
        current = w;
      } else if (current.length + 1 + w.length <= maxChars) {
        current += ` ${w}`;
      } else {
        lines.push(current);
        current = w;
        if (lines.length === maxLines - 1) break;
      }
    }
    if (lines.length < maxLines && current) lines.push(current);
    return lines;
  }

  function debounce(fn, ms = 210) {
    let timer = null;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), ms);
    };
  }

  async function apiJson(url, options) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      const err = new Error(data.error || `Request failed (${res.status})`);
      err.payload = data;
      throw err;
    }
    return data;
  }

  function evidenceBadge(level) {
    const lv = String(level || "").toLowerCase();
    if (lv.startsWith("high")) return `<span class="pill-badge pill-green">${escapeHtml(level)}</span>`;
    if (lv.startsWith("med")) return `<span class="pill-badge pill-amber">${escapeHtml(level)}</span>`;
    return `<span class="pill-badge pill-slate">${escapeHtml(level || "Low")}</span>`;
  }

  // ---------- Show ONLY ONE Big Dashboard Step at a Time ----------
  function showOnlyStep(stepId) {
    ["step-login", "step-drug", "step-result", "step-kg", "step-gnn", "step-xai", "step-safety", "step-top20"].forEach((id) => {
      el(id).classList.toggle("hidden", id !== stepId);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function updateHeaderUser(user) {
    if (!user) {
      el("header-user").classList.add("hidden");
      return;
    }
    const displayName = user.name || user.email.split("@")[0];
    const initials = displayName
      .split(/[\s._-]+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((p) => p[0].toUpperCase())
      .join("") || "U";
    el("user-name").textContent = displayName;
    el("user-avatar").textContent = initials;
    el("header-user").classList.remove("hidden");
  }

  function loadSavedUser() {
    try {
      const raw = localStorage.getItem(SESSION_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function initLogin() {
    const pwdInput = el("login-password");
    const pwdToggle = el("btn-toggle-pwd");
    const errBox = el("login-error");

    pwdToggle.addEventListener("click", () => {
      const showing = pwdInput.type === "text";
      pwdInput.type = showing ? "password" : "text";
      pwdToggle.textContent = showing ? "Show" : "Hide";
    });

    el("btn-fill-demo").addEventListener("click", () => {
      el("login-email").value = "researcher@aimedcare.local";
      pwdInput.value = "demo1234";
      errBox.classList.add("hidden");
    });

    el("login-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const email = el("login-email").value.trim();
      const password = pwdInput.value;
      if (!email || !password) {
        errBox.textContent = "Please enter both username/email and password.";
        errBox.classList.remove("hidden");
        return;
      }
      const rawName = email.includes("@") ? email.split("@")[0] : email;
      const user = {
        name: titleCase(rawName.replace(/[._-]+/g, " ")),
        email,
      };
      if (el("login-remember").checked) {
        try {
          localStorage.setItem(SESSION_KEY, JSON.stringify(user));
        } catch {
          // ignore
        }
      }
      pwdInput.value = "";
      errBox.classList.add("hidden");
      updateHeaderUser(user);
      showOnlyStep("step-drug");
      setTimeout(() => el("drug-search-input").focus(), 60);
    });

    el("btn-logout").addEventListener("click", () => {
      try {
        localStorage.removeItem(SESSION_KEY);
      } catch {
        // ignore
      }
      resetAll();
      updateHeaderUser(null);
      showOnlyStep("step-login");
      setTimeout(() => el("login-email").focus(), 60);
    });

    const saved = loadSavedUser();
    if (saved && saved.email) {
      updateHeaderUser(saved);
      showOnlyStep("step-drug");
      setTimeout(() => el("drug-search-input").focus(), 60);
    } else {
      updateHeaderUser(null);
      showOnlyStep("step-login");
    }
  }

  // ---------- Autocomplete ----------
  function renderSuggestions(box, items, onPick, metaFn) {
    if (!items.length) {
      box.innerHTML = `<div class="suggestion-item"><span>No matching drug in PrimeKG</span></div>`;
      box.classList.remove("hidden");
      return;
    }
    box.innerHTML = items
      .map(
        (item, i) => `<button type="button" class="suggestion-item" data-i="${i}">
          <span>${escapeHtml(titleCase(item.name))}</span>
          <span class="suggestion-meta">${escapeHtml(metaFn(item))}</span>
        </button>`
      )
      .join("");
    box.classList.remove("hidden");
    box.querySelectorAll("button[data-i]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const picked = items[Number(btn.dataset.i)];
        box.classList.add("hidden");
        onPick(picked);
      });
    });
  }

  function resetAll() {
    state.selectedDrug = null;
    state.displayDrugName = "";
    state.currentKg = null;
    el("drug-search-input").value = "";
    el("drug-error").classList.add("hidden");
    el("drug-suggestions").classList.add("hidden");
  }

  // ---------- Predict One Drug -> Multiple Diseases ----------
  async function predictForDrug(drugObj = null) {
    const errBox = el("drug-error");
    errBox.classList.add("hidden");
    el("drug-suggestions").classList.add("hidden");

    const drugName = (drugObj?.name || el("drug-search-input").value || "").trim();
    const drugIndex = drugObj?.node_index ?? state.selectedDrug?.node_index ?? null;
    const topK = Number(el("top-k-select").value || 10);

    if (drugIndex === null && !drugName) {
      errBox.textContent = "Please enter a drug name.";
      errBox.classList.remove("hidden");
      return;
    }

    const btn = el("btn-predict");
    const btnText = el("btn-predict-text");
    btn.disabled = true;
    btnText.textContent = "Predicting...";

    try {
      const data = await apiJson("/api/predict-drug", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          drug_index: drugIndex,
          drug_name: drugName,
          top_k: topK,
        }),
      });

      state.selectedDrug = {
        node_index: data.drug_info.node_index,
        name: data.drug_info.drug_name,
      };
      state.displayDrugName = titleCase(drugName || data.drug_info.drug_name);
      state.lastDrugResponse = data;
      state.lastCounterfactual = null;
      state.currentKg = data.star_graph || null;

      el("drug-search-input").value = state.displayDrugName;
      el("result-drug-title").textContent = state.displayDrugName;
      el("result-drug-name").textContent = `${state.displayDrugName} (${titleCase(data.drug_info.drug_name)})`;
      el("result-drug-meta").textContent = `Known Use: ${titleCase(data.drug_info.known_use || "Unavailable in dataset")} • Category: ${data.drug_info.drug_category || "Unavailable in dataset"}`;

      // Target Diversity & Hub-Protein Quality Analysis banner
      const div = data.target_diversity;
      const divBanner = el("diversity-banner");
      if (div && div.summary) {
        divBanner.textContent = div.summary;
        divBanner.className = `diversity-banner${div.over_reliance_warning ? " warn" : ""}`;
      } else {
        divBanner.className = "diversity-banner hidden";
      }

      const noveltyPill = (d) => {
        const lbl = d.novelty_label || d.known_kg_status || "New Model Candidate";
        const cls = lbl.includes("Known")
          ? "novelty-known"
          : lbl.includes("Previously") || lbl.includes("Off-Label")
          ? "novelty-off"
          : lbl.includes("Contra")
          ? "novelty-bad"
          : "novelty-new";
        return `<span class="pill-badge ${cls}">${escapeHtml(lbl)}</span>`;
      };

      const uncSpan = (d) => {
        const ul = String(d.uncertainty_level || "Low Uncertainty");
        const cls = ul.startsWith("Low") ? "unc-low" : ul.startsWith("Mod") ? "unc-med" : "unc-high";
        return `<span class="${cls}">${escapeHtml(ul.replace(" Uncertainty", ""))}</span><br/><span class="nd-meta">${Number(d.model_agreement_pct ?? 100).toFixed(0)}% agree</span>`;
      };

      const diseases = data.top_diseases || [];
      el("result-tbody").innerHTML = diseases
        .map(
          (d, i) => `<tr data-dis-idx="${d.disease_index}" data-i="${i}">
            <td><strong>#${d.rank}</strong></td>
            <td><strong>${escapeHtml(titleCase(d.disease_name))}</strong></td>
            <td><strong>${Number(d.probability_percent).toFixed(2)}%</strong><br/><span class="nd-meta">${escapeHtml(d.evidence_level)}</span></td>
            <td>${noveltyPill(d)}</td>
            <td>${uncSpan(d)}</td>
            <td class="cell-center"><span class="priority-pill">${Number(d.research_priority_score ?? 0).toFixed(1)}</span></td>
            <td class="meta-mono">${escapeHtml((d.target_proteins || []).slice(0, 3).join(", "))}</td>
            <td>${escapeHtml(shortLabel(titleCase(d.pathway || "Unavailable in dataset"), 24))}</td>
          </tr>`
        )
        .join("");

      const tbody = el("result-tbody");
      tbody.querySelectorAll("tr[data-dis-idx]").forEach((tr) => {
        tr.addEventListener("click", () => {
          tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("active-row"));
          tr.classList.add("active-row");
          openCounterfactualDrawer(data.drug_info.node_index, Number(tr.dataset.disIdx));
        });
      });

      el("xai-cf-drawer").classList.add("hidden");
      showOnlyStep("step-result");
      if (diseases[0]) {
        tbody.querySelector("tr")?.classList.add("active-row");
        openCounterfactualDrawer(data.drug_info.node_index, diseases[0].disease_index);
      }
    } catch (err) {
      errBox.textContent = err.message || "Drug not found in PrimeKG.";
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btnText.textContent = "Predict Possible Diseases →";
    }
  }

  // ---------- Innovative XAI + Counterfactual Sensitivity & Report ----------
  async function openCounterfactualDrawer(drugIdx, diseaseIdx) {
    const drawer = el("xai-cf-drawer");
    drawer.classList.remove("hidden");
    el("xai-cf-title").textContent = `${state.displayDrugName} → Loading...`;
    el("xai-cf-summary").textContent = "Computing real feature-perturbation counterfactual analysis...";
    el("xai-cf-bars").innerHTML = "";

    try {
      const cf = await apiJson("/api/explain-counterfactual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ drug_index: drugIdx, disease_index: diseaseIdx }),
      });
      state.lastCounterfactual = cf;
      el("xai-cf-title").textContent = `${titleCase(state.displayDrugName || cf.drug_name)} → ${titleCase(cf.disease_name)}`;
      el("xai-cf-score").textContent = `${Number(cf.base_probability_percent).toFixed(2)}% (${cf.evidence_level})`;
      el("xai-cf-summary").textContent = cf.summary;

      const maxImp = Math.max(...(cf.perturbations || []).map((p) => Number(p.impact_magnitude || 0)), 1);
      el("xai-cf-bars").innerHTML = (cf.perturbations || [])
        .map((p) => {
          const width = Math.max(2, (Number(p.impact_magnitude || 0) / maxImp) * 100);
          const sign = p.delta_percent > 0 ? `+${p.delta_percent}` : `${p.delta_percent}`;
          const flipTxt = p.flips_prediction ? " (FLIPS!)" : "";
          return `<div class="cf-bar-row">
            <strong>${escapeHtml(p.factor)}</strong>
            <div class="cf-bar-track"><div class="cf-bar-fill" style="width:${width.toFixed(1)}%"></div></div>
            <span class="${p.flips_prediction ? "cf-delta-flip" : ""}" style="text-align:right;">${sign}%${flipTxt}</span>
          </div>`;
        })
        .join("");

      const reasons = cf.explanation?.reasons || [];
      el("xai-cf-reasons").innerHTML = reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("");

      el("xai-cf-proteins").innerHTML = cf.shared_proteins?.length
        ? cf.shared_proteins.slice(0, 8).map((p) => `<span class="safety-chip chip-flag-on">${escapeHtml(p)}</span>`).join("")
        : `<span class="nd-meta">No direct shared protein targets recorded in PrimeKG.</span>`;

      el("xai-cf-pathways").innerHTML = cf.shared_pathways?.length
        ? cf.shared_pathways.slice(0, 6).map((pw) => `<span class="safety-chip chip-effect">${escapeHtml(pw)}</span>`).join("")
        : `<span class="nd-meta">No direct shared biological pathways recorded in PrimeKG.</span>`;
    } catch (err) {
      el("xai-cf-summary").textContent = `Counterfactual explanation error: ${err.message}`;
    }
  }

  function downloadResearchReport() {
    if (!state.lastDrugResponse) return;
    const report = {
      title: "Intelligent Drug Repurposing — Automated Research Report",
      generated_at: state.lastDrugResponse.generated_at,
      drug: state.lastDrugResponse.drug_info,
      target_diversity_analysis: state.lastDrugResponse.target_diversity,
      predicted_diseases: state.lastDrugResponse.top_diseases,
      counterfactual_explanation_sample: state.lastCounterfactual,
      disclaimer:
        "Computational research report only — not a medical diagnosis, prescription, or clinical recommendation.",
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = (state.displayDrugName || "drug").toLowerCase().replace(/[^a-z0-9]+/g, "_");
    a.href = url;
    a.download = `drug_repurposing_report_${slug}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // ---------- Radial Star Knowledge Graph: 1 Drug -> Many Diseases & Proteins ----------
  function applyKgTransform() {
    const vp = el("kg-viewport");
    if (vp) {
      vp.setAttribute("transform", `translate(${state.kgPanX}, ${state.kgPanY}) scale(${state.kgZoom})`);
    }
  }

  function updateNodeBar(node, links, nodeMap) {
    el("nd-dot").style.background = NODE_COLORS[node.color] || "#64748b";
    el("nd-label").textContent = titleCase(node.label);
    const connected = (links || []).filter((l) => l.source === node.id || l.target === node.id);
    const probText = node.probability_score != null ? ` • Score: ${(Number(node.probability_score) * 100).toFixed(2)}%` : "";
    const evText = node.evidence_level ? ` • Evidence: ${node.evidence_level}` : "";
    el("nd-meta").textContent = `Type: ${titleCase(node.type)}${probText}${evText} • Links: ${connected.length}`;
  }

  function renderKnowledgeGraph(kg) {
    state.currentKg = kg;
    state.kgZoom = 1;
    state.kgPanX = 0;
    state.kgPanY = 0;
    const svg = el("kg-svg");
    if (!kg || !kg.nodes?.length) {
      svg.innerHTML = `<text x="460" y="240" text-anchor="middle" font-size="16" fill="#64748b">No Knowledge Graph data available.</text>`;
      return;
    }

    const W = 920;
    const H = 480;
    const cx = W / 2;
    const cy = H / 2;

    const drugNode = kg.nodes.find((n) => n.type === "drug") || kg.nodes[0];
    const diseases = kg.nodes.filter((n) => n.type === "disease");
    const proteins = kg.nodes.filter((n) => n.type === "protein");

    const ringNodes = [];
    const maxLen = Math.max(diseases.length, proteins.length);
    for (let i = 0; i < maxLen; i++) {
      if (i < diseases.length) ringNodes.push(diseases[i]);
      if (i < proteins.length) ringNodes.push(proteins[i]);
    }

    const pos = {};
    const nodeMap = {};
    kg.nodes.forEach((n) => (nodeMap[n.id] = n));
    pos[drugNode.id] = { x: cx, y: cy };

    const rx = 290;
    const ry = 172;
    ringNodes.forEach((n, i) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * i) / Math.max(ringNodes.length, 1);
      pos[n.id] = {
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
      };
    });

    const edgesSvg = (kg.links || [])
      .map((l) => {
        const s = pos[l.source];
        const t = pos[l.target];
        if (!s || !t) return "";
        const isDis = l.relation === "predicted_association";
        const isProtDis = l.relation === "disease_protein";
        const stroke = isProtDis ? "#cbd5e1" : isDis ? "#94a3b8" : "#60a5fa";
        const dash = isProtDis ? ' stroke-dasharray="4 4"' : "";
        return `<line x1="${s.x.toFixed(1)}" y1="${s.y.toFixed(1)}" x2="${t.x.toFixed(1)}" y2="${t.y.toFixed(1)}" stroke="${stroke}" stroke-width="${isProtDis ? 1.3 : 2}"${dash}/>`;
      })
      .join("");

    const ringSvg = ringNodes
      .map((n) => {
        const p = pos[n.id];
        const isDis = n.type === "disease";
        const r = isDis ? 17 : 13.5;
        const fill = isDis ? "#e11d48" : "#16a34a";
        const dx = p.x - cx;
        const dy = p.y - cy;
        const dist = Math.hypot(dx, dy) || 1;
        const lx = p.x + (dx / dist) * (r + 14);
        const ly = p.y + (dy / dist) * (r + 14);
        const anchor = Math.abs(dx) < 40 ? "middle" : dx > 0 ? "start" : "end";
        const lines = wrapLines(titleCase(n.label), isDis ? 18 : 14, 2);
        const labelSvg = lines
          .map((line, i) => `<tspan x="${lx.toFixed(1)}" dy="${i === 0 ? 0 : 14}">${escapeHtml(line)}</tspan>`)
          .join("");

        return `<g class="kg-node" data-id="${escapeHtml(n.id)}">
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${fill}" stroke="#ffffff" stroke-width="2.4"/>
          <text x="${lx.toFixed(1)}" y="${(ly - (lines.length - 1) * 5).toFixed(1)}" text-anchor="${anchor}" font-size="12" font-weight="700" fill="#1e293b">${labelSvg}</text>
        </g>`;
      })
      .join("");

    const centerLines = wrapLines(titleCase(state.displayDrugName || drugNode.label), 13, 2);
    const centerText = centerLines
      .map((line, i) => `<tspan x="${cx}" dy="${i === 0 ? 0 : 14}">${escapeHtml(line)}</tspan>`)
      .join("");

    const centerSvg = `<g class="kg-node" data-id="${escapeHtml(drugNode.id)}">
      <circle cx="${cx}" cy="${cy}" r="48" fill="#2563eb" fill-opacity="0.16"/>
      <circle cx="${cx}" cy="${cy}" r="38" fill="#1a66d8" stroke="#ffffff" stroke-width="3"/>
      <text x="${cx}" y="${cy + (centerLines.length === 1 ? 5 : -2)}" text-anchor="middle" font-size="13.5" font-weight="800" fill="#ffffff">${centerText}</text>
    </g>`;

    svg.innerHTML = `<g id="kg-viewport">${edgesSvg}${ringSvg}${centerSvg}</g>`;
    applyKgTransform();

    svg.querySelectorAll(".kg-node").forEach((g) => {
      g.addEventListener("click", (evt) => {
        evt.stopPropagation();
        const node = nodeMap[g.dataset.id];
        if (node) updateNodeBar(node, kg.links || [], nodeMap);
      });
    });

    updateNodeBar(drugNode, kg.links || [], nodeMap);
  }

  // ---------- Step 5: Graph Neural Networks (R-GCN) ----------
  function renderGnnCurves(history) {
    const svg = el("gnn-curve-svg");
    if (!history || !history.length) {
      svg.innerHTML = `<text x="460" y="140" text-anchor="middle" font-size="15" fill="#64748b">No R-GCN epoch history available.</text>`;
      return;
    }

    const W = 920;
    const H = 280;
    const padL = 56;
    const padR = 26;
    const padT = 18;
    const padB = 42;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const maxEpoch = Math.max(...history.map((e) => Number(e.epoch || 0)), 1);
    const sx = (ep) => padL + ((ep - 1) / Math.max(maxEpoch - 1, 1)) * pw;
    const sy = (val) => padT + ph - Math.max(0, Math.min(1, val)) * ph;

    let grid = "";
    [0, 0.25, 0.5, 0.75, 1.0].forEach((t) => {
      const y = sy(t);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${t === 0 ? "#94a3b8" : "#e2e8f0"}" stroke-width="1"${t > 0 ? ' stroke-dasharray="4 4"' : ""}/>`;
      grid += `<text x="${padL - 9}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="#64748b">${t.toFixed(2)}</text>`;
    });

    history.forEach((pt) => {
      const ep = Number(pt.epoch);
      if (ep === 1 || ep % 5 === 0 || ep === maxEpoch) {
        grid += `<text x="${sx(ep).toFixed(1)}" y="${padT + ph + 20}" text-anchor="middle" font-size="11.5" fill="#64748b">${ep}</text>`;
      }
    });

    const linePath = (key, color) => {
      const d = history
        .map((pt, i) => `${i === 0 ? "M" : "L"}${sx(Number(pt.epoch)).toFixed(1)},${sy(Number(pt[key] || 0)).toFixed(1)}`)
        .join(" ");
      const dots = history
        .map(
          (pt) => `<circle cx="${sx(Number(pt.epoch)).toFixed(1)}" cy="${sy(Number(pt[key] || 0)).toFixed(1)}" r="3.4" fill="${color}"/>`
        )
        .join("");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linejoin="round"/>${dots}`;
    };

    svg.innerHTML =
      grid +
      linePath("training_loss", "#dc2626") +
      linePath("val_roc_auc", "#2563eb") +
      linePath("val_pr_auc", "#16a34a") +
      `<text x="${padL + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">Training Epoch</text>`;
  }

  let gnnLoaded = false;
  async function openGnnStep() {
    showOnlyStep("step-gnn");
    if (gnnLoaded) return;
    try {
      const data = await apiJson("/api/gnn");
      const rgcn = data.rgcn || {};
      const test = rgcn.test || {};
      const rank = rgcn.ranking || {};
      const history = data.epoch_history || [];

      const fmtPct = (v) => `${(Number(v || 0) * 100).toFixed(2)}%`;
      el("gnn-subtitle").textContent = `Trained on PrimeKG (${history.length} epochs • ${Number(rgcn.training_duration_sec || 0).toFixed(2)}s) • Checkpoint: ${data.checkpoint_path} (${data.checkpoint_exists ? "Ready" : "Missing"})`;
      el("gnn-acc").textContent = fmtPct(test.accuracy);
      el("gnn-prec").textContent = fmtPct(test.precision);
      el("gnn-rec").textContent = fmtPct(test.recall);
      el("gnn-f1").textContent = fmtPct(test.f1_score);

      el("gnn-ranking-chips").innerHTML = `
        <span class="gnn-chip">ROC-AUC: ${fmtPct(test.roc_auc)}</span>
        <span class="gnn-chip">PR-AUC: ${fmtPct(test.pr_auc)}</span>
        <span class="gnn-chip">MRR: ${Number(rank.mrr || 0).toFixed(4)}</span>
        <span class="gnn-chip">Hits@1: ${fmtPct(rank.hits_at_1)}</span>
        <span class="gnn-chip">Hits@10: ${fmtPct(rank.hits_at_10)}</span>
        <span class="gnn-chip">Hits@50: ${fmtPct(rank.hits_at_50)}</span>
      `;

      renderGnnCurves(history);

      const rows = data.comparison_table || [];
      el("gnn-compare-tbody").innerHTML = rows
        .map((r) => {
          const isGnn = String(r.model || "").toLowerCase().includes("r-gcn");
          return `<tr class="${isGnn ? "gnn-highlight-row" : ""}">
            <td><strong>${escapeHtml(r.model)}</strong></td>
            <td>${fmtPct(r.test_accuracy ?? r.accuracy)}</td>
            <td>${fmtPct(r.test_f1_score ?? r.f1_score)}</td>
            <td>${fmtPct(r.test_roc_auc ?? r.roc_auc)}</td>
            <td>${fmtPct(r.test_pr_auc ?? r.pr_auc)}</td>
            <td>${Number(r.mrr || 0).toFixed(4)}</td>
            <td>${fmtPct(r.hits_at_10)}</td>
          </tr>`;
        })
        .join("");

      gnnLoaded = true;
    } catch (err) {
      el("gnn-subtitle").textContent = `Unable to load R-GCN metrics: ${err.message}`;
    }
  }

  // ---------- Dedicated Step: Explainable AI (XAI) Updated Version ----------
  let globalFeatureImportances = null;

  async function renderXaiGlobalFeatures() {
    const box = el("xai-page-features");
    if (!globalFeatureImportances) {
      try {
        const ov = await apiJson("/api/overview");
        globalFeatureImportances = ov?.curves?.feature_importances || [];
      } catch {
        globalFeatureImportances = [];
      }
    }
    const items = globalFeatureImportances.slice(0, 6);
    if (!items.length) {
      box.innerHTML = `<span class="nd-meta">Feature importance data unavailable.</span>`;
      return;
    }
    const maxVal = Math.max(...items.map((x) => Number(x.importance || 0)), 0.01);
    box.innerHTML = items
      .map((item) => {
        const val = Number(item.importance || 0);
        const w = Math.max(3, (val / maxVal) * 100);
        return `<div class="cf-bar-row">
          <strong class="meta-mono" style="font-size:12.5px;">${escapeHtml(item.feature)}</strong>
          <div class="cf-bar-track"><div class="fi-bar-fill" style="width:${w.toFixed(1)}%"></div></div>
          <span style="text-align:right;font-weight:700;color:#4c1d95;">${val.toFixed(4)}</span>
        </div>`;
      })
      .join("");
  }

  async function loadXaiPageForDisease(diseaseIdx) {
    const diseases = state.lastDrugResponse?.top_diseases || [];
    const row = diseases.find((d) => d.disease_index === diseaseIdx) || diseases[0];
    if (!row || !state.selectedDrug) return;

    el("xai-kpi-conf").textContent = `${Number(row.probability_percent).toFixed(2)}%`;
    el("xai-kpi-unc").textContent = String(row.uncertainty_level || "Low").replace(" Uncertainty", "");
    el("xai-kpi-novelty").textContent = row.novelty_label || row.known_kg_status || "Candidate";
    el("xai-kpi-prio").textContent = `${Number(row.research_priority_score ?? 0).toFixed(1)}/100`;
    el("xai-page-agree").textContent = `${Number(row.model_agreement_pct ?? 100).toFixed(0)}% Tree Agreement`;

    el("xai-page-cf-summary").textContent = "Computing real counterfactual sensitivity...";
    el("xai-page-cf-bars").innerHTML = "";

    try {
      const cf = await apiJson("/api/explain-counterfactual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ drug_index: state.selectedDrug.node_index, disease_index: row.disease_index }),
      });
      state.lastCounterfactual = cf;

      const reasons = cf.explanation?.reasons || row.explanation_reasons || [];
      el("xai-page-reasons").innerHTML = reasons
        .map(
          (r, i) => `<li class="xai-numbered-item">
            <span class="xai-num-badge">${i + 1}</span>
            <span>${escapeHtml(r)}</span>
          </li>`
        )
        .join("");

      el("xai-page-cf-summary").textContent = cf.summary;
      const maxImp = Math.max(...(cf.perturbations || []).map((p) => Number(p.impact_magnitude || 0)), 1);
      el("xai-page-cf-bars").innerHTML = (cf.perturbations || [])
        .map((p) => {
          const width = Math.max(2, (Number(p.impact_magnitude || 0) / maxImp) * 100);
          const sign = p.delta_percent > 0 ? `+${p.delta_percent}` : `${p.delta_percent}`;
          const flipTxt = p.flips_prediction ? " (FLIPS!)" : "";
          return `<div class="cf-bar-row">
            <strong>${escapeHtml(p.factor)}</strong>
            <div class="cf-bar-track"><div class="cf-bar-fill" style="width:${width.toFixed(1)}%"></div></div>
            <span class="${p.flips_prediction ? "cf-delta-flip" : ""}" style="text-align:right;">${sign}%${flipTxt}</span>
          </div>`;
        })
        .join("");

      el("xai-page-proteins").innerHTML = cf.shared_proteins?.length
        ? cf.shared_proteins.slice(0, 12).map((p) => `<span class="safety-chip chip-flag-on">${escapeHtml(p)}</span>`).join("")
        : `<span class="nd-meta">No direct shared target proteins recorded in PrimeKG for this pair.</span>`;

      el("xai-page-pathways").innerHTML = cf.shared_pathways?.length
        ? cf.shared_pathways.slice(0, 8).map((pw) => `<span class="safety-chip chip-effect">${escapeHtml(pw)}</span>`).join("")
        : `<span class="nd-meta">No direct shared biological pathways recorded in PrimeKG for this pair.</span>`;
    } catch (err) {
      el("xai-page-cf-summary").textContent = `Unable to load XAI explanation: ${err.message}`;
    }
  }

  async function openXaiStep() {
    showOnlyStep("step-xai");
    el("xai-page-drug").textContent = state.displayDrugName || "Selected Drug";
    const diseases = state.lastDrugResponse?.top_diseases || [];
    const sel = el("xai-disease-select");
    sel.innerHTML = diseases
      .map(
        (d) => `<option value="${d.disease_index}">#${d.rank} ${escapeHtml(titleCase(d.disease_name))} (${Number(d.probability_percent).toFixed(2)}%)</option>`
      )
      .join("");

    const div = state.lastDrugResponse?.target_diversity;
    const divBanner = el("xai-page-diversity");
    if (div && div.summary) {
      divBanner.textContent = div.summary;
      divBanner.className = `diversity-banner${div.over_reliance_warning ? " warn" : ""}`;
    } else {
      divBanner.className = "diversity-banner hidden";
    }

    renderXaiGlobalFeatures();
    if (diseases[0]) {
      await loadXaiPageForDisease(diseases[0].disease_index);
    }
  }

  // ---------- Step 6: Structured Safety, Age-Based Dosage & Verification ----------
  const FLAG_LABELS = {
    requires_specialist: "Specialist Supervision Required",
    weight_or_bsa_based_pediatric: "Pediatric Weight / BSA Dosing",
    renal_check: "Kidney (Renal) Function Check",
    glucose_bp_monitoring: "Blood Glucose & BP Monitoring",
    cardiac_monitoring: "Cardiac Monitoring Required",
    taper_required_if_prolonged: "Gradual Taper If Prolonged",
  };

  function syncAgeInputFromSelect() {
    const val = el("age-group-select").value;
    if (val === "child") el("safety-age-input").value = 10;
    else if (val === "senior") el("safety-age-input").value = 72;
    else el("safety-age-input").value = 35;
  }

  function syncSelectFromAgeInput() {
    const age = Number(el("safety-age-input").value);
    if (age < 18) el("age-group-select").value = "child";
    else if (age >= 65) el("age-group-select").value = "senior";
    else el("age-group-select").value = "adult";
  }

  async function openSafetyStep(customAge = null) {
    showOnlyStep("step-safety");
    const ageVal = customAge !== null ? Number(customAge) : Number(el("safety-age-input").value || 35);
    if (!Number.isNaN(ageVal)) {
      el("safety-age-input").value = Math.min(130, Math.max(0, ageVal));
      syncSelectFromAgeInput();
    }

    el("safety-drug-title").textContent = state.displayDrugName || "Selected Drug";
    el("safety-summary-tbody").innerHTML = `<tr><td colspan="3" class="cell-center">Loading structured drug safety &amp; age-based guidance...</td></tr>`;

    if (state.selectedDrug?.node_index == null) {
      el("safety-summary-tbody").innerHTML = `<tr><td colspan="3" class="cell-center">Please search and predict a drug first.</td></tr>`;
      return;
    }

    try {
      const data = await apiJson(`/api/drug/${state.selectedDrug.node_index}/safety?age=${encodeURIComponent(el("safety-age-input").value)}`);
      el("safety-drug-title").textContent = titleCase(state.displayDrugName || data.drug_name);
      el("safety-drug-class").textContent = data.drug_class || "Drug";
      el("safety-source-label").textContent = `Source: ${data.data_source || "PrimeKG"} • Age Group: ${titleCase(data.age_group)} (${data.age_years} yrs)`;
      el("safety-match-count").textContent = `${data.matched_count}/${data.total_fields} Verified`;
      el("safety-match-count").className = data.all_matched ? "pill-badge pill-green" : "pill-badge pill-amber";
      const badge = el("safety-overall-badge");
      badge.textContent = data.status_label;
      badge.className = data.all_matched ? "badge-true" : "badge-false";
      el("safety-dosage-notice").textContent = data.dosage_notice;

      const chk = (flag) =>
        flag ? `<span class="chk-yes">TRUE</span>` : `<span class="chk-no">FALSE</span>`;
      const checks = data.checks || {};

      const sidePreview = data.side_effects?.length
        ? `${data.side_effect_count} recorded in PrimeKG — e.g., ${data.side_effects.slice(0, 5).join(", ")}`
        : "No side effects recorded in PrimeKG.";
      const symPreview = data.symptoms?.length
        ? data.symptoms.slice(0, 2).join(" | ")
        : "No linked indication symptoms recorded in PrimeKG.";

      el("safety-summary-tbody").innerHTML = `
        <tr>
          <td class="results-attr">1. Side Effects</td>
          <td>${escapeHtml(sidePreview)}</td>
          <td class="cell-center">${chk(checks.side_effects)}</td>
        </tr>
        <tr>
          <td class="results-attr">2. Symptoms</td>
          <td>${escapeHtml(symPreview)}</td>
          <td class="cell-center">${chk(checks.symptoms)}</td>
        </tr>
        <tr>
          <td class="results-attr">3. Age-Based Dosage Guidance (${escapeHtml(titleCase(data.age_group))})</td>
          <td><strong>${escapeHtml(data.age_based_guidance)}</strong><br/><span class="nd-meta">Exact mg dose: Prescribed individually by a licensed doctor/pharmacist.</span></td>
          <td class="cell-center">${chk(checks.age_quantity)}</td>
        </tr>
        <tr>
          <td class="results-attr">4. Food Balance / Diet</td>
          <td>${escapeHtml(data.food_balance_guidance)}</td>
          <td class="cell-center">${chk(checks.food_balance)}</td>
        </tr>
        <tr>
          <td class="results-attr">5. Overdose Problems</td>
          <td>${escapeHtml(data.overdose_problems)}</td>
          <td class="cell-center">${chk(checks.overdose_problems)}</td>
        </tr>
        <tr>
          <td class="results-attr">Overall Result</td>
          <td><strong>${data.matched_count} of ${data.total_fields} fields verified</strong>${data.in_top20_dataset ? " (Top 20 Safety Dataset CSV + PrimeKG)" : " (Not in Top 20 Safety Dataset CSV)"}</td>
          <td class="cell-center"><span class="${data.all_matched ? "badge-true" : "badge-false"}">${data.status_label}</span></td>
        </tr>
      `;

      // Clinical Monitoring Protocol Flags
      const flagEntries = Object.entries(data.monitoring_flags || {});
      el("safety-flags-section").classList.toggle("hidden", !flagEntries.length);
      el("safety-flags-list").innerHTML = flagEntries
        .map(([k, val]) => `<span class="safety-chip ${val ? "chip-flag-on" : "chip-flag-off"}">${val ? "✓" : "–"} ${escapeHtml(FLAG_LABELS[k] || k)}</span>`)
        .join("");

      el("safety-effect-count").textContent = `${data.side_effect_count} recorded`;
      el("safety-effects-list").innerHTML = data.side_effects?.length
        ? data.side_effects.map((e) => `<span class="safety-chip chip-effect">${escapeHtml(titleCase(e))}</span>`).join("")
        : `<span class="nd-meta">No side effects recorded in PrimeKG for this drug.</span>`;

      el("safety-contra-count").textContent = `${data.contraindication_count} recorded`;
      el("safety-contras-list").innerHTML = data.contraindications?.length
        ? data.contraindications.map((c) => `<span class="safety-chip chip-contra">${escapeHtml(titleCase(c))}</span>`).join("")
        : `<span class="nd-meta">No contraindications recorded in PrimeKG for this drug.</span>`;
    } catch (err) {
      el("safety-summary-tbody").innerHTML = `<tr><td colspan="3" class="cell-center">Error loading safety data: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  // ---------- Step 7: Top 20 Drugs 5-Field Check (TRUE / FALSE) ----------
  let top20Loaded = false;
  let top20Cache = [];

  function showTop20Detail(item) {
    const panel = el("top20-detail-panel");
    panel.classList.remove("hidden");
    el("top20-detail-title").textContent = `#${item.rank} ${titleCase(item.drug_name)} (${item.matched_count}/${item.total_fields} fields matched)`;
    const st = el("top20-detail-status");
    st.textContent = item.status_label;
    st.className = item.all_matched ? "badge-true" : "badge-false";

    el("top20-detail-effects").innerHTML = item.side_effects?.length
      ? item.side_effects.map((e) => `<span class="safety-chip chip-effect">${escapeHtml(titleCase(e))}</span>`).join("")
      : `<span class="nd-meta">Unavailable in dataset</span>`;

    el("top20-detail-symptoms").innerHTML = item.symptoms?.length
      ? item.symptoms.map((s) => `<li>${escapeHtml(s)}</li>`).join("")
      : `<li>Unavailable in dataset</li>`;

    el("top20-detail-child").textContent = item.child_dosage_guidance || "Unavailable in dataset";
    el("top20-detail-adult").textContent = item.adult_dosage_guidance || "Unavailable in dataset";
    el("top20-detail-senior").textContent = item.senior_dosage_guidance || "Unavailable in dataset";
    el("top20-detail-food").textContent = item.food_balance_info || "Unavailable in dataset";
    el("top20-detail-overdose").textContent = item.overdose_info || "Unavailable in dataset";
    if (el("chk-drug")) el("chk-drug").value = item.drug_name;
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function openTop20Step() {
    showOnlyStep("step-top20");
    if (top20Loaded) return;
    const tbody = el("top20-tbody");
    tbody.innerHTML = `<tr><td colspan="9" class="cell-center">Loading top 20 drugs dataset...</td></tr>`;

    try {
      const data = await apiJson("/api/top20-drugs");
      el("top20-note").textContent = data.note;
      top20Cache = data.drugs || [];

      el("chk-drug").innerHTML = top20Cache
        .map((d) => `<option value="${escapeHtml(d.drug_name)}">#${d.rank} ${escapeHtml(titleCase(d.drug_name))} (${escapeHtml(d.drug_class)})</option>`)
        .join("");

      const chk = (flag) =>
        flag
          ? `<span class="chk-yes">TRUE</span>`
          : `<span class="chk-no">FALSE</span>`;

      tbody.innerHTML = top20Cache
        .map(
          (d, i) => `<tr data-i="${i}">
            <td><strong>#${d.rank}</strong></td>
            <td><strong>${escapeHtml(titleCase(d.drug_name))}</strong></td>
            <td class="cell-center">${chk(d.checks.side_effects)}</td>
            <td class="cell-center">${chk(d.checks.symptoms)}</td>
            <td class="cell-center">${chk(d.checks.age_quantity)}</td>
            <td class="cell-center">${chk(d.checks.food_balance)}</td>
            <td class="cell-center">${chk(d.checks.overdose_problems)}</td>
            <td class="cell-center"><strong>${d.matched_count}/${d.total_fields}</strong></td>
            <td class="cell-center"><span class="${d.all_matched ? "badge-true" : "badge-false"}">${d.status_label}</span></td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("tr[data-i]").forEach((tr) => {
        tr.addEventListener("click", () => {
          tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("active-row"));
          tr.classList.add("active-row");
          showTop20Detail(top20Cache[Number(tr.dataset.i)]);
        });
      });

      if (top20Cache[0]) {
        tbody.querySelector("tr")?.classList.add("active-row");
        showTop20Detail(top20Cache[0]);
      }
      top20Loaded = true;
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="9" class="cell-center">Failed to load top 20 drugs: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  async function runTop20Verify(e) {
    e.preventDefault();
    const out = el("top20-verify-output");
    out.classList.remove("hidden");
    out.innerHTML = `<span class="nd-meta">Checking all 5 fields against DATA/top20_drugs_safety_dataset.csv...</span>`;

    try {
      const res = await apiJson("/api/top20-drugs/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          drug_name: el("chk-drug").value,
          age_group: el("chk-age").value,
          side_effect: el("chk-effect").value.trim(),
          symptom: el("chk-symptom").value.trim(),
          food: el("chk-food").value.trim(),
          overdose: el("chk-overdose").value.trim(),
        }),
      });

      const pill = (name, ok) =>
        `<span class="${ok ? "chk-yes" : "chk-no"}">${name}: ${ok ? "TRUE" : "FALSE"}</span>`;

      out.innerHTML = `
        <div class="verify-head">
          <span>${escapeHtml(titleCase(res.drug_name))} — ${res.matched_count}/${res.total_fields} Matched</span>
          <span class="${res.all_matched ? "badge-true" : "badge-false"}">${res.status_label}</span>
        </div>
        <div class="verify-badges">
          ${pill("Side Effects", res.checks.side_effects)}
          ${pill("Symptoms", res.checks.symptoms)}
          ${pill("Age Guidance", res.checks.age_quantity)}
          ${pill("Food Balance", res.checks.food_balance)}
          ${pill("Overdose", res.checks.overdose_problems)}
        </div>
        <p class="nd-meta"><strong>${escapeHtml(titleCase(res.age_group))} Guidance:</strong> ${escapeHtml(res.age_guidance)}</p>
        <p class="nd-meta"><strong>Food Balance:</strong> ${escapeHtml(res.food_balance_info)}</p>
        <p class="nd-meta"><strong>Overdose Warning:</strong> ${escapeHtml(res.overdose_info)}</p>
      `;
    } catch (err) {
      out.innerHTML = `<span class="chk-no">ERROR: ${escapeHtml(err.message)}</span>`;
    }
  }

  function initSteps() {
    const searchDrugs = debounce(async (q) => {
      if (!q.trim()) {
        el("drug-suggestions").classList.add("hidden");
        return;
      }
      try {
        const data = await apiJson(`/api/drugs?q=${encodeURIComponent(q)}&limit=10`);
        renderSuggestions(
          el("drug-suggestions"),
          data.results || [],
          (picked) => {
            state.selectedDrug = picked;
            predictForDrug(picked);
          },
          (item) => `${item.protein_count} targets`
        );
      } catch {
        el("drug-suggestions").classList.add("hidden");
      }
    }, 200);

    el("drug-search-input").addEventListener("input", (e) => {
      state.selectedDrug = null;
      el("drug-error").classList.add("hidden");
      searchDrugs(e.target.value);
    });

    el("drug-step-form").addEventListener("submit", (e) => {
      e.preventDefault();
      predictForDrug();
    });

    el("btn-back-to-drug").addEventListener("click", () => {
      showOnlyStep("step-drug");
      setTimeout(() => el("drug-search-input").focus(), 60);
    });

    el("btn-to-kg").addEventListener("click", () => {
      renderKnowledgeGraph(state.currentKg);
      showOnlyStep("step-kg");
    });

    el("btn-download-report").addEventListener("click", downloadResearchReport);

    el("btn-back-to-result").addEventListener("click", () => {
      showOnlyStep("step-result");
    });

    el("btn-to-gnn").addEventListener("click", () => {
      openGnnStep();
    });

    el("btn-back-to-kg").addEventListener("click", () => {
      showOnlyStep("step-kg");
    });

    el("btn-to-safety").addEventListener("click", () => {
      openSafetyStep();
    });

    el("btn-back-to-gnn").addEventListener("click", () => {
      showOnlyStep("step-gnn");
    });

    el("btn-to-xai").addEventListener("click", () => {
      openXaiStep();
    });

    el("btn-back-to-top20").addEventListener("click", () => {
      showOnlyStep("step-top20");
    });

    el("xai-disease-select").addEventListener("change", (e) => {
      loadXaiPageForDisease(Number(e.target.value));
    });

    el("btn-xai-download").addEventListener("click", downloadResearchReport);

    el("btn-to-top20").addEventListener("click", () => {
      openTop20Step();
    });

    el("btn-back-to-safety").addEventListener("click", () => {
      showOnlyStep("step-safety");
    });

    el("top20-verify-form").addEventListener("submit", runTop20Verify);

    el("age-group-select").addEventListener("change", () => {
      syncAgeInputFromSelect();
      openSafetyStep(Number(el("safety-age-input").value));
    });

    el("btn-apply-age").addEventListener("click", () => {
      openSafetyStep(Number(el("safety-age-input").value));
    });

    el("kg-zoom-in").addEventListener("click", () => {
      state.kgZoom = Math.min(2.2, +(state.kgZoom + 0.18).toFixed(2));
      applyKgTransform();
    });

    el("kg-zoom-out").addEventListener("click", () => {
      state.kgZoom = Math.max(0.55, +(state.kgZoom - 0.18).toFixed(2));
      applyKgTransform();
    });

    el("kg-reset").addEventListener("click", () => {
      state.kgZoom = 1;
      state.kgPanX = 0;
      state.kgPanY = 0;
      applyKgTransform();
    });

    const stage = el("kg-stage");
    stage.addEventListener("mousedown", (e) => {
      if (e.target.closest(".kg-node")) return;
      state.dragging = true;
      state.dragStartX = e.clientX - state.kgPanX;
      state.dragStartY = e.clientY - state.kgPanY;
    });
    window.addEventListener("mousemove", (e) => {
      if (!state.dragging) return;
      state.kgPanX = e.clientX - state.dragStartX;
      state.kgPanY = e.clientY - state.dragStartY;
      applyKgTransform();
    });
    window.addEventListener("mouseup", () => {
      state.dragging = false;
    });

    el("btn-new-search").addEventListener("click", () => {
      resetAll();
      showOnlyStep("step-drug");
      setTimeout(() => el("drug-search-input").focus(), 60);
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".autocomplete-wrap")) {
        el("drug-suggestions").classList.add("hidden");
      }
    });
  }

  initSteps();
  initLogin();
})();
