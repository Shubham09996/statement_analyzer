(() => {
  const $ = (id) => document.getElementById(id);

  let selectedFile = null;
  let currentReport = null;
  let txFiltered = [];
  let txPage = 1;
  const TX_PAGE_SIZE = 50;

  const esc = (str) =>
    String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const fmtMoney = (val, currency = "INR") => {
    if (val === null || val === undefined || val === "") return "—";
    const num = Number(val);
    if (Number.isNaN(num)) return esc(val);
    const sym = currency === "INR" ? "₹" : currency === "USD" ? "$" : currency === "EUR" ? "€" : `${currency} `;
    const sign = num < 0 ? "-" : "";
    return `${sign}${sym}${Math.abs(num).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  };

  // Health check on load
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const pill = $("apiStatusPill");
      const txt = $("apiStatusText");
      if (data.openai_configured) {
        pill.classList.add("ready");
        txt.textContent = `OpenAI Ready (${data.openai_key_masked})`;
      } else {
        txt.textContent = "OpenAI Key Missing (set in API Settings)";
      }
      if (data.default_model && $("modelSelect")) {
        $("modelSelect").value = data.default_model;
      }
    } catch {
      $("apiStatusText").textContent = "Backend unreachable";
    }
  }

  // Settings toggle
  $("toggleSettingsBtn").addEventListener("click", () => {
    $("settingsPanel").classList.toggle("hidden");
  });

  // File Selection & Drag/Drop
  const dropZone = $("dropZone");
  const pdfInput = $("pdfInput");

  function setSelectedFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      showError("Only .pdf files are supported.");
      return;
    }
    hideError();
    selectedFile = file;
    $("selectedFileName").textContent = file.name;
    $("selectedFileMeta").textContent = `${(file.size / 1024).toFixed(1)} KB • Ready for ChatGPT OCR & PDF forensics`;
    $("analyzeBtn").disabled = false;
  }

  $("browseBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    pdfInput.click();
  });

  dropZone.addEventListener("click", (e) => {
    if (!["BUTTON", "INPUT"].includes(e.target.tagName)) pdfInput.click();
  });

  $("pdfPasswordInput").addEventListener("click", (e) => e.stopPropagation());

  pdfInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files?.[0]) setSelectedFile(e.dataTransfer.files[0]);
  });

  function showError(msg) {
    const el = $("errorBanner");
    el.textContent = msg;
    el.classList.remove("hidden");
  }
  function hideError() {
    $("errorBanner").classList.add("hidden");
  }

  // Analyze PDF via Backend
  $("analyzeBtn").addEventListener("click", async () => {
    if (!selectedFile) return;
    hideError();
    $("progressCard").classList.remove("hidden");
    $("analyzeBtn").disabled = true;
    $("progressTitle").textContent = `Analyzing ${selectedFile.name}...`;
    const tStart = Date.now();
    let pollTimer = null;
    const baseDetail = "Inspecting PDF metadata/fonts/overlays, running OCR extraction, and reconciling balances...";
    let phaseDetail = baseDetail;
    $("progressDetail").textContent = baseDetail;
    const progressTimer = setInterval(() => {
      const sec = Math.floor((Date.now() - tStart) / 1000);
      $("progressDetail").textContent = `${phaseDetail} (${sec}s elapsed — large/scanned 6-month PDFs run in background without gateway timeout)`;
    }, 1000);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("model", $("modelSelect").value);
      const pdfPassword = $("pdfPasswordInput").value;
      if (pdfPassword) formData.append("password", pdfPassword);
      const overrideKey = $("apiKeyOverride").value.trim();
      if (overrideKey) formData.append("api_key", overrideKey);

      const submitRes = await fetch("/api/analyze-async", { method: "POST", body: formData });
      const submitData = await submitRes.json();
      if (!submitRes.ok) {
        if (submitData.error_code === "PDF_PASSWORD_REQUIRED" || submitData.error_code === "INVALID_PDF_PASSWORD") {
          $("pdfPasswordInput").focus();
          $("pdfPasswordInput").style.borderColor = "var(--amber)";
        }
        throw new Error(submitData.detail || `HTTP ${submitRes.status}`);
      }

      const jobId = submitData.job_id;
      phaseDetail = `Queued background job ${jobId} — extracting all pages and reconciling balances...`;

      const data = await new Promise((resolve, reject) => {
        const pollOnce = async () => {
          try {
            const jobRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
            const jobData = await jobRes.json();
            if (!jobRes.ok) {
              reject(new Error(jobData.detail || `HTTP ${jobRes.status}`));
              return;
            }
            if (jobData.status === "COMPLETED") {
              resolve(jobData.result);
              return;
            }
            if (jobData.status === "FAILED") {
              if (jobData.error_code === "PDF_PASSWORD_REQUIRED" || jobData.error_code === "INVALID_PDF_PASSWORD") {
                $("pdfPasswordInput").focus();
                $("pdfPasswordInput").style.borderColor = "var(--amber)";
              }
              reject(new Error(jobData.detail || "Background analysis failed."));
              return;
            }
            pollTimer = setTimeout(pollOnce, 2000);
          } catch (pollErr) {
            reject(pollErr);
          }
        };
        pollTimer = setTimeout(pollOnce, 1000);
      });

      $("pdfPasswordInput").style.borderColor = "var(--border)";
      renderReport(data);
    } catch (err) {
      showError(`Analysis Error: ${err.message}`);
    } finally {
      clearInterval(progressTimer);
      if (pollTimer) clearTimeout(pollTimer);
      $("progressCard").classList.add("hidden");
      $("analyzeBtn").disabled = false;
    }
  });

  // Load Example JSON
  $("loadSampleBtn").addEventListener("click", async () => {
    hideError();
    $("progressCard").classList.remove("hidden");
    $("progressTitle").textContent = "Loading Reference Example JSON...";
    $("progressDetail").textContent = "Loading BSA-20261204-8BC4821567.json...";
    try {
      const res = await fetch("/api/sample");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load sample");
      renderReport(data);
    } catch (err) {
      showError(err.message);
    } finally {
      $("progressCard").classList.add("hidden");
    }
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Render full dashboard
  function renderReport(report) {
    currentReport = report;
    $("dashboard").classList.remove("hidden");

    const currency = report.metadata?.currency || "INR";
    const tamp = report.tampering_analysis || {
      verdict: report.status === "SUSPICIOUS" ? "SUSPICIOUS" : "AUTHENTIC",
      risk_score: 0,
      summary: "No tampering data included.",
      pillars: {},
      findings: [],
    };

    // Verdict Banner
    const banner = $("verdictBanner");
    banner.className = "verdict-banner " + (
      tamp.verdict === "LIKELY_EDITED" ? "edited" : tamp.verdict === "SUSPICIOUS" ? "suspicious" : "authentic"
    );
    const badge = $("verdictBadge");
    badge.className = `verdict-badge ${tamp.verdict}`;
    badge.textContent = tamp.verdict === "LIKELY_EDITED"
      ? "EDITED / TAMPERED"
      : tamp.verdict === "SUSPICIOUS"
      ? "SUSPICIOUS PDF"
      : "AUTHENTIC PDF";

    $("reportIdChip").textContent = report.report_id || "REPORT";
    $("docTypeChip").textContent = report.metadata?.document_type || "BANK_STATEMENT";
    const metaCost = report.metadata || {};
    const apiCalls = metaCost.api_calls_made;
    const tokTotal = metaCost.token_usage?.total_tokens;
    const totalSec = metaCost.timings?.total_sec;
    const timeSuffix = totalSec !== undefined ? ` • ${totalSec}s` : "";
    if (apiCalls !== undefined) {
      $("apiCostChip").textContent = metaCost.cache_hit
        ? `API Calls: 0 (Cache Hit)${timeSuffix}`
        : `API Calls: ${apiCalls} • ${tokTotal || 0} tokens${timeSuffix}`;
    } else {
      $("apiCostChip").textContent = `Pre-extracted Sample`;
    }
    $("verdictTitle").textContent =
      tamp.verdict === "AUTHENTIC"
        ? "No PDF Editing or Tampering Detected"
        : tamp.verdict === "SUSPICIOUS"
        ? "PDF Shows Suspicious Modification Signals"
        : "High Probability: PDF Was Edited or Tampered";
    $("verdictSummary").textContent = tamp.summary || "";

    const score = Number(tamp.risk_score || 0);
    $("riskScoreNum").textContent = score;
    const fill = $("riskBarFill");
    fill.style.width = `${Math.min(100, Math.max(2, score))}%`;
    fill.style.background = score >= 45 ? "var(--red)" : score >= 18 ? "var(--amber)" : "var(--emerald)";

    // 4-Pillar Forensics Strip
    renderPillars(tamp.pillars || {});

    // Account Banner
    const meta = report.metadata || {};
    const acctItems = [
      ["Bank", meta.bank_name || "Unknown"],
      ["Account", `${meta.account_number_masked || "—"} (${meta.account_type || "—"})`],
      ["IFSC / Branch", `${meta.ifsc || "—"} ${meta.branch ? "• " + meta.branch : ""}`],
      ["Statement Period", `${meta.period_start || "—"} to ${meta.period_end || "—"}`],
      ["Pages & OCR", `${meta.page_count || 0} pg • ${meta.extraction_method || "text"}${meta.ocr_model ? " (" + meta.ocr_model + ")" : ""}`],
      ["Reconciliation", report.validation?.reconciled ? "VERIFIED" : "DISCREPANCY"],
    ];
    $("accountBanner").innerHTML = acctItems
      .map(([lbl, val]) => `<div class="acct-item"><span>${esc(lbl)}</span><strong>${esc(val)}</strong></div>`)
      .join("");

    // KPI Grid
    const sum = report.summary || {};
    const ov = report.overview || {};
    const sal = report.salary_analysis || report.income?.salary_like || {};
    const probSal = sal.probable_salary || null;
    const salConfirmed = sal.underwriting_status === "SALARY_CONFIRMED" || sal.status === "DETECTED";
    const salDisplayVal = salConfirmed
      ? fmtMoney(sal.monthly_median || sal.latest_net_salary || sal.total, currency)
      : probSal
      ? fmtMoney(probSal.monthly_median || probSal.latest_net_salary, currency)
      : "Not Detected";
    const salSub = salConfirmed
      ? `Confirmed • ${sal.count || 0} credit(s)${sal.employer_name ? " • " + sal.employer_name : ""}`
      : probSal
      ? `Probable • ${probSal.count || 0} credit(s)${probSal.employer_name ? " • " + probSal.employer_name : ""}`
      : "No salary / recurring payroll credits";
    const netNum = Number(sum.net_cash_flow || 0);
    const kpis = [
      { label: "Opening Balance", value: fmtMoney(sum.opening_balance, currency), sub: `Source: ${ov.opening_balance_source || "statement"}` },
      { label: "Closing Balance", value: fmtMoney(sum.closing_balance, currency), sub: `Source: ${ov.closing_balance_source || "statement"}` },
      { label: "Total Credits", value: fmtMoney(sum.total_credits, currency), sub: `${ov.credit_count ?? "—"} credit txns`, cls: "pos" },
      { label: "Total Debits", value: fmtMoney(sum.total_debits, currency), sub: `${ov.debit_count ?? "—"} debit txns`, cls: "neg" },
      { label: "Net Cash Flow", value: fmtMoney(sum.net_cash_flow, currency), sub: `${sum.months_covered || "—"} months covered`, cls: netNum >= 0 ? "pos" : "neg" },
      { label: "Avg Daily Balance", value: fmtMoney(ov.average_daily_balance || report.balances?.average_daily_balance, currency), sub: `Min EOD: ${fmtMoney(report.balances?.min_eod_balance, currency)}` },
      { label: "Detected Salary", value: salDisplayVal, sub: salSub, cls: salConfirmed ? "pos" : "" },
      { label: "Est. Monthly Income", value: fmtMoney(report.income?.estimated_monthly_income, currency), sub: `Stability: ${report.income?.income_stability?.label || "—"} (CV ${report.income?.income_stability?.cv_pct || "0"}%)`, cls: "pos" },
      { label: "Monthly EMI / FOIR", value: report.emi?.foir_pct ? `${report.emi.foir_pct}%` : fmtMoney(report.emi?.estimated_monthly_emi || 0, currency), sub: `Bounces: ${report.bounces?.confirmed_incident_count ?? 0} • Pass-thru: ${report.cashflow?.pass_through_count ?? 0}` },
    ];
    $("kpiGrid").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value ${k.cls || ""}">${k.value}</div>
        <div class="kpi-sub">${esc(k.sub)}</div>
      </div>`
      )
      .join("");

    // General Document card if non-statement or present
    if (report.general_document && report.general_document.length > 0 && (report.transactions || []).length === 0) {
      $("generalDocCard").classList.remove("hidden");
      $("generalDocBody").innerHTML = report.general_document
        .map(
          (g) => `
          <div class="finding-item" style="margin-bottom:10px">
            <div class="finding-top"><strong>Page ${esc(g.page)}: ${esc(g.title || "Document Extract")}</strong></div>
            <p class="finding-desc">${esc(g.summary || "")}</p>
            <pre class="json-raw" style="margin-top:8px;max-height:220px">${esc(JSON.stringify(g.key_fields || {}, null, 2))}</pre>
          </div>`
        )
        .join("");
    } else {
      $("generalDocCard").classList.add("hidden");
    }

    // Charts
    renderMonthlyChart(report.monthly || [], currency);
    renderBalanceChart(report.balances?.eod_series || [], currency);
    renderCategoryBars(report.expenses?.categories || [], currency);
    renderChannelsAndTop(report.expenses || {}, currency);
    renderSalarySection(report.salary_analysis || report.income?.salary_like || {}, report.income?.recurring_credits || [], currency);

    // Forensics & Validation Tab
    renderForensicsTab(tamp, report.validation || {}, report.risk_indicators || []);

    // Transactions Tab
    setupTransactions(report.transactions || [], currency);

    // RAG Tab Reset
    $("ragIndexChip").textContent = `Chunks indexed: ${report.metadata?.rag_chunks_indexed ?? "Ready"}`;
    $("ragMessages").innerHTML = `<div class="rag-empty">Ask any question below to query this PDF using RAG.</div>`;

    // JSON Tab
    renderJsonViews(report);
  }

  function renderPillars(pillars) {
    const cards = [
      {
        title: "Metadata & Creator",
        data: pillars.metadata_and_creator || {},
        detail: (d) =>
          `Creator: ${d.creator || "—"} | Producer: ${d.producer || "—"}`,
      },
      {
        title: "Structure & Fonts",
        data: pillars.structure_and_fonts || {},
        detail: (d) =>
          `PDF %%EOF markers: ${d.eof_count ?? "—"} | Text pages: ${d.page_composition?.text_pages ?? "—"}`,
      },
      {
        title: "Balance Chain Math",
        data: pillars.mathematical_reconciliation || {},
        detail: (d) =>
          `${d.balance_links_checked ?? 0} links checked, ${d.balance_chain_breaks ?? 0} breaks`,
      },
      {
        title: "ChatGPT Vision Inspection",
        data: pillars.openai_visual_inspection || {},
        detail: (d) =>
          `Pages flagged: ${d.pages_flagged ?? 0} | Max visual score: ${d.max_visual_risk_score ?? 0}/100`,
      },
    ];
    $("pillarsGrid").innerHTML = cards
      .map((c) => {
        const st = c.data.status || "PASS";
        return `
        <div class="pillar-card">
          <div class="pillar-top">
            <span class="pillar-title">${esc(c.title)}</span>
            <span class="pillar-status ${esc(st)}">${esc(st)}</span>
          </div>
          <div class="pillar-detail">${esc(c.detail(c.data))}</div>
        </div>`;
      })
      .join("");
  }

  function renderMonthlyChart(monthly, currency) {
    const box = $("monthlyChart");
    if (!monthly.length) {
      box.innerHTML = `<p class="card-sub">No monthly data extracted.</p>`;
      return;
    }
    const w = 560;
    const h = 220;
    const padL = 56;
    const padB = 34;
    const padT = 18;
    const plotW = w - padL - 16;
    const plotH = h - padT - padB;
    const maxVal = Math.max(
      1,
      ...monthly.flatMap((m) => [Number(m.total_credits || 0), Number(m.total_debits || 0)])
    );
    const groupW = plotW / monthly.length;
    const barW = Math.max(6, Math.min(22, groupW * 0.34));

    const bars = monthly
      .map((m, i) => {
        const cr = Number(m.total_credits || 0);
        const db = Number(m.total_debits || 0);
        const crH = (cr / maxVal) * plotH;
        const dbH = (db / maxVal) * plotH;
        const gx = padL + i * groupW + groupW / 2;
        return `
          <rect x="${gx - barW - 2}" y="${padT + plotH - crH}" width="${barW}" height="${crH}" rx="3" fill="#10b981">
            <title>${esc(m.label)} Credits: ${fmtMoney(cr, currency)}</title>
          </rect>
          <rect x="${gx + 2}" y="${padT + plotH - dbH}" width="${barW}" height="${dbH}" rx="3" fill="#ef4444">
            <title>${esc(m.label)} Debits: ${fmtMoney(db, currency)}</title>
          </rect>
          <text x="${gx}" y="${h - 12}" text-anchor="middle" fill="#8b9bb4" font-size="10">${esc((m.label || m.month).slice(0, 6))}</text>
        `;
      })
      .join("");

    box.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="220">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#253047"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${w - 16}" y2="${padT + plotH}" stroke="#253047"/>
        <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" fill="#8b9bb4" font-size="10">${(maxVal / 1000).toFixed(0)}k</text>
        <text x="${padL - 6}" y="${padT + plotH}" text-anchor="end" fill="#8b9bb4" font-size="10">0</text>
        ${bars}
        <rect x="${w - 150}" y="4" width="10" height="10" rx="2" fill="#10b981"/><text x="${w - 135}" y="13" fill="#8b9bb4" font-size="10">Credits</text>
        <rect x="${w - 80}" y="4" width="10" height="10" rx="2" fill="#ef4444"/><text x="${w - 65}" y="13" fill="#8b9bb4" font-size="10">Debits</text>
      </svg>`;
  }

  function renderBalanceChart(series, currency) {
    const box = $("balanceChart");
    if (!series.length) {
      box.innerHTML = `<p class="card-sub">No EOD balance series available.</p>`;
      return;
    }
    // Downsample if huge
    const step = Math.max(1, Math.floor(series.length / 90));
    const pts = series.filter((_, idx) => idx % step === 0 || idx === series.length - 1);
    const vals = pts.map((p) => Number(p.balance || 0));
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals, minV + 1);
    const w = 560;
    const h = 220;
    const padL = 62;
    const padB = 34;
    const padT = 18;
    const plotW = w - padL - 16;
    const plotH = h - padT - padB;

    const coords = pts.map((p, i) => {
      const x = padL + (i / Math.max(1, pts.length - 1)) * plotW;
      const y = padT + plotH - ((Number(p.balance || 0) - minV) / (maxV - minV)) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const areaCoords = `${padL},${padT + plotH} ${coords.join(" ")} ${padL + plotW},${padT + plotH}`;

    box.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="220">
        <defs>
          <linearGradient id="balGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#3b82f6" stop-opacity="0.35"/>
            <stop offset="100%" stop-color="#3b82f6" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#253047"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${w - 16}" y2="${padT + plotH}" stroke="#253047"/>
        <polygon points="${areaCoords}" fill="url(#balGrad)"/>
        <polyline fill="none" stroke="#60a5fa" stroke-width="2.2" points="${coords.join(" ")}"/>
        <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" fill="#8b9bb4" font-size="10">${(maxV / 1000).toFixed(0)}k</text>
        <text x="${padL - 6}" y="${padT + plotH}" text-anchor="end" fill="#8b9bb4" font-size="10">${(minV / 1000).toFixed(0)}k</text>
        <text x="${padL}" y="${h - 12}" fill="#8b9bb4" font-size="10">${esc(pts[0].date)}</text>
        <text x="${w - 16}" y="${h - 12}" text-anchor="end" fill="#8b9bb4" font-size="10">${esc(pts[pts.length - 1].date)}</text>
      </svg>`;
  }

  function renderCategoryBars(categories, currency) {
    const box = $("categoryBars");
    if (!categories.length) {
      box.innerHTML = `<p class="card-sub">No expense categories available.</p>`;
      return;
    }
    box.innerHTML = categories
      .slice(0, 8)
      .map(
        (c) => `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${esc(c.label || c.category)} <small style="color:var(--text-muted)">(${c.count})</small></span>
          <strong>${fmtMoney(c.amount, currency)} (${esc(c.pct_of_debits)}%)</strong>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Number(c.pct_of_debits || 0))}%"></div></div>
      </div>`
      )
      .join("");
  }

  function renderChannelsAndTop(expenses, currency) {
    const box = $("channelsAndTop");
    const outModes = expenses.outflow_modes || [];
    const inModes = expenses.inflow_modes || [];
    const dests = expenses.top_destinations || [];
    if (!outModes.length && !inModes.length && !dests.length) {
      box.innerHTML = `<p class="card-sub">No channel data available.</p>`;
      return;
    }

    const renderModeGroup = (title, modes, grad) => {
      if (!modes.length) return "";
      const rows = modes
        .map(
          (m) => `
        <div class="bar-row">
          <div class="bar-meta">
            <span><strong>${esc(m.label || m.channel)}</strong> (${m.count} txns)</span>
            <strong>${fmtMoney(m.amount, currency)} (${esc(m.pct)}%)</strong>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Number(m.pct || 0))}%;background:${grad}"></div></div>
        </div>`
        )
        .join("");
      return `<div style="margin-bottom:12px"><div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.04em">${esc(title)}</div>${rows}</div>`;
    };

    const inHtml = renderModeGroup("Inflow Modes (Credits — NEFT / IMPS / UPI separated)", inModes, "linear-gradient(90deg,#10b981,#22c55e)");
    const outHtml = renderModeGroup("Outflow Modes (Debits — NEFT / IMPS / UPI separated)", outModes, "linear-gradient(90deg,#f59e0b,#ef4444)");
    const destHtml = dests.slice(0, 4).length
      ? `<div style="margin-top:10px;border-top:1px solid var(--border);padding-top:10px;font-size:0.8rem;color:var(--text-muted)">
           <strong style="color:var(--text)">Top Destinations:</strong><br/>
           ${dests
             .slice(0, 4)
             .map((d) => `${esc(d.destination)}: ${fmtMoney(d.amount, currency)} (${d.count}x)`)
             .join(" • ")}
         </div>`
      : "";
    box.innerHTML = inHtml + outHtml + destHtml;
  }

  function renderSalarySection(sal, recurringCredits, currency) {
    const chip = $("salaryStatusChip");
    const box = $("salaryDetectionBox");
    if (!chip || !box) return;
    const status = sal.underwriting_status || sal.status || "NONE_IDENTIFIED";
    chip.textContent = status;

    const activeGroup = (sal.confirmed_salary || (sal.count > 0 ? sal : null) || sal.probable_salary);
    if (!activeGroup || !(activeGroup.records || []).length) {
      const recHtml = (recurringCredits || []).length
        ? `<div style="margin-top:8px;font-size:0.82rem;color:var(--text-muted)">
             <strong style="color:var(--text)">Recurring Credits Observed:</strong>
             ${recurringCredits.slice(0, 3).map((r) => `${esc(r.source)} (${r.occurrences}x, median ${fmtMoney(r.median_amount, currency)})`).join(" • ")}
           </div>`
        : "";
      box.innerHTML = `<p class="card-sub">${esc(sal.description || "No explicit or probable recurring salary credits detected in this statement.")}</p>${recHtml}`;
      return;
    }

    const metaRow = `
      <div style="display:flex;flex-wrap:wrap;gap:14px;font-size:0.84rem;margin-bottom:10px">
        <span>Employer: <strong>${esc(activeGroup.employer_name || "Generic / Unspecified")}</strong></span>
        <span>Monthly Median: <strong style="color:var(--emerald)">${fmtMoney(activeGroup.monthly_median, currency)}</strong></span>
        <span>Latest Salary: <strong>${fmtMoney(activeGroup.latest_net_salary, currency)}</strong></span>
        <span>Window: <strong>${esc(activeGroup.expected_credit_window || "—")}</strong></span>
        <span>Continuity: <strong>${esc(activeGroup.continuity || "—")}</strong></span>
      </div>`;

    const recs = (activeGroup.records || [])
      .slice(-6)
      .reverse()
      .map(
        (r) => `
      <div class="finding-item PASS" style="padding:8px 12px;margin-bottom:6px">
        <div class="finding-top">
          <span><strong>${esc(r.actual_credit_date)}</strong> • <span class="chip">${esc(r.channel || "—")}</span> • ${esc(r.employer || "—")}</span>
          <strong style="color:var(--emerald)">${fmtMoney(r.amount, currency)}</strong>
        </div>
        <p class="finding-desc" style="margin:4px 0 0;font-size:0.78rem">${esc(r.narration || "")}</p>
      </div>`
      )
      .join("");
    box.innerHTML = metaRow + recs;
  }

  function renderForensicsTab(tamp, validation, riskIndicators) {
    const findings = tamp.findings || [];
    $("forensicFindingsList").innerHTML = findings.length
      ? findings
          .map(
            (f) => `
          <div class="finding-item ${esc(f.severity)}">
            <div class="finding-top">
              <strong>${esc(f.title)}</strong>
              <div>
                ${f.page ? `<span class="chip">Page ${esc(f.page)}</span>` : ""}
                <span class="sev-tag ${esc(f.severity)}">${esc(f.severity)} • ${esc(f.category)}</span>
              </div>
            </div>
            <p class="finding-desc">${esc(f.description)}</p>
          </div>`
          )
          .join("")
      : `<div class="finding-item PASS">
           <div class="finding-top"><strong>No Tampering Signals Found</strong><span class="sev-tag PASS">CLEAN</span></div>
           <p class="finding-desc">All metadata, font, structural, and visual checks passed cleanly.</p>
         </div>`;

    const checks = validation.checks || [];
    const issues = validation.issues || [];
    $("validationChecksList").innerHTML =
      checks
        .map(
          (c) => `
        <div class="finding-item ${c.passed ? "PASS" : "HIGH"}">
          <div class="finding-top">
            <strong>${esc(c.name)}</strong>
            <span class="sev-tag ${c.passed ? "PASS" : "HIGH"}">${c.passed ? "PASSED" : "FAILED"}</span>
          </div>
          <p class="finding-desc">${esc(c.message || `Expected: ${c.expected}, Actual: ${c.actual}`)}</p>
        </div>`
        )
        .join("") +
      issues
        .map(
          (iss) => `
        <div class="finding-item ${esc(iss.severity)}">
          <div class="finding-top">
            <strong>${esc(iss.code)}</strong>
            <span class="sev-tag ${esc(iss.severity)}">${esc(iss.severity)}</span>
          </div>
          <p class="finding-desc">${esc(iss.message)}</p>
        </div>`
        )
        .join("");

    $("riskIndicatorsList").innerHTML = riskIndicators.length
      ? riskIndicators
          .map(
            (r) => `
          <div class="finding-item ${esc(r.severity)}">
            <div class="finding-top">
              <strong>${esc(r.title)}</strong>
              <span class="sev-tag ${esc(r.severity)}">${esc(r.severity)}</span>
            </div>
            <p class="finding-desc">${esc(r.description)}</p>
          </div>`
          )
          .join("")
      : `<p class="card-sub">No adverse financial risk indicators detected.</p>`;
  }

  // Transactions Table
  function setupTransactions(txs, currency) {
    $("txCountTab").textContent = txs.length;
    const channels = [...new Set(txs.map((t) => t.channel).filter(Boolean))].sort();
    if ($("txChannelFilter")) {
      $("txChannelFilter").innerHTML =
        `<option value="ALL">All Channels</option>` +
        channels.map((ch) => `<option value="${esc(ch)}">${esc(ch)}</option>`).join("");
    }
    const cats = [...new Set(txs.map((t) => t.category).filter(Boolean))].sort();
    $("txCategoryFilter").innerHTML =
      `<option value="ALL">All Categories</option>` +
      cats.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");

    const applyFilter = () => {
      const q = $("txSearch").value.trim().toLowerCase();
      const typeF = $("txTypeFilter").value;
      const chanF = $("txChannelFilter") ? $("txChannelFilter").value : "ALL";
      const catF = $("txCategoryFilter").value;
      const flaggedOnly = $("txFlaggedOnly").checked;
      txFiltered = txs.filter((t) => {
        if (typeF !== "ALL" && t.transaction_type !== typeF) return false;
        if (chanF !== "ALL" && t.channel !== chanF) return false;
        if (catF !== "ALL" && t.category !== catF) return false;
        if (flaggedOnly && (!t.flags || t.flags.length === 0)) return false;
        if (q) {
          const hay = `${t.id} ${t.date} ${t.narration} ${t.counterparty || ""} ${t.channel || ""}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      txPage = 1;
      renderTxPage(currency);
    };

    $("txSearch").oninput = applyFilter;
    $("txTypeFilter").onchange = applyFilter;
    if ($("txChannelFilter")) $("txChannelFilter").onchange = applyFilter;
    $("txCategoryFilter").onchange = applyFilter;
    $("txFlaggedOnly").onchange = applyFilter;
    applyFilter();
  }

  function renderTxPage(currency) {
    const start = (txPage - 1) * TX_PAGE_SIZE;
    const slice = txFiltered.slice(start, start + TX_PAGE_SIZE);
    $("txTableBody").innerHTML = slice.length
      ? slice
          .map((t) => {
            const flags = t.flags || [];
            const hasBreak = flags.includes("BALANCE_MISMATCH");
            return `
            <tr class="${hasBreak ? "flagged-row" : ""}">
              <td style="font-family:var(--mono)">${esc(t.id)}</td>
              <td style="white-space:nowrap">${esc(t.date)}</td>
              <td class="narration-cell">${esc(t.narration)}</td>
              <td>${esc(t.counterparty || "—")}</td>
              <td><span class="chip">${esc(t.channel || "—")}</span></td>
              <td><span class="chip">${esc(t.category || "—")}</span></td>
              <td class="num neg">${Number(t.debit) > 0 ? fmtMoney(t.debit, currency) : "—"}</td>
              <td class="num pos">${Number(t.credit) > 0 ? fmtMoney(t.credit, currency) : "—"}</td>
              <td class="num">${t.balance !== null && t.balance !== undefined ? fmtMoney(t.balance, currency) : "—"}</td>
              <td>${esc(t.source_page ?? "—")}</td>
              <td>${flags.length ? flags.map((f) => `<span class="sev-tag HIGH">${esc(f)}</span>`).join(" ") : `<span class="sev-tag PASS">OK</span>`}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="11" style="text-align:center;color:var(--text-muted);padding:24px">No matching transactions.</td></tr>`;

    const totalPages = Math.max(1, Math.ceil(txFiltered.length / TX_PAGE_SIZE));
    $("txPagination").innerHTML = `
      <span>Showing ${txFiltered.length ? start + 1 : 0}–${Math.min(start + TX_PAGE_SIZE, txFiltered.length)} of ${txFiltered.length} transactions</span>
      <div style="display:flex;gap:8px">
        <button id="prevTxPg" class="btn btn-ghost btn-sm" ${txPage <= 1 ? "disabled" : ""}>Prev</button>
        <span style="padding:4px 8px">Page ${txPage} / ${totalPages}</span>
        <button id="nextTxPg" class="btn btn-ghost btn-sm" ${txPage >= totalPages ? "disabled" : ""}>Next</button>
      </div>`;
    $("prevTxPg")?.addEventListener("click", () => {
      if (txPage > 1) { txPage--; renderTxPage(currency); }
    });
    $("nextTxPg")?.addEventListener("click", () => {
      if (txPage < totalPages) { txPage++; renderTxPage(currency); }
    });
  }

  // JSON Response Views
  function syntaxHighlight(jsonStr) {
    const escaped = esc(jsonStr);
    return escaped.replace(
      /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
      (match) => {
        let cls = "j-num";
        if (/^"/.test(match)) {
          cls = /:$/.test(match) ? "j-key" : "j-str";
        } else if (/true|false/.test(match)) {
          cls = "j-bool";
        } else if (/null/.test(match)) {
          cls = "j-null";
        }
        return `<span class="${cls}">${match}</span>`;
      }
    );
  }

  function buildJsonTree(key, val, depth = 0) {
    const label = key !== null ? `<span class="j-key">"${esc(key)}"</span>: ` : "";
    if (val === null) return `<div>${label}<span class="j-null">null</span></div>`;
    if (typeof val !== "object") {
      const cls = typeof val === "string" ? "j-str" : typeof val === "boolean" ? "j-bool" : "j-num";
      const disp = typeof val === "string" ? `"${esc(val)}"` : esc(val);
      return `<div>${label}<span class="${cls}">${disp}</span></div>`;
    }
    const isArr = Array.isArray(val);
    const entries = isArr ? val.map((v, i) => [i, v]) : Object.entries(val);
    const openBr = isArr ? "[" : "{";
    const closeBr = isArr ? "]" : "}";
    const collapsed = depth >= 2 || (isArr && entries.length > 20);
    const wrapper = document.createElement("div");
    const header = document.createElement("div");
    header.innerHTML = `<span class="tree-toggle">${collapsed ? "▶" : "▼"} ${label}${openBr} <small style="color:var(--text-muted)">${entries.length} ${isArr ? "items" : "keys"}</small> ${collapsed ? closeBr : ""}</span>`;
    const body = document.createElement("div");
    body.className = "tree-node" + (collapsed ? " hidden" : "");

    let populated = false;
    const end = document.createElement("div");
    end.textContent = closeBr;
    if (collapsed) end.classList.add("hidden");

    const populate = () => {
      if (populated) return;
      populated = true;
      entries.slice(0, 500).forEach(([k, v]) => {
        const child = buildJsonTree(isArr ? null : k, v, depth + 1);
        if (typeof child === "string") {
          const d = document.createElement("div");
          d.innerHTML = child;
          body.appendChild(d);
        } else {
          body.appendChild(child);
        }
      });
      if (entries.length > 500) {
        const more = document.createElement("div");
        more.style.color = "var(--text-muted)";
        more.textContent = `... (${entries.length - 500} more items — switch to Raw JSON or Download to view all)`;
        body.appendChild(more);
      }
    };

    wrapper.appendChild(header);
    wrapper.appendChild(body);
    wrapper.appendChild(end);

    if (!collapsed) {
      populate();
    }

    header.querySelector(".tree-toggle").addEventListener("click", () => {
      populate();
      const isHidden = body.classList.toggle("hidden");
      end.classList.toggle("hidden", isHidden);
      header.querySelector(".tree-toggle").innerHTML = `${isHidden ? "▶" : "▼"} ${label}${openBr} <small style="color:var(--text-muted)">${entries.length} ${isArr ? "items" : "keys"}</small> ${isHidden ? closeBr : ""}`;
    });

    return wrapper;
  }

  function renderJsonViews(report) {
    const rawStr = JSON.stringify(report, null, 2);
    // Avoid freezing DOM if sample JSON is huge (600+ KB): cap highlighted preview or render cleanly
    const renderRaw = (filterText = "") => {
      let target = report;
      if (filterText.trim()) {
        const q = filterText.trim().toLowerCase();
        const filtered = {};
        Object.entries(report).forEach(([k, v]) => {
          if (k.toLowerCase().includes(q) || JSON.stringify(v).toLowerCase().includes(q)) {
            filtered[k] = v;
          }
        });
        target = filtered;
      }
      const str = JSON.stringify(target, null, 2);
      if (str.length > 250000) {
        $("jsonRawView").textContent = str.slice(0, 250000) + "\n\n... [Preview truncated at 250KB for browser responsiveness — use Interactive Tree, Filter, Copy, or Download .json for full file]";
      } else {
        $("jsonRawView").innerHTML = syntaxHighlight(str);
      }
    };

    renderRaw();
    $("jsonSearchInput").oninput = (e) => renderRaw(e.target.value);

    const treeContainer = $("jsonTreeView");
    treeContainer.innerHTML = "";
    treeContainer.appendChild(buildJsonTree(null, report, 0));

    $("jsonRawBtn").onclick = () => {
      $("jsonRawBtn").classList.add("active");
      $("jsonTreeBtn").classList.remove("active");
      $("jsonRawView").classList.remove("hidden");
      $("jsonTreeView").classList.add("hidden");
    };
    $("jsonTreeBtn").onclick = () => {
      $("jsonTreeBtn").classList.add("active");
      $("jsonRawBtn").classList.remove("active");
      $("jsonTreeView").classList.remove("hidden");
      $("jsonRawView").classList.add("hidden");
    };

    $("copyJsonBtn").onclick = async () => {
      await navigator.clipboard.writeText(rawStr);
      $("copyJsonBtn").textContent = "Copied!";
      setTimeout(() => ($("copyJsonBtn").textContent = "Copy JSON"), 1600);
    };

    $("downloadJsonBtn").onclick = () => {
      const blob = new Blob([rawStr], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${report.report_id || "statement-report"}.json`;
      a.click();
      URL.revokeObjectURL(url);
    };
  }

  // RAG Ask PDF
  async function submitRagQuestion(question) {
    if (!currentReport || !question.trim()) return;
    const box = $("ragMessages");
    const emptyEl = box.querySelector(".rag-empty");
    if (emptyEl) emptyEl.remove();

    const userMsg = document.createElement("div");
    userMsg.className = "rag-msg user";
    userMsg.textContent = question;
    box.appendChild(userMsg);

    const loadingMsg = document.createElement("div");
    loadingMsg.className = "rag-msg assistant";
    loadingMsg.textContent = "Searching PDF chunks and generating answer...";
    box.appendChild(loadingMsg);
    box.scrollTop = box.scrollHeight;

    $("ragAskBtn").disabled = true;
    try {
      const payload = {
        source_sha256: currentReport.source_sha256,
        question: question.trim(),
        model: $("modelSelect").value,
        report: currentReport,
      };
      const overrideKey = $("apiKeyOverride").value.trim();
      if (overrideKey) payload.api_key = overrideKey;

      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      $("ragIndexChip").textContent = `Chunks indexed: ${data.chunks_indexed} (${data.retrieval_method})`;
      const sourcesHtml = (data.sources || [])
        .map((s) => `<span class="chip">${esc(s.section)}${s.page ? ` • Pg ${esc(s.page)}` : ""} (${esc(s.score)})</span>`)
        .join("");

      loadingMsg.innerHTML = `
        <div style="white-space:pre-wrap">${esc(data.answer)}</div>
        <div class="rag-sources">
          <span>Retrieved sources (${data.token_usage?.total_tokens || 0} tokens):</span>
          ${sourcesHtml}
        </div>`;
    } catch (err) {
      loadingMsg.className = "rag-msg error";
      loadingMsg.textContent = `RAG Error: ${err.message}`;
    } finally {
      $("ragAskBtn").disabled = false;
      box.scrollTop = box.scrollHeight;
    }
  }

  $("ragForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("ragInput").value.trim();
    if (!q) return;
    $("ragInput").value = "";
    submitRagQuestion(q);
  });

  document.querySelectorAll(".rag-chip").forEach((btn) => {
    btn.addEventListener("click", () => submitRagQuestion(btn.dataset.q));
  });

  checkHealth();
})();
