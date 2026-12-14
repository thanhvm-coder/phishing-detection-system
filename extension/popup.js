const API_BASE_URL = "http://127.0.0.1:5000";
const API_HEALTH_URL = `${API_BASE_URL}/api/health`;
const API_BATCH_URL = `${API_BASE_URL}/api/check-urls`;
const MAX_BATCH_URLS = 50;

let latestBatchData = null;
let activeFilter = "all";

async function checkApiHealth() {
  const pill = document.getElementById("api-status");
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1200);
  try {
    const resp = await fetch(API_HEALTH_URL, { signal: controller.signal });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    pill.textContent = `Online · ${data.model_mode || "ensemble"}`;
    pill.className = "pill online";
  } catch {
    pill.textContent = "API Offline";
    pill.className = "pill offline";
  } finally {
    clearTimeout(timer);
  }
}

function renderCurrentTab(tab, storedResult) {
  const badge = document.getElementById("verdict-badge");
  const urlEl = document.getElementById("current-url");
  const scoreEl = document.getElementById("risk-score");
  const latencyEl = document.getElementById("latency-ms");

  const displayUrl = (storedResult && storedResult.url) || (tab && tab.url) || "Không có URL";
  urlEl.textContent = displayUrl;
  urlEl.title = displayUrl;

  if (!storedResult) {
    badge.textContent = "Trang nội bộ";
    badge.className = "status-badge status-neutral";
    scoreEl.textContent = "—";
    latencyEl.textContent = "—";
    return;
  }

  if (storedResult.status === "phishing" || storedResult.is_phishing) {
    badge.textContent = "PHISHING";
    badge.className = "status-badge status-phishing";
  } else if (storedResult.status === "safe") {
    badge.textContent = "An toàn";
    badge.className = "status-badge status-safe";
  } else if (storedResult.status === "offline") {
    badge.textContent = "Offline";
    badge.className = "status-badge status-neutral";
  } else {
    badge.textContent = storedResult.status === "paused" ? "Tạm dừng" : "Cho phép tạm";
    badge.className = "status-badge status-neutral";
  }

  scoreEl.textContent =
    typeof storedResult.risk_score === "number"
      ? `${(storedResult.risk_score * 100).toFixed(2)}%`
      : "—";
  latencyEl.textContent =
    typeof storedResult.latency_ms === "number"
      ? `${storedResult.latency_ms.toFixed(2)} ms`
      : "—";
}

function parseInputUrls(rawText) {
  const lines = String(rawText || "").split(/\r?\n/);
  const uniqueUrls = [];
  const seen = new Set();
  let duplicatesRemoved = 0;

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      continue;
    }
    if (seen.has(trimmed)) {
      duplicatesRemoved += 1;
      continue;
    }
    seen.add(trimmed);
    uniqueUrls.push(trimmed);
  }
  return { urls: uniqueUrls, duplicatesRemoved };
}

function updateUrlCounter() {
  const input = document.getElementById("batch-urls-input");
  const counter = document.getElementById("url-counter");
  const { urls } = parseInputUrls(input.value);
  counter.textContent = `${urls.length} / ${MAX_BATCH_URLS} URL`;
  counter.className =
    urls.length > MAX_BATCH_URLS ? "counter-pill over-limit" : "counter-pill";
}

function showFeedback(message, type) {
  const box = document.getElementById("batch-feedback");
  if (!message) {
    box.textContent = "";
    box.className = "feedback-banner hidden";
    return;
  }
  box.textContent = message;
  box.className = `feedback-banner ${type === "error" ? "feedback-error" : "feedback-info"}`;
}

function formatScorePercent(val) {
  return typeof val === "number" ? `${(val * 100).toFixed(2)}%` : "N/A";
}

function renderBatchSummary(summary) {
  const section = document.getElementById("summary-section");
  section.classList.remove("hidden");

  const total = Number(summary.total_scanned || 0);
  const benign = Number(summary.benign_count || 0);
  const phishing = Number(summary.phishing_count || 0);
  const rate = Number(summary.phishing_rate_percent || 0);
  const latency = Number(summary.total_latency_ms || 0);
  const cacheHits = Number(summary.cache_hits || 0);

  document.getElementById("kpi-total").textContent = String(total);
  document.getElementById("kpi-benign").textContent = String(benign);
  document.getElementById("kpi-phishing").textContent = String(phishing);
  document.getElementById("batch-latency-badge").textContent = `${latency.toFixed(2)} ms`;
  document.getElementById("phishing-rate-text").textContent = `Tỷ lệ rủi ro: ${rate.toFixed(1)}%`;
  document.getElementById("cache-hit-text").textContent = `Cache hits: ${cacheHits}`;

  const safePct = total > 0 ? (benign / total) * 100 : 0;
  const phishPct = total > 0 ? (phishing / total) * 100 : 0;
  document.getElementById("ratio-safe-bar").style.width = `${safePct}%`;
  document.getElementById("ratio-phish-bar").style.width = `${phishPct}%`;
}

function renderBatchResults(data) {
  const resultsSection = document.getElementById("results-section");
  const container = document.getElementById("results-list");
  resultsSection.classList.remove("hidden");
  container.textContent = "";

  const allResults = Array.isArray(data.results) ? data.results : [];
  const filtered = allResults.filter((item) => {
    if (activeFilter === "phishing") {
      return Boolean(item.is_phishing);
    }
    if (activeFilter === "benign") {
      return !item.is_phishing;
    }
    return true;
  });

  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "Không có URL nào thuộc bộ lọc đã chọn.";
    container.appendChild(empty);
    return;
  }

  for (const item of filtered) {
    const isPhish = Boolean(item.is_phishing);
    const card = document.createElement("article");
    card.className = `result-item ${isPhish ? "is-phishing" : "is-safe"}`;

    const topRow = document.createElement("div");
    topRow.className = "result-top";

    const badge = document.createElement("span");
    badge.className = `status-badge ${isPhish ? "status-phishing" : "status-safe"}`;
    badge.textContent = isPhish ? "LỪA ĐẢO" : "AN TOÀN";

    const riskEl = document.createElement("span");
    riskEl.className = "risk-pill";
    riskEl.textContent = `Risk Score: ${formatScorePercent(item.risk_score)}`;

    topRow.appendChild(badge);
    topRow.appendChild(riskEl);
    card.appendChild(topRow);

    const urlEl = document.createElement("p");
    urlEl.className = "result-url";
    urlEl.textContent = String(item.url || item.normalized_url || "");
    card.appendChild(urlEl);

    const scoresRow = document.createElement("div");
    scoresRow.className = "score-chips";
    const scores = item.model_scores || {};

    if (typeof scores.xgboost === "number") {
      const chip = document.createElement("span");
      chip.className = "score-chip";
      chip.textContent = `XGBoost: ${formatScorePercent(scores.xgboost)}`;
      scoresRow.appendChild(chip);
    }
    if (typeof scores.urlnet === "number") {
      const chip = document.createElement("span");
      chip.className = "score-chip";
      chip.textContent = `URLNet: ${formatScorePercent(scores.urlnet)}`;
      scoresRow.appendChild(chip);
    }
    if (typeof item.latency_ms === "number") {
      const chip = document.createElement("span");
      chip.className = "score-chip";
      chip.textContent = item.cached ? `Cache · ${item.latency_ms}ms` : `${item.latency_ms}ms`;
      scoresRow.appendChild(chip);
    }
    card.appendChild(scoresRow);

    if (Array.isArray(item.reasons) && item.reasons.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "reasons-list";
      for (const reason of item.reasons) {
        const li = document.createElement("li");
        li.textContent = String(reason);
        ul.appendChild(li);
      }
      card.appendChild(ul);
    }

    container.appendChild(card);
  }
}

function escapeCsvCell(value) {
  const str = String(value ?? "");
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function exportResultsCsv() {
  if (!latestBatchData || !Array.isArray(latestBatchData.results)) {
    return;
  }
  const headers = [
    "URL",
    "Normalized_URL",
    "Status",
    "Risk_Score_Percent",
    "XGBoost_Percent",
    "URLNet_Percent",
    "Reasons",
    "Cached",
    "Latency_ms"
  ];
  const rows = [headers.join(",")];

  for (const item of latestBatchData.results) {
    const scores = item.model_scores || {};
    const row = [
      item.url || "",
      item.normalized_url || "",
      item.is_phishing ? "Phishing" : "Benign",
      typeof item.risk_score === "number" ? (item.risk_score * 100).toFixed(2) : "",
      typeof scores.xgboost === "number" ? (scores.xgboost * 100).toFixed(2) : "",
      typeof scores.urlnet === "number" ? (scores.urlnet * 100).toFixed(2) : "",
      Array.isArray(item.reasons) ? item.reasons.join(" | ") : "",
      item.cached ? "true" : "false",
      typeof item.latency_ms === "number" ? item.latency_ms.toFixed(3) : ""
    ].map(escapeCsvCell);
    rows.push(row.join(","));
  }

  const csvContent = "\uFEFF" + rows.join("\r\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");

  const link = document.createElement("a");
  link.href = url;
  link.download = `phishing_batch_report_${stamp}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

async function runBatchAnalysis() {
  const input = document.getElementById("batch-urls-input");
  const analyzeBtn = document.getElementById("analyze-batch-btn");
  const { urls, duplicatesRemoved } = parseInputUrls(input.value);

  if (urls.length === 0) {
    showFeedback("Vui lòng nhập ít nhất 1 URL hợp lệ trước khi phân tích.", "error");
    return;
  }
  if (urls.length > MAX_BATCH_URLS) {
    showFeedback(
      `Danh sách có ${urls.length} URL duy nhất, vượt giới hạn tối đa ${MAX_BATCH_URLS} URL/lần.`,
      "error"
    );
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Đang phân tích...";
  showFeedback("", "info");

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10000);

  try {
    const resp = await fetch(API_BATCH_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ urls }),
      signal: controller.signal
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }

    latestBatchData = data;
    await chrome.storage.local.set({
      lastBatchReport: {
        rawInput: input.value,
        data
      }
    });

    const notes = [];
    if (duplicatesRemoved > 0) {
      notes.push(`Đã tự động loại bỏ ${duplicatesRemoved} URL trùng lặp.`);
    }
    if (Array.isArray(data.invalid_urls) && data.invalid_urls.length > 0) {
      const badList = data.invalid_urls.map((x) => x.url).join(", ");
      notes.push(`Bỏ qua ${data.invalid_urls.length} URL sai định dạng: ${badList}`);
    }
    if (notes.length > 0) {
      showFeedback(notes.join(" "), "info");
    }

    renderBatchSummary(data.summary);
    renderBatchResults(data);
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Không thể kết nối Flask Backend (127.0.0.1:5000).";
    showFeedback(`Lỗi phân tích: ${message}`, "error");
  } finally {
    clearTimeout(timer);
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Phân tích ngay";
  }
}

async function clearBatchWorkspace() {
  document.getElementById("batch-urls-input").value = "";
  updateUrlCounter();
  showFeedback("", "info");
  latestBatchData = null;
  document.getElementById("summary-section").classList.add("hidden");
  document.getElementById("results-section").classList.add("hidden");
  document.getElementById("results-list").textContent = "";
  await chrome.storage.local.remove("lastBatchReport");
}

function setActiveFilter(nextFilter) {
  activeFilter = nextFilter;
  for (const btn of document.querySelectorAll(".filter-tab")) {
    btn.classList.toggle("active", btn.dataset.filter === nextFilter);
  }
  if (latestBatchData) {
    renderBatchResults(latestBatchData);
  }
}

async function initPopup() {
  await checkApiHealth();

  const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const stored = await chrome.storage.local.get({
    protectionEnabled: true,
    tabResults: {},
    lastBatchReport: null
  });

  const toggle = document.getElementById("protection-toggle");
  toggle.checked = Boolean(stored.protectionEnabled);

  let tabResult = activeTab ? stored.tabResults[String(activeTab.id)] : null;
  if (activeTab && activeTab.url && activeTab.url.startsWith(chrome.runtime.getURL("blocked.html"))) {
    const params = new URL(activeTab.url).searchParams;
    tabResult = {
      url: params.get("target") || activeTab.url,
      status: "phishing",
      is_phishing: true,
      risk_score: Number(params.get("score") || 0),
      latency_ms: Number(params.get("latency_ms") || 0)
    };
  }
  renderCurrentTab(activeTab, tabResult);

  if (stored.lastBatchReport && stored.lastBatchReport.data) {
    document.getElementById("batch-urls-input").value = stored.lastBatchReport.rawInput || "";
    updateUrlCounter();
    latestBatchData = stored.lastBatchReport.data;
    renderBatchSummary(latestBatchData.summary);
    renderBatchResults(latestBatchData);
  } else {
    updateUrlCounter();
  }

  toggle.addEventListener("change", async () => {
    await chrome.storage.local.set({ protectionEnabled: toggle.checked });
  });

  document.getElementById("recheck-btn").addEventListener("click", async () => {
    if (!activeTab || !activeTab.url) {
      return;
    }
    await chrome.runtime.sendMessage({
      type: "RECHECK_TAB",
      tabId: activeTab.id,
      url: activeTab.url
    });
    const refreshed = await chrome.storage.local.get({ tabResults: {} });
    renderCurrentTab(activeTab, refreshed.tabResults[String(activeTab.id)]);
  });

  document.getElementById("clear-allowlist-btn").addEventListener("click", async () => {
    await chrome.storage.local.set({ allowlist: {} });
  });

  document.getElementById("batch-urls-input").addEventListener("input", updateUrlCounter);
  document.getElementById("analyze-batch-btn").addEventListener("click", () => {
    void runBatchAnalysis();
  });
  document.getElementById("clear-batch-btn").addEventListener("click", () => {
    void clearBatchWorkspace();
  });
  document.getElementById("export-csv-btn").addEventListener("click", exportResultsCsv);

  for (const btn of document.querySelectorAll(".filter-tab")) {
    btn.addEventListener("click", () => {
      setActiveFilter(btn.dataset.filter || "all");
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  void initPopup();
});
