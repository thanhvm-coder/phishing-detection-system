const API_CHECK_URL = "http://127.0.0.1:5000/api/check-url";
const REQUEST_TIMEOUT_MS = 1500;
const ALLOWLIST_TTL_MS = 15 * 60 * 1000;

function isInspectableUrl(rawUrl) {
  if (!rawUrl || typeof rawUrl !== "string") {
    return false;
  }
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return false;
    }
    const host = parsed.hostname.toLowerCase();
    if (host === "127.0.0.1" || host === "localhost") {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function getStorageState() {
  const stored = await chrome.storage.local.get({
    protectionEnabled: true,
    allowlist: {},
    tabResults: {}
  });
  return stored;
}

async function isAllowlisted(rawUrl) {
  const { allowlist } = await getStorageState();
  const now = Date.now();
  let changed = false;
  const cleaned = {};

  for (const [key, expiresAt] of Object.entries(allowlist)) {
    if (typeof expiresAt === "number" && expiresAt > now) {
      cleaned[key] = expiresAt;
    } else {
      changed = true;
    }
  }

  if (changed) {
    await chrome.storage.local.set({ allowlist: cleaned });
  }

  try {
    const host = new URL(rawUrl).hostname.toLowerCase();
    return Boolean(cleaned[rawUrl] || cleaned[host]);
  } catch {
    return Boolean(cleaned[rawUrl]);
  }
}

async function setTabBadge(tabId, text, color) {
  try {
    await chrome.action.setBadgeText({ tabId, text });
    await chrome.action.setBadgeBackgroundColor({ tabId, color });
  } catch {
    // Tab may have closed before badge update
  }
}

async function saveTabResult(tabId, result) {
  const { tabResults } = await getStorageState();
  tabResults[String(tabId)] = {
    ...result,
    checkedAt: new Date().toISOString()
  };
  await chrome.storage.local.set({ tabResults });
}

async function checkTabUrl(tabId, targetUrl) {
  if (!isInspectableUrl(targetUrl)) {
    await setTabBadge(tabId, "", "#6b7280");
    return;
  }

  const { protectionEnabled } = await getStorageState();
  if (!protectionEnabled) {
    await setTabBadge(tabId, "PAU", "#6b7280");
    await saveTabResult(tabId, {
      url: targetUrl,
      status: "paused",
      is_phishing: false,
      reasons: []
    });
    return;
  }

  if (await isAllowlisted(targetUrl)) {
    await setTabBadge(tabId, "ALW", "#f59e0b");
    await saveTabResult(tabId, {
      url: targetUrl,
      status: "allowlisted",
      is_phishing: false,
      reasons: ["Người dùng đã tạm thời cho phép truy cập trang này (15 phút)."]
    });
    return;
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(API_CHECK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: targetUrl }),
      signal: controller.signal
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    await saveTabResult(tabId, {
      ...data,
      status: data.is_phishing ? "phishing" : "safe"
    });

    if (data.is_phishing) {
      await setTabBadge(tabId, "!", "#dc2626");
      const blockedParams = new URLSearchParams({
        target: targetUrl,
        score: String(data.risk_score ?? 0),
        latency_ms: String(data.latency_ms ?? 0),
        reasons: JSON.stringify(Array.isArray(data.reasons) ? data.reasons : [])
      });
      const blockedPageUrl = `${chrome.runtime.getURL("blocked.html")}?${blockedParams.toString()}`;
      await chrome.tabs.update(tabId, { url: blockedPageUrl });
    } else {
      await setTabBadge(tabId, "OK", "#16a34a");
    }
  } catch (err) {
    // Fail-open when backend API is offline or times out so browsing is never blocked
    await setTabBadge(tabId, "OFF", "#6b7280");
    await saveTabResult(tabId, {
      url: targetUrl,
      status: "offline",
      is_phishing: false,
      error: err instanceof Error ? err.message : "Backend unavailable",
      reasons: []
    });
  } finally {
    clearTimeout(timeoutId);
  }
}

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  const candidateUrl = changeInfo.url || (changeInfo.status === "loading" ? tab.url : null);
  if (!candidateUrl) {
    return;
  }
  if (candidateUrl.startsWith(chrome.runtime.getURL("blocked.html"))) {
    return;
  }
  void checkTabUrl(tabId, candidateUrl);
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  const { tabResults } = await getStorageState();
  if (Object.prototype.hasOwnProperty.call(tabResults, String(tabId))) {
    delete tabResults[String(tabId)];
    await chrome.storage.local.set({ tabResults });
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message !== "object") {
    return false;
  }

  if (message.type === "RECHECK_TAB" && typeof message.tabId === "number" && message.url) {
    checkTabUrl(message.tabId, message.url)
      .then(() => sendResponse({ ok: true }))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }

  if (message.type === "ALLOWLIST_URL" && typeof message.url === "string") {
    (async () => {
      const { allowlist } = await getStorageState();
      const expiresAt = Date.now() + ALLOWLIST_TTL_MS;
      allowlist[message.url] = expiresAt;
      try {
        const host = new URL(message.url).hostname.toLowerCase();
        allowlist[host] = expiresAt;
      } catch {
        // Keep exact URL key only
      }
      await chrome.storage.local.set({ allowlist });
      sendResponse({ ok: true });
    })();
    return true;
  }

  return false;
});
