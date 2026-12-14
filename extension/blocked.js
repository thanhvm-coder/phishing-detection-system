document.addEventListener("DOMContentLoaded", () => {
  const params = new URLSearchParams(window.location.search);
  const targetUrl = params.get("target") || "";
  const scoreRaw = Number(params.get("score") || "0");
  let reasons = [];
  try {
    const parsed = JSON.parse(params.get("reasons") || "[]");
    if (Array.isArray(parsed)) {
      reasons = parsed;
    }
  } catch {
    reasons = [];
  }

  document.getElementById("blocked-url").textContent = targetUrl || "Không xác định";
  document.getElementById("risk-score").textContent = `${(scoreRaw * 100).toFixed(2)}%`;

  const reasonsList = document.getElementById("reasons-list");
  reasonsList.textContent = "";
  if (reasons.length === 0) {
    const li = document.createElement("li");
    li.textContent = "Mô hình phát hiện cấu trúc URL khớp với mẫu trang lừa đảo.";
    reasonsList.appendChild(li);
  } else {
    for (const reason of reasons) {
      const li = document.createElement("li");
      li.textContent = String(reason);
      reasonsList.appendChild(li);
    }
  }

  document.getElementById("back-btn").addEventListener("click", () => {
    if (window.history.length > 1) {
      window.history.back();
    } else {
      window.location.href = "about:blank";
    }
  });

  document.getElementById("proceed-btn").addEventListener("click", async () => {
    if (!targetUrl) {
      return;
    }
    await chrome.runtime.sendMessage({
      type: "ALLOWLIST_URL",
      url: targetUrl
    });
    window.location.href = targetUrl;
  });
});
