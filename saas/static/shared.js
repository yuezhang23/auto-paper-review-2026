// Tiny shared helpers for every page — no framework, no build step (matches the pattern
// dashboard/static/app.js already uses in this repo). One auth token in localStorage, one
// fetch wrapper that attaches it.
const TOKEN_KEY = "saas_token";

function getToken() {
  return localStorage.getItem(TOKEN_KEY);
}

function setToken(token) {
  localStorage.setItem(TOKEN_KEY, token);
}

function clearToken() {
  localStorage.removeItem(TOKEN_KEY);
}

async function api(path, { method = "GET", body } = {}) {
  const headers = { "Content-Type": "application/json" };
  const token = getToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (res.status === 401) {
    clearToken();
    window.location.href = "/static/index.html";
    throw new Error("not authenticated");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail ? JSON.stringify(data.detail) : res.statusText);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function requireAuth() {
  if (!getToken()) {
    window.location.href = "/static/index.html";
  }
}

function nav(active) {
  const links = [
    ["index.html", "Home"],
    ["papers.html", "Papers"],
    ["presubmission.html", "Pre-submission"],
    ["review.html", "Review"],
    ["novelty.html", "Novelty (premium)"],
    ["chat.html", "Chat"],
    ["usage.html", "Usage"],
    ["billing.html", "Billing"],
  ];
  return links
    .map(([href, label]) =>
      `<a href="${href}" class="${href === active ? "active" : ""}">${label}</a>`
    )
    .join("");
}
