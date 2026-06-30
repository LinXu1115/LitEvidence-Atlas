const nativeFetch = window.fetch.bind(window);
let fetchInstalled = false;

function isSameOriginApi(input) {
  const rawUrl = typeof input === "string" ? input : input?.url;
  if (!rawUrl) return false;
  const url = new URL(rawUrl, location.origin);
  const localHosts = new Set(["localhost", "127.0.0.1"]);
  const trustedHost = url.hostname === location.hostname
    || (localHosts.has(url.hostname) && localHosts.has(location.hostname));
  return trustedHost && url.pathname.startsWith("/api/");
}

export const supabase = {
  auth: {
    async getSession() {
      return {
        data: {
          session: {
            access_token: "local-dev-token",
            user: { id: "local-user", email: "local@litkb.local" },
          },
        },
        error: null,
      };
    },
    async signOut() {
      return { error: null };
    },
  },
};

export async function getAccessToken() {
  return "local-dev-token";
}

export async function authFetch(input, init = {}) {
  const headers = new Headers(init.headers || {});
  if (isSameOriginApi(input) && !headers.has("Authorization")) {
    headers.set("Authorization", "Bearer local-dev-token");
  }
  return nativeFetch(input, { ...init, headers });
}

export function installAuthFetch() {
  if (fetchInstalled) return;
  window.fetch = authFetch;
  window.authFetch = authFetch;
  fetchInstalled = true;
}

export async function requireLogin() {
  installAuthFetch();
  return {
    access_token: "local-dev-token",
    user: { id: "local-user", email: "local@litkb.local" },
  };
}

export async function logout() {
  location.href = "index.html";
}

installAuthFetch();
window.authFetch = authFetch;
window.logout = logout;
