// One place that reacts to a missing or expired login (HTTP 401 from the API).

let redirecting = false;

export function handleUnauthorized() {
  if (redirecting || window.location.pathname === "/login") return;
  redirecting = true;
  sessionStorage.setItem("authMessage", "Your session has expired. Please log in again.");
  window.location.assign("/login");
}

// fetch() with the login cookie attached and a redirect to /login on 401.
export async function apiFetch(url, options = {}) {
  const response = await fetch(url, { credentials: "include", ...options });
  if (response.status === 401) {
    handleUnauthorized();
    throw new Error("Session expired");
  }
  return response;
}
