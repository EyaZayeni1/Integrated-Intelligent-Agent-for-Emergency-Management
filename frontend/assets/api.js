const API_ROOT = "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_ROOT}${path}`, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  const payload = await response.json();
  if (!response.ok) {
    const error = new Error(
      typeof payload.detail === "string"
        ? payload.detail
        : JSON.stringify(payload.detail ?? payload),
    );
    error.payload = payload;
    throw error;
  }
  return payload;
}

export const api = {
  state: () => request("/state"),
  start: () => request("/start", { method: "POST" }),
  pause: () => request("/pause", { method: "POST" }),
  resume: () => request("/resume", { method: "POST" }),
  reset: (scenario) =>
    request(`/reset${scenario ? `?scenario=${encodeURIComponent(scenario)}` : ""}`, {
      method: "POST",
    }),
  step: () => request("/step", { method: "POST" }),
  speed: (speed) =>
    request("/speed", {
      method: "POST",
      body: JSON.stringify({ speed }),
    }),
  event: (event) =>
    request("/events", {
      method: "POST",
      body: JSON.stringify(event),
    }),
  randomCriticalPatient: () =>
    request("/events/random-critical-patient", { method: "POST" }),
  randomPatient: () => request("/events/random-patient", { method: "POST" }),
  professorDemoCriticalPatient: () =>
    request("/events/professor-demo-critical-patient", { method: "POST" }),
  trigger: (kind) =>
    request(`/events/${encodeURIComponent(kind)}`, { method: "POST" }),
};
