const API_BASE = import.meta.env.VITE_API_URL || "/api";


export async function getModels() {
  const response = await fetch(`${API_BASE}/models`);
  if (!response.ok) throw new Error("Could not load models.");
  return response.json();
}


export async function predictImage(file, modelId) {
  const form = new FormData();
  form.append("file", file);
  form.append("model_id", modelId);

  const response = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: form,
  });

  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.detail || "Prediction failed.");
  }
  return body;
}


export async function getHistory() {
  const response = await fetch(`${API_BASE}/history`);
  if (!response.ok) throw new Error("Could not load history.");
  return response.json();
}
