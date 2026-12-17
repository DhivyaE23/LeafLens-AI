const API_BASE = import.meta.env.VITE_API_URL || "/api";


async function parseResponse(response) {
  const text = await response.text();

  if (!text) {
    throw new Error(`Server returned an empty response (${response.status}).`);
  }

  try {
    return JSON.parse(text);
  } catch (error) {
    if (error instanceof SyntaxError) {
      throw new Error(
        `Server returned an invalid response (${response.status}).`,
      );
    }
    throw error;
  }
}


export async function getModels() {
  const response = await fetch(`${API_BASE}/models`);
  const body = await parseResponse(response);
  if (!response.ok) throw new Error(body.detail || "Could not load models.");
  return body;
}


export async function predictImage(file, modelId) {
  const form = new FormData();
  form.append("file", file);
  form.append("model_id", modelId);

  const response = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: form,
  });

  const body = await parseResponse(response);
  if (!response.ok) {
    throw new Error(body.detail || "Prediction failed.");
  }
  return body;
}


export async function getHistory() {
  const response = await fetch(`${API_BASE}/history`);
  const body = await parseResponse(response);
  if (!response.ok) throw new Error(body.detail || "Could not load history.");
  return body;
}
