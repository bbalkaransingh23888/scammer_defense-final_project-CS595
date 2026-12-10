const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

export async function analyzeMessage(message) {
  const response = await fetch(`${API_BASE_URL}/api/analyze/`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ message }),
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const error = new Error(data.detail || "Unable to analyze the message.");
    error.status = response.status;
    error.hint = data.hint;
    throw error;
  }

  return data;
}
