// api.js — Day 23
//
// The frontend and backend run as two fully independent local processes:
//   backend:  python main.py     (its own terminal — listens on 8004, see main.py's BACKEND_PORT)
//   frontend: npm run dev         (its own terminal, Vite)
//
// Because of that, the frontend must never assume a relative path resolves to
// the backend — it needs an explicit base URL. Set this in frontend/.env:
//
//   VITE_API_BASE_URL=http://localhost:8004
//   VITE_WS_BASE_URL=ws://localhost:8004
//
// and restart `npm run dev` after adding/changing it (Vite only reads .env at startup).
//
// The fallback defaults below MUST match main.py's BACKEND_PORT (8004) — if
// frontend/.env is ever missing or not picked up, these are what's actually
// used, and a mismatch here is exactly what causes a 404 on /transcribe
// (silently hitting the wrong server on the wrong port).

export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8004";
export const WS_BASE_URL = import.meta.env.VITE_WS_BASE_URL || "ws://localhost:8004";

console.log("[api] API_BASE_URL =", API_BASE_URL, " WS_BASE_URL =", WS_BASE_URL);

export async function transcribeAudio(blob) {
  const form = new FormData();
  form.append("audio", blob, "recording.webm");
  const res = await fetch(`${API_BASE_URL}/transcribe`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(`Transcription failed: ${res.status} ${await res.text()}`);
  }
  return res.json(); // { text }
}

export function openChatSocket() {
  return new WebSocket(`${WS_BASE_URL}/ws/chat`);
}