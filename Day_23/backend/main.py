"""
main.py — Day 23 backend

Run standalone (independent of the frontend process) — USE THIS EXACT COMMAND:
    python main.py

Do NOT use `uvicorn main:app --reload` unless you also pass --port 8004 —
the CLI form does not read the port hardcoded at the bottom of this file
(the `if __name__ == "__main__":` block only runs when you execute this
file directly with `python main.py`), so it silently falls back to
uvicorn's own default port 8000. That mismatch has been the #1 cause of
"404 on /transcribe" so far: the frontend was correctly calling 8004, but
a server was actually listening on 8000 instead.

Exposes:
  - GET  /                       sanity-check landing route — confirms THIS file is
                                  actually what's running, and lists every real route
  - GET  /health                 simple liveness check
  - POST /transcribe             (reuses the Day-22 faster_whisper STT service)
  - WS   /ws/chat                the combined RAG-answer + cloned-voice-audio stream
  - POST /tts/benchmark          runs the non-streaming vs streaming latency comparison

Design notes on "text, then audio":
  A single HTTP response can't stream both a growing text answer and follow-on binary
  audio cleanly, so this uses a WebSocket. Frontend and backend agree on a tiny JSON
  envelope:

      {"type": "text_delta",  "data": "<token(s)>"}
      {"type": "text_end"}
      {"type": "audio_chunk", "data": "<base64 pcm16 mono 24kHz>", "seq": 3}
      {"type": "done"}

  Flow: the LLM answer streams in as text_delta events until it's complete (text_end),
  and only then is the FULL answer handed to XTTS for synthesis. Audio is still
  generated and sent in small chunks (synthesize_stream) so playback can start as
  soon as the first chunk is ready rather than waiting for the whole clip to render —
  but it always starts speaking only after the text answer is fully shown, not
  interleaved with it.

Text source: the streamed text_delta events come from your ACTUAL Day 21 RAG
chain (retrieval + cross-encoder reranking + history-aware follow-ups + Groq
generation), imported directly from conver_chat.py. Set RAG_DAY20_PATH near
the top of this file to the folder on YOUR machine that contains
conver_chat.py, landchain.py, and rag_config.py.

Note: chain.stream() and tts.synthesize_stream() both run synchronously inside
the websocket handler, so a single request blocks the event loop for its
duration. Fine for local single-user testing/demo; if you ever need to serve
multiple concurrent users, wrap those calls with asyncio.to_thread().
"""

import base64
import json
import os
import sys
import time

from dotenv import load_dotenv
load_dotenv()  # reads backend/.env — must run before any os.getenv/os.environ reads below

# --- Skip HuggingFace's online "is there a newer version?" check ------------
# Every HF model load (embedding model, cross-encoder reranker) does a HEAD
# request to huggingface.co by default, EVEN when the model is already fully
# cached locally, just to check for updates. On a flaky/slow connection this
# either wastes minutes retrying, or fails outright with a DNS error — as
# happened here — even though the cached files on disk are completely usable.
# Since both models are already downloaded (confirmed working earlier), skip
# that online check entirely and load straight from the local cache. This
# MUST be set before any transformers/huggingface_hub-dependent import below,
# since some of those libraries read these env vars at import time.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# NOTE: matches your actual filename on disk — tts_services.py (with an "s").
from tts_services import XTTSService, SAMPLE_RATE

# =============================================================================
# >>> SET THIS to the folder on YOUR machine that contains conver_chat.py,
#     landchain.py, and rag_config.py. Edit this one line — nothing else. <<<
# =============================================================================
RAG_DAY20_PATH = r"C:\Users\PMYLS\Desktop\RAG\enterprise_rag_engine\Day_20\Backend"

if not os.path.isdir(RAG_DAY20_PATH):
    raise RuntimeError(
        f"RAG_DAY20_PATH does not exist: {RAG_DAY20_PATH}\n"
        "Edit RAG_DAY20_PATH near the top of main.py to point at the folder "
        "that actually contains conver_chat.py, landchain.py, and rag_config.py "
        "on your machine."
    )
if not os.path.isfile(os.path.join(RAG_DAY20_PATH, "conver_chat.py")):
    raise RuntimeError(
        f"conver_chat.py was not found inside: {RAG_DAY20_PATH}\n"
        "RAG_DAY20_PATH points at a real folder, but conver_chat.py isn't in it. "
        "Double-check the path or copy conver_chat.py / landchain.py / "
        "rag_config.py into that folder."
    )
if RAG_DAY20_PATH not in sys.path:
    # conver_chat.py/landchain.py use flat imports (e.g. `from landchain import
    # build_retriever`), so this folder needs to be importable directly.
    #
    # IMPORTANT: use append(), not insert(0, ...). RAG_DAY20_PATH's folder also
    # contains its own file named main.py (your Day 21 backend). uvicorn.run()
    # below re-imports a module by the string name "main" — if RAG_DAY20_PATH
    # were placed FIRST in sys.path, Python would resolve that import to your
    # Day 21 main.py instead of THIS file, silently serving the wrong FastAPI
    # app (one with no /transcribe or /ws/chat routes at all — this was the
    # actual cause of the persistent 404s, not a port/CORS issue). Appending
    # keeps this file's own directory first, which Python already put there
    # automatically when you ran `python main.py`.
    sys.path.append(RAG_DAY20_PATH)

from conver_chat import build_conversational_compressed_chain  # noqa: E402
from langchain_core.messages import HumanMessage, AIMessage      # noqa: E402

BACKEND_PORT = 8004  # single source of truth — used in the startup banner AND at the bottom of this file

app = FastAPI(title="RAG Voice Chat — Day 23")

# --- CORS -------------------------------------------------------------------
# The frontend (npm run dev, typically http://localhost:5173 for Vite or
# http://localhost:3000 for CRA) runs as a fully separate process/origin from
# this backend, so CORS must be explicit.
FRONTEND_ORIGINS = os.getenv(
    "FRONTEND_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- catch-all 404 logger -----------------------------------------------------
# Prints every unmatched request straight to the terminal, so the NEXT time a
# 404 happens you see exactly what URL/method actually hit this server —
# instead of guessing from the browser console alone.
@app.exception_handler(404)
async def log_404(request: Request, exc):
    client = request.client.host if request.client else "?"
    print(f"[404] {request.method} {request.url.path}  (from {client})")
    return JSONResponse(status_code=404, content={"detail": "Not Found"})


# --- landing route: confirms THIS file is what's actually running -----------
@app.get("/")
def root():
    return {
        "service": "Day 23 RAG Voice Chat backend",
        "status": "running",
        "routes": ["/health", "/transcribe (POST)", "/ws/chat (WebSocket)", "/tts/benchmark (POST)", "/docs"],
    }


# --- lazy-load the heavy TTS model once, not per-request --------------------
_tts_service = None


def get_tts():
    global _tts_service
    if _tts_service is None:
        # Saves/reuses the computed voice conditioning next to reference_voice.wav
        # as cloned_voice_conditioning.pt — reuse this same .pt path (plus the
        # .wav) in another project to skip recomputing conditioning from scratch.
        cache_path = os.path.join(
            os.path.dirname(os.getenv("REFERENCE_VOICE_PATH", "reference_voice.wav")) or ".",
            "cloned_voice_conditioning.pt",
        )
        _tts_service = XTTSService(conditioning_cache_path=cache_path)
    return _tts_service


# --- lazy-build the RAG chain once (retriever + reranker + LLM) --------------
_rag_chain = None
_session_histories = {}


def get_rag_chain():
    global _rag_chain
    if _rag_chain is None:
        t0 = time.time()
        print("[rag] building chain (retriever + reranker + LLM) — this can take a "
              "while on first use if the reranker model needs to download...")
        _rag_chain = build_conversational_compressed_chain()
        print(f"[rag] chain built in {time.time() - t0:.1f}s")
    return _rag_chain


def get_session_history(session_id):
    return _session_histories.setdefault(session_id, [])


def stream_rag_answer(session_id, query):
    """
    Generator yielding ("sources", list[dict]) once retrieval resolves, and
    ("token", str) for each incremental answer chunk from your real chain
    (history-aware retriever + cross-encoder reranker + Groq generation).
    Updates the session's chat history afterward so follow-ups stay contextualized.
    """
    chain = get_rag_chain()
    history = get_session_history(session_id)

    full_answer = ""
    sources_sent = False
    t_query_start = time.time()
    print(f"[rag] query received: {query!r} — waiting for chain.stream() first chunk...")

    for chunk in chain.stream({"input": query, "chat_history": history}):
        if not sources_sent and "context" in chunk:
            sources_sent = True
            print(f"[rag] retrieval+reranking done in {time.time() - t_query_start:.1f}s "
                  f"({len(chunk['context'])} chunks retrieved)")
            sources = [
                {
                    "filename": doc.metadata.get("source_filename", "Unknown"),
                    "page": doc.metadata.get("page_number", "Unknown"),
                }
                for doc in chunk["context"]
            ]
            yield ("sources", sources)

        if "answer" in chunk:
            token = chunk["answer"]
            if not full_answer:
                print(f"[rag] first answer token received at {time.time() - t_query_start:.1f}s total")
            full_answer += token
            yield ("token", token)

    print(f"[rag] answer complete, {len(full_answer)} chars, "
          f"{time.time() - t_query_start:.1f}s total")
    history.append(HumanMessage(content=query))
    history.append(AIMessage(content=full_answer))


@app.get("/health")
def health():
    return {"status": "ok"}


# --- STT passthrough (Day-22 project) ---------------------------------------
@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """
    Bridges to the Day-22 faster_whisper transcription router.
    Kept here so the frontend only has to talk to one backend base URL.
    """
    import tempfile
    from fastapi import HTTPException
    from faster_whisper import WhisperModel  # loaded lazily; already used in Day-22

    suffix = os.path.splitext(audio.filename or "recording.webm")[1] or ".webm"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        data = await audio.read()
        with open(tmp_path, "wb") as f:
            f.write(data)

        # A valid webm/opus clip with real audio is realistically at least a
        # few KB even for ~1s of speech. Anything smaller is almost always an
        # empty container (mic held too briefly, or no track data captured)
        # rather than a decodable clip — fail clearly instead of letting
        # faster_whisper/av throw an opaque EOFError.
        MIN_BYTES = 2000
        if len(data) < MIN_BYTES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Recorded audio is only {len(data)} bytes — too short to "
                    "contain real speech. Hold the mic button for at least "
                    "1 second and confirm the browser actually granted mic access."
                ),
            )

        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(tmp_path)
        text = " ".join(seg.text for seg in segments).strip()
    finally:
        os.remove(tmp_path)
    return {"text": text}


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    await ws.accept()
    tts = get_tts()
    try:
        while True:
            raw = await ws.receive_text()
            payload = json.loads(raw)
            query = payload.get("query", "")
            session_id = payload.get("session_id", "default")

            # --- Step 1: stream the REAL RAG answer (retrieval + reranking +
            # history-aware reformulation + Groq generation) from your
            # actual conver_chat.py chain ---
            full_text = ""
            for kind, value in stream_rag_answer(session_id, query):
                if kind == "sources":
                    await ws.send_text(json.dumps({"type": "sources", "data": value}))
                elif kind == "token":
                    full_text += value
                    await ws.send_text(json.dumps({"type": "text_delta", "data": value}))

            await ws.send_text(json.dumps({"type": "text_end"}))

            # --- Step 2: only now, speak the complete answer in the cloned voice ---
            seq = 0
            t_start = time.time()
            first_audio_sent = False
            for pcm_chunk in tts.synthesize_stream(full_text):
                b64 = base64.b64encode(pcm_chunk).decode("ascii")
                await ws.send_text(json.dumps({
                    "type": "audio_chunk", "data": b64,
                    "seq": seq, "sample_rate": SAMPLE_RATE,
                }))
                if not first_audio_sent:
                    first_audio_sent = True
                    ttfa = time.time() - t_start
                    await ws.send_text(json.dumps({
                        "type": "metric", "name": "time_to_first_audio_s",
                        "value": round(ttfa, 3),
                    }))
                seq += 1

            await ws.send_text(json.dumps({"type": "done"}))
    except WebSocketDisconnect:
        pass


class BenchmarkRequest(BaseModel):
    text: str


@app.post("/tts/benchmark")
def tts_benchmark(req: BenchmarkRequest):
    """Runs the latency comparison and returns raw numbers."""
    # NOTE: matches your actual filename on disk — beachmark_latency.py (typo, kept
    # as-is to match what's actually saved; rename both if you want it corrected).
    from beachmark_latency import compare
    return compare(get_tts(), req.text)


if __name__ == "__main__":
    # Lets you run `python main.py` directly instead of the uvicorn CLI command.
    # NOTE: --reload (auto-restart on code changes) only works via the uvicorn CLI,
    # not through uvicorn.run() from inside a script — use `uvicorn main:app --reload
    # --port 8004` during active development if you want auto-restart, and
    # `python main.py` otherwise.
    import uvicorn

    print("=" * 70)
    print(f"  Starting Day 23 backend on http://localhost:{BACKEND_PORT}")
    print(f"  Running from  : {__file__}")
    print(f"  Sanity check  : http://localhost:{BACKEND_PORT}/")
    print(f"  Route list    : http://localhost:{BACKEND_PORT}/docs")
    print(f"  RAG_DAY20_PATH: {RAG_DAY20_PATH}")
    print("=" * 70)

    # Pass the app OBJECT directly (not the string "main:app"). Passing a
    # string makes uvicorn re-import a module named "main" from sys.path,
    # which is exactly what caused this file to get shadowed by
    # RAG_DAY20_PATH's own main.py earlier. Passing the object skips that
    # re-import entirely — the app actually built above is what runs, no
    # ambiguity possible. (The only reason to use the string form is
    # --reload, which doesn't apply here since this is python main.py, not
    # the uvicorn CLI.)
    uvicorn.run(app, host="0.0.0.0", port=BACKEND_PORT)