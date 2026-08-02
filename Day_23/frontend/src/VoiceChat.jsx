import React, { useRef, useState, useCallback } from "react";
import { transcribeAudio, openChatSocket } from "./api";
import { StreamingAudioPlayer } from "./streamingAudioPlayer";
import "./VoiceChat.css";

// UI states for the mic button
const MIC_IDLE = "idle";
const MIC_RECORDING = "recording";
const MIC_TRANSCRIBING = "transcribing";

export default function VoiceChat() {
  const [micState, setMicState] = useState(MIC_IDLE);
  const [messages, setMessages] = useState([]); // { role, text }
  const [ttfa, setTtfa] = useState(null);
  const [isSpeaking, setIsSpeaking] = useState(false);

  // One session per page load — matches rag_bridge's per-session chat history,
  // so follow-up questions ("what about page 2?") stay contextualized.
  const sessionIdRef = useRef(
    `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  );

  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const playerRef = useRef(null);
  const socketRef = useRef(null);

  const recordingStartRef = useRef(0);

  const startRecording = useCallback(async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const recorder = new MediaRecorder(stream);
    chunksRef.current = [];
    recorder.ondataavailable = (e) => chunksRef.current.push(e.data);
    recorder.onstop = async () => {
      setMicState(MIC_TRANSCRIBING);
      const blob = new Blob(chunksRef.current, { type: "audio/webm" });
      console.log(`[mic] recorded blob: ${blob.size} bytes, ${chunksRef.current.length} chunk(s)`);
      try {
        const { text } = await transcribeAudio(blob);
        setMicState(MIC_IDLE);
        if (text) sendQuery(text);
      } catch (err) {
        console.error(err);
        setMicState(MIC_IDLE);
        alert(err.message || "Transcription failed — see console for details.");
      }
    };
    recorder.start();
    mediaRecorderRef.current = recorder;
    recordingStartRef.current = Date.now();
    setMicState(MIC_RECORDING);
  }, []);

  const MIN_HOLD_MS = 400;
  const MAX_RECORDING_MS = 60000; // safety net: auto-stop after 60s so it can never listen forever
  const maxTimeoutRef = useRef(null);

  const stopRecording = useCallback(() => {
    if (maxTimeoutRef.current) {
      clearTimeout(maxTimeoutRef.current);
      maxTimeoutRef.current = null;
    }
    const held = Date.now() - recordingStartRef.current;
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state !== "recording") return;

    if (held < MIN_HOLD_MS) {
      // Too short to contain real speech — stop the recorder but discard the
      // result instead of sending an effectively-empty clip to the backend.
      recorder.onstop = () => {
        setMicState(MIC_IDLE);
        recorder.stream.getTracks().forEach((t) => t.stop());
      };
      recorder.stop();
      return;
    }
    recorder.stop();
    recorder.stream.getTracks().forEach((t) => t.stop());
  }, []);

  // Click-to-toggle: click once to start, click again (or say "Stop listening")
  // to explicitly stop — no reliance on holding a mouse button down, which
  // breaks if the release happens off-button or the tab loses focus mid-hold.
  const handleMicClick = useCallback(() => {
    if (micState === MIC_IDLE) {
      startRecording();
      maxTimeoutRef.current = setTimeout(stopRecording, MAX_RECORDING_MS);
    } else if (micState === MIC_RECORDING) {
      stopRecording();
    }
    // no-op while MIC_TRANSCRIBING — button is disabled in that state
  }, [micState, startRecording, stopRecording]);

  const sendQuery = useCallback((queryText) => {
    setMessages((prev) => [...prev, { role: "user", text: queryText }, { role: "assistant", text: "" }]);
    setTtfa(null);
    setIsSpeaking(false);

    const player = new StreamingAudioPlayer(24000);
    playerRef.current = player;

    const ws = openChatSocket();
    socketRef.current = ws;

    ws.onopen = () => ws.send(JSON.stringify({ query: queryText, session_id: sessionIdRef.current }));

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "text_delta") {
        setMessages((prev) => {
          const copy = [...prev];
          copy[copy.length - 1] = {
            ...copy[copy.length - 1],
            text: copy[copy.length - 1].text + msg.data,
          };
          return copy;
        });
      } else if (msg.type === "sources") {
        setMessages((prev) => {
          const copy = [...prev];
          copy[copy.length - 1] = { ...copy[copy.length - 1], sources: msg.data };
          return copy;
        });
      } else if (msg.type === "text_end") {
        setIsSpeaking(true);
      } else if (msg.type === "audio_chunk") {
        player.pushChunk(msg.data);
      } else if (msg.type === "metric" && msg.name === "time_to_first_audio_s") {
        setTtfa(msg.value);
      } else if (msg.type === "done") {
        setIsSpeaking(false);
        ws.close();
      }
    };

    ws.onerror = (err) => console.error("chat socket error", err);
  }, []);

  return (
    <div className="voice-chat">
      <div className="vc-header">
        <span className="vc-dot" />
        <h1>Voice RAG Assistant</h1>
        <span>cloned-voice · streaming</span>
      </div>

      <div className="messages">
        {messages.length === 0 && (
          <div className="empty-state">
            <strong>Click the mic and ask something</strong>
            Your question is transcribed, answered from your documents, and
            spoken back in your cloned voice as it streams in. Click again to
            stop listening.
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.role}`}>
            {m.text}
            {m.sources && m.sources.length > 0 && (
              <div className="bubble-sources">
                {m.sources.map((s, j) => (
                  <span key={j}>{s.filename} · p{s.page}</span>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      {(isSpeaking || ttfa !== null) && (
        <div className="ttfa-indicator">
          {isSpeaking ? "🔊 speaking..." : `first audio in ${ttfa}s`}
        </div>
      )}

      <button
        className={`mic-button ${micState}`}
        onClick={handleMicClick}
        disabled={micState === MIC_TRANSCRIBING}
      >
        {micState === MIC_IDLE && <>🎤 Click to talk</>}
        {micState === MIC_RECORDING && <>■ Stop listening</>}
        {micState === MIC_TRANSCRIBING && <>Transcribing</>}
      </button>
    </div>
  );
}
