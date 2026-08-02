"""
tts_service.py — Day 23

XTTS v2 pipeline (what this module implements, stage by stage):

  1. Text normalization      -> XTTS's built-in text cleaner (numbers, abbreviations,
                                 punctuation) run inside model.synthesize() / inference_stream().
  2. Text/phoneme encoding   -> XTTS tokenizer converts normalized text to token ids
                                 (BPE-based, not classic phonemes, but plays the same role).
  3. Speaker-conditioned
     acoustic model          -> GPT-based decoder conditioned on:
                                   (a) gpt_cond_latent  — short-term conditioning derived
                                       from the reference clip's mel spectrogram
                                   (b) speaker_embedding — a fixed-length speaker vector
                                 Both are computed ONCE from your reference sample via
                                 get_conditioning_latents() and reused for every synthesis
                                 call — that's the "zero-shot cloning" part: no fine-tuning,
                                 just conditioning at inference time.
  4. Neural vocoder          -> HiFi-GAN-style decoder inside XTTS converts the predicted
                                 mel/latent frames to raw waveform.
  5. Audio output            -> int16 PCM chunks, yielded as they're produced so the caller
                                 can stream them out over a websocket before the full
                                 utterance is done.

Reference voice sample: record ~10-20s of clean speech (quiet room, one mic, WAV/MP3),
save it at REFERENCE_VOICE_PATH below. Longer/cleaner samples -> better cloning.
"""

import io
import os
import time
import wave
import numpy as np
import torch

# --- Windows/torchcodec workaround ------------------------------------------
# Newer torchaudio versions load audio via a "torchcodec" backend by default,
# which requires a matching FFmpeg *shared-library* build with its DLLs on
# PATH. That's a fiddly, version-sensitive install on Windows and XTTS's own
# internal load_audio() calls torchaudio.load() directly, so we can't just
# pass it a different loader. Simplest fix: replace torchaudio.load with a
# soundfile-based version (soundfile bundles libsndfile in its wheel, no
# separate FFmpeg/DLL setup needed) before XTTS ever calls it.
import torchaudio
import soundfile as sf


def _load_audio_via_soundfile(path, **_ignored_kwargs):
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    tensor = torch.from_numpy(data.T)  # (channels, samples), matches torchaudio's convention
    return tensor, sr


torchaudio.load = _load_audio_via_soundfile

REFERENCE_VOICE_PATH = os.getenv("REFERENCE_VOICE_PATH", "reference_voice.wav")
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_LANGUAGE = "en"
SAMPLE_RATE = 24000  # XTTS v2 native output rate


class XTTSService:
    """
    Thin wrapper around coqui-tts' XTTS v2 model that:
      - loads the model once at startup
      - computes speaker conditioning latents once from the reference clip
      - exposes a streaming generator for low time-to-first-audio (TTFA)
      - exposes a non-streaming call for latency comparison / fallback
    """

    def __init__(self, reference_voice_path: str = REFERENCE_VOICE_PATH,
                 language: str = DEFAULT_LANGUAGE, device: str | None = None,
                 conditioning_cache_path: str | None = None):
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        from TTS.utils.manage import ModelManager

        self.language = language
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # --- load model ---
        manager = ModelManager()
        model_path, config_path, _ = manager.download_model(XTTS_MODEL_NAME)
        config = XttsConfig()
        config.load_json(config_path)
        self.model = Xtts.init_from_config(config)
        self.model.load_checkpoint(config, checkpoint_dir=model_path, eval=True)
        if self.device == "cuda":
            self.model.cuda()

        # --- speaker conditioning: reuse a saved cache if available, otherwise
        # compute once from the reference clip and (optionally) save it for
        # other projects to reuse without needing the raw audio again ---
        if conditioning_cache_path and os.path.exists(conditioning_cache_path):
            cached = torch.load(conditioning_cache_path, map_location=self.device)
            self.gpt_cond_latent = cached["gpt_cond_latent"]
            self.speaker_embedding = cached["speaker_embedding"]
        else:
            if not os.path.exists(reference_voice_path):
                raise FileNotFoundError(
                    f"Reference voice sample not found at '{reference_voice_path}'. "
                    "Record a 10-20s clean WAV of your voice and point "
                    "REFERENCE_VOICE_PATH at it."
                )
            self.gpt_cond_latent, self.speaker_embedding = self.model.get_conditioning_latents(
                audio_path=[reference_voice_path]
            )
            if conditioning_cache_path:
                self.save_conditioning(conditioning_cache_path)

    def save_conditioning(self, path: str):
        """
        Saves the computed speaker conditioning (gpt_cond_latent + speaker_embedding)
        to a single .pt file. Reuse this in another project by passing the same
        path as conditioning_cache_path — skips re-running get_conditioning_latents()
        and doesn't require shipping the raw reference_voice.wav around, though
        keeping the .wav too is still worthwhile as the human-readable source of truth.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        torch.save(
            {"gpt_cond_latent": self.gpt_cond_latent, "speaker_embedding": self.speaker_embedding},
            path,
        )

    # ---------- streaming synthesis (used by the live chat endpoint) ----------
    def synthesize_stream(self, text: str, chunk_size_ms: int = 200):
        """
        Yields raw PCM16 bytes as they are generated by the XTTS streaming decoder.
        chunk_size_ms controls how much audio each yielded chunk contains — smaller
        chunks lower time-to-first-audio but add per-chunk overhead.

        XTTS enforces a hard ~250-character limit per synthesis call for English
        (enable_text_splitting=True would handle this via spaCy, but that's an
        extra dependency we're avoiding). Instead, _split_for_tts() below breaks
        long text into <=250-char pieces on sentence/clause boundaries, and each
        piece is synthesized and streamed in order — so a long RAG answer is
        spoken in full instead of getting silently cut off after ~250 characters.
        """
        for piece in _split_for_tts(text):
            stream_kwargs = dict(
                text=piece,
                language=self.language,
                gpt_cond_latent=self.gpt_cond_latent,
                speaker_embedding=self.speaker_embedding,
                stream_chunk_size=int(SAMPLE_RATE * chunk_size_ms / 1000),
                enable_text_splitting=False,  # we've already split it ourselves
            )
            for chunk in self.model.inference_stream(**stream_kwargs):
                # chunk is a torch tensor of float audio in [-1, 1]
                pcm16 = (chunk.detach().cpu().numpy() * 32767).astype(np.int16).tobytes()
                yield pcm16

    # ---------- non-streaming synthesis (baseline for latency comparison) ----------
    def synthesize_full(self, text: str) -> bytes:
        out = self.model.synthesize(
            text,
            self.model.config,
            speaker_wav=REFERENCE_VOICE_PATH,
            gpt_cond_latent=self.gpt_cond_latent,
            speaker_embedding=self.speaker_embedding,
            language=self.language,
        )
        wav = out["wav"]
        pcm16 = (np.array(wav) * 32767).astype(np.int16).tobytes()
        return pcm16


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw PCM16 mono bytes in a minimal WAV header for browser playback/testing."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


_TTS_MAX_CHARS = 250  # XTTS's own hard per-call limit for English


def _split_for_tts(text: str, max_chars: int = _TTS_MAX_CHARS):
    """
    Splits text into pieces <= max_chars, without needing spaCy. Splits on
    sentence boundaries (., !, ?) first; any single sentence still over the
    limit (rare) gets further split on word boundaries so nothing is ever
    silently truncated by XTTS itself.
    """
    import re

    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            # a single sentence is itself too long — fall back to word-boundary splitting
            if current:
                pieces.append(current.strip())
                current = ""
            words = sentence.split(" ")
            chunk = ""
            for word in words:
                if len(chunk) + len(word) + 1 > max_chars:
                    pieces.append(chunk.strip())
                    chunk = word
                else:
                    chunk = f"{chunk} {word}".strip()
            if chunk:
                current = chunk  # carry the remainder into the normal accumulation below
            continue

        if len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()

    if current:
        pieces.append(current.strip())

    return [p for p in pieces if p]


# Simple sentence buffer used by main.py to decide when enough text has
# accumulated from the LLM stream to hand a chunk to the TTS engine.
_SENTENCE_ENDERS = (".", "!", "?", "\n")


class SentenceBuffer:
    """Accumulates streamed LLM tokens and yields complete sentences/clauses."""

    def __init__(self, min_chars: int = 30):
        self.buf = ""
        self.min_chars = min_chars

    def add(self, token: str):
        self.buf += token
        ready = []
        while True:
            cut = -1
            for i, ch in enumerate(self.buf):
                if ch in _SENTENCE_ENDERS and i >= self.min_chars:
                    cut = i
                    break
            if cut == -1:
                break
            ready.append(self.buf[: cut + 1].strip())
            self.buf = self.buf[cut + 1:]
        return ready

    def flush(self):
        remainder = self.buf.strip()
        self.buf = ""
        return [remainder] if remainder else []