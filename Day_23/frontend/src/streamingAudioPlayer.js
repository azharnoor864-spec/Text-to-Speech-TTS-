// streamingAudioPlayer.js — Day 23
//
// Plays PCM16 mono chunks as they arrive over the websocket, scheduling each
// buffer to start exactly when the previous one ends so there's no gap and
// no need to wait for the whole answer before hearing anything.

export class StreamingAudioPlayer {
  constructor(sampleRate = 24000) {
    this.sampleRate = sampleRate;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate });
    this.nextStartTime = 0;
    this.chunkCount = 0;
  }

  // base64-encoded PCM16 mono bytes, little-endian
  pushChunk(base64Pcm) {
    const bytes = Uint8Array.from(atob(base64Pcm), (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    const sampleCount = bytes.length / 2;
    const floatData = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      floatData[i] = view.getInt16(i * 2, true) / 32768;
    }

    const audioBuffer = this.ctx.createBuffer(1, sampleCount, this.sampleRate);
    audioBuffer.copyToChannel(floatData, 0);

    const source = this.ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this.ctx.destination);

    const now = this.ctx.currentTime;
    const startAt = Math.max(now, this.nextStartTime);
    source.start(startAt);
    this.nextStartTime = startAt + audioBuffer.duration;
    this.chunkCount += 1;
  }

  reset() {
    this.nextStartTime = 0;
    this.chunkCount = 0;
  }

  close() {
    this.ctx.close();
  }
}
