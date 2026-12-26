/**
 * AudioWorkletProcessor for smooth, click-free 48 kHz mono PCM streaming playback.
 *
 * Key properties:
 * - Supports ANY host AudioContext sample rate (16k / 44.1k / 48k / 96k) via
 *   fractional-phase linear interpolation using AudioWorklet's built-in `sampleRate`.
 * - Smooth soft-PLL playback-rate control (±0.6% around target 120 ms cushion) absorbs
 *   SDR-vs-soundcard crystal clock drift indefinitely with ZERO pointer jumps or clicks.
 * - Crossfaded emergency trim (> 400 ms bursts) and smooth fade-in / fade-out on prime
 *   and underrun so neither AI denoise 96 ms blocks nor Wi-Fi hiccups ever pop.
 */

const INPUT_RATE_HZ = 48000;

class PcmRingPlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    const outRate = (typeof sampleRate === "number" && sampleRate > 0) ? sampleRate : INPUT_RATE_HZ;
    this._baseStep = INPUT_RATE_HZ / outRate;

    this._cap = 48000;        // 1.0 s @ 48 kHz
    this._prefill = 5760;     // 120 ms initial cushion (covers Wi-Fi jitter & 96 ms AI bursts)
    this._target = 5760;      // 120 ms steady PLL lock target
    this._maxBuf = 19200;     // 400 ms emergency trim ceiling
    this._fadeLen = Math.max(16, Math.round(outRate * 0.005)); // exact 5 ms in output sampleRate domain

    this._ring = new Float32Array(this._cap);
    this._rPos = 0;
    this._rFrac = 0.0;
    this._wPos = 0;
    this._avail = 0;
    this._priming = true;
    this._fadeInRem = 0;
    this._lastOut = 0.0;

    // Crossfade buffer for click-free emergency latency trims
    this._xfadeBuf = new Float32Array(this._fadeLen);
    this._xfadePos = this._fadeLen;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "flush") {
        this._reset();
        return;
      }
      if (msg.type === "pcm" && msg.samples instanceof Float32Array) {
        this._push(msg.samples);
      }
    };
  }

  _reset() {
    this._rPos = 0;
    this._rFrac = 0.0;
    this._wPos = 0;
    this._avail = 0;
    this._priming = true;
    this._fadeInRem = 0;
    this._lastOut = 0.0;
    this._xfadePos = this._fadeLen;
  }

  _push(samples) {
    const n = samples.length;
    if (n === 0) return;

    let srcOff = 0;
    let take = n;
    if (take > this._cap) {
      srcOff = take - this._cap;
      take = this._cap;
    }

    const overflow = (this._avail + take) - this._cap;
    if (overflow > 0) {
      this._rPos = (this._rPos + overflow) % this._cap;
      this._avail -= overflow;
      this._rFrac = 0.0;
    }

    const first = Math.min(take, this._cap - this._wPos);
    this._ring.set(samples.subarray(srcOff, srcOff + first), this._wPos);
    if (take > first) {
      this._ring.set(samples.subarray(srcOff + first, srcOff + take), 0);
    }
    this._wPos = (this._wPos + take) % this._cap;
    this._avail += take;

    // Emergency latency cap (e.g. after browser tab suspension) with 5 ms output-rate crossfade
    if (this._avail > this._maxBuf) {
      const needIn = Math.ceil(this._fadeLen * this._baseStep) + 2;
      if (!this._priming && this._avail >= needIn) {
        let p = this._rFrac;
        for (let k = 0; k < this._fadeLen; k++) {
          const idx = Math.floor(p);
          const frac = p - idx;
          const i0 = (this._rPos + idx) % this._cap;
          const i1 = (i0 + 1) >= this._cap ? 0 : (i0 + 1);
          this._xfadeBuf[k] = this._ring[i0] + (this._ring[i1] - this._ring[i0]) * frac;
          p += this._baseStep;
        }
        this._xfadePos = 0;
      }
      const drop = this._avail - this._target;
      this._rPos = (this._rPos + drop) % this._cap;
      this._avail -= drop;
      this._rFrac = 0.0;
    }
  }

  process(_inputs, outputs) {
    const ch = outputs[0] && outputs[0][0];
    if (!ch) return true;
    const n = ch.length;

    if (this._priming) {
      if (this._avail < this._prefill + 2) {
        ch.fill(0);
        this._lastOut = 0.0;
        return true;
      }
      this._priming = false;
      this._fadeInRem = this._fadeLen;
      this._rFrac = 0.0;
    }

    // Gentle proportional PLL around target buffer level (±0.6% max -> < 0.1 semitone, inaudible)
    const err = (this._avail - this._rFrac) - this._target;
    const adj = Math.max(-0.006, Math.min(0.006, err * 0.0000012));
    const step = this._baseStep * (1.0 + adj);
    const minNeed = Math.ceil(step) + 1;

    for (let i = 0; i < n; i++) {
      if (this._avail < minNeed) {
        // Underrun: ramp smoothly from last output sample to zero and re-enter priming
        const remOut = n - i;
        const ramp = Math.min(32, remOut);
        const startVal = this._lastOut;
        for (let k = 0; k < ramp; k++) {
          ch[i + k] = startVal * (1.0 - (k + 1) / ramp);
        }
        for (let k = i + ramp; k < n; k++) ch[k] = 0.0;
        this._rPos = this._wPos;
        this._rFrac = 0.0;
        this._avail = 0;
        this._priming = true;
        this._fadeInRem = 0;
        this._xfadePos = this._fadeLen;
        this._lastOut = 0.0;
        return true;
      }

      const i0 = this._rPos;
      const i1 = (i0 + 1) >= this._cap ? 0 : (i0 + 1);
      let v = this._ring[i0] + (this._ring[i1] - this._ring[i0]) * this._rFrac;

      if (this._xfadePos < this._fadeLen) {
        const w = this._xfadePos / this._fadeLen;
        v = this._xfadeBuf[this._xfadePos] * (1.0 - w) + v * w;
        this._xfadePos += 1;
      }
      if (this._fadeInRem > 0) {
        v *= (this._fadeLen - this._fadeInRem) / this._fadeLen;
        this._fadeInRem -= 1;
      }

      ch[i] = v;
      this._lastOut = v;

      this._rFrac += step;
      const adv = Math.floor(this._rFrac);
      if (adv > 0) {
        this._rFrac -= adv;
        this._rPos += adv;
        if (this._rPos >= this._cap) this._rPos -= this._cap;
        this._avail -= adv;
      }
    }
    return true;
  }
}

registerProcessor("pcm-ring-player", PcmRingPlayerProcessor);
