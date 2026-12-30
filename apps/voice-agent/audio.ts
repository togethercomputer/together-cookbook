// Phone calls carry 8 kHz mu-law audio: one byte a sample, 8,000 samples a second.
// Together AI's speech models take and return linear 16-bit PCM.

function decodeMulaw(byte: number): number {
  const inverted = ~byte & 0xff;
  const exponent = (inverted >> 4) & 0x07;
  const magnitude = (((inverted & 0x0f) << 3) + 0x84) << exponent;
  return inverted & 0x80 ? 0x84 - magnitude : magnitude - 0x84;
}

function encodeMulaw(sample: number): number {
  const sign = sample < 0 ? 0x80 : 0;
  const magnitude = Math.min(Math.abs(sample), 32635) + 0x84;
  const exponent = Math.floor(Math.log2(magnitude)) - 7;
  const mantissa = (magnitude >> (exponent + 3)) & 0x0f;
  return ~(sign | (exponent << 4) | mantissa) & 0xff;
}

/** Phone audio to 16 kHz PCM, for speech-to-text. */
export function phoneToPcm(phone: Buffer): Buffer {
  const pcm = Buffer.alloc(phone.length * 4);
  phone.forEach((byte, i) => {
    const sample = decodeMulaw(byte);
    const next = decodeMulaw(phone[i + 1] ?? byte);
    // Double the sample rate with a point halfway to the next sample
    pcm.writeInt16LE(sample, i * 4);
    pcm.writeInt16LE((sample + next) >> 1, i * 4 + 2);
  });
  return pcm;
}

/** 24 kHz PCM from text-to-speech to phone audio. */
export function pcmToPhone(pcm: Buffer): Buffer {
  const phone = Buffer.alloc(Math.floor(pcm.length / 6));
  for (let i = 0; i < phone.length; i++) {
    // Average each group of three samples to go from 24 kHz to 8 kHz
    const sum =
      pcm.readInt16LE(i * 6) + pcm.readInt16LE(i * 6 + 2) + pcm.readInt16LE(i * 6 + 4);
    phone[i] = encodeMulaw(Math.round(sum / 3));
  }
  return phone;
}
