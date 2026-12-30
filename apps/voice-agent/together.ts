import WebSocket from "ws";
import { pcmToPhone, phoneToPcm } from "./audio.ts";

const headers = {
  Authorization: `Bearer ${process.env.TOGETHER_API_KEY}`,
  "Content-Type": "application/json",
};

export type Message = { role: "system" | "user" | "assistant"; content: string };

/** Speech-to-text: streams the caller's audio, and reports what they say. */
export function transcribe(caller: {
  onSpeech: () => void;
  onTurnEnd: (text: string) => void;
}) {
  const query = new URLSearchParams({
    model: "openai/whisper-large-v3",
    input_audio_format: "pcm_s16le_16000",
    min_silence_duration_ms: "500", // a pause this long ends the caller's turn
    max_speech_duration_s: "15",
  });
  const socket = new WebSocket(`wss://api.together.ai/v1/realtime?${query}`, { headers });

  // Keep what the caller says while the connection opens, then send it
  const early: string[] = [];
  socket.on("open", () => early.forEach((message) => socket.send(message)));

  socket.on("message", (data) => {
    const event = JSON.parse(data.toString());
    if (event.type === "conversation.item.input_audio_transcription.delta") {
      if (event.delta.trim()) caller.onSpeech();
    } else if (event.type === "conversation.item.input_audio_transcription.completed") {
      if (event.transcript.trim()) caller.onTurnEnd(event.transcript.trim());
    }
  });
  socket.on("error", (error) => console.error("Speech-to-text:", error.message));

  return {
    send(phoneAudio: Buffer) {
      const audio = phoneToPcm(phoneAudio).toString("base64");
      const message = JSON.stringify({ type: "input_audio_buffer.append", audio });
      if (socket.readyState === WebSocket.CONNECTING) early.push(message);
      if (socket.readyState === WebSocket.OPEN) socket.send(message);
    },
    close: () => socket.close(),
  };
}

/** Calls the API, and tries once more if it fails or takes over three seconds. */
async function post(path: string, body: object, signal: AbortSignal) {
  async function attempt() {
    const timeout = new AbortController();
    const timer = setTimeout(() => timeout.abort(), 3000);
    const response = await fetch(`https://api.together.ai/v1/${path}`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.any([signal, timeout.signal]),
    }).finally(() => clearTimeout(timer));
    if (!response.ok) throw new Error(`${path}: ${await response.text()}`);
    return response;
  }

  return attempt().catch((error) => {
    if (signal.aborted) throw error;
    return attempt();
  });
}

/** Chat: yields the reply one sentence at a time, as the model writes it. */
export async function* reply(messages: Message[], signal: AbortSignal) {
  const response = await post(
    "chat/completions",
    {
      model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
      reasoning: { enabled: false },
      messages,
      stream: true,
    },
    signal,
  );

  let lines = "";
  let sentence = "";
  for await (const chunk of response.body!.pipeThrough(new TextDecoderStream())) {
    lines += chunk;
    const complete = lines.split("\n");
    lines = complete.pop()!;

    for (const line of complete) {
      if (!line.startsWith("data: {")) continue;
      sentence += JSON.parse(line.slice(6)).choices[0]?.delta?.content ?? "";
      // A sentence ends at a period and a space, but not in "7 p.m. on Friday"
      const end = sentence.match(/(?<![ap]\.m)[.!?]\s/);
      if (end) {
        yield sentence.slice(0, end.index! + 1).trim();
        sentence = sentence.slice(end.index! + 2);
      }
    }
  }
  if (sentence.trim()) yield sentence.trim();
}

/** Text-to-speech: returns a sentence as phone audio. */
export async function speak(
  text: string,
  signal = new AbortController().signal,
  voice = "af_heart",
) {
  const response = await post(
    "audio/speech",
    { model: "hexgrad/Kokoro-82M", voice, input: text, response_format: "raw" },
    signal,
  );
  return pcmToPhone(Buffer.from(await response.arrayBuffer()));
}
