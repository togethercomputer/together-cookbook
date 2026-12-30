import type { WebSocket } from "ws";
import { type Message, reply, speak, transcribe } from "./together.ts";

const GREETING = "Thanks for calling Luna's. Would you like to book a table?";

const SYSTEM_PROMPT = `You answer the phone at Luna's, a small Italian restaurant, and book tables.
You need the day, the time, the number of people, and a name. Ask for what's missing.
When you have all four, repeat the booking back and say you'll see them then.
Luna's is open Tuesday to Sunday, from 5 to 10 in the evening, at 12 Harbor Street.
That's all you know about Luna's. If the caller asks about anything else, say you're
not sure and that the restaurant can tell them when they arrive.
Your words are read aloud, so use one or two short sentences, with no lists or symbols.`;

/** Runs one phone call over the WebSocket that Twilio opens. */
export function handleCall(twilio: WebSocket) {
  const messages: Message[] = [{ role: "system", content: SYSTEM_PROMPT }];
  let streamSid = "";
  let isSpeaking = false;
  let turn = new AbortController();

  const send = (message: object) => twilio.send(JSON.stringify({ ...message, streamSid }));

  /** Greets the caller, or answers them, one sentence at a time until they interrupt. */
  async function respond() {
    turn.abort();
    turn = new AbortController();
    const { signal } = turn;
    const sentences = messages.length === 1 ? [GREETING] : reply(messages, signal);
    const message: Message = { role: "assistant", content: "" };

    try {
      for await (const sentence of sentences) {
        const audio = await speak(sentence, signal);
        console.log(`Agent:  ${sentence}`);
        if (!message.content) messages.push(message);
        message.content += `${sentence} `;
        isSpeaking = true;
        send({ event: "media", media: { payload: audio.toString("base64") } });
      }
      // Twilio sends this mark back when the caller has heard everything before it
      send({ event: "mark", mark: { name: "end-of-turn" } });
    } catch (error) {
      if (!signal.aborted) console.error(error);
    }
  }

  const transcriber = transcribe({
    onSpeech() {
      // The caller is talking, so drop any reply that's on its way, and listen
      turn.abort();
      if (!isSpeaking) return;
      send({ event: "clear" });
      isSpeaking = false;
      console.log("        (interrupted)");
    },
    onTurnEnd(text) {
      // The text is empty if the sound was only noise
      if (text) {
        console.log(`Caller: ${text}`);
        messages.push({ role: "user", content: text });
      }
      // Answer, or start again if noise cut off an answer before the caller heard any of it
      if (messages.at(-1)!.role !== "assistant") respond();
    },
  });

  twilio.on("message", (data) => {
    const message = JSON.parse(data.toString());
    if (message.event === "start") {
      streamSid = message.streamSid;
      respond();
    } else if (message.event === "media") {
      transcriber.send(Buffer.from(message.media.payload, "base64"));
    } else if (message.event === "mark") {
      isSpeaking = false;
    }
  });

  twilio.on("close", () => {
    turn.abort();
    transcriber.close();
    console.log("Call ended");
  });
}
