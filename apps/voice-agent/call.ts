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

  /** Says each sentence as soon as it's ready, until the caller interrupts. */
  async function say(sentences: (signal: AbortSignal) => AsyncIterable<string> | string[]) {
    turn.abort();
    turn = new AbortController();
    const { signal } = turn;
    const message: Message = { role: "assistant", content: "" };

    try {
      for await (const sentence of sentences(signal)) {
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
      console.log(`Caller: ${text}`);
      messages.push({ role: "user", content: text });
      say((signal) => reply(messages, signal));
    },
  });

  twilio.on("message", (data) => {
    const message = JSON.parse(data.toString());
    if (message.event === "start") {
      streamSid = message.streamSid;
      say(() => [GREETING]);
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
