// Calls the agent without a phone. This script plays Twilio's part, speaks the
// caller's lines, and saves both sides of the call to call.wav.
import { writeFileSync } from "node:fs";
import twilioSdk from "twilio";
import WebSocket from "ws";
import { phoneToPcm } from "./audio.ts";
import { speak } from "./together.ts";

const CALLER = [
  { line: "Yes, please. I'd like a table for four on Saturday." },
  { line: "Seven o'clock, and the name is Sam." },
  { line: "Oh wait, sorry. Can you make that five people?", interrupts: true },
];

const FRAME = 160; // 20 milliseconds of phone audio
const SILENCE = Buffer.alloc(FRAME, 0xff);

function toFrames(audio: Buffer): Buffer[] {
  const count = Math.ceil(audio.length / FRAME);
  return Array.from({ length: count }, (_, i) =>
    Buffer.concat([audio.subarray(i * FRAME, (i + 1) * FRAME), SILENCE], FRAME),
  );
}

const lines = await Promise.all(
  CALLER.map(async ({ line, interrupts }) => ({
    frames: toFrames(await speak(line, undefined, "am_michael")),
    interrupts,
  })),
);

// Ask the server where to stream the call, in a request signed the way Twilio signs it
const signature = twilioSdk.getExpectedTwilioSignature(
  process.env.TWILIO_AUTH_TOKEN!,
  "https://localhost:3001/voice",
  {},
);
const response = await fetch("http://localhost:3001/voice", {
  method: "POST",
  headers: { "X-Twilio-Signature": signature },
});
const address = (await response.text()).match(/wss:\/\/(.+?)"/);
if (!address) throw new Error("The server refused the call. Restart it and try again.");

const twilio = new WebSocket(`ws://${address[1]}`);
const send = (message: object) => twilio.send(JSON.stringify(message));

let toPlay: (Buffer | string)[] = []; // the agent's audio, and its marks
let toSay: Buffer[] = []; // the caller's current line
let heard = 0; // frames of the agent's current turn
let isAnswered = true; // whether the agent has replied to the caller's last line
const recording: Buffer[] = [];

twilio.on("message", (data) => {
  const message = JSON.parse(data.toString());
  if (message.event === "media") {
    toPlay.push(...toFrames(Buffer.from(message.media.payload, "base64")));
    if (toSay.length === 0) isAnswered = true;
  } else if (message.event === "mark") {
    toPlay.push(message.mark.name);
  } else if (message.event === "clear") {
    // Drop the audio that hasn't played, and return its marks
    for (const name of toPlay.filter((item) => typeof item === "string")) {
      send({ event: "mark", mark: { name } });
    }
    toPlay = [];
  }
});

function sayNextLine() {
  toSay = lines.shift()!.frames;
  heard = 0;
  isAnswered = false;
}

/** Sends and plays 20 milliseconds of the call. */
function tick() {
  let playing = toPlay.shift();
  if (typeof playing === "string") {
    send({ event: "mark", mark: { name: playing } });
    playing = undefined;
    if (isAnswered) {
      if (lines.length === 0) return hangUp();
      sayNextLine();
    }
  } else if (playing) {
    heard++;
    // Interrupt the agent one second into its answer
    if (lines[0]?.interrupts && heard === 50) sayNextLine();
  }

  const saying = toSay.shift();
  send({ event: "media", media: { payload: (saying ?? SILENCE).toString("base64") } });
  recording.push(saying ?? playing ?? SILENCE);
}

twilio.on("open", () => {
  send({ event: "start", streamSid: "test-call" });
  const startedAt = Date.now();
  let ticks = 0;
  setInterval(() => {
    for (; ticks < (Date.now() - startedAt) / 20; ticks++) tick();
  }, 20);
});

function hangUp() {
  const audio = phoneToPcm(Buffer.concat(recording));
  const header = Buffer.from("RIFF....WAVEfmt ....................data....");
  header.writeUInt32LE(36 + audio.length, 4);
  header.writeUInt32LE(16, 16); // length of the format block
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // one channel
  header.writeUInt32LE(16000, 24); // samples a second
  header.writeUInt32LE(32000, 28); // bytes a second
  header.writeUInt16LE(2, 32); // bytes a sample
  header.writeUInt16LE(16, 34); // bits a sample
  header.writeUInt32LE(audio.length, 40);
  writeFileSync("call.wav", Buffer.concat([header, audio]));
  console.log("Saved the call to call.wav");
  process.exit();
}
