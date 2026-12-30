import { randomUUID } from "node:crypto";
import { createServer, type IncomingMessage } from "node:http";
import { text } from "node:stream/consumers";
import twilio from "twilio";
import { WebSocketServer } from "ws";
import { handleCall } from "./call.ts";

const PORT = 3001;
const expected = new Set<string>(); // addresses of calls that are about to connect

/** Twilio asks what to do with a new call. Answer: stream its audio to this server. */
async function answer(request: IncomingMessage) {
  const { host, "x-twilio-signature": signature } = request.headers;
  const form = Object.fromEntries(new URLSearchParams(await text(request)));

  // Twilio signs its requests with your auth token, so turn away anyone else
  const url = `https://${host}${request.url}`;
  if (!twilio.validateRequest(process.env.TWILIO_AUTH_TOKEN!, String(signature), url, form)) {
    throw new Error("Refused a request that Twilio didn't sign with TWILIO_AUTH_TOKEN");
  }

  // Give each call its own address, which works once
  const path = `/call/${randomUUID()}`;
  expected.add(path);
  return `<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="wss://${host}${path}" />
  </Connect>
</Response>`;
}

const server = createServer((request, response) => {
  answer(request).then(
    (twiml) => response.setHeader("Content-Type", "text/xml").end(twiml),
    (error) => {
      console.error(error.message);
      response.writeHead(403).end();
    },
  );
});

new WebSocketServer({
  server,
  verifyClient: ({ req }: { req: IncomingMessage }) => expected.delete(req.url!),
}).on("connection", handleCall);

server.listen(PORT, () => console.log(`Ready for calls on http://localhost:${PORT}`));
