import { createServer } from "node:http";
import { WebSocketServer } from "ws";
import { handleCall } from "./call.ts";

const PORT = 3001;

const server = createServer((request, response) => {
  // Twilio asks what to do with a new call. Answer: stream its audio to this server.
  response.setHeader("Content-Type", "text/xml");
  response.end(`<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="wss://${request.headers.host}/call" />
  </Connect>
</Response>`);
});

new WebSocketServer({ server, path: "/call" }).on("connection", handleCall);

server.listen(PORT, () => console.log(`Ready for calls on http://localhost:${PORT}`));
