# Phone voice agent

A voice agent in TypeScript that answers the phone, books a restaurant table, and stops talking when the caller interrupts. It uses Together AI for speech-to-text, chat, and text-to-speech, and Twilio for the phone line. To build it step by step, follow the [guide](https://docs.together.ai/docs/how-to-build-phone-voice-agent) in the Together AI docs.

## Requirements

- [Node.js](https://nodejs.org/en/download) 24 or later, which runs TypeScript files directly.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).
- To take real calls, a [Twilio phone number](https://www.twilio.com/docs/phone-numbers) and an [ngrok account](https://dashboard.ngrok.com/signup). You can test the agent without them.

## Run the agent

Get the code, install the packages, and save your API key in `.env`:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/voice-agent
npm install
export TOGETHER_API_KEY=<your_together_key>
echo "TOGETHER_API_KEY=$TOGETHER_API_KEY" > .env
```

Start the server:

```bash
npm run dev
```

In a second terminal in the same folder, make a test call:

```bash
npm run test-call
```

The script acts as Twilio and speaks a caller's lines. The call takes about 30 seconds, and you can play `call.wav` to hear it.

To connect a phone number, follow [Step 5 of the guide](https://docs.together.ai/docs/how-to-build-phone-voice-agent#step-5-connect-a-phone-number). Before you take real calls, restrict who can connect to your server, because anyone who finds its URL can spend your Together AI credits.

## Files

| File | What it does |
| --- | --- |
| `server.ts` | Answers Twilio's requests and accepts the call's audio over a WebSocket. |
| `call.ts` | Runs one call: listens, replies, and stops when the caller interrupts. The agent's instructions are here. |
| `together.ts` | Calls the speech-to-text, chat, and text-to-speech models. |
| `audio.ts` | Converts between phone audio and the format the models use. |
| `test-call.ts` | Calls the agent without a phone and records the call. |

The code matches the guide. If you change one, change the other.
