# Live captions app

A Next.js app that shows captions while you speak, using Parakeet TDT 0.6B v3 and realtime transcription over WebRTC. To build it step by step, follow the [guide](https://docs.together.ai/docs/live-captions-app) in the Together AI docs.

![The captions app, with a sentence appearing in large black text under earlier captions in gray, a button to stop the captions, and a label that says the app is listening.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 20.9 or later.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).
- A microphone.
- A network that allows outbound UDP, which the app uses to send audio. Some office networks and VPNs block it.

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/live-captions
npm install
```

Save your API key in `.env.local`, where Next.js reads it:

```bash
export TOGETHER_API_KEY=<your_together_key>
echo "TOGETHER_API_KEY=$TOGETHER_API_KEY" > .env.local
```

Start the app:

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), select **Start captions**, and say a few sentences.

Before you publish the app, add sign-in and rate limiting to the session route, because anyone who can reach it can spend your Together AI credits. Serve the app over HTTPS, because browsers allow the microphone only on HTTPS sites and `localhost`.

## Files

| File | What it does |
| --- | --- |
| `app/api/session/route.ts` | Requests a client secret, which lets the browser start a call without your API key. |
| `app/run-call.ts` | Sends the microphone to Together AI over WebRTC, and passes on each caption. |
| `app/page.tsx` | The page: starts and stops the captions, shows them, and reconnects if a call drops. |

The code matches the guide. If you change one, change the other.
