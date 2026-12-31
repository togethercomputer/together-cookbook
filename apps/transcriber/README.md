# Audio transcription app

A Next.js app that records or uploads audio, transcribes it with Whisper Large v3, and summarizes it with Kimi K3.1 Pro. To build it step by step, follow the [guide](https://docs.together.ai/docs/how-to-build-real-time-audio-transcription-app) in the Together AI docs.

![The transcription app, with an audio player, a transcript with the current word highlighted, and a summary that lists key points and action items.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 20.9 or later.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/transcriber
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

Open [http://localhost:3000](http://localhost:3000). Record yourself, or choose an audio file.

Before you publish the app, add sign-in and rate limiting to both routes, because anyone who can reach them can spend your Together AI credits.

## Files

| File | What it does |
| --- | --- |
| `app/api/transcribe/route.ts` | Sends an audio file to Whisper and returns the transcript, with a time for each word. |
| `app/api/summarize/route.ts` | Streams a summary of the transcript. |
| `app/page.tsx` | The page: takes a recording or a file, then shows the transcript and summary. |
| `app/recorder.tsx` | Records from the microphone. |
| `app/transcript.tsx` | Plays the audio and highlights the current word. |

The code matches the guide. If you change one, change the other.
