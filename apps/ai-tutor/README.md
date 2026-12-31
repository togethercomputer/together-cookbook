# AI tutor

A Next.js app that teaches any topic from web sources, one short lesson at a time, with Exa and Kimi K3.1 Pro. To build it step by step, follow the [guide](https://docs.together.ai/docs/ai-tutor) in the Together AI docs.

![The tutor, with a lesson on how vaccines work, a question for the student, and a list of five sources.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 20.9 or later.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).
- An [Exa API key](https://dashboard.exa.ai/api-keys).

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/ai-tutor
npm install
```

Save your API keys in `.env.local`, where Next.js reads them:

```bash
export TOGETHER_API_KEY=<your_together_key>
export EXA_API_KEY=<your_exa_key>
echo "TOGETHER_API_KEY=$TOGETHER_API_KEY" > .env.local
echo "EXA_API_KEY=$EXA_API_KEY" >> .env.local
```

Start the app:

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Choose a level, then enter a topic or select one of the examples.

Before you publish the app, add sign-in and rate limiting to both routes, because anyone who can reach them can spend your Together AI and Exa credits.

## Files

| File | What it does |
| --- | --- |
| `app/api/sources/route.ts` | Searches the web with Exa for pages about the topic. |
| `app/api/tutor/route.ts` | Streams the tutor's next message, based on the level and the sources. |
| `app/page.tsx` | The page: the topic, the lesson, and the sources. |
| `app/message.tsx` | Shows one message and formats its Markdown. |

The code matches the guide. If you change one, change the other.
