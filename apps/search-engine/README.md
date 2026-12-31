# AI search engine

A Next.js app that finds web sources with Exa and writes cited answers with Kimi K3.1 Pro. To build it step by step, follow the [guide](https://docs.together.ai/docs/ai-search-engine) in the Together AI docs.

![The search engine, with a question about heat pumps, six source cards, and an answer with numbered links to the sources.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 20.9 or later.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).
- An [Exa API key](https://dashboard.exa.ai/api-keys).

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/search-engine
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

Open [http://localhost:3000](http://localhost:3000). Ask a question, or select one of the examples.

Before you publish the app, add sign-in and rate limiting to both routes, because anyone who can reach them can spend your Together AI and Exa credits.

## Files

| File | What it does |
| --- | --- |
| `app/api/sources/route.ts` | Searches the web with Exa and returns up to six sources. |
| `app/api/answer/route.ts` | Streams an answer that cites the sources. |
| `app/page.tsx` | The search page: requests the sources, then the answer. |
| `app/answer.tsx` | Shows the answer, with each citation linked to its source. |

The code matches the guide. If you change one, change the other.
