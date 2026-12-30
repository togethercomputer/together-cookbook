# Chat API

A small chat API in front of Together AI, ready to deploy to [Render](https://render.com). It comes in TypeScript with Express and in Python with FastAPI. To build it step by step, follow the [guide](https://docs.together.ai/docs/render-chat-api) in the Together AI docs.

## Requirements

- [Node.js](https://nodejs.org/en/download) 24 for TypeScript, or [uv](https://docs.astral.sh/uv/getting-started/installation/) for Python.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).
- A [Render account](https://dashboard.render.com/register), to deploy the API.

## Run the API

The API uses two keys:

- `TOGETHER_API_KEY` is your Together AI API key. The server uses it to call Together AI, and callers of your API never see it.
- `CHAT_API_KEY` is a password for your own API. You choose its value, and the server refuses any chat request that doesn't include it. It doesn't come from Together AI.

Get the code and set your Together AI API key:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/chat-api
export TOGETHER_API_KEY=<your_together_key>
```

The start commands below set `CHAT_API_KEY` to `local-test-key`, a made-up value for testing on your computer. You can use any other value, as long as you send the same one in your requests.

Start the TypeScript version:

```bash
cd typescript
npm install
CHAT_API_KEY=local-test-key npm start
```

Or start the Python version:

```bash
cd python
CHAT_API_KEY=local-test-key uv run --with-requirements requirements.txt uvicorn main:app --port 3000
```

In a second terminal, send it a message. The `Authorization` header holds the `CHAT_API_KEY` value that you started the server with:

```bash
curl http://localhost:3000/chat \
  -H "Authorization: Bearer local-test-key" \
  -H "Content-Type: application/json" \
  -d '{"message": "In one sentence, what is a vector database?"}'
```

## Deploy it to Render

Copy the files in `typescript` or `python` to the root of a Git repository of your own, and push it. In the [Render Dashboard](https://dashboard.render.com/), select **New** > **Blueprint**, connect the repository, and enter your Together API key when Render asks for it. Render creates a random `CHAT_API_KEY` to replace the test value. To call the deployed API, copy the key from the service's **Environment** page.

Keep `CHAT_API_KEY` in server-side code, because anyone who has it can spend your Together AI credits.

## Files

| File | What it does |
| --- | --- |
| `typescript/server.ts` | The API in TypeScript, with Express. |
| `python/main.py` | The API in Python, with FastAPI. |
| `render.yaml` | In each folder, tells Render how to build and run that version. |

The code matches the guide. If you change one, change the other.
