# Chat app

A Next.js chat app that streams replies from Kimi K3.1 Pro, renders Markdown, and remembers the conversation. To build it step by step, follow the [guide](https://docs.together.ai/docs/nextjs-chat-quickstart) in the Together AI docs.

![The chat app, showing a question about recursion and a formatted answer with a Python code block.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 20.9 or later.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/chat-app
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

Open [http://localhost:3000](http://localhost:3000). Select one of the suggestions, or ask your own question.

Before you publish the app, add sign-in and rate limiting to the route, because anyone who can reach it can spend your Together AI credits.

## Files

| File | What it does |
| --- | --- |
| `app/api/chat/route.ts` | Sends the conversation to the model and streams back the reply. |
| `app/page.tsx` | The chat page: keeps the conversation, shows each reply as it arrives, and can stop a reply. |
| `app/message.tsx` | Shows one message, with Markdown formatting for replies. |

The code matches the guide. If you change one, change the other.
