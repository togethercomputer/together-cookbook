# App builder

A Next.js app that turns a prompt into a working React app with Kimi K3 and runs it in the browser, in the style of Lovable. To build it step by step, follow the [guide](https://docs.together.ai/docs/how-to-build-a-lovable-clone-with-kimi-k2) in the Together AI docs.

![The app builder, with two requests on the left and the kanban board that Kimi K3 built for them on the right.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 20.9 or later.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/app-builder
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

Open [http://localhost:3000](http://localhost:3000). Describe an app, or select one of the examples. Then ask for changes.

Before you publish the app, add sign-in and rate limiting to the API route, because anyone who can reach it can spend your Together AI credits.

> [!NOTE]
> The preview runs code that a model wrote. It runs in a sandboxed `<iframe>`, so it can't read the page around it, its cookies, or its storage. It loads React, Lucide icons, and Tailwind CSS from public CDNs, so it needs an internet connection.

## Files

| File | What it does |
| --- | --- |
| `app/api/generate/route.ts` | Asks Kimi K3 for an app and streams back the code. |
| `app/preview.tsx` | Compiles the code and runs it in a sandboxed `<iframe>`. |
| `app/page.tsx` | The page: the requests, the code, and the preview. |

The code matches the guide. If you change one, change the other.
