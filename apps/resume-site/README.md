# Resume-to-website app

A Next.js app that turns a PDF resume into a personal website with Kimi K3.1 Pro and structured outputs. To build it step by step, follow the [guide](https://docs.together.ai/docs/pdf-to-website-with-structured-outputs) in the Together AI docs.

![The app, with a personal website made from the resume of a fictional product engineer and a button to download it.](screenshot.png)

## Requirements

- [Node.js](https://nodejs.org/en/download) 24 or later. The package that reads the PDF doesn't support earlier versions.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).

## Run the app

Get the code and install the packages:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/resume-site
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

Open [http://localhost:3000](http://localhost:3000). Drop a PDF resume on the page, then select **Download site** to save the website as one HTML file. The PDF needs selectable text, so a scan won't work.

Before you publish the app, add sign-in and rate limiting to the API route, because anyone who can reach it can spend your Together AI credits. A resume holds personal information, so also tell people how you handle what they upload.

## Files

| File | What it does |
| --- | --- |
| `app/resume.ts` | The schema for the data that the website needs. |
| `app/api/resume/route.ts` | Extracts the text of a PDF and has the model fill in the schema. |
| `app/site.tsx` | The design of the website. |
| `app/page.tsx` | Takes a PDF, shows the website, and saves it as one HTML file. |

The code matches the guide. If you change one, change the other.
