import Together from "together-ai";

const together = new Together();

const SYSTEM_PROMPT = `Summarize the transcript the user sends.
Start with a two-sentence summary, without a heading.
Then add a "Key points" heading with up to five bullets.
If anyone agrees to do something, add an "Action items" heading with a bullet for each.
Use Markdown, with ### for headings. Write in the language of the transcript.`;

export async function POST(request: Request) {
  const { transcript } = await request.json();

  const stream = await together.chat.completions.create({
    model: "moonshotai/Kimi-K3.1-Pro",
    reasoning_effort: "low", // think briefly, so the reply starts sooner
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: transcript },
    ],
    stream: true,
  });

  return new Response(stream.toReadableStream());
}
