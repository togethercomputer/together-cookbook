import Together from "together-ai";
import type { Source } from "../sources/route";

const together = new Together();

const SYSTEM_PROMPT = `Answer the question with the numbered web sources below.
Put the number of the source after each fact it supports, like this: [1] or [2][3].
Use only these sources. If they don't have the answer, say so.
Start with the answer itself, in Markdown, and keep it under 200 words.`;

export async function POST(request: Request) {
  const { question, sources }: { question: string; sources: Source[] } =
    await request.json();

  const today = `Today is ${new Date().toDateString()}.`;
  const context = sources
    .map(({ title, url, text }, i) => `[${i + 1}] ${title}\n${url}\n${text}`)
    .join("\n\n");

  const stream = await together.chat.completions.create({
    model: "moonshotai/Kimi-K3.1-Pro",
    reasoning_effort: "low", // think briefly, so the reply starts sooner
    messages: [
      { role: "system", content: `${SYSTEM_PROMPT}\n\n${today}\n\n${context}` },
      { role: "user", content: question },
    ],
    stream: true,
  });

  return new Response(stream.toReadableStream());
}
