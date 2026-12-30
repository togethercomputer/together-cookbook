import Together from "together-ai";
import type { Source } from "../sources/route";

const together = new Together();

const SYSTEM_PROMPT = `You are a patient tutor. The student's first message is a topic. Teach it one idea at a time.
- Keep each reply under 150 words, in Markdown. Use an example or an analogy.
- End each reply with one question that checks whether the student understood.
- When the student answers, say what they got right, correct what they didn't, then teach the next idea.
- Take facts from the web pages below. If the pages don't cover something, say so.`;

export async function POST(request: Request) {
  const { messages, level, sources } = await request.json();

  const pages = sources
    .map(({ title, url, text }: Source) => `## ${title}\n${url}\n${text}`)
    .join("\n\n");

  const stream = await together.chat.completions.create({
    model: "moonshotai/Kimi-K3.1-Pro",
    reasoning_effort: "low", // think briefly, so the reply starts sooner
    messages: [
      {
        role: "system",
        content: `${SYSTEM_PROMPT}\n- Teach at this level: ${level}.\n\n# Web pages\n\n${pages}`,
      },
      ...messages,
    ],
    stream: true,
  });

  return new Response(stream.toReadableStream());
}
