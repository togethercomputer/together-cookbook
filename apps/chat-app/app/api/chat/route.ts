import Together from "together-ai";

const together = new Together();

const SYSTEM_PROMPT =
  "You are a friendly, knowledgeable assistant. Answer in Markdown, and keep answers short unless asked for detail.";

export async function POST(request: Request) {
  const { messages } = await request.json();

  const stream = await together.chat.completions.create(
    {
      model: "moonshotai/Kimi-K3.1-Pro",
      reasoning_effort: "low", // think briefly, so the reply starts sooner
      messages: [{ role: "system", content: SYSTEM_PROMPT }, ...messages],
      stream: true,
    },
    { signal: request.signal },
  );

  return new Response(stream.toReadableStream());
}
