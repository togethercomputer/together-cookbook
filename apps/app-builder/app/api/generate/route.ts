import Together from "together-ai";

const together = new Together();

const SYSTEM_PROMPT = `You build small React apps. Reply with the full code of one file, App.tsx, and nothing else: no explanation and no Markdown fences.
- Write TypeScript, and export the app as the default component. It takes no props.
- Style it with Tailwind CSS classes. Make it look polished, with a clear layout, generous spacing, and hover states.
- Make every control work. Start with realistic sample data if the app needs data.
- Keep data in React state, because localStorage isn't available.
- Import only from react and lucide-react.
- When the user asks for a change, reply with the full updated file.`;

export async function POST(request: Request) {
  const { messages } = await request.json();

  const stream = await together.chat.completions.create(
    {
      model: "moonshotai/Kimi-K3",
      reasoning_effort: "low", // think briefly, so the code starts sooner
      messages: [{ role: "system", content: SYSTEM_PROMPT }, ...messages],
      stream: true,
    },
    { signal: request.signal },
  );

  return new Response(stream.toReadableStream());
}
