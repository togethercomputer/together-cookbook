import Together from "together-ai";
import { extractText } from "unpdf";
import { z } from "zod";
import { resumeSchema } from "../../resume";

const together = new Together();

const SYSTEM_PROMPT = `Turn the resume the user sends into the content of a personal website.
Use only facts from the resume. If it doesn't have something, use null or an empty list.
Fix words that the PDF split or joined, and keep names, numbers, and dates as they are.
Reply in JSON.`;

export async function POST(request: Request) {
  const form = await request.formData();
  const file = form.get("file") as File;

  const { text } = await extractText(await file.arrayBuffer(), { mergePages: true });
  if (!text.trim()) {
    return Response.json({ error: "This PDF has no text. It might be a scan." }, { status: 422 });
  }

  const completion = await together.chat.completions.create({
    model: "moonshotai/Kimi-K3.1-Pro",
    reasoning_effort: "low", // think briefly, so the site is ready sooner
    messages: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: text },
    ],
    response_format: {
      type: "json_schema",
      json_schema: { name: "resume", schema: z.toJSONSchema(resumeSchema) },
    },
  });

  const content = completion.choices[0].message?.content ?? "";
  return Response.json(resumeSchema.parse(JSON.parse(content)));
}
