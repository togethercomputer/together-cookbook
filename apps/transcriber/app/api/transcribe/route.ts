import Together from "together-ai";

const together = new Together();

export async function POST(request: Request) {
  const form = await request.formData();

  const transcription = await together.audio.transcriptions.create({
    model: "openai/whisper-large-v3",
    file: form.get("file") as File,
    language: "auto",
    response_format: "verbose_json",
    timestamp_granularities: "word",
  });

  return Response.json(transcription);
}
