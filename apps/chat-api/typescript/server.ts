import { timingSafeEqual } from "node:crypto";
import express from "express";
import Together from "together-ai";

const { CHAT_API_KEY, PORT = "3000" } = process.env;
const MODEL = process.env.TOGETHER_MODEL ?? "deepseek-ai/DeepSeek-V4.1-Flash-1017";
if (!CHAT_API_KEY) throw new Error("Set CHAT_API_KEY before you start the server.");

const together = new Together({ timeout: 60_000 });
const app = express();
app.use(express.json());

function isAuthorized(header = "") {
  const given = Buffer.from(header);
  const expected = Buffer.from(`Bearer ${CHAT_API_KEY}`);
  return given.length === expected.length && timingSafeEqual(given, expected);
}

app.get("/health", (_req, res) => {
  res.json({ ok: true });
});

app.post("/chat", async (req, res) => {
  if (!isAuthorized(req.get("authorization"))) {
    return res.status(401).json({ error: "Wrong or missing API key." });
  }

  const message = req.body?.message;
  if (typeof message !== "string" || !message.trim() || message.length > 8000) {
    return res.status(400).json({ error: "Send a message of 1 to 8,000 characters." });
  }

  try {
    const completion = await together.chat.completions.create({
      model: MODEL,
      reasoning: { enabled: false }, // answer right away
      max_tokens: 1024,
      messages: [
        { role: "system", content: "You are a helpful assistant. Keep answers short." },
        { role: "user", content: message },
      ],
    });
    res.json({ reply: completion.choices[0].message?.content, usage: completion.usage });
  } catch (error) {
    console.error(error);
    res.status(502).json({ error: "The model request failed." });
  }
});

app.listen(Number(PORT), "0.0.0.0", () => console.log(`Listening on port ${PORT}`));
