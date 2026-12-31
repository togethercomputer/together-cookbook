"use client";

import { FormEvent, useState } from "react";
import { ChatCompletionStream } from "together-ai/lib/ChatCompletionStream";
import { Answer } from "./answer";
import type { Source } from "./api/sources/route";

const SUGGESTIONS = [
  "Why is the sky blue at noon but red at sunset?",
  "What did the James Webb telescope find this year?",
  "How do heat pumps work in cold climates?",
];

export default function Search() {
  const [input, setInput] = useState("");
  const [question, setQuestion] = useState("");
  const [sources, setSources] = useState<Source[]>([]);
  const [answer, setAnswer] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  async function post(path: string, body: object) {
    const response = await fetch(path, { method: "POST", body: JSON.stringify(body) });
    if (!response.ok || !response.body) throw new Error(`${path} failed`);
    return response;
  }

  async function search(question: string) {
    setInput(question);
    setQuestion(question);
    setSources([]);
    setAnswer("");
    setError("");
    setIsLoading(true);

    try {
      const sources = await (await post("/api/sources", { question })).json();
      setSources(sources);

      const response = await post("/api/answer", { question, sources });
      const stream = ChatCompletionStream.fromReadableStream(response.body!);
      stream.on("content", (_delta, content) => setAnswer(content));
      await stream.done();
    } catch {
      setError("The search failed. Check the terminal that runs the app for the error.");
    } finally {
      setIsLoading(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (input.trim() && !isLoading) search(input.trim());
  }

  return (
    <main
      className={`mx-auto w-full max-w-3xl px-4 font-sans ${question ? "py-8" : "my-auto"}`}
    >
      {!question && (
        <h1 className="mb-8 text-center text-3xl font-medium">What do you want to know?</h1>
      )}

      <form
        onSubmit={handleSubmit}
        className="flex items-center gap-2 rounded-full border border-foreground/15 py-2 pl-5 pr-2 shadow-sm focus-within:border-foreground/40"
      >
        <input
          autoFocus
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Ask a question"
          className="min-w-0 flex-1 bg-transparent outline-none"
        />
        <button
          disabled={!input.trim() || isLoading}
          className="rounded-full bg-foreground px-4 py-2 text-sm text-background disabled:opacity-30"
        >
          Search
        </button>
      </form>

      {!question && (
        <div className="mt-6 flex flex-col items-center gap-2">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              onClick={() => search(suggestion)}
              className="rounded-full px-4 py-1.5 text-sm text-foreground/60 hover:bg-foreground/5 hover:text-foreground"
            >
              {suggestion}
            </button>
          ))}
        </div>
      )}

      {question && (
        <>
          <h1 className="mb-6 mt-10 text-2xl font-medium">{question}</h1>
          {error && <p className="text-red-600">{error}</p>}

          <div className="mb-8 grid gap-2 sm:grid-cols-3">
            {sources.length === 0 &&
              isLoading &&
              Array.from({ length: 6 }, (_, i) => (
                <div key={i} className="h-20 animate-pulse rounded-xl bg-foreground/5" />
              ))}
            {sources.map(({ url, title, favicon }, i) => (
              <a
                key={url}
                href={url}
                target="_blank"
                className="flex h-20 flex-col justify-between rounded-xl bg-foreground/5 p-3 text-sm hover:bg-foreground/10"
              >
                <span className="line-clamp-2 leading-snug">{title}</span>
                <span className="flex items-center gap-1.5 text-xs text-foreground/60">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  {favicon && <img src={favicon} alt="" className="size-3.5 rounded-sm" />}
                  <span className="truncate">{new URL(url).hostname.replace("www.", "")}</span>
                  <span className="ml-auto">{i + 1}</span>
                </span>
              </a>
            ))}
          </div>

          {sources.length > 0 && isLoading && !answer && (
            <p className="animate-pulse text-foreground/60">Reading the sources…</p>
          )}
          <Answer text={answer} sources={sources} />
        </>
      )}
    </main>
  );
}
