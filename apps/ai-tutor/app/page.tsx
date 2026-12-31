"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatCompletionStream } from "together-ai/lib/ChatCompletionStream";
import type { Source } from "./api/sources/route";
import { type ChatMessage, Message } from "./message";

const LEVELS = ["Elementary school", "High school", "College", "Expert"];
const TOPICS = ["Black holes", "How vaccines work", "Compound interest"];
const FOLLOW_UPS = ["Explain it in simpler words", "Give me another example", "Quiz me"];

export default function Tutor() {
  const [level, setLevel] = useState(LEVELS[1]);
  const [sources, setSources] = useState<Source[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  // Bring each new message into view
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  async function post(path: string, body: object) {
    const response = await fetch(path, { method: "POST", body: JSON.stringify(body) });
    if (!response.ok || !response.body) throw new Error(`${path} failed`);
    return response;
  }

  async function send(text: string) {
    const history: ChatMessage[] = [...messages, { role: "user", content: text }];
    const showReply = (content: string) =>
      setMessages([...history, { role: "assistant", content }]);

    showReply("");
    setInput("");
    setError("");
    setIsLoading(true);

    try {
      let pages = sources;
      if (messages.length === 0) {
        // The first message is the topic, so find pages about it
        setSources([]);
        pages = await (await post("/api/sources", { topic: text, level })).json();
        setSources(pages);
      }

      const response = await post("/api/tutor", { messages: history, level, sources: pages });
      const stream = ChatCompletionStream.fromReadableStream(response.body!);
      stream.on("content", (_delta, content) => showReply(content));
      await stream.done();
    } catch {
      setMessages(messages);
      setInput(text);
      setError("The request failed. Check the terminal that runs the app for the error.");
    } finally {
      setIsLoading(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (input.trim() && !isLoading) send(input.trim());
  }

  function startOver() {
    setMessages([]);
    setSources([]);
    setInput("");
    setError("");
  }

  const hasStarted = messages.length > 0;

  const levelPicker = (
    <select
      aria-label="Level"
      value={level}
      onChange={(event) => setLevel(event.target.value)}
      className="rounded-full border border-foreground/15 bg-background px-3 py-1.5 text-sm"
    >
      {LEVELS.map((name) => (
        <option key={name}>{name}</option>
      ))}
    </select>
  );

  const form = (
    <form
      onSubmit={handleSubmit}
      className="flex items-center gap-2 rounded-full border border-foreground/15 bg-background py-2 pl-5 pr-2 shadow-sm focus-within:border-foreground/40"
    >
      <input
        autoFocus
        value={input}
        onChange={(event) => setInput(event.target.value)}
        placeholder={hasStarted ? "Answer, or ask a question" : "Enter a topic"}
        className="min-w-0 flex-1 bg-transparent outline-none"
      />
      <button
        disabled={!input.trim() || isLoading}
        className="rounded-full bg-foreground px-4 py-2 text-sm text-background disabled:opacity-30"
      >
        {hasStarted ? "Send" : "Teach me"}
      </button>
    </form>
  );

  if (!hasStarted) {
    return (
      <main className="m-auto w-full max-w-xl px-4 py-8 font-sans">
        <h1 className="mb-8 text-center text-3xl font-medium">What do you want to learn?</h1>
        {form}
        {error && <p className="mt-4 text-center text-sm text-red-600">{error}</p>}
        <p className="mt-4 text-center text-sm text-foreground/60">Level: {levelPicker}</p>
        <div className="mt-8 flex flex-wrap justify-center gap-2">
          {TOPICS.map((topic) => (
            <button
              key={topic}
              onClick={() => send(topic)}
              className="rounded-full px-4 py-1.5 text-sm text-foreground/60 hover:bg-foreground/5 hover:text-foreground"
            >
              {topic}
            </button>
          ))}
        </div>
      </main>
    );
  }

  return (
    <main className="mx-auto grid w-full max-w-5xl flex-1 grid-cols-1 grid-rows-[auto_auto_1fr] gap-x-12 px-4 font-sans md:grid-cols-[1fr_15rem] md:grid-rows-[auto_1fr]">
      <header className="sticky top-0 z-10 flex items-center justify-between gap-4 bg-background py-4 md:col-span-2">
        <h1 className="truncate font-medium">{messages[0].content}</h1>
        <div className="flex shrink-0 gap-2">
          {levelPicker}
          <button
            onClick={startOver}
            disabled={isLoading}
            className="rounded-full border border-foreground/15 px-3 py-1.5 text-sm hover:bg-foreground/5 disabled:opacity-30"
          >
            New topic
          </button>
        </div>
      </header>

      <aside className="mb-6 min-w-0 md:order-last md:mb-0">
        <div className="md:sticky md:top-20">
          <h2 className="mb-3 text-sm text-foreground/60">Sources</h2>
          <ol className="flex gap-2 overflow-x-auto text-sm md:flex-col">
            {sources.length === 0 &&
              Array.from({ length: 5 }, (_, i) => (
                <li key={i} className="h-16 min-w-40 animate-pulse rounded-xl bg-foreground/5" />
              ))}
            {sources.map(({ title, url }) => (
              <li key={url} className="min-w-40">
                <a
                  href={url}
                  target="_blank"
                  className="block rounded-xl bg-foreground/5 p-3 hover:bg-foreground/10"
                >
                  <span className="line-clamp-2 leading-snug">{title}</span>
                  <span className="mt-1 block truncate text-xs text-foreground/60">
                    {new URL(url).hostname.replace("www.", "")}
                  </span>
                </a>
              </li>
            ))}
          </ol>
        </div>
      </aside>

      <section className="flex min-w-0 flex-col gap-6 md:pt-2">
        {messages.slice(1).map((message, i) => (
          <Message key={i} {...message} />
        ))}
        {error && <p className="text-sm text-red-600">{error}</p>}

        <div className="sticky bottom-0 mt-auto bg-background pb-6 pt-2">
          <div className="mb-3 flex flex-wrap gap-2">
            {FOLLOW_UPS.map((followUp) => (
              <button
                key={followUp}
                onClick={() => send(followUp)}
                disabled={isLoading}
                className="rounded-full border border-foreground/15 px-3 py-1 text-sm hover:bg-foreground/5 disabled:opacity-30"
              >
                {followUp}
              </button>
            ))}
          </div>
          {form}
        </div>
        <div ref={endRef} />
      </section>
    </main>
  );
}
