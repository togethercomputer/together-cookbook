"use client";

import { FormEvent, useState } from "react";
import { ChatCompletionStream } from "together-ai/lib/ChatCompletionStream";
import { Preview } from "./preview";

type Message = { role: "user" | "assistant"; content: string };

const SUGGESTIONS = [
  "A pomodoro timer with a task list",
  "A tip calculator that splits the bill",
  "A kanban board with cards I can drag",
];

export default function AppBuilder() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [tab, setTab] = useState<"preview" | "code">("preview");
  const [isBuilding, setIsBuilding] = useState(false);
  const [error, setError] = useState("");
  const [previewError, setPreviewError] = useState("");

  const code = messages.findLast(({ role }) => role === "assistant")?.content ?? "";

  async function build(request: string) {
    const history: Message[] = [...messages, { role: "user", content: request }];
    setMessages(history);
    setInput("");
    setError("");
    setPreviewError("");
    setTab("code");
    setIsBuilding(true);

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        body: JSON.stringify({ messages: history }),
      });
      if (!response.ok || !response.body) throw new Error("Request failed");

      const stream = ChatCompletionStream.fromReadableStream(response.body);
      stream.on("content", (_delta, content) => {
        // Models sometimes wrap the code in a Markdown fence, so remove it
        const code = content.replace(/^\s*```.*\n?/, "").replace(/\n```\s*$/, "");
        setMessages([...history, { role: "assistant", content: code }]);
      });
      await stream.done();
    } catch {
      setMessages(messages); // go back to the last version that works
      setInput(request);
      setError("The build failed. Check the terminal that runs the app for the error.");
    } finally {
      setTab("preview");
      setIsBuilding(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (input.trim() && !isBuilding) build(input.trim());
  }

  const form = (
    <form
      onSubmit={handleSubmit}
      className="flex items-center gap-2 rounded-full border border-foreground/15 py-2 pl-5 pr-2 shadow-sm focus-within:border-foreground/40"
    >
      <input
        autoFocus
        value={input}
        onChange={(event) => setInput(event.target.value)}
        placeholder={code ? "Ask for a change" : "Describe an app"}
        className="min-w-0 flex-1 bg-transparent outline-none"
      />
      <button
        disabled={!input.trim() || isBuilding}
        className="rounded-full bg-foreground px-4 py-2 text-sm text-background disabled:opacity-30"
      >
        Build
      </button>
    </form>
  );

  if (messages.length === 0) {
    return (
      <main className="m-auto w-full max-w-xl px-4 py-8 font-sans">
        <h1 className="mb-8 text-center text-3xl font-medium">What do you want to build?</h1>
        {form}
        {error && <p className="mt-4 text-center text-sm text-red-600">{error}</p>}
        <div className="mt-6 flex flex-col items-center gap-2">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              onClick={() => build(suggestion)}
              className="rounded-full px-4 py-1.5 text-sm text-foreground/60 hover:bg-foreground/5 hover:text-foreground"
            >
              {suggestion}
            </button>
          ))}
        </div>
      </main>
    );
  }

  return (
    <main className="flex h-dvh flex-col gap-4 p-4 font-sans md:flex-row">
      <aside className="flex max-h-60 flex-col gap-4 md:max-h-none md:w-80">
        <header className="flex items-center justify-between">
          <h1 className="font-medium">App builder</h1>
          <button
            onClick={() => {
              setMessages([]);
              setInput("");
              setError("");
            }}
            disabled={isBuilding}
            className="rounded-full border border-foreground/15 px-3 py-1 text-sm hover:bg-foreground/5 disabled:opacity-30"
          >
            New app
          </button>
        </header>
        <ol className="flex flex-col gap-2 overflow-y-auto">
          {messages
            .filter(({ role }) => role === "user")
            .map(({ content }, i) => (
              <li key={i} className="rounded-2xl bg-foreground/5 px-4 py-2.5 text-sm">
                {content}
              </li>
            ))}
          {isBuilding && (
            <li className="animate-pulse px-4 py-2 text-sm text-foreground/60">Building…</li>
          )}
          {error && <li className="px-4 py-2 text-sm text-red-600">{error}</li>}
        </ol>
        {form}
      </aside>

      <section className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border border-foreground/15">
        <nav className="flex gap-1 border-b border-foreground/15 p-2 text-sm">
          {(["preview", "code"] as const).map((name) => (
            <button
              key={name}
              onClick={() => setTab(name)}
              disabled={isBuilding}
              className={`rounded-full px-4 py-1.5 capitalize ${tab === name ? "bg-foreground/10" : "text-foreground/60 hover:text-foreground"}`}
            >
              {name}
            </button>
          ))}
        </nav>

        {tab === "code" ? (
          // Reversing the column keeps the newest line in view
          <div className="flex min-h-0 flex-1 flex-col-reverse overflow-auto">
            <pre className="flex-1 p-4 font-mono text-xs leading-relaxed">{code}</pre>
          </div>
        ) : (
          <Preview code={code} onError={setPreviewError} />
        )}

        {previewError && (
          <div className="flex items-center justify-between gap-4 border-t border-foreground/15 p-3 text-sm">
            <p className="truncate text-red-600">{previewError}</p>
            <button
              onClick={() => build(`Fix this error: ${previewError}`)}
              className="shrink-0 rounded-full bg-foreground px-4 py-1.5 text-background"
            >
              Fix it
            </button>
          </div>
        )}
      </section>
    </main>
  );
}
