"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatCompletionStream } from "together-ai/lib/ChatCompletionStream";
import { type ChatMessage, Message } from "./message";

const SUGGESTIONS = [
  "Plan a three-day trip to Lisbon",
  "Explain recursion with a short Python example",
  "Compare tea and coffee in a table",
];

export default function Chat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const isAtBottomRef = useRef(true);

  // Keep the newest words in view, unless you've scrolled up to read
  useEffect(() => {
    const list = listRef.current;
    if (list && isAtBottomRef.current) list.scrollTop = list.scrollHeight;
  }, [messages]);

  function handleScroll() {
    const { scrollHeight, scrollTop, clientHeight } = listRef.current!;
    isAtBottomRef.current = scrollHeight - scrollTop - clientHeight < 50;
  }

  async function send(text: string) {
    const history: ChatMessage[] = [...messages, { role: "user", content: text }];
    let hasReply = false;
    const showReply = (content: string) =>
      setMessages([...history, { role: "assistant", content }]);

    isAtBottomRef.current = true;
    showReply("");
    setInput("");
    setError("");
    setIsStreaming(true);
    const abort = (abortRef.current = new AbortController());

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        body: JSON.stringify({ messages: history }),
        signal: abort.signal,
      });
      if (!response.ok || !response.body) throw new Error("Request failed");

      const reply = ChatCompletionStream.fromReadableStream(response.body);
      reply.on("content", (_delta, content) => {
        hasReply = true;
        showReply(content);
      });
      await reply.done();
    } catch {
      if (!hasReply) setMessages(history);
      if (!abort.signal.aborted) {
        setError("No reply. Check the terminal that runs the app for the error.");
      }
    } finally {
      setIsStreaming(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (input.trim() && !isStreaming) send(input.trim());
  }

  function startOver() {
    setMessages([]);
    setError("");
  }

  return (
    <main className="mx-auto flex h-dvh w-full max-w-2xl flex-col px-4 font-sans">
      <header className="flex items-center justify-between py-4">
        <h1 className="font-medium">Chat</h1>
        <button
          onClick={startOver}
          disabled={isStreaming || messages.length === 0}
          className="rounded-full border border-foreground/15 px-3 py-1 text-sm hover:bg-foreground/5 disabled:invisible"
        >
          New chat
        </button>
      </header>

      <div
        ref={listRef}
        onScroll={handleScroll}
        className="flex flex-1 flex-col gap-6 overflow-y-auto py-4"
      >
        {messages.length === 0 && (
          <div className="m-auto w-full max-w-md text-center">
            <h2 className="mb-6 text-2xl font-medium">What can I help with?</h2>
            <div className="flex flex-col gap-2">
              {SUGGESTIONS.map((suggestion) => (
                <button
                  key={suggestion}
                  onClick={() => send(suggestion)}
                  className="rounded-xl border border-foreground/15 px-4 py-3 text-left text-sm hover:bg-foreground/5"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((message, i) => (
          <Message key={i} {...message} />
        ))}
        {error && <p className="text-sm text-red-600">{error}</p>}
      </div>

      <form
        onSubmit={handleSubmit}
        className="mb-6 flex items-center gap-2 rounded-full border border-foreground/15 py-2 pl-5 pr-2 shadow-sm focus-within:border-foreground/40"
      >
        <input
          autoFocus
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Ask anything"
          className="flex-1 bg-transparent outline-none"
        />
        {isStreaming ? (
          <button
            type="button"
            onClick={() => abortRef.current?.abort()}
            className="rounded-full bg-foreground px-4 py-2 text-sm text-background"
          >
            Stop
          </button>
        ) : (
          <button
            disabled={!input.trim()}
            className="rounded-full bg-foreground px-4 py-2 text-sm text-background disabled:opacity-30"
          >
            Send
          </button>
        )}
      </form>
    </main>
  );
}
