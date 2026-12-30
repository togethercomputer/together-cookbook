"use client";

import { DragEvent, useRef, useState } from "react";
import Markdown from "react-markdown";
import { ChatCompletionStream } from "together-ai/lib/ChatCompletionStream";
import { Recorder } from "./recorder";
import { Transcript, type Word } from "./transcript";

export default function Transcriber() {
  const [file, setFile] = useState<File | null>(null);
  const [words, setWords] = useState<Word[] | null>(null);
  const [summary, setSummary] = useState("");
  const [error, setError] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  function startOver(file: File | null) {
    abortRef.current?.abort();
    abortRef.current = new AbortController();
    setFile(file);
    setWords(null);
    setSummary("");
    setError("");
    return abortRef.current.signal;
  }

  async function transcribe(file: File) {
    const signal = startOver(file);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch("/api/transcribe", {
        method: "POST",
        body: form,
        signal,
      });
      if (!response.ok) throw new Error("Request failed");

      const { text, words } = await response.json();
      if (!text.trim()) return setError("There's no speech in this recording.");
      setWords(words);
      await summarize(text, signal);
    } catch {
      if (signal.aborted) return;
      setError("The request failed. Check the terminal that runs the app for the error.");
    }
  }

  async function summarize(transcript: string, signal: AbortSignal) {
    const response = await fetch("/api/summarize", {
      method: "POST",
      body: JSON.stringify({ transcript }),
      signal,
    });
    if (!response.ok || !response.body) throw new Error("Request failed");

    const stream = ChatCompletionStream.fromReadableStream(response.body);
    stream.on("content", (_delta, content) => {
      if (!signal.aborted) setSummary(content);
    });
    await stream.done();
  }

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    const [dropped] = event.dataTransfer.files;
    if (dropped) transcribe(dropped);
  }

  if (!file) {
    return (
      <main className="m-auto w-full max-w-xl px-4 font-sans">
        <h1 className="mb-2 text-center text-3xl font-medium">Transcribe anything</h1>
        <p className="mb-8 text-center text-foreground/60">
          Record your voice or add an audio file.
        </p>
        <div
          onDragOver={(event) => event.preventDefault()}
          onDrop={handleDrop}
          className="rounded-3xl border border-foreground/15 shadow-sm"
        >
          <Recorder onRecorded={transcribe} />
          <label className="block cursor-pointer border-t border-foreground/15 p-5 text-center text-sm text-foreground/60 hover:text-foreground">
            Drop an audio file here, or <span className="underline">choose one</span>
            <input
              type="file"
              accept="audio/*,video/mp4"
              className="hidden"
              onChange={(event) => event.target.files?.[0] && transcribe(event.target.files[0])}
            />
          </label>
        </div>
      </main>
    );
  }

  return (
    <main className="mx-auto w-full max-w-5xl px-6 py-8 font-sans">
      <header className="mb-8 flex items-center justify-between">
        <h1 className="font-medium">{file.name}</h1>
        <button
          onClick={() => startOver(null)}
          className="rounded-full border border-foreground/15 px-4 py-1.5 text-sm hover:bg-foreground/5"
        >
          New transcript
        </button>
      </header>

      {error && <p className="text-red-600">{error}</p>}
      {!words && !error && (
        <p className="animate-pulse text-foreground/60">Transcribing…</p>
      )}
      {words && (
        <div className="grid gap-10 md:grid-cols-[1fr_20rem]">
          <Transcript file={file} words={words} />
          <aside className="h-fit rounded-3xl bg-foreground/5 p-6">
            <h2 className="mb-3 font-medium">Summary</h2>
            {!summary && !error && (
              <p className="animate-pulse text-sm text-foreground/60">Summarizing…</p>
            )}
            <div className="prose prose-sm prose-headings:font-medium dark:prose-invert">
              <Markdown>{summary}</Markdown>
            </div>
          </aside>
        </div>
      )}
    </main>
  );
}
