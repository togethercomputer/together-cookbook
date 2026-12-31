"use client";

import { useEffect, useRef, useState } from "react";
import { runCall } from "./run-call";

type Caption = { text: string; isFinal: boolean };

export default function LiveCaptions() {
  const [status, setStatus] = useState<"off" | "connecting" | "live">("off");
  const [captions, setCaptions] = useState<Caption[]>([]);
  const [error, setError] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  // Hang up if you leave the page
  useEffect(() => () => abortRef.current?.abort(), []);

  // A new draft replaces the last one, and so does the final caption
  function showCaption(text: string, isFinal: boolean) {
    setCaptions((captions) => {
      const finals = captions.filter((caption) => caption.isFinal);
      return text.trim() ? [...finals, { text, isFinal }] : finals;
    });
  }

  // When a call ends mid-sentence, no final caption comes, so keep the draft
  function keepDraft() {
    setCaptions((captions) => captions.map(({ text }) => ({ text, isFinal: true })));
  }

  function stop(error = "") {
    abortRef.current?.abort();
    keepDraft();
    setStatus("off");
    setError(error);
  }

  async function start() {
    abortRef.current = new AbortController();
    const { signal } = abortRef.current;
    setStatus("connecting");
    setError("");

    let microphone: MediaStream;
    try {
      microphone = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      return stop("Allow microphone access in your browser to start captions.");
    }
    const turnOff = () => microphone.getTracks().forEach((track) => track.stop());
    if (signal.aborted) return turnOff();
    signal.addEventListener("abort", turnOff);

    // If a call that worked drops, keep its captions and start another one
    let retries = 0;
    do {
      try {
        await runCall({
          microphone,
          signal,
          onReady: () => setStatus("live"),
          onCaption: (text, isFinal) => {
            retries = 3;
            showCaption(text, isFinal);
          },
        });
      } catch (error) {
        if (!signal.aborted) console.error(error);
      }
      if (signal.aborted) return;

      keepDraft();
      setStatus("connecting");
      await new Promise((resolve) => setTimeout(resolve, 1000));
      if (signal.aborted) return;
    } while (retries-- > 0);
    stop("The captions stopped. Check your network, and the terminal that runs the app.");
  }

  const transcript = captions.map((caption) => caption.text).join("\n");

  return (
    <main className="mx-auto flex h-dvh w-full max-w-4xl flex-col px-6 font-sans">
      {/* Reversing the column keeps the newest caption in view */}
      <div className="flex flex-1 flex-col-reverse overflow-y-auto py-10">
        <div className="space-y-5 text-3xl leading-snug font-medium sm:text-5xl sm:leading-tight">
          {captions.length === 0 && (
            <p className="text-foreground/45">
              {status === "live" ? "Say something…" : "Your captions appear here."}
            </p>
          )}
          {captions.map((caption, i) => (
            <p
              key={i}
              className={`transition-colors duration-700 ${
                i === captions.length - 1 ? "" : "text-foreground/45"
              }`}
            >
              {caption.text}
            </p>
          ))}
        </div>
      </div>

      <footer className="flex items-center gap-4 border-t border-foreground/10 py-6">
        <button
          onClick={() => (status === "off" ? start() : stop())}
          className="rounded-full bg-foreground px-5 py-2.5 text-sm text-background hover:opacity-85"
        >
          {status === "off" ? "Start captions" : "Stop captions"}
        </button>
        {status === "connecting" && (
          <span className="animate-pulse text-sm text-foreground/60">Connecting…</span>
        )}
        {status === "live" && (
          <span className="flex items-center gap-2 text-sm text-foreground/60">
            <span className="size-2 animate-pulse rounded-full bg-red-500" />
            Listening
          </span>
        )}
        {error && <span className="text-sm text-red-600">{error}</span>}
        {status === "off" && transcript && (
          <a
            download="captions.txt"
            href={`data:text/plain;charset=utf-8,${encodeURIComponent(transcript)}`}
            className="ml-auto text-sm text-foreground/60 underline hover:text-foreground"
          >
            Save as text
          </a>
        )}
      </footer>
    </main>
  );
}
