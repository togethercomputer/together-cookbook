"use client";

import { useEffect, useRef, useState } from "react";

export type Word = { word: string; start: number; end: number };

export function Transcript({ file, words }: { file: File; words: Word[] }) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [current, setCurrent] = useState(-1);

  // Load the file into the player, and free its memory when you leave this screen
  useEffect(() => {
    const url = URL.createObjectURL(file);
    audioRef.current!.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Follow the audio, and highlight the word that's playing
  useEffect(() => {
    let frame = requestAnimationFrame(function follow() {
      const time = audioRef.current?.currentTime ?? 0;
      setCurrent(time ? words.findLastIndex((word) => word.start <= time) : -1);
      frame = requestAnimationFrame(follow);
    });
    return () => cancelAnimationFrame(frame);
  }, [words]);

  function playFrom(word: Word) {
    if (!audioRef.current) return;
    audioRef.current.currentTime = word.start;
    audioRef.current.play();
  }

  return (
    <section>
      <audio ref={audioRef} controls className="mb-6 w-full" />
      <p className="text-lg leading-8">
        {words.map((word, i) => (
          <span
            key={i}
            onClick={() => playFrom(word)}
            className={`cursor-pointer rounded hover:bg-foreground/10 ${
              i === current ? "bg-orange-300 text-black" : ""
            }`}
          >
            {word.word}{" "}
          </span>
        ))}
      </p>
    </section>
  );
}
