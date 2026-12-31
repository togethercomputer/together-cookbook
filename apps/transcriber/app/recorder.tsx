"use client";

import { useEffect, useRef, useState } from "react";

export function Recorder({ onRecorded }: { onRecorded: (file: File) => void }) {
  const [seconds, setSeconds] = useState(0);
  const [levels, setLevels] = useState<number[]>([]);
  const [isStarting, setIsStarting] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [error, setError] = useState("");
  const stopRef = useRef<(keep: boolean) => void>(() => {});

  // Turn off the microphone if you leave this screen
  useEffect(() => () => stopRef.current(false), []);

  async function start() {
    setError("");
    setIsStarting(true);
    let hasLeft = false;
    stopRef.current = () => {
      hasLeft = true;
    };

    let microphone: MediaStream;
    try {
      microphone = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setError("Allow microphone access in your browser to record.");
      return;
    } finally {
      setIsStarting(false);
    }
    if (hasLeft) {
      microphone.getTracks().forEach((track) => track.stop());
      return;
    }

    // Collect the recording in memory
    const recorder = new MediaRecorder(microphone);
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => chunks.push(event.data);

    // Measure the volume 10 times a second to draw the waveform
    const audioContext = new AudioContext();
    const analyser = audioContext.createAnalyser();
    audioContext.createMediaStreamSource(microphone).connect(analyser);
    const samples = new Uint8Array(analyser.fftSize);
    const startedAt = Date.now();
    const timer = setInterval(() => {
      analyser.getByteTimeDomainData(samples);
      const level = Math.max(...samples.map((sample) => Math.abs(sample - 128)));
      setLevels((levels) => [...levels.slice(-47), level / 128]);
      setSeconds(Math.floor((Date.now() - startedAt) / 1000));
    }, 100);

    let keepRecording = true;
    recorder.onstop = () => {
      clearInterval(timer);
      microphone.getTracks().forEach((track) => track.stop());
      audioContext.close();
      setIsRecording(false);
      if (!keepRecording) return;
      // Chrome and Firefox record WebM, and Safari records MP4
      const extension = recorder.mimeType.includes("mp4") ? "mp4" : "webm";
      onRecorded(
        new File(chunks, `recording.${extension}`, { type: recorder.mimeType }),
      );
    };

    setLevels([]);
    setSeconds(0);
    setIsRecording(true);
    stopRef.current = (keep) => {
      keepRecording = keep;
      if (recorder.state === "recording") recorder.stop();
    };
    recorder.start();
  }

  const clock = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;

  return (
    <div className="flex h-44 flex-col items-center justify-center gap-5">
      {isRecording && (
        <div className="flex items-center gap-4">
          <div className="flex h-10 w-72 items-center justify-end gap-[3px]">
            {levels.map((level, i) => (
              <div
                key={i}
                className="w-[3px] shrink-0 rounded-full bg-red-500"
                style={{ height: `${Math.max(8, level * 100)}%` }}
              />
            ))}
          </div>
          <span className="text-sm tabular-nums text-foreground/60">{clock}</span>
        </div>
      )}
      <button
        onClick={isRecording ? () => stopRef.current(true) : start}
        disabled={isStarting}
        className="flex items-center gap-2 rounded-full bg-foreground px-5 py-2.5 text-sm text-background hover:opacity-85 disabled:opacity-50"
      >
        <span
          className={`size-2.5 bg-red-500 ${isRecording ? "rounded-xs" : "rounded-full"}`}
        />
        {isRecording ? "Stop and transcribe" : "Start recording"}
      </button>
      {error && <p className="text-sm text-red-600">{error}</p>}
    </div>
  );
}
