"use client";

import { DragEvent, useRef, useState } from "react";
import type { Resume } from "./resume";
import { Site } from "./site";

export default function ResumeToWebsite() {
  const [resume, setResume] = useState<Resume | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const siteRef = useRef<HTMLDivElement>(null);

  async function build(file: File) {
    setError("");
    setIsLoading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch("/api/resume", { method: "POST", body: form });
      if (response.status === 422) return setError((await response.json()).error);
      if (!response.ok) throw new Error("Request failed");
      setResume(await response.json());
    } catch {
      setError("The request failed. Check the terminal that runs the app for the error.");
    } finally {
      setIsLoading(false);
    }
  }

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    const [file] = event.dataTransfer.files;
    if (file && !isLoading) build(file);
  }

  // Save the site as one HTML file, with the page's styles inside it
  function download() {
    const styles = Array.from(document.styleSheets)
      .flatMap((sheet) => Array.from(sheet.cssRules))
      .map((rule) => rule.cssText)
      .join("\n");
    const html = `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${resume!.name.replaceAll("<", "&lt;")}</title>
<style>${styles}</style>
${siteRef.current!.innerHTML}
</html>`;

    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    link.download = "index.html";
    link.click();
    URL.revokeObjectURL(link.href);
  }

  if (resume) {
    return (
      <main className="font-sans">
        <header className="sticky top-0 flex items-center justify-between border-b border-foreground/15 bg-background px-4 py-3 text-sm">
          <button
            onClick={() => setResume(null)}
            className="rounded-full border border-foreground/15 px-4 py-1.5 hover:bg-foreground/5"
          >
            New resume
          </button>
          <button
            onClick={download}
            className="rounded-full bg-foreground px-4 py-1.5 text-background"
          >
            Download site
          </button>
        </header>
        <div ref={siteRef}>
          <Site resume={resume} />
        </div>
      </main>
    );
  }

  return (
    <main className="m-auto w-full max-w-xl px-4 py-8 font-sans">
      <h1 className="mb-2 text-center text-3xl font-medium">Turn your resume into a website</h1>
      <p className="mb-8 text-center text-foreground/60">Add a PDF, and get a site you can publish.</p>
      <label
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
        className="block cursor-pointer rounded-3xl border border-foreground/15 px-6 py-16 text-center shadow-sm hover:bg-foreground/5"
      >
        {isLoading ? (
          <span className="animate-pulse text-foreground/60">Reading your resume…</span>
        ) : (
          <>
            Drop a PDF here, or <span className="underline">choose one</span>
          </>
        )}
        <input
          type="file"
          accept="application/pdf"
          disabled={isLoading}
          className="hidden"
          onChange={(event) => event.target.files?.[0] && build(event.target.files[0])}
        />
      </label>
      {error && <p className="mt-4 text-center text-sm text-red-600">{error}</p>}
    </main>
  );
}
