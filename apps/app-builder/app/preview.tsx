"use client";

import { useEffect, useMemo, useRef } from "react";
import { transform } from "sucrase";

// The packages that a generated app can import
const IMPORTS = {
  react: "https://esm.sh/react@19",
  "react/": "https://esm.sh/react@19/",
  "react-dom/": "https://esm.sh/react-dom@19/",
  "lucide-react": "https://esm.sh/lucide-react@1?external=react",
};

// Compile the generated code, then put it in a page that runs it
function buildPage(code: string) {
  let app = "";
  let error = "";
  try {
    app = transform(code, {
      transforms: ["typescript", "jsx"],
      jsxRuntime: "automatic",
      production: true,
    }).code;
  } catch (cause) {
    error = String(cause); // the code has a syntax error
  }

  return `<!doctype html>
<meta charset="utf-8">
<script>
  const report = (error) => parent.postMessage({ previewError: String(error) }, "*");
  addEventListener("error", (event) => report(event.error ?? event.message));
  addEventListener("unhandledrejection", (event) => report(event.reason));
</script>
<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
<script type="importmap">${JSON.stringify({ imports: IMPORTS })}</script>
<div id="root" style="padding: 1rem; font-family: sans-serif">Loading the preview…</div>
<script type="module">
  import { createElement } from "react";
  import { createRoot } from "react-dom/client";
  if (${JSON.stringify(error)}) throw ${JSON.stringify(error)};
  const { default: App } = await import("data:text/javascript,${encodeURIComponent(app)}");
  const root = document.getElementById("root");
  root.removeAttribute("style");
  createRoot(root).render(createElement(App));
</script>`;
}

export function Preview({ code, onError }: { code: string; onError: (error: string) => void }) {
  const page = useMemo(() => buildPage(code), [code]);
  const frameRef = useRef<HTMLIFrameElement>(null);

  useEffect(() => {
    // Take errors from the preview only, not from other windows
    const handleMessage = ({ data, source }: MessageEvent) => {
      if (source !== frameRef.current?.contentWindow) return;
      if (data?.previewError) onError(data.previewError);
    };
    window.addEventListener("message", handleMessage);
    return () => window.removeEventListener("message", handleMessage);
  }, [onError]);

  // Without allow-same-origin, the generated code can't reach this app or its cookies
  return (
    <iframe
      ref={frameRef}
      title="Preview"
      srcDoc={page}
      sandbox="allow-scripts allow-forms allow-modals"
      className="size-full bg-white"
    />
  );
}
