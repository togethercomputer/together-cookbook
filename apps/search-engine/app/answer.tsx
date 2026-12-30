import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Source } from "./api/sources/route";

export function Answer({ text, sources }: { text: string; sources: Source[] }) {
  // Turn each citation, such as [2], into a link to that source
  const linked = text.replace(/\[(\d+)\]/g, (citation, number) => {
    const source = sources[number - 1];
    return source ? `[${number}](<${source.url}>)` : citation;
  });

  return (
    <div className="prose max-w-none dark:prose-invert">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              className="mx-0.5 rounded-md bg-foreground/10 px-1.5 py-0.5 text-xs font-medium no-underline hover:bg-orange-300 hover:text-black"
            >
              {children}
            </a>
          ),
        }}
      >
        {linked}
      </Markdown>
    </div>
  );
}
