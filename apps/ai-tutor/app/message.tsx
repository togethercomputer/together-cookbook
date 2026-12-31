import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

export type ChatMessage = { role: "user" | "assistant"; content: string };

export function Message({ role, content }: ChatMessage) {
  if (role === "user") {
    return (
      <div className="ml-auto max-w-[80%] whitespace-pre-wrap rounded-2xl bg-foreground/5 px-4 py-2.5">
        {content}
      </div>
    );
  }

  // The reply is empty until the first words arrive
  if (!content) {
    return <div className="size-3 animate-pulse rounded-full bg-foreground/40" />;
  }

  return (
    <div className="prose max-w-none dark:prose-invert prose-code:before:content-none prose-code:after:content-none">
      <Markdown remarkPlugins={[remarkGfm]}>{content}</Markdown>
    </div>
  );
}
