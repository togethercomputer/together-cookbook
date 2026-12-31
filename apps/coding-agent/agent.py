import json

from rich.markdown import Markdown
from rich.markup import escape
from together import Together

from tools import FUNCTIONS, TOOLS, console, workspace

client = Together()

SYSTEM_PROMPT = f"""You are a coding agent working in {workspace}.
Read the relevant files before you edit them, and make the smallest edit that
does the job. After an edit, run the code or its tests to check your work.
When you're done, say what you changed in a sentence or two."""


def call_tool(tool_call):
    name = tool_call.function.name
    try:
        arguments = json.loads(tool_call.function.arguments)
        target = arguments.get("path") or arguments.get("command") or ""
        console.print(f"[cyan]●[/cyan] [bold]{name}[/bold] {escape(target)}")
        return FUNCTIONS[name](**arguments)
    except Exception as error:
        # The model reads the error and tries something else
        console.print(f"  [red]{escape(str(error))}[/red]")
        return f"Error: {error}"


def run_turn(messages):
    """Call the model until it answers without asking for a tool."""
    while True:
        with console.status("Thinking"):
            response = client.chat.completions.create(
                model="zai-org/GLM-5.3",
                messages=messages,
                tools=TOOLS,
            )
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            console.print(Markdown(message.content or ""))
            return

        for tool_call in message.tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": call_tool(tool_call),
                }
            )


def main():
    console.print(f"[bold]Coding agent[/bold] in {workspace}")
    console.print(
        "Ask for a change, or enter q to quit.", style="bright_black"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        request = console.input("\n[bold cyan]>[/bold cyan] ").strip()
        if request in ("q", "quit", "exit"):
            break
        if request:
            messages.append({"role": "user", "content": request})
            run_turn(messages)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        console.print("\nBye!")
