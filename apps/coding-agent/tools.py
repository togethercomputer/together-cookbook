import difflib
import os
import re
import signal
import subprocess
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm
from rich.syntax import Syntax

console = Console()
workspace = Path.cwd()

# Leave hidden files and installed packages out of file lists
SKIP = re.compile(r"/(\.|__pycache__|node_modules)")


def resolve(path):
    """Turn a relative path into a full one, and refuse to leave the workspace."""
    full_path = (workspace / path).resolve()
    if not full_path.is_relative_to(workspace):
        raise ValueError(f"{path} is outside the workspace")
    return full_path


def list_files(path="."):
    files = [
        str(file.relative_to(workspace))
        for file in sorted(resolve(path).rglob("*"))
        if file.is_file()
        and not SKIP.search(f"/{file.relative_to(workspace)}")
    ]
    return "\n".join(files) or "No files found."


def read_file(path):
    return resolve(path).read_text()


def edit_file(path, old_text, new_text):
    file = resolve(path)
    before = file.read_text() if file.exists() else ""

    if before and before.count(old_text) != 1:
        raise ValueError("old_text must match exactly one place in the file")
    after = before.replace(old_text, new_text) if before else new_text

    diff = difflib.unified_diff(
        before.splitlines(), after.splitlines(), path, path, lineterm=""
    )
    console.print(
        Syntax("\n".join(diff), "diff", theme="ansi_light", word_wrap=True)
    )
    if not Confirm.ask("Apply this edit?", default=True):
        return "The user declined this edit."

    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(after)
    return f"Saved {path}."


def stop(process):
    """Stop a command and everything it started."""
    if os.name == "nt":
        kill = ["taskkill", "/F", "/T", "/PID", str(process.pid)]
        subprocess.run(kill, capture_output=True)
    else:
        os.killpg(process.pid, signal.SIGKILL)


def run_command(command):
    if not Confirm.ask(f"Run [bold]{escape(command)}[/bold]?", default=True):
        return "The user declined to run this command."

    process = subprocess.Popen(
        command,
        shell=True,
        cwd=workspace,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,  # Lets stop() reach everything the command starts
    )
    try:
        output, _ = process.communicate(timeout=60)
        result = f"Exit code {process.returncode}"
    except subprocess.TimeoutExpired:
        stop(process)
        output, _ = process.communicate()
        result = "Stopped, because it was still running after 60 seconds"
    except KeyboardInterrupt:
        stop(process)
        raise

    console.print(output, style="bright_black", markup=False, highlight=False)
    return f"{result}\n{output}"


def tool(function, description, **parameters):
    """Describe a function in the format the API expects."""
    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    name: {"type": "string", "description": text}
                    for name, text in parameters.items()
                },
                "required": list(parameters),
            },
        },
    }


TOOLS = [
    tool(
        list_files,
        "List every file under a directory.",
        path="Directory, relative to the workspace. Use . for all files.",
    ),
    tool(
        read_file,
        "Read a file.",
        path="File path, relative to the workspace.",
    ),
    tool(
        edit_file,
        "Replace text in a file, or create the file if it doesn't exist.",
        path="File path, relative to the workspace.",
        old_text="Exact text to replace. It must appear once in the file. Empty for a new file.",
        new_text="Text to put in its place.",
    ),
    tool(
        run_command,
        "Run a shell command in the workspace, such as a test suite.",
        command="The command to run.",
    ),
]

FUNCTIONS = {
    function.__name__: function
    for function in (list_files, read_file, edit_file, run_command)
}
