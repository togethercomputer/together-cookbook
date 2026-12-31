# Coding agent

A coding agent in about 200 lines of Python. It reads your code, then edits files and runs commands with your approval, using GLM-5.3 and function calling. To build it step by step, follow the [guide](https://docs.together.ai/docs/how-to-build-coding-agents) in the Together AI docs.

![The coding agent in a terminal. It reads two files, shows a one-line fix as a diff, asks for approval, and runs the tests, which pass.](screenshot.png)

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python if you need it.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).

## Run the agent

Get the code and set your API key:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/coding-agent
export TOGETHER_API_KEY=<your_together_key>
```

The `demo` folder has a small project with a bug, left in on purpose, and a test that fails because of it. Start the agent there:

```bash
cd demo
uv run ../agent.py
```

Then ask it to fix the bug:

```text
> The tests fail. Find out why and fix it.
```

> [!WARNING]
> A command that you approve runs with your full permissions, so read each one before you approve it. If you remove the approval prompts, run the agent in a container or a virtual machine.

## Files

| File | What it does |
| --- | --- |
| `agent.py` | Runs the loop: sends your request to the model, runs the tools it asks for, and sends back the results. |
| `tools.py` | The four tools: list files, read a file, edit a file, and run a command. |
| `demo/` | A project with a bug to try the agent on. |

The code matches the guide. If you change one, change the other.
