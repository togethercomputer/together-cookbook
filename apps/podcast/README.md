# PDF to podcast

A Python program that turns a PDF into a podcast with two speakers, in the style of NotebookLM. Kimi K3.1 Pro writes the podcast script, and Kokoro reads it aloud. To build it step by step, and to hear an episode, follow the [guide](https://docs.together.ai/docs/open-notebooklm-pdf-to-podcast) in the Together AI docs.

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python if you need it.
- A [Together AI API key](https://docs.together.ai/docs/administration/api-keys).

## Run the program

Get the code and set your API key:

```bash
git clone --depth 1 https://github.com/togethercomputer/together-cookbook.git
cd together-cookbook/apps/podcast
export TOGETHER_API_KEY=<your_together_key>
```

Download a research paper to try it on, or use a PDF of your own:

```bash
curl -L https://arxiv.org/pdf/2406.04692 -o paper.pdf
```

Make the podcast:

```bash
uv run podcast.py paper.pdf
```

The program prints the conversation and saves the recording as `podcast.wav`. The PDF needs selectable text, so a scan won't work.

## Files

| File | What it does |
| --- | --- |
| `podcast.py` | Reads the PDF, has a model write the podcast script, records each line, and joins the recordings. |

The code matches the guide. If you change one, change the other.
