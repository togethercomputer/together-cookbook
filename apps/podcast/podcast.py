import io
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel
from pypdf import PdfReader
from rich.console import Console
from together import Together

client = Together()
console = Console()

VOICES = {"host": "af_heart", "guest": "am_michael"}
PAUSE_SECONDS = 0.35

SYSTEM_PROMPT = """Turn the document the user sends into a podcast script of about 500 words.
The host is curious and asks what a listener would ask. The guest has read the
document closely, but didn't write it.

- Open with a hook, explain the most interesting ideas, and end with a takeaway.
- Take every fact and number from the document. Don't make up stories about the speakers.
- Write how people talk: short turns, contractions, and reactions to what was just said.
- Explain each technical term the first time it comes up.
- Write for the ear: no Markdown, links, or citations. Spell out symbols, such as "percent".

Reply in JSON."""


class Line(BaseModel):
    speaker: Literal["host", "guest"]
    text: str


class Script(BaseModel):
    title: str
    lines: list[Line]


def read_pdf(path: str) -> str:
    text = "\n\n".join(page.extract_text() for page in PdfReader(path).pages)
    if not text.strip():
        sys.exit("This PDF has no text. It might be a scan.")
    return text


def write_script(document: str) -> Script:
    response = client.chat.completions.create(
        model="moonshotai/Kimi-K3.1-Pro",
        reasoning_effort="low",  # think briefly, so the script is ready sooner
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": document},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "script",
                "schema": Script.model_json_schema(),
            },
        },
    )
    return Script.model_validate_json(response.choices[0].message.content)


def speak(line: Line) -> bytes:
    response = client.audio.speech.create(
        model="hexgrad/Kokoro-82M",
        voice=VOICES[line.speaker],
        input=line.text,
        response_format="wav",
    )
    return response.read()


def save_podcast(clips: list[bytes], path: str) -> float:
    """Join the clips into one WAV file and return its length in seconds."""
    with wave.open(path, "wb") as podcast:
        for i, clip in enumerate(clips):
            with wave.open(io.BytesIO(clip)) as audio:
                if i == 0:
                    podcast.setparams(audio.getparams())
                podcast.writeframes(audio.readframes(audio.getnframes()))
            podcast.writeframes(
                bytes(int(PAUSE_SECONDS * podcast.getframerate()) * 2)
            )
        return podcast.getnframes() / podcast.getframerate()


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run podcast.py <file.pdf>")

    with console.status("Reading the PDF and writing the script..."):
        script = write_script(read_pdf(sys.argv[1]))

    console.print(f"\n{script.title}\n", style="bold", markup=False)
    for line in script.lines:
        color = "magenta" if line.speaker == "host" else "cyan"
        console.print(line.speaker.title(), style=color, end="  ")
        console.print(line.text, markup=False, highlight=False, end="\n\n")

    with console.status("Recording the voices..."):
        with ThreadPoolExecutor(max_workers=8) as pool:
            clips = list(pool.map(speak, script.lines))
        seconds = save_podcast(clips, "podcast.wav")

    minutes, seconds = divmod(round(seconds), 60)
    console.print(f"Saved podcast.wav ({minutes}:{seconds:02})")


if __name__ == "__main__":
    main()
