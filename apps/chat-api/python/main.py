import logging
import os
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from together import AsyncTogether, TogetherError

CHAT_API_KEY = os.environ["CHAT_API_KEY"]
MODEL = os.environ.get(
    "TOGETHER_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1017"
)

together = AsyncTogether(timeout=60)
app = FastAPI()
logger = logging.getLogger("uvicorn.error")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


def check_key(
    given: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())],
):
    if not secrets.compare_digest(
        given.credentials.encode(), CHAT_API_KEY.encode()
    ):
        raise HTTPException(401, "Wrong or missing API key.")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat", dependencies=[Depends(check_key)])
async def chat(request: ChatRequest):
    try:
        completion = await together.chat.completions.create(
            model=MODEL,
            reasoning={"enabled": False},  # answer right away
            max_tokens=1024,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Keep answers short.",
                },
                {"role": "user", "content": request.message},
            ],
        )
    except TogetherError as error:
        logger.exception("The model request failed")
        raise HTTPException(502, "The model request failed.") from error

    return {
        "reply": completion.choices[0].message.content,
        "usage": completion.usage,
    }
