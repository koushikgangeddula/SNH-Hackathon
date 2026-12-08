import base64
import binascii
import io
from typing import Annotated, Literal
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

Ms = Annotated[int, Field(ge=0, le=4000)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Frame(Strict):
    t: Ms
    jpeg: Annotated[str, Field(min_length=4, max_length=160000)]


class Motion(Strict):
    t: Ms
    acceleration: Annotated[float, Field(ge=0, le=200)]
    rotation: Annotated[float, Field(ge=0, le=3000)]


class Burst(Strict):
    mode: Literal["shortcuts", "isl"] = "shortcuts"
    frames: list[Frame] = Field(default_factory=list, max_length=12)
    pcm: Annotated[str, Field(max_length=42668)] = ""
    audio_t: Ms = 0
    motion: list[Motion] = Field(default_factory=list, max_length=128)
    budget_ms: int = Field(default=1200, ge=1, le=3000)

    @model_validator(mode="after")
    def coherent(self):
        for items in (self.frames, self.motion):
            if any(b.t <= a.t for a, b in zip(items, items[1:])):
                raise ValueError("timestamps must increase within a channel")
        if self.mode == "isl" and self.pcm:
            raise ValueError("ISL mode accepts only sign video and device motion")
        if (
            self.pcm
            and self.frames
            and (
                self.frames[-1].t < self.audio_t
                or self.frames[0].t > self.audio_t + 1000
            )
        ):
            raise ValueError("audio and camera windows do not overlap")
        return self


def decode(burst):
    frames = []
    try:
        for frame in burst.frames:
            with Image.open(
                io.BytesIO(base64.b64decode(frame.jpeg, validate=True))
            ) as im:
                if im.format != "JPEG" or max(im.size) > 640 or min(im.size) < 16:
                    raise ValueError("JPEG must be 16–640 pixels per side")
                frames.append((frame.t, np.array(im.convert("RGB"))[:, :, ::-1].copy()))
        raw = base64.b64decode(burst.pcm, validate=True)
        if raw and len(raw) != 32000:
            raise ValueError("send exactly one second of mono PCM16 at 16 kHz")
    except (OSError, binascii.Error, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid encoded media") from exc
    return frames, np.frombuffer(raw, dtype="<i2").astype(float) / 32768


class Evidence(Strict):
    source: str
    scores: dict[str, float]
    quality: float


class Decision(Strict):
    state: Literal["suggest", "clarify"]
    reason: str
    text: str | None = None
    score: float
    mode: Literal["shortcuts", "isl"]
    route: list[str]
    events: list[str]
    model_faults: dict[str, str]
    evidence: list[Evidence]
    quality: dict[str, float | None]
    tracking: list[dict]
    compute_ms: dict[str, float]
    server_ms: float
    version: str
