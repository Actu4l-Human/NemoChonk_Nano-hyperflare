from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Case:
    group: str
    key: str
    prompt: str
    score: Callable[[str], bool]
    image: bytes | None = None
