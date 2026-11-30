from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Evidence:
    id: str
    title: str
    excerpt: str
    url: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class Answer:
    status: Literal["ok", "no_evidence", "unavailable"]
    text: str
    sources: tuple[Evidence, ...] = ()
    actions: tuple[str, ...] = ()
