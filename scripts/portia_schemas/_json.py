"""Path-aware readers for the projected fields of Rust JSON artifacts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, NoReturn


@dataclass(frozen=True)
class Field:
    value: object
    path: str = "$"

    def fail(self, message: str) -> NoReturn:
        raise ValueError(f"{self.path}: {message}")

    def obj(self) -> dict[str, object]:
        if not isinstance(self.value, dict):
            self.fail("expected an object")
        return self.value

    def get(self, key: str, default: object = ...) -> Field:
        child = Field(self.obj().get(key, default), f"{self.path}.{key}")
        if child.value is ...:
            child.fail("missing field")
        return child

    def items(self) -> Iterator[Field]:
        if not isinstance(self.value, list):
            self.fail("expected an array")
        return (Field(value, f"{self.path}[{index}]") for index, value in enumerate(self.value))

    def text(self) -> str:
        if not isinstance(self.value, str):
            self.fail("expected a string")
        return self.value

    def optional_text(self) -> str | None:
        return None if self.value is None else self.text()

    def one_of(self, choices: Iterable[str]) -> str:
        value = self.text()
        if value not in choices:
            self.fail(f"unknown value {value!r}")
        return value

    def uint(self, maximum: int = 2**64 - 1) -> int:
        if type(self.value) is not int or not 0 <= self.value <= maximum:
            self.fail(f"expected an integer in [0, {maximum}]")
        return self.value

    def number(self) -> float:
        if type(self.value) not in (int, float):
            self.fail("expected a number")
        return float(self.value)

    def boolean(self) -> bool:
        if not isinstance(self.value, bool):
            self.fail("expected a boolean")
        return self.value

    def variant(self) -> tuple[str, Field]:
        obj = self.obj()
        if len(obj) != 1:
            self.fail("expected exactly one enum tag")
        key = next(iter(obj))
        return key, self.get(key)


def read_json(path: str | Path) -> object:
    with Path(path).open(encoding="utf-8") as source:
        try:
            return json.load(source)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: $: {exc}") from exc
