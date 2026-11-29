"""Path-aware readers for the projected fields of Rust JSON artifacts."""
from __future__ import annotations

import json
import math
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
        try:
            number = float(self.value)
        except OverflowError as exc:
            raise ValueError(f"{self.path}: expected a finite number") from exc
        if not math.isfinite(number):
            self.fail("expected a finite number")
        return number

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
    return parse_json(Path(path).read_text(encoding="utf-8"), path)


def read_json_object(path: str | Path) -> dict:
    return Field(read_json(path), f"{path}: $").obj()


def parse_json(raw: str | bytes, source: str | Path) -> object:
    duplicate = object()
    has_duplicates = False

    def decode_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal has_duplicates
        result = {}
        for key, value in pairs:
            if key in result:
                has_duplicates = True
                value = duplicate
            result[key] = value
        return result

    def reject_duplicates(field: Field) -> None:
        if field.value is duplicate:
            field.fail("duplicate JSON object key")
        if isinstance(field.value, dict):
            for key in field.value:
                reject_duplicates(field.get(key))
        elif isinstance(field.value, list):
            for item in field.items():
                reject_duplicates(item)

    try:
        data = json.loads(raw, object_pairs_hook=decode_object)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: $: {exc}") from exc
    if has_duplicates:
        reject_duplicates(Field(data, f"{source}: $"))
    return data
