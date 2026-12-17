"""``reported.toml``: what the paper prints about ParaNO, read as numbers that remember how they were printed, so a
measured value is judged by printing it the paper's way and comparing the text."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPORTED_FILE = Path(__file__).with_name("reported.toml")
TABLE_SCALE = 1e-3
TABLES = ("tab1", "tab2", "tab3")
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
NUMBER = r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|" + "|".join(NUMBER_WORDS)
PRINTED = re.compile(rf"(?P<value>{NUMBER})(?: ± (?P<std>{NUMBER}))?(?P<rest>.*)")
SHARE = re.compile(r" (?:out )?of (?:the )?(?P<total>\w+)")


@dataclass(frozen=True)
class Printed:
    """A number as the paper prints it, in units of ``scale``: a table's "23.91 ± 1.18" is 23.91 thousandths, "23%" is
    23 hundredths and "five of six" five sixths. ``digits`` counts the printed decimals."""

    text: str
    value: float
    std: float | None
    digits: int
    scale: float

    @classmethod
    def parse(cls, text: str, unit: float = 1.0) -> Printed:
        match = PRINTED.fullmatch(text)
        if match is None:
            raise ValueError(f"{text!r} is not a printed number.")
        rest = match["rest"]
        share = SHARE.fullmatch(rest)
        scale = 0.01 if rest == "%" else 1 / _number(share["total"]) if share else unit
        std = None if match["std"] is None else _number(match["std"])
        return cls(text, _number(match["value"]), std, _decimals(match["value"]), scale)

    def render(self, value: float, std: float | None = None) -> str:
        match = PRINTED.fullmatch(self.text)
        if (std is None) != (match["std"] is None):
            raise ValueError(f"{self.text!r} prints {'a' if match['std'] else 'no'} standard deviation.")
        spread = "" if std is None else f" ± {_like(match['std'], std / self.scale)}"
        return f"{_like(match['value'], value / self.scale)}{spread}{match['rest']}"

    def shows(self, value: float, std: float | None = None) -> bool:
        return self.render(value, std) == self.text

    @property
    def absolute(self) -> float:
        return self.value * self.scale


@dataclass(frozen=True)
class Entry:
    """ParaNO's entry in a table, with the one known reason a measured value may print otherwise."""

    printed: Printed
    known_difference: str | None = None


@dataclass(frozen=True)
class Figure1:
    parameters: Printed
    derives_from: str


@dataclass(frozen=True)
class Claim:
    """``on`` and ``over`` are the task and the baseline the text names, where it names them."""

    name: str
    printed: tuple[Printed, ...]
    measure: str
    derives_from: tuple[str, ...]
    on: str | None = None
    over: str | None = None


@dataclass(frozen=True)
class Reported:
    """Tables and baselines are keyed by cell; baselines by the name each table prints."""

    tables: dict[str, dict[str, Entry]]
    figure_1: Figure1
    figure_5: dict[str, int]
    claims: dict[str, Claim]
    baselines: dict[str, dict[str, Printed]]

    def entry(self, cell: str) -> Entry:
        return next(entries[cell] for entries in self.tables.values() if cell in entries)


def read_reported(path: str | Path = REPORTED_FILE) -> Reported:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    tables = {item: {cell: Entry(Printed.parse(entry["printed"], TABLE_SCALE), entry.get("known_difference"))
                     for cell, entry in data[item].items()} for item in TABLES}
    baselines = {cell: {name: Printed.parse(text, TABLE_SCALE) for name, text in printed.items()}
                 for item in data["baselines"].values() for cell, printed in item.items()}
    figure_1 = Figure1(Printed.parse(data["fig1"]["parameters"]), data["fig1"]["derives_from"])
    claims = {name: Claim(name, tuple(map(Printed.parse, claim["printed"])), claim["measure"],
                          tuple(claim["derives_from"]), claim.get("on"), claim.get("over"))
              for name, claim in data["claims"].items()}
    return Reported(tables, figure_1, dict(data["fig5"]), claims, baselines)


def _number(token: str) -> float:
    return float(NUMBER_WORDS.index(token)) if token in NUMBER_WORDS else float(token.replace(",", ""))


def _decimals(token: str) -> int:
    return len(token.partition(".")[2])


def _like(token: str, number: float) -> str:
    """``number`` in the style of ``token``: as a word, with thousands separators, or to its decimals."""
    if token in NUMBER_WORDS:
        rounded = round(number)
        return NUMBER_WORDS[rounded] if 0 <= rounded < len(NUMBER_WORDS) else str(rounded)
    return f"{number:{',' if ',' in token else ''}.{_decimals(token)}f}"
