# CI's docs job runs this file without the project's environment, so it imports only the standard library and pytest;
# the one test that needs the command-line interfaces imports them itself, and is skipped there.
import os
import re
import shlex
import tomllib
from itertools import takewhile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
CITING_DOCUMENTS = ("README.md", "parano/README.md", "parano/MODEL_CARD.md", "nl6/README.md", "nl6/DATASET_CARD.md",
                    "paper/benchmarks/GEO_PDE_CARD.md", "paper/benchmarks/the_well/CARD.md")
PACKAGES = ("parano", "nl6")
SETUP_COMMANDS = ("pip", "uv", "git", "cd", "source", "hf")
CLIS = (["python", "-m", "paper"], ["python", "-m", "nl6"])


def block(language: str) -> re.Pattern:
    return re.compile(rf"```{language}\n(.*?)```", re.DOTALL)


def documents() -> list[Path]:
    """Every Markdown file of the repository, hidden folders such as .git and .venv aside."""
    found = []
    for folder, subfolders, files in os.walk(ROOT):
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        found.extend(Path(folder) / name for name in files if name.endswith(".md"))
    return sorted(found)


def blocks(language: str) -> list[tuple[str, str]]:
    return [(path.relative_to(ROOT).as_posix(), text) for path in documents()
            for text in block(language).findall(path.read_text(encoding="utf-8"))]


def commands() -> list[tuple[str, list[str]]]:
    lines = [(document, shlex.split(line, comments=True)) for document, text in blocks("bash")
             for line in text.splitlines()]
    return [(document, words) for document, words in lines if words]


def indentation(line: str) -> int:
    return len(line) - len(line.lstrip())


def read_preferred_citation(cff_text: str) -> dict:
    """A small reader suffices, since `preferred-citation` holds only scalar fields and one list of authors."""
    lines = cff_text.splitlines()
    block_lines = list(takewhile(lambda line: line.startswith(" "), lines[lines.index("preferred-citation:") + 1 :]))
    field_indent = indentation(block_lines[0])
    citation = {"authors": []}
    for line in block_lines:
        key, _, value = line.strip().removeprefix("- ").partition(":")
        value = value.strip().strip("\"'")
        if indentation(line) > field_indent:
            if line.lstrip().startswith("- "):
                citation["authors"].append({})
            citation["authors"][-1][key] = value
        elif value:
            citation[key] = value
    return citation


def bibtex_entry(citation: dict) -> str:
    """Google Scholar's entry for an arXiv preprint, the form readers paste: its key and fields, and no DOI."""
    authors = citation["authors"]
    first_title_word = re.match(r"[A-Za-z]+", citation["title"]).group()
    key = f"{authors[0]['family-names']}{citation['year']}{first_title_word}".lower()
    author_list = " and ".join(f"{author['family-names']}, {author['given-names']}" for author in authors)
    return (
        f"@{citation['type']}{{{key},\n"
        f"  title={{{citation['title']}}},\n"
        f"  author={{{author_list}}},\n"
        f"  journal={{{citation['journal']}}},\n"
        f"  year={{{citation['year']}}}\n"
        "}"
    )


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("document", CITING_DOCUMENTS)
def test_every_citing_document_has_a_bibtex_block(document):
    assert block("bibtex").search((ROOT / document).read_text(encoding="utf-8")), f"{document} has no BibTeX block"


def test_every_bibtex_block_is_the_entry_of_the_citation_file():
    expected = bibtex_entry(read_preferred_citation((ROOT / "CITATION.cff").read_text(encoding="utf-8")))
    for document, text in blocks("bibtex"):
        assert normalize_whitespace(text) == normalize_whitespace(expected), document


def test_every_python_block_is_an_example_that_ci_runs():
    examples = {path.read_text(encoding="utf-8") for path in EXAMPLES.glob("*.py")}
    for document, text in blocks("python"):
        assert text in examples, f"A Python block of {document} is no file of examples/:\n{text}"


def test_every_example_is_shown_in_a_document():
    shown = {text for _, text in blocks("python")}
    for path in EXAMPLES.glob("*.py"):
        assert path.read_text(encoding="utf-8") in shown, f"examples/{path.name} is in no document"


def test_every_command_is_a_setup_step_or_one_of_the_clis():
    for document, words in commands():
        assert words[0] in SETUP_COMMANDS or words[:3] in CLIS, f"{document}: {shlex.join(words)}"


def test_every_cli_command_parses_and_names_what_exists():
    paper_cli, nl6_cli = pytest.importorskip("paper.__main__"), pytest.importorskip("nl6.__main__")
    from nl6 import task
    from paper.cells import cell
    from paper.listing import describe
    from paper.reproduce import Options, expand

    for document, words in commands():
        if words[:3] not in CLIS:
            continue
        cli = paper_cli if words[2] == "paper" else nl6_cli
        try:
            args = cli.parser().parse_args(words[3:])
        except SystemExit:
            pytest.fail(f"{document}: {shlex.join(words)} does not parse")
        if args.command == "list" and cli is paper_cli:
            describe(args.target)
        elif args.command == "train":
            cell(args.cell)
        elif args.command == "reproduce":
            expand(args.targets)
            Options(tuple(args.seeds), args.samples, args.records, args.checkpoints, args.strict, args.device)
        elif args.command in ("build", "verify"):
            task(args.task)


def test_the_citation_and_both_packages_carry_one_version():
    cited = re.search(r"^version: (\S+)$", (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.MULTILINE)
    for package in PACKAGES:
        project = tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        module = (ROOT / package / "src" / package / "__init__.py").read_text(encoding="utf-8")
        declared = re.search(r'^__version__ = "(.+)"$', module, re.MULTILINE)
        assert project["version"] == declared.group(1) == cited.group(1), package


def test_each_package_carries_the_repository_licence():
    # Each package holds its own copy, since a distribution may not take a licence file from a parent folder (PEP 639).
    licence = (ROOT / "LICENSE").read_bytes()
    for package in PACKAGES:
        assert (ROOT / package / "LICENSE").read_bytes() == licence, f"{package}/LICENSE differs from LICENSE"
