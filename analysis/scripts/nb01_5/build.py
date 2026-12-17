#!/usr/bin/env python3
"""Build notebook 01.5 (Russian main copy and English copy) from one code file and two prose files.

The code is written once in `code.py`; `strings_ru.json` translates its comments, docstrings and
printed text for the Russian copy, and `summary_ru.py` replaces the one cell whose output is prose.
Both notebooks therefore run exactly the same computation and write byte-identical result tables.

    micromamba run -n ogfg python scripts/nb01_5/build.py
"""

import ast
import hashlib
import json
import re
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK_NAME = "01_5_open_questions.ipynb"
CYRILLIC = re.compile(r"[Ѐ-ӿ]")

# Interleaving of prose blocks (plain names) and code cells (in brackets), top to bottom.
ORDER = [
    "intro", "setup_note", "[setup]", "[load]", "[hallmark]",
    "recap", "[functions]",
    "s1", "[snr]", "[snr_figure]", "s1_read",
    "s2", "[per_guide_curves]", "s2_read",
    "s3", "[cotl1_summary]", "s3a",
    "s3b", "[private]", "s3c", "[design]", "s3d", "[scan]", "s3e",
    "[drivers]", "s3f", "[removal]", "s3g",
    "s4", "[panel_offtarget]", "s4a", "[neighbours]", "s4b", "[spacer_pairs]",
    "s5", "[depth_controls]", "s5a", "[thinning]", "s5b", "[depth_guides]", "s5c",
    "s6", "[null]", "s6a", "[mgat4b]", "s6b",
    "s7", "[knockdown]", "s7a",
    "s8", "[summary]", "s8b",
    "s9", "[save]", "sources",
]


def split_code(text):
    parts = re.split(r"(?m)^# %% \[(\w+)\]\n", text)
    assert not parts[0].strip(), "code.py must start with a cell marker"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def split_prose(path):
    parts = re.split(r"(?m)^<!-- (\w+) -->\n", path.read_text(encoding="utf-8"))
    assert not parts[0].strip(), f"unexpected preamble in {path.name}"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def translate(text, replacements):
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def check_code(english, russian):
    """Only text may differ: every expression, format spec, number and name must be identical.

    A string constant is either unchanged or replaced by Russian text; f-string expressions and
    format specifications are separate nodes and are compared exactly."""
    translated = 0

    def compare(left, right):
        nonlocal translated
        assert type(left) is type(right), (type(left), type(right))
        if isinstance(left, ast.Constant) and isinstance(left.value, str):
            if left.value != right.value:
                assert CYRILLIC.search(right.value) and not CYRILLIC.search(left.value), \
                    (left.value, right.value)
                translated += 1
        elif isinstance(left, ast.AST):
            for field in left._fields:
                compare(getattr(left, field), getattr(right, field))
        elif isinstance(left, list):
            assert len(left) == len(right), (len(left), len(right))
            for a, b in zip(left, right):
                compare(a, b)
        else:
            assert left == right, (left, right)

    compare(ast.parse(english), ast.parse(russian))
    return translated


def build(order, code, prose, language):
    notebook = nbformat.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"codemirror_mode": {"name": "ipython", "version": 3},
                          "file_extension": ".py", "mimetype": "text/x-python", "name": "python",
                          "nbconvert_exporter": "python", "pygments_lexer": "ipython3",
                          "version": "3.11.16"},
    }
    for item in order:
        name = item.strip("[]")
        source = (code[name] if item.startswith("[") else prose[name]).rstrip("\n")
        make = nbformat.v4.new_code_cell if item.startswith("[") else nbformat.v4.new_markdown_cell
        cell = make(source)
        cell.id = hashlib.sha256(f"{language}:{item}".encode()).hexdigest()[:8]
        notebook.cells.append(cell)
    return notebook


def main():
    replacements = sorted(json.loads((HERE / "strings_ru.json").read_text(encoding="utf-8")).items(),
                          key=lambda item: len(item[0]), reverse=True)
    code_en = split_code((HERE / "code.py").read_text(encoding="utf-8"))
    prose_en = split_prose(HERE / "prose_en.md")
    prose_ru = split_prose(HERE / "prose_ru.md")

    assert set(prose_en) == set(prose_ru), set(prose_en) ^ set(prose_ru)
    assert {item.strip("[]") for item in ORDER if item.startswith("[")} == set(code_en), "code cells"
    assert {item for item in ORDER if not item.startswith("[")} == set(prose_en), "prose blocks"
    assert len(ORDER) == len(set(ORDER)) == len(code_en) + len(prose_en)
    joined = "".join(code_en.values())
    for old, _ in replacements:
        assert old in joined, f"translation key not found in code.py: {old!r}"

    code_ru = {name: translate(text, replacements) for name, text in code_en.items()}
    code_ru["summary"] = (HERE / "summary_ru.py").read_text(encoding="utf-8")
    translated = check_code("".join(code_en.values()), "".join(code_ru.values()))
    print(f"code: {len(code_en)} cells, {translated} translated string constants")
    for name, text in code_en.items():
        assert not CYRILLIC.search(text), f"Russian text left in the English copy: {name}"
    for name in ["intro", "s1", "s5", "s8b"]:
        assert CYRILLIC.search(prose_ru[name]), f"untranslated prose block: {name}"

    written = []
    for language, directory, code_cells, prose_cells in [
        ("ru", ROOT / "notebooks", code_ru, prose_ru),
        ("en", ROOT / "notebooks/eng", code_en, prose_en),
    ]:
        notebook = build(ORDER, code_cells, prose_cells, language)
        path = directory / NOTEBOOK_NAME
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        written.append(path)
        print(f"{path.relative_to(ROOT)}: {len(notebook.cells)} cells "
              f"({sum(c.cell_type == 'code' for c in notebook.cells)} code)")
    return written


if __name__ == "__main__":
    main()
