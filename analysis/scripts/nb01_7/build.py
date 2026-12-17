#!/usr/bin/env python3
"""Build notebook 01.7 (Russian main copy and English copy) from one code file and two prose files.

The code is written once in `code.py`, in English; `strings_ru.json` translates whole source lines that carry
comments, printed text or Markdown for the Russian copy, and `check_code` compares the two syntax trees so that
only text can differ. Figure text, the site-class labels and column names stay English in both copies, so the two
notebooks write byte-identical tables and figures, which `scripts/71_run_notebook01_7.py` verifies by executing
both. Prose lives in `prose_ru.md` and `prose_en.md` (blocks marked `<!-- name -->`); code cells are marked
`# %% [name]`; ORDER interleaves them.

    micromamba run -n ogfg python scripts/nb01_7/build.py
"""

import ast
import hashlib
import json
import re

import nbformat
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK_NAME = "01_7_guide_sequences.ipynb"
CYRILLIC = re.compile(r"[Ѐ-ӿ]")

ORDER = ["intro", "setup_note", "[setup]",
         "s1", "[guides]", "s1_read", "[composition_text]",
         "s2", "[universe]",
         "s3", "[genome]", "[seed_sites]", "[seed_sites_text]", "s3_read",
         "s4", "[null]", "[landscape_figure]", "s4_read",
         "s5", "[near_matches]", "s5_read",
         "s6", "[response]", "[response_text]", "[seed_figure]", "s6_read",
         "s7", "[cases]", "s7_cotl1", "[case_cotl1]", "s7_stk24", "[case_stk24]", "s7_quiet", "[case_quiet]",
         "s8", "[crispick]", "s8_read",
         "s9", "[summary]", "s9_static",
         "save_note", "[save]", "sources"]


def split_code(text):
    parts = re.split(r"(?m)^# %% \[(\w+)\]\n", text)
    assert not parts[0].strip(), "code.py must start with a cell marker"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def split_prose(path):
    parts = re.split(r"(?m)^<!-- (\w+) -->\n", path.read_text(encoding="utf-8"))
    assert not parts[0].strip(), f"unexpected preamble in {path.name}"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def translate(text, table):
    return "\n".join(table.get(line, line) for line in text.split("\n"))


def check_code(english, russian):
    """Only text may differ: every expression, format spec, number and name must be identical.

    A string constant is either unchanged or English text replaced by Russian text, as in the builders of
    notebooks 10, 01.1/01.2 and 01.6b."""
    translated = 0

    def compare(left, right):
        nonlocal translated
        assert type(left) is type(right), (type(left), type(right))
        if isinstance(left, ast.Constant) and isinstance(left.value, str):
            if left.value != right.value:
                assert CYRILLIC.search(right.value) and not CYRILLIC.search(left.value), (left.value, right.value)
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


def build(code, prose, language):
    notebook = nbformat.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3 (ogfg)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    for item in ORDER:
        name = item.strip("[]")
        source = (code[name] if item.startswith("[") else prose[name]).rstrip("\n")
        make = nbformat.v4.new_code_cell if item.startswith("[") else nbformat.v4.new_markdown_cell
        cell = make(source)
        cell.id = hashlib.sha256(f"{language}:{item}".encode()).hexdigest()[:8]
        notebook.cells.append(cell)
    nbformat.validate(notebook)
    return notebook


def main():
    table = json.loads((HERE / "strings_ru.json").read_text(encoding="utf-8"))
    code_en = split_code((HERE / "code.py").read_text(encoding="utf-8"))
    prose_en = split_prose(HERE / "prose_en.md")
    prose_ru = split_prose(HERE / "prose_ru.md")

    assert set(prose_en) == set(prose_ru), set(prose_en) ^ set(prose_ru)
    assert {item.strip("[]") for item in ORDER if item.startswith("[")} == set(code_en), "code cells"
    assert {item for item in ORDER if not item.startswith("[")} == set(prose_en), "prose blocks"
    joined = "".join(code_en.values())
    for line in table:
        assert joined.count(line) == 1, f"translation line must occur exactly once in code.py: {line[:60]!r}"

    code_ru = {name: translate(text, table) for name, text in code_en.items()}
    translated = check_code("".join(code_en.values()), "".join(code_ru.values()))
    print(f"code: {len(code_en)} cells, {translated} translated string constants, {len(table)} translated lines")
    for name, text in code_en.items():
        assert not CYRILLIC.search(text), f"Russian text left in the English code: {name}"
    for name, text in prose_ru.items():
        assert CYRILLIC.search(text), f"untranslated prose block: {name}"
    for name, text in prose_en.items():
        assert not CYRILLIC.search(text), f"Russian text in the English prose block: {name}"

    written = []
    for language, directory, code_cells, prose_cells in [("ru", ROOT / "notebooks", code_ru, prose_ru),
                                                         ("en", ROOT / "notebooks/eng", code_en, prose_en)]:
        notebook = build(code_cells, prose_cells, language)
        path = directory / NOTEBOOK_NAME
        nbformat.write(notebook, path)
        written.append(path)
        print(f"{path.relative_to(ROOT)}: {len(notebook.cells)} cells "
              f"({sum(c.cell_type == 'code' for c in notebook.cells)} code)")
    return written


if __name__ == "__main__":
    main()
