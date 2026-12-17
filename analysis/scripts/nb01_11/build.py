#!/usr/bin/env python3
"""Build notebook 01.11 (Russian main copy and English copy) from one code file and two prose files.

The builder of notebook 01.6b (`scripts/nb01_6b/build.py`), reused: the code is written once in `code.py` (English
comments and printed text); `strings_ru.json` translates them for the Russian copy, and `check_code` makes sure that only
text differs, so both copies run exactly the same computation and write byte-identical tables and figures (figure text
is English in both). Prose lives in `prose_ru.md` and `prose_en.md` (blocks marked `<!-- name -->`); code cells are
marked `# %% [name]`; ORDER interleaves them. The sixteen gene pages (a heading and a `show_gene(...)` cell each) are
generated from the gene list of the notebook-01.6 run. Execute with `scripts/ctcf/run_notebook01_11.py`.

    micromamba run -n ogfg python scripts/nb01_11/build.py
"""

import ast
import csv
import hashlib
import json
import re
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK_NAME = "01_11_ctcf_context.ipynb"
NB016_GUIDES = ROOT / "results/runs/20260929T215332Z_notebook01_6/guide_features.csv"
CYRILLIC = re.compile(r"[Ѐ-ӿ]")

ORDER = ["intro", "setup_note", "[setup]", "[load]",
         "s1", "[support_table]", "s1_read",
         "s2", "[controls]", "s2_read",
         "s3", "[overview]", "[where_figure]", "s3_mid", "[experiments_figure]", "s3_read",
         "s4", "[gene_page]", "GENES",
         "s5", "[b_figure]", "s5_mid", "[b_table]", "s5_read",
         "s6", "[c_figure]", "s6_read",
         "s7", "[d_figure]", "s7_read",
         "s8", "[e_figure]", "s8_read",
         "s9", "[f_table]", "s9_read",
         "s10", "[depth]", "s10_read",
         "s11", "[summary]", "s11_static",
         "save_note", "[save]", "sources"]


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

    A string constant is either unchanged or replaced by Russian text; f-string expressions and format
    specifications are separate nodes and are compared exactly (the rule of the notebook-01.6 builder)."""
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


def panel_genes():
    with NB016_GUIDES.open() as handle:
        genes = sorted({row["gene"] for row in csv.DictReader(handle)})
    assert len(genes) == 16
    return genes


def build(code, prose, language, genes):
    notebook = nbformat.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3 (ogfg)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    for item in ORDER:
        if item == "GENES":
            for k, gene in enumerate(genes, start=1):
                for kind, source in [("md", f"### 4.{k} {gene}"), ("code", f'show_gene("{gene}")')]:
                    make = nbformat.v4.new_markdown_cell if kind == "md" else nbformat.v4.new_code_cell
                    cell = make(source)
                    cell.id = hashlib.sha256(f"{language}:{gene}:{kind}".encode()).hexdigest()[:8]
                    notebook.cells.append(cell)
            continue
        name = item.strip("[]")
        source = (code[name] if item.startswith("[") else prose[name]).rstrip("\n")
        make = nbformat.v4.new_code_cell if item.startswith("[") else nbformat.v4.new_markdown_cell
        cell = make(source)
        cell.id = hashlib.sha256(f"{language}:{item}".encode()).hexdigest()[:8]
        notebook.cells.append(cell)
    nbformat.validate(notebook)
    return notebook


def main():
    replacements = sorted(json.loads((HERE / "strings_ru.json").read_text(encoding="utf-8")).items(),
                          key=lambda item: len(item[0]), reverse=True)
    code_en = split_code((HERE / "code.py").read_text(encoding="utf-8"))
    prose_en = split_prose(HERE / "prose_en.md")
    prose_ru = split_prose(HERE / "prose_ru.md")

    assert set(prose_en) == set(prose_ru), set(prose_en) ^ set(prose_ru)
    assert {item.strip("[]") for item in ORDER if item.startswith("[")} == set(code_en), "code cells"
    assert {item for item in ORDER if not item.startswith("[") and item != "GENES"} == set(prose_en), "prose blocks"
    joined = "".join(code_en.values())
    for old, _ in replacements:
        assert joined.count(old) == 1, f"translation key must occur exactly once in code.py: {old!r}"

    code_ru = {name: translate(text, replacements) for name, text in code_en.items()}
    translated = check_code("".join(code_en.values()), "".join(code_ru.values()))
    print(f"code: {len(code_en)} cells, {translated} translated string constants, {len(replacements)} translation keys")
    for name, text in code_en.items():
        assert not CYRILLIC.search(text), f"Russian text left in the English code: {name}"
    for name, text in prose_ru.items():
        assert CYRILLIC.search(text), f"untranslated prose block: {name}"
    for name, text in prose_en.items():
        assert not CYRILLIC.search(text), f"Russian text in the English prose block: {name}"

    genes = panel_genes()
    written = []
    for language, directory, code_cells, prose_cells in [("ru", ROOT / "notebooks", code_ru, prose_ru),
                                                          ("en", ROOT / "notebooks/eng", code_en, prose_en)]:
        notebook = build(code_cells, prose_cells, language, genes)
        path = directory / NOTEBOOK_NAME
        nbformat.write(notebook, path)
        written.append(path)
        print(f"{path.relative_to(ROOT)}: {len(notebook.cells)} cells "
              f"({sum(c.cell_type == 'code' for c in notebook.cells)} code)")
    return written


if __name__ == "__main__":
    main()
