#!/usr/bin/env python3
"""Build the English copies of notebooks 01.1 and 01.2 into notebooks/eng/.

The Russian notebooks are built by `build.py` from `code_shared.py`, `code_01_1.py`, `code_01_2.py` and the Russian
prose. Here the same code cells are translated line by line with `strings_en.json` (whole source lines holding
Russian comments, docstrings or printed text -> English lines), the prose comes from `prose_01_1_en.md` and
`prose_01_2_en.md`, and the syntax trees of the two copies are compared so that only text differs, as for notebook
10. Both copies therefore run the same computation and must write byte-identical tables and figures (figure text
is English in both); `scripts/70_check_map_notebooks_en.py` executes the English copies and checks this against
the saved Russian runs. `build.py` and the Russian notebooks are not touched.

    micromamba run -n ogfg python scripts/nb01_map/build_en.py
"""

import ast
import json
import re

import nbformat

import build

CYRILLIC = re.compile(r"[Ѐ-ӿ]")
PROSE_EN = {"01_1_map_step_by_step.ipynb": "prose_01_1_en.md", "01_2_inside_programme.ipynb": "prose_01_2_en.md"}


def translate(text, table):
    return "\n".join(table.get(line, line) for line in text.split("\n"))


def check_code(russian, english):
    """Only text may differ: every expression, format spec, number and name must be identical.

    A string constant is either unchanged or Russian text replaced by English text (the rule of the notebook-10
    and notebook-01.6 builders)."""
    translated = 0

    def compare(left, right):
        nonlocal translated
        assert type(left) is type(right), (type(left), type(right))
        if isinstance(left, ast.Constant) and isinstance(left.value, str):
            if left.value != right.value:
                assert CYRILLIC.search(left.value) and not CYRILLIC.search(right.value), (left.value, right.value)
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

    compare(ast.parse(russian), ast.parse(english))
    return translated


def main():
    table = json.loads((build.HERE / "strings_en.json").read_text(encoding="utf-8"))
    shared = build.split_code((build.HERE / "code_shared.py").read_text(encoding="utf-8"))
    used, written = set(), []
    for name, spec in build.NOTEBOOKS.items():
        code_ru = {**shared, **build.split_code((build.HERE / spec["code"]).read_text(encoding="utf-8"))}
        cells = [item[1:-1] for item in spec["order"] if item.startswith("[")]
        code_en = {}
        for cell in cells:
            used |= {line for line in code_ru[cell].split("\n") if line in table}
            code_en[cell] = translate(code_ru[cell], table)
            assert not CYRILLIC.search(code_en[cell]), f"Russian text left in {name}, cell {cell}"
        translated = check_code("".join(code_ru[c] for c in cells), "".join(code_en[c] for c in cells))
        prose_ru = build.split_prose((build.HERE / spec["prose"]).read_text(encoding="utf-8"))
        prose_en = build.split_prose((build.HERE / PROSE_EN[name]).read_text(encoding="utf-8"))
        assert set(prose_en) == set(prose_ru), f"prose blocks differ in {name}: {set(prose_en) ^ set(prose_ru)}"
        for block, text in prose_en.items():
            assert not CYRILLIC.search(text), f"Russian text in the English prose of {name}: {block}"
        notebook_cells = []
        for item in spec["order"]:
            if item.startswith("["):
                notebook_cells.append(nbformat.v4.new_code_cell(code_en[item[1:-1]].rstrip("\n")))
            else:
                notebook_cells.append(nbformat.v4.new_markdown_cell(prose_en[item].rstrip("\n")))
        notebook = nbformat.v4.new_notebook(cells=notebook_cells, metadata={
            "kernelspec": {"display_name": "Python 3 (ogfg)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}})
        nbformat.validate(notebook)
        path = build.ROOT / "notebooks/eng" / name
        nbformat.write(notebook, path)
        written.append(path)
        print(f"{path.relative_to(build.ROOT)}: {len(notebook_cells)} cells, {translated} translated string constants")
    unused = set(table) - used
    assert not unused, f"translation lines not found in the code: {sorted(unused)[:3]}"
    return written


if __name__ == "__main__":
    main()
