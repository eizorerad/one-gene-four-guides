"""Builder of the Mixscale-series notebooks (protocol mixscale-series-v1 §11). A copy of the sibling series'
`scripts/mx/mxlib.py` (read-only there) with this series' paths.

Each notebook lives in `scripts/ms/<nb>/`: `spec.json` (file name, cell order, decision, runs read), `code.py` (cells
marked `# %% [name]`), `prose_ru.md` and `prose_en.md` (blocks marked `<!-- name -->`) and `strings_en.json` (whole
source lines of the code holding Russian text -> English lines). The Russian notebook goes to `notebooks/mixscale/`,
the English copy to `notebooks/mixscale/eng/`. The English code is the Russian code with translated lines only; the
syntax trees are compared so that only Russian string constants may differ (the rule of the notebook-01.1/01.2 and
notebook-10 builders). Both copies therefore compute the same thing and must write byte-identical tables and figures
(figure text is English in both); `scripts/ms/run_notebook.py` checks that.

    micromamba run -n ogfg python scripts/ms/mslib.py ms01
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
KERNEL = {"kernelspec": {"display_name": "Python 3 (ogfg)", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}


def split_code(text):
    parts = re.split(r"(?m)^# %% \[(\w+)\]\n", text)
    assert not parts[0].strip(), "code.py must start with a cell marker"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def split_prose(text):
    parts = re.split(r"(?m)^<!-- (\w+) -->\n", text)
    assert not parts[0].strip(), "unexpected preamble in a prose file"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def check_code(russian, english):
    """Only text may differ: a string constant is unchanged or Russian text replaced by English text."""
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


def notebook_of(order, code, prose, tag):
    nb = nbformat.v4.new_notebook(metadata=KERNEL)
    for item in order:
        name = item.strip("[]")
        source = (code[name] if item.startswith("[") else prose[name]).rstrip("\n")
        cell = (nbformat.v4.new_code_cell if item.startswith("[") else nbformat.v4.new_markdown_cell)(source)
        cell.id = hashlib.sha256(f"{tag}:{item}".encode()).hexdigest()[:8]
        nb.cells.append(cell)
    nbformat.validate(nb)
    return nb


def build(nb_dir):
    folder = HERE / nb_dir
    spec = json.loads((folder / "spec.json").read_text())
    order = spec["order"]
    code = split_code((folder / "code.py").read_text(encoding="utf-8"))
    prose_ru = split_prose((folder / "prose_ru.md").read_text(encoding="utf-8"))
    prose_en = split_prose((folder / "prose_en.md").read_text(encoding="utf-8"))
    cells = [i.strip("[]") for i in order if i.startswith("[")]
    blocks = [i for i in order if not i.startswith("[")]
    assert set(cells) == set(code), set(cells) ^ set(code)
    assert set(blocks) == set(prose_ru) == set(prose_en), (set(blocks) ^ set(prose_ru), set(blocks) ^ set(prose_en))
    for name, text in prose_ru.items():
        assert CYRILLIC.search(text), f"Russian prose block without Russian text: {name}"
    for name, text in prose_en.items():
        assert not CYRILLIC.search(text), f"Russian text in the English prose: {name}"
    table = json.loads((folder / "strings_en.json").read_text(encoding="utf-8"))
    code_en, used = {}, set()
    for c in cells:
        used |= {line for line in code[c].split("\n") if line in table}
        code_en[c] = "\n".join(table.get(line, line) for line in code[c].split("\n"))
        assert not CYRILLIC.search(code_en[c]), f"Russian text left in the English code, cell {c}"
    unused = set(table) - used
    assert not unused, f"translation lines not found in the code: {sorted(unused)[:3]}"
    translated = check_code("".join(code[c] for c in cells), "".join(code_en[c] for c in cells))
    ru = notebook_of(order, code, prose_ru, "ru")
    en = notebook_of(order, code_en, prose_en, "en")
    out_ru = ROOT / "notebooks/mixscale" / spec["notebook"]
    out_en = ROOT / "notebooks/mixscale/eng" / spec["notebook"]
    out_en.parent.mkdir(parents=True, exist_ok=True)
    out_ru.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(ru, out_ru)
    nbformat.write(en, out_en)
    print(f"{out_ru.relative_to(ROOT)} and {out_en.relative_to(ROOT)}: {len(ru.cells)} cells, "
          f"{translated} translated string constants")
    return spec, out_ru, out_en


if __name__ == "__main__":
    build(sys.argv[1])
