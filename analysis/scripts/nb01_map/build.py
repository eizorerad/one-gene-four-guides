#!/usr/bin/env python3
"""Build notebooks 01.1 and 01.2 (explanations of the notebook-01 programme map).

Code lives in `code_shared.py` (cells common to both notebooks: setup, loading, programmes and the
notebook-01 map functions), `code_01_1.py` and `code_01_2.py`; prose lives in `prose_01_1.md` and
`prose_01_2.md`. Cells are marked `# %% [name]` in code and `<!-- name -->` in prose; ORDER lists
interleave them. Execute the built notebooks with `scripts/67_run_map_notebooks.py`.

    micromamba run -n ogfg python scripts/nb01_map/build.py
"""

import re
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

NOTEBOOKS = {
    "01_1_map_step_by_step.ipynb": {
        "code": "code_01_1.py", "prose": "prose_01_1.md",
        "order": ["intro", "setup_note", "[setup]", "[load]", "[programmes]",
                  "functions_note", "[map_functions]", "follow_note", "[follow]",
                  "s1", "[cells_table]", "[cells_figure]", "s1_read",
                  "s2", "[normalisation]", "[normalisation_figure]", "s2_read",
                  "s3", "[programme_sizes]", "[programme_sizes_figure]", "s3_read",
                  "s4", "[score_strip]", "[score_strip_figure]", "s4_read",
                  "s5", "[ruler]", "[ruler_figure]", "s5_read",
                  "s6", "[one_cell]", "[one_cell_figure]", "s6_read",
                  "s7", "[map_check]", "[map_figure]", "s7_read",
                  "s8", "[null_maps]", "[null_figure]", "s8_read",
                  "s9", "[summary]", "s9_static",
                  "save_note", "[save]", "sources"],
    },
    "01_2_inside_programme.ipynb": {
        "code": "code_01_2.py", "prose": "prose_01_2.md",
        "order": ["intro", "setup_note", "[setup]", "[load]", "[programmes]", "[map_functions]",
                  "functions_note", "[gene_functions]", "[figure_functions]",
                  "s1", "[cotl1_map]", "[cotl1_map_text]",
                  "s2", "s3", "[cotl1_volcano]", "[cotl1_volcano_text]", "s3_read",
                  "s4", "[cotl1_genes]", "[cotl1_genes_text]",
                  "s5", "[cotl1_inside]", "[cotl1_inside_text]",
                  "s6", "[cotl1_cells]", "[cotl1_cells_text]",
                  "s7", "s7_pdha1", "[pdha1]", "[pdha1_volcano]", "[pdha1_inside]", "[pdha1_cells]",
                  "[pdha1_text]",
                  "s7_ctbp1", "[ctbp1]", "[ctbp1_volcano]", "[ctbp1_inside]", "[ctbp1_cells]",
                  "[ctbp1_text]",
                  "s8", "[summary]", "s8_static",
                  "save_note", "[save]", "sources"],
    },
}


def split_code(text):
    parts = re.split(r"(?m)^# %% \[(\w+)\]\n", text)
    assert not parts[0].strip(), "a code file must start with a cell marker"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def split_prose(text):
    parts = re.split(r"(?m)^<!-- (\w+) -->\n", text)
    assert not parts[0].strip(), "a prose file must start with a block marker"
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def build(name, spec, shared):
    code = {**shared, **split_code((HERE / spec["code"]).read_text(encoding="utf-8"))}
    prose = split_prose((HERE / spec["prose"]).read_text(encoding="utf-8"))
    used_code = [item[1:-1] for item in spec["order"] if item.startswith("[")]
    used_prose = [item for item in spec["order"] if not item.startswith("[")]
    own_code = set(split_code((HERE / spec["code"]).read_text(encoding="utf-8")))
    assert own_code <= set(used_code), f"unused code cells in {name}: {own_code - set(used_code)}"
    assert set(prose) == set(used_prose), f"prose blocks differ in {name}: {set(prose) ^ set(used_prose)}"
    cells = []
    for item in spec["order"]:
        if item.startswith("["):
            cells.append(nbformat.v4.new_code_cell(code[item[1:-1]].rstrip("\n")))
        else:
            cells.append(nbformat.v4.new_markdown_cell(prose[item].rstrip("\n")))
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (ogfg)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    nbformat.validate(notebook)
    path = ROOT / "notebooks" / name
    nbformat.write(notebook, path)
    print(f"{path.relative_to(ROOT)}: {len(cells)} cells")


def main():
    shared = split_code((HERE / "code_shared.py").read_text(encoding="utf-8"))
    for name, spec in NOTEBOOKS.items():
        build(name, spec, shared)


if __name__ == "__main__":
    main()
