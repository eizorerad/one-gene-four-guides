"""Build notebook 12 (Russian main copy and English copy) from `code.py` and the two prose files.

The code cells are taken verbatim from `code.py` (split at `# %% [name]`) and are identical in both copies; all
printed text and figure text is English. Only the markdown cells differ (`prose_ru.md`, `prose_en.md`, split at
`<!-- name -->`). `scripts/34_run_twelfth_notebook.py` executes both copies and requires byte-identical outputs.

    micromamba run -n ogfg python scripts/nb12/build.py
"""
from pathlib import Path
import hashlib
import re

import nbformat

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
ORDER = ["title", "setup",
         "audit_md", "audit", "audit_read",
         "bridge_md", "bridge", "bridge_read",
         "precision_md", "precision", "precision_read",
         "model_md", "model", "model_read",
         "transfer_md", "transfer", "transfer_read",
         "knockdown_md", "knockdown", "knockdown_read",
         "private_md", "private", "private_read",
         "depth_md", "depth", "depth_read",
         "mock_md", "mock", "mock_read",
         "day4_md", "day4", "day4_read",
         "matrix_md", "matrix", "matrix_read",
         "conclusion", "questions", "sources", "save"]


def sections(text, pattern):
    parts = re.split(pattern, text)
    assert not parts[0].strip(), "unexpected preamble"
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def english_links(text):
    """The English copy lives one directory deeper, so relative links need one more level."""
    return re.sub(r"\]\((?!https?:|#)", "](../", text)


def build(language, out_path):
    code = sections((HERE / "code.py").read_text(), re.compile(r"^# %% \[(\w+)\]\n", re.M))
    prose = sections((HERE / f"prose_{language}.md").read_text(encoding="utf-8"), re.compile(r"^<!-- (\w+) -->\n", re.M))
    assert not set(code) & set(prose), set(code) & set(prose)
    assert set(ORDER) == set(code) | set(prose), (set(ORDER) ^ (set(code) | set(prose)))
    for name, text in code.items():
        assert not CYRILLIC.search(text), f"Russian text in a code cell: {name}"
    for name, text in prose.items():
        assert bool(CYRILLIC.search(text)) == (language == "ru"), f"wrong language in prose block {name}"
    cells = []
    for name in ORDER:
        if name in code:
            cell = nbformat.v4.new_code_cell(code[name])
        else:
            cell = nbformat.v4.new_markdown_cell(english_links(prose[name]) if language == "en" else prose[name])
        cell.id = hashlib.sha256(f"nb12:{language}:{name}".encode()).hexdigest()[:8]
        cells.append(cell)
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                        "language": "python"}})
    nbformat.validate(nb)
    nbformat.write(nb, out_path)
    return nb


if __name__ == "__main__":
    build("ru", ROOT / "notebooks/12_timecourse_replication.ipynb")
    build("en", ROOT / "notebooks/eng/12_timecourse_replication.ipynb")
    print("built notebooks/12_timecourse_replication.ipynb and notebooks/eng/12_timecourse_replication.ipynb")
