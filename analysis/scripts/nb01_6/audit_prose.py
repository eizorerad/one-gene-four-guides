"""Audit of the prose of notebook 01.6 against the tables the run saved.

Numbers: a number in a gene section must be a value from that gene's rows of the saved tables (rounded to the number of
decimals it is written with; an unsigned number may match the absolute value, a percentage the value times 100).
Numbers in the general sections must appear in the shared tables. Small structural integers (guide numbers,
"four guides", 16 genes, 64 guides) are always allowed. This checks provenance of numbers, not the sense of
the sentences; the sentences are read against the tables by a person.

Lint of the gene sections (both languages): the seven bullets in the fixed order; none of the words the text rules
forbid; every pair of guides that shares a spacer stretch in the 01.5 table is named with its length; the sentence
"Position, ... order the four guides identically" lists exactly the chromatin features whose within-gene order equals
the position order in `feature_collinearity.csv`, and says "one observation"; the DNase maximum quoted for the gene is the
one in `gene_contrasts.csv`.

Parity: the Russian and the English block quote the same numbers.

    micromamba run -n ogfg python scripts/nb01_6/audit_prose.py results/runs/<run_id>
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GENES = ["COTL1", "CTBP1", "EPB41L2", "ETHE1", "GNG5", "IFT25", "MGAT4B", "MPG", "NDUFV2", "PDHA1", "RPL29",
         "SH3KBP1", "SPAG7", "STK24", "TMED4", "TMSB10"]
STRUCTURAL = {1, 2, 3, 4, 6, 16, 64}
CONSTANTS = {0.05, 0.01, 0.0031, 0.10, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 5, 10, 20, 23, 25, 50, 75, 100, 200, 300, 2000, 201, 0.95, -8.0, -50.0}   # protocol constants; allowed in the general blocks only
# words that contain digits but are not quantities
NOT_NUMBERS = re.compile(
    r"\b(?:g[1-4]|log2|H3K4me3|H3K27ac|H3K4|RS3seq|GRCh38|hg38|v32|chr\d+|chrX|ENCFF\w+|ENCSR\w+|"
    r"01\.[56]|notebooks?\s+0?\d+|ноутбук\w*\s+0?\d+(?:[–-]0?\d+)?|Notebook\s+0?\d+|CRISPRi|CRISPRko|N\s*=\s*120|\d+/\d+|"
    + "|".join(GENES) + r"|[Dd]ecision\s+0?\d+|Q\b|E_adj|E\b|p_rest|UMI|CP10k|[Ff]ig\.?\s*\d+|\d+-nt|\d+-bp|\d{4}-\d{2}-\d{2}|\d+-(?:й|го|му|м|е|ю)\b|\d+th)",
    flags=re.I)
NUMBER = re.compile(r"(?<![\w.])([−+\-]?)(\d+(?:[.,]\d+)?)(\s?%)?(?![\w])")


def split_blocks(path):
    parts = re.split(r"(?m)^<!-- (\w+) -->\n", path.read_text(encoding="utf-8"))
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def numeric_values(frame):
    out = []
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        out += [float(v) for v in values]
    return out


def gene_facts(run_dir, gene):
    facts = []
    for name in ["guide_features", "tss_signal", "heterogeneity", "gene_checklists", "between_genes", "gene_facts", "same_site_pairs", "gene_contrasts",
                 "gene_feature_rho", "gencode_starts", "shared_spacer_pairs", "neighbour_repression", "feature_collinearity", "pair_z",
                 "dhs_gene_contrasts", "same_site_pairs_opposite_strand"]:
        path = run_dir / f"{name}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        key = "gene" if "gene" in frame.columns else frame.columns[0]
        rows = frame[frame[key] == gene]
        facts += numeric_values(rows)
    for name in ["association_A", "integrated_and_bridge", "chromatin_summary"]:      # a gene text may quote the panel-wide result it is compared with
        path = run_dir / f"{name}.csv"
        if path.exists():
            facts += numeric_values(pd.read_csv(path))
    return facts


BLOCK_TABLES = {
    "s1_read": ["guide_features"],
    "s2_read": ["guide_features", "integrated_and_bridge"],
    "s3_read": ["same_site_pairs", "same_site_pairs_opposite_strand", "integrated_and_bridge"],
    "s4_read": ["tss_signal", "gencode_starts", "tss_status_counts"],
    "s5_read": ["integrated_and_bridge", "guide_features"],
    "s6_read": ["feature_variation", "chromatin_summary", "feature_collinearity", "preferred_zone_tiers", "dhs_summary", "dhs_gene_contrasts", "guide_features"],
    "s7_read": ["guide_features", "heterogeneity", "between_genes"],
    "s8_read": ["heterogeneity", "verdict_counts", "integrated_and_bridge", "floor_sensitivity"],
    "s9_power_read": ["power", "positive_control", "integrated_and_bridge"],
    "s9_read": ["association_A", "association_detection", "association_all16", "integrated_and_bridge", "guide_features"],
    "s9b_read": ["integrated_and_bridge", "ridge_coefficients"],
    "s10_read": ["between_genes", "integrated_and_bridge", "tss_signal", "guide_features"],
    "s11": ["integrated_and_bridge", "chromatin_summary"],
    "s12_read": ["bridge_gene_level", "integrated_and_bridge"],
    "s13_read": ["integrated_and_bridge", "association_A", "verdict_counts", "same_site_pairs", "feature_collinearity", "between_genes", "bridge_gene_level",
                 "heterogeneity", "guide_features", "power", "chromatin_summary", "gene_contrasts"],
}


def table_facts(run_dir, names):
    facts = []
    for name in names:
        path = run_dir / f"{name}.csv"
        if path.exists():
            facts += numeric_values(pd.read_csv(path))
    return facts


def matches(token_sign, token_digits, percent, facts):
    text = token_digits.replace(",", ".")
    decimals = len(text.split(".")[1]) if "." in text else 0
    value = float(text)
    signed = -value if token_sign in ("-", "−") else value
    for fact in facts:
        for candidate in (fact * 100,) if percent else (fact,):
            rounded = round(candidate, decimals)
            if abs(rounded - signed) < 1e-9 or (not token_sign and abs(abs(rounded) - value) < 1e-9):
                return True
    return False


def check_block(text, facts):
    text = NOT_NUMBERS.sub(" ", text)
    text = re.sub(r"(\d+(?:[.,]\d+)?)(\s?[–-]\s?\d+(?:[.,]\d+)?\s?%)", r"\1%\2", text)     # "60–85%" is a range of percentages
    unmatched, checked = [], 0
    for m in NUMBER.finditer(text):
        sign, digits, percent = m.group(1), m.group(2), m.group(3)
        value = float(digits.replace(",", "."))
        if not percent and value == int(value) and int(value) in STRUCTURAL and "." not in digits and not sign:
            continue
        checked += 1
        if not matches(sign, digits, bool(percent), facts):
            unmatched.append(m.group(0).strip())
    return checked, unmatched


BULLETS = {"en": ["Measurement", "Same place", "Position and chromatin", "Sequence", "K562 TSS", "Flags of 01.5", "What could decide"],
           "ru": ["Измерение", "Один сайт", "Положение и хроматин", "Последовательность", "TSS K562", "Флаги 01.5", "Что решило бы вопрос"]}
FORBIDDEN = {"en": re.compile(r"\b(because|due to|explains|drives)\b", re.I), "ru": re.compile(r"(потому что|из-за|объясняет|определяет)", re.I)}
POSITION_SENTENCE = {"en": re.compile(r"Position(?:,| and) ([^.;]+?)\s+(?:order|rank)\s+the four guides identically"),
                     "ru": re.compile(r"Положение(?:,| и) ([^.;]+?)\s+(?:упорядочивают|ранжируют)\s+четыре guides одинаково")}
ONE_OBSERVATION = {"en": "one observation", "ru": "одно наблюдение"}
DNASE_MAXIMUM = {"en": re.compile(r"DNase maximum of the map \(([\d.]+)\) lies at ([−+]?\d+) bp"),
                 "ru": re.compile(r"максимум DNase на карте \(([\d.]+)\) лежит на ([−+]?\d+) п\. н\.", re.I)}
FEATURE_WORDS = {"DNase": "dnase", "H3K4me3": "h3k4me3", "H3K27ac": "h3k27ac"}
AND = {"en": " and ", "ru": " и "}


def lint_gene_blocks(run_dir, language, blocks):
    """Problems found in the gene sections of one language (a list of strings)."""
    run_dir = Path(run_dir)
    problems = []
    spacer = pd.read_csv(run_dir / "shared_spacer_pairs.csv")
    collinear = pd.read_csv(run_dir / "feature_collinearity.csv").set_index("gene")
    contrasts = pd.read_csv(run_dir / "gene_contrasts.csv").set_index("gene")
    for gene in GENES:
        name, text = f"p_{gene}", blocks[f"p_{gene}"]
        headings = re.findall(r"(?m)^\* \*\*([^*]+?)\.\*\*", text)
        if headings != BULLETS[language]:
            problems.append(f"{language} {name}: bullets {headings}")
        if FORBIDDEN[language].search(text):
            problems.append(f"{language} {name}: forbidden word {FORBIDDEN[language].search(text).group(0)!r}")
        # shared spacer stretches: every pair with its length in a sentence that speaks of nucleotides
        sentences = [s for s in re.split(r"(?<=[.;])\s+", text) if re.search(r"\b(nt|нт)\b", s)]
        joined = " ".join(sentences)
        for row in spacer.loc[spacer.gene == gene].itertuples():
            a, b = row.pair.split("–")
            if str(int(row.shared_nt)) not in re.findall(r"\d+", joined) or a not in joined or b not in joined:
                problems.append(f"{language} {name}: shared spacer {row.pair} {row.shared_nt} nt is not named")
        # position sentence and the one-observation statement
        m = POSITION_SENTENCE[language].search(text)
        expected = {f for f in FEATURE_WORDS.values() if abs(collinear.loc[gene, f]) > 0.999}
        if not m:
            problems.append(f"{language} {name}: no sentence on features that order the guides like position")
        else:
            listed = {FEATURE_WORDS[w] for w in re.split(r",\s*|" + AND[language], m.group(1)) if w in FEATURE_WORDS}
            if listed != expected:
                problems.append(f"{language} {name}: features listed {sorted(listed)} but collinear with position {sorted(expected)}")
        if ONE_OBSERVATION[language] not in text:
            problems.append(f"{language} {name}: no '{ONE_OBSERVATION[language]}'")
        # DNase maximum of the map
        m = DNASE_MAXIMUM[language].search(text)
        if not m:
            problems.append(f"{language} {name}: no DNase maximum")
        else:
            value, offset = float(m.group(1)), int(m.group(2).replace("−", "-"))
            if abs(value - round(contrasts.loc[gene, "dnase_peak"], 2)) > 1e-9 or offset != int(contrasts.loc[gene, "dnase_peak_offset"]):
                problems.append(f"{language} {name}: DNase maximum {value} at {offset} but table {contrasts.loc[gene, 'dnase_peak']:.2f} at {contrasts.loc[gene, 'dnase_peak_offset']}")
    return problems


PARITY_NUMBER = re.compile(r"(?<![\w.])[−+\-]?\d+(?:[.,]\d+)?%?")


def number_multiset(text):
    text = re.sub(r"\]\([^)]*\)", "]", text)                       # link targets
    text = re.sub(r"(?<=\d)[,\u00a0\u202f ](?=\d{3}(?!\d))", "", text)    # thousands separators: 200,000 and 200 000
    return sorted(m.group(0).replace(",", ".").replace("-", "−") for m in PARITY_NUMBER.finditer(text))


def audit(run_dir):
    run_dir = Path(run_dir)
    result = {"blocks": 0, "numbers_checked": 0, "unmatched": [], "lint": [], "parity": []}
    all_blocks = {language: split_blocks(HERE / f"prose_{language}.md") for language in ["ru", "en"]}
    for language, blocks in all_blocks.items():
        for name, text in blocks.items():
            if name.startswith("p_"):
                facts = gene_facts(run_dir, name[2:])
            elif name in BLOCK_TABLES:
                facts = table_facts(run_dir, BLOCK_TABLES[name]) + list(CONSTANTS)
            else:
                continue
            checked, unmatched = check_block(text, facts)
            result["blocks"] += 1
            result["numbers_checked"] += checked
            result["unmatched"] += [{"language": language, "block": name, "token": t} for t in unmatched]
        result["lint"] += lint_gene_blocks(run_dir, language, blocks)
    for name in all_blocks["en"]:
        if number_multiset(all_blocks["en"][name]) != number_multiset(all_blocks["ru"][name]):
            result["parity"].append(name)
    return result


if __name__ == "__main__":
    report = audit(sys.argv[1])
    print(json.dumps(report, indent=1, ensure_ascii=False))
    sys.exit(1 if report["unmatched"] or report["lint"] or report["parity"] else 0)
