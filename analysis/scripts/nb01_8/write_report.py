"""Write consultation 020's owner report with an auditable numeric selector for every result."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import pandas as pd
from ogfg.offtarget_atlas import sha256
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'docs/consultations/020-guide-offtarget-atlas.report.md'


def main(runid):
    out=ROOT/'results/runs'/runid
    manifest=json.loads((out/'manifest.json').read_text())
    evidence=[]
    def val(name,filters,column,fmt='g'):
        frame=pd.read_csv(out/(name+'.csv'))
        for key,value in filters.items():frame=frame.loc[frame[key]==value]
        assert len(frame)==1,(name,filters)
        value=frame.iloc[0][column]
        evidence.append(dict(table=name+'.csv',selector=json.dumps(filters,sort_keys=True),column=column,
                             value=str(value),formatted=format(value,fmt)))
        return format(value,fmt)
    def fact(metric,fmt='g'):return val('facts',{'metric':metric},'value',fmt)
    gid='COTL1_CGGCGGGGATGGGAGCGCGG'
    def nn(pam,scope,col,fmt='g',kind='dinuc'):
        return val('composition_null',dict(guide_id=gid,kind=kind,pam_class=pam,scope=scope),col,fmt)
    def corr(scope,within,col,fmt='.3f'):
        return val('correlations',dict(pam_class='NGG',scope=scope,feature='gc',
                   outcome=scope+'_NGG_offtarget',within_gene=within),col,fmt)
    def enr(measure,cl,col,fmt='g',pam='NGG',strict=False):
        return val('response_enrichment'+('_distinct_sites' if strict else ''),dict(measure=measure,pam_class=pam,site_class=cl),col,fmt)
    def cov(measure,col):return val('response_coverage_either_pam',dict(guide_id=gid,measure=measure),col)
    text=f'''# Independent guide off-target atlas — owner report

Completed analysis {datetime.now(timezone.utc).date().isoformat()} UTC; run `{runid}`.
This is post hoc and exploratory: COTL1 g2's response and its earlier candidate sites were known before the request.

Built the Russian [notebook](../../notebooks/01_8_guide_offtarget_atlas.ipynb) and
[HTML](../../notebooks/01_8_guide_offtarget_atlas.html), and the independently executed English
[notebook](../../notebooks/eng/01_8_guide_offtarget_atlas.ipynb) and
[HTML](../../notebooks/eng/01_8_guide_offtarget_atlas.html). They contain all {fact('guides')}
guides for {fact('target_genes')} targets, complete spacer/PAM sequences, coordinates, design and measured
features, every guide's site summary and ranked previews, composition nulls, response joins and four figures.
The complete CSV site lists accompany the previews. Code/prose/builder are in `scripts/nb01_8/`,
runner `scripts/71_run_notebook01_8.py`, reusable scanner `src/ogfg/offtarget_atlas.py` and its C++ implementation.

The [manifest](../../results/runs/{runid}/manifest.json) pins every input, source and output checksum.
The scan includes {fact('genome_contigs')} hg38 sequence records, both strands, NGG and NAG separately,
through four substitutions; promoter scope uses the lower central spacer base within an inclusive
window around every GENCODE transcript start (parameters in `parameters.csv`).
Physical sites and gene associations are distinguished; the exact intended coordinate is excluded from
other-site counts. Additional primary-chromosome counts identify the alternative-contig caveat.
The scan took {fact('scan_seconds','.2f')} seconds with {fact('scan_peak_rss_mib','.2f')} MiB peak process RSS.
All work stayed in the supplied MBZUAI allocation, without a GPU, new Slurm submission or cancellation.

**Main finding about GC.** COTL1 g2's spacer is `CGGCGGGGATGGGAGCGCGG`, followed by `CGG`;
its GC fraction is {val('atlas_64_guides',dict(guide_id=gid),'gc','.2f')}.
It has {nn('NGG','genome','observed')} other NGG reference sites, of which
{nn('NGG','promoter','observed')} are in the promoter union; its separate NAG counts are
{nn('NAG','genome','observed')} and {nn('NAG','promoter','observed')}.
These are candidate sequence matches, not occupied or silenced loci. Composition alone can generate
a burden of this size; that is compatible with GC/dinucleotide content contributing to sequence
availability, while the causal link to the cellular response remains untested.

Against exact dinucleotide-preserving controls, COTL1 g2's NGG genome count compares with a null mean of
{nn('NGG','genome','null_mean','.2f')} and a central null range of
{nn('NGG','genome','null_low','.2f')}–{nn('NGG','genome','null_high','.2f')}; its empirical upper tail is
{nn('NGG','genome','empirical_tail','.3f')}. The promoter mean is
{nn('NGG','promoter','null_mean','.2f')}, range
{nn('NGG','promoter','null_low','.2f')}–{nn('NGG','promoter','null_high','.2f')}, tail
{nn('NGG','promoter','empirical_tail','.3f')}. Its observed-minus-null excesses are
{nn('NGG','genome','excess','.2f')} genome sites and
{nn('NGG','promoter','excess','.2f')} promoter sites, small relative to the shuffle spread.
For NAG, the corresponding null means are {nn('NAG','genome','null_mean','.2f')} and
{nn('NAG','promoter','null_mean','.2f')}, with tails
{nn('NAG','genome','empirical_tail','.3f')} and {nn('NAG','promoter','empirical_tail','.3f')}.
Mononucleotide permutations give the same qualitative conclusion: every observed count lies within its
own null range. Raw burden therefore does not establish an exceptional sequence order beyond composition.
Finite shuffle counts and multiple comparisons make these descriptive checks, not formal discoveries.

Across guides, promoter NGG GC correlation is {corr('promoter',False,'estimate')}
with gene-cluster interval [{corr('promoter',False,'low')}, {corr('promoter',False,'high')}];
within genes it is {corr('promoter',True,'estimate')}
[{corr('promoter',True,'low')}, {corr('promoter',True,'high')}].
Genome NGG correlation is {corr('genome',False,'estimate')}
[{corr('genome',False,'low')}, {corr('genome',False,'high')}].
The NAG and composition-adjusted results are also shown in the notebook. Every raw-GC interval crosses zero.
The effective units are the {fact('target_genes')} selected target genes; guides and cells are dependent.
The notebook does not assume that the expected composition confound must produce a strong empirical correlation
in this restricted panel.

**What supports sequence-associated repression.** The original all-promoter association table includes
shared intended positions beside neighbouring genes; local KRAB repression there is not evidence of
binding a different locus. The stricter distinct-position sensitivity removes that coordinate.
Its NGG strongest-match decrease rate is
{enr('response_down','0-2','events',strict=True)}/{enr('response_down','0-2','pairs',strict=True)} =
{enr('response_down','0-2','rate','.3f',strict=True)}, with cluster interval
[{enr('response_down','0-2','low','.3f',strict=True)}, {enr('response_down','0-2','high','.3f',strict=True)}].
The corresponding increase count is {enr('response_up','0-2','events',strict=True)}. This still supports
sequence-associated repression but is a post hoc sensitivity, not occupancy validation. Scrambled
response comparisons use this strict definition on both real and shuffled spacers.

For comparison, in the all-association analysis, measured BH-ranked decreases occur in
{enr('response_down','0-2','events')} of the
{enr('response_down','0-2','pairs')} guide–gene pairs: rate {enr('response_down','0-2','rate','.3f')},
cluster interval [{enr('response_down','0-2','low','.3f')}, {enr('response_down','0-2','high','.3f')}].
The corresponding increase count is {enr('response_up','0-2','events')}.
For four substitutions the decrease rate is {enr('response_down','4','events')}/
{enr('response_down','4','pairs')} = {enr('response_down','4','rate','.4f')}, compared with
{enr('response_down','none<=4','rate','.4f')} without an NGG site. All PAM and direction classes remain separate.
Private rank-sum decreases show {enr('private_z5_down','0-2','events')}/
{enr('private_z5_down','0-2','pairs')}, {enr('private_z5_down','3','events')}/
{enr('private_z5_down','3','pairs')} and {enr('private_z5_down','4','events')}/
{enr('private_z5_down','4','pairs')} in the successive match classes, versus
{enr('private_z5_down','none<=4','events')}/{enr('private_z5_down','none<=4','pairs')} without a site.
Intervals, including zero-event degeneracy warnings, are in `response_enrichment.csv`.
The old-window bridge exactly reproduces the prior rank-sum enrichment before the expanded search.
The coordinate audit separately records the legacy candidate containing an unresolved reference
base, which the unambiguous-sequence scanner excludes; it loses no unambiguous legacy candidate.

**What sequence does not explain.** COTL1 g2 has {cov('response_down','moved')} measured decreases:
{cov('response_down','with_either_pam_site')} have a promoter candidate of either PAM class and
{cov('response_down','no_either_pam_site')} have neither. All {cov('response_up','moved')} increases lack such a site.
Of its {cov('private_z5_down','moved')} private decreases,
{cov('private_z5_down','with_either_pam_site')} have a candidate and
{cov('private_z5_down','no_either_pam_site')} have neither. These coverage unions are yes/no questions,
not merged NGG/NAG counts. TTLL12 and NR6A1 remain plausible candidates in the complete promoter table,
but most changed transcripts remain unexplained by the search.

**Further analyses.** The notebook reports seed-GC and CpG correlations with cluster intervals, site–TSS
distance-specific response rates with intervals, per-position mismatch profiles, and scrambled-spacer
response joins. Scrambled spacers sometimes overlap responsive genes by chance; the negative control is
not expected to be literally zero. `scrambled_response_summary.csv` separates shuffle variability from
gene-cluster uncertainty. These post hoc associations do not control all expression, chromatin or
guide-strength confounding. The site-ranking penalty is an unvalidated, position-aware heuristic;
it is not a calibrated dCas9 binding probability or a Cas9-cutting score.

**Validation and limitations.** All supplied input checksums match. Each intended spacer plus PAM is verified
against the genome. Independent brute force checks both strands/PAMs and chunk edges; exact dinucleotide
sampling is tested on a fully enumerated small sequence set. The earlier enrichment bridge and every
per-guide saved response/private count are asserted. The eligible project test suite passes; the other
version's untracked test module is deliberately excluded to preserve independence. Both language copies
execute every cell through Jupyter's supported in-process ipykernel backend and reproduce every CSV/PNG
byte. Ordinary notebook socket startup was rejected by this environment; `OGFG_ATLAS_EXECUTOR=nbclient`
retains the standard execution option for environments permitting local sockets.

No bulges, other PAMs, sites beyond the substitution budget or K562 variants are searched. Alternative
reference contigs are not independent additional chromosome copies. No-site is not no-off-target.
Promoter annotation is a plausibility proxy. Cell-based calls rank one capture and are not biological
replication. Sequence similarity is not occupancy: no dCas9 binding data exists here. Dose, indirect
responses and cell state remain competing explanations. Thus sequence-associated repression has support,
but the claim that GC *causes* COTL1 g2's unusual response is not demonstrated.

The required plan review command failed before inference on read-only application state, and the failure
was handled conservatively. A final review was requested after execution and numerical verification;
it failed at the same initialization step, so no independent review approval is claimed. Exact requests,
stderr and the outcome are preserved beside this report. Rendering sources are archived in the run;
the report/audit stages pin their later source revisions separately without changing the numerical
notebook-stage code. Git staging/committing in the original repository also fails because `.git`
is mounted read-only. Existing work is preserved; an additive patch is provided. No commit is falsely
claimed, and no project-wide DONE marker is created.

**Кратко по-русски.** Два полностью выполненных ноутбука показывают все guides и полные последовательности,
полный ограниченный поиск NGG/NAG, контроль состава и измеренный ответ. Число мест COTL1 g2 обычное для
перестановок того же состава; сильная связь с GC внутри этой панели не установлена. Хорошие промоторные
совпадения связаны прежде всего со снижениями, но большинство ответов COTL1 g2 остаётся без найденного
места. Это поддержка отдельных кандидатов, а не доказанный механизм. Коммиты в исходном репозитории
невозможны из-за режима только для чтения; подготовлен отдельный patch.
'''
    REPORT.write_text(text)
    evidence=pd.DataFrame(evidence);evidence.to_csv(out/'report_numbers.csv',index=False)
    # Every reported numeric occurrence is generated from the selected table cell.
    for r in evidence.itertuples():assert r.formatted in text
    manifest['outputs']['report_numbers.csv']=sha256(out/'report_numbers.csv')
    (out/'report_numbers.csv.sha256').write_text(sha256(out/'report_numbers.csv')+'  report_numbers.csv\n')
    manifest['artefacts'][str(REPORT.relative_to(ROOT))]=sha256(REPORT)
    manifest['postprocessing']={'script':str(Path(__file__).relative_to(ROOT)),'sha256':sha256(__file__),
                                'numeric_selectors':len(evidence),'time_utc':datetime.now(timezone.utc).isoformat()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    (out/'manifest.json.sha256').write_text(sha256(out/'manifest.json')+'  manifest.json\n')
    REPORT.with_name(REPORT.name+'.sha256').write_text(sha256(REPORT)+'  '+REPORT.name+'\n')
    print('Owner report written; numeric selectors:',len(evidence))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_id');main(p.parse_args().run_id)
