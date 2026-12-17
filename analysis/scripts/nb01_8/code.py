# %% [setup]
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'config/cohort.yml').exists())
sys.path.insert(0, str(ROOT / 'scripts/nb01_8'))
from scan import prepare, PARAMETERS
from analysis import build_tables
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.max_columns', 24)
pd.set_option('display.precision', 4)
run_id = os.environ['OGFG_RUN_ID']
OUT = ROOT / 'results/runs' / run_id
SCAN = Path(os.environ['OGFG_ATLAS_SCAN']) if os.environ.get('OGFG_ATLAS_SCAN') else prepare()

def table(name):
    return pd.read_csv(OUT / (name + '.csv'))

def show(name, columns=None):
    frame = table(name)
    display(frame if columns is None else frame[columns])
    return frame

def picture(name):
    display(Image(filename=str(OUT / (name + '.png'))))

# %% [calculate]
build_tables(SCAN, OUT)
parameters = pd.DataFrame([{'parameter': k, 'value': json.dumps(v, ensure_ascii=False)} for k, v in PARAMETERS.items()])
parameters.to_csv(OUT / 'parameters.csv', index=False)
display(parameters)
show('facts')
show('input_verification', ['path', 'verification'])

# %% [atlas]
atlas = table('atlas_64_guides')
display(atlas[['gene', 'guide', 'guide_id', 'spacer', 'pam', 'hg38_spacer_pam', 'chrom',
               'spacer_start', 'spacer_end', 'strand', 'Orientation', 'offset']])
display(atlas[['gene', 'guide', 'gc', 'longest_gc_run', 'longest_g_or_c_run', 'cpg', 'seed_gc',
               'on_target', 'kd', 'kd_low', 'kd_high', 'cells', 'genome_NGG_offtarget', 'genome_NAG_offtarget',
               'promoter_NGG_offtarget', 'promoter_NAG_offtarget']])

# %% [gc]
correlations = table('correlations')
gc_rows = correlations.loc[(correlations.feature == 'gc') & correlations.outcome.str.endswith('_offtarget')]
if ((gc_rows.low <= 0) & (gc_rows.high >= 0)).all():
    display(Markdown('In this panel every GC correlation interval crosses zero, including the within-gene analysis. A strong positive GC association is not established here.'))
display(correlations.loc[(correlations.feature == 'gc') & correlations.outcome.str.endswith('_offtarget'),
                         ['pam_class', 'scope', 'within_gene', 'estimate', 'low', 'high', 'gene_clusters', 'guides']])
picture('gc_and_sites')

# %% [null]
null = table('composition_null')
cotl_id = atlas.loc[(atlas.gene == 'COTL1') & (atlas.guide == 'g2'), 'guide_id'].iloc[0]
display(null.loc[null.guide_id == cotl_id, ['kind', 'pam_class', 'scope', 'observed', 'null_mean', 'null_low', 'null_high',
                                          'excess', 'log2_excess', 'empirical_tail', 'tail_mc_low', 'tail_mc_high',
                                          'unique_spacers', 'identity_draws']])
cotl_null = null.loc[null.guide_id == cotl_id]
if ((cotl_null.observed >= cotl_null.null_low) & (cotl_null.observed <= cotl_null.null_high)).all():
    display(Markdown('COTL1 g2 lies inside its own composition-null range for both shuffles, PAMs and scopes. Its observed burden does not establish an unusual sequence order beyond composition.'))
display(correlations.loc[(correlations.feature == 'gc') & correlations.outcome.str.endswith('_dinuc_log2_excess'),
                         ['pam_class', 'scope', 'within_gene', 'estimate', 'low', 'high']])
picture('composition_adjusted')

# %% [response]
enrichment = table('response_enrichment')
display(enrichment[['measure', 'pam_class', 'site_class', 'events', 'pairs', 'rate', 'low', 'high',
                    'clusters_with_pairs', 'interval_note']])
strict_enrichment = table('response_enrichment_distinct_sites')
display(strict_enrichment[['measure', 'pam_class', 'site_class', 'events', 'pairs', 'rate', 'low', 'high']])
picture('response_enrichment')
show('old_scan_bridge')
coverage = table('response_coverage_either_pam')
display(coverage.loc[coverage.guide_id == cotl_id])
cotl_response = coverage.loc[(coverage.guide_id == cotl_id) & coverage.measure.isin(['response_down', 'response_up'])]
if (cotl_response.no_either_pam_site > cotl_response.moved / 2).all():
    display(Markdown("Most of COTL1 g2's measured decreases and increases have no promoter site in either searched PAM class. Sequence matches therefore leave most of this response unexplained."))
negative = table('scrambled_response_summary')
display(negative.loc[negative.measure.isin(['response_down', 'private_z5_down'])])

# %% [extra]
show('tss_distance_enrichment')
display(correlations.loc[correlations.feature.isin(['seed_gc', 'cpg']) & correlations.outcome.str.endswith('_offtarget'),
                         ['feature', 'pam_class', 'scope', 'within_gene', 'estimate', 'low', 'high']])
picture('seed_and_unexplained')

# %% [conclusion]
display(null.loc[(null.guide_id == cotl_id) & (null.kind == 'dinuc')])
display(coverage.loc[coverage.guide_id == cotl_id])
files = sorted(OUT.glob('*.csv'))
notebook_directory = ROOT / ('notebooks/eng' if os.environ.get('OGFG_LANGUAGE') == 'en' else 'notebooks')
display(Markdown('**Saved tables:** ' + ', '.join(f'[{p.name}]({os.path.relpath(p, notebook_directory)})' for p in files)))


# %% [guide_functions]
def show_gene(gene):
    sites = table('genome_sites')
    promoter = table('promoter_sites')
    for r in atlas.loc[atlas.gene == gene].itertuples():
        display(Markdown(f'#### {gene} {r.guide}\n\n`{r.spacer}` + `{r.pam}` = **`{r.hg38_spacer_pam}`**'))
        display(atlas.loc[atlas.guide_id == r.guide_id,
                         ['guide', 'gc', 'cpg', 'seed_gc', 'on_target', 'kd', 'cells', 'genome_NGG_offtarget',
                          'genome_NAG_offtarget', 'promoter_NGG_offtarget', 'promoter_NAG_offtarget']])
        display(null.loc[(null.guide_id == r.guide_id) & (null.scope == 'promoter'),
                         ['kind', 'pam_class', 'observed', 'null_mean', 'null_low', 'null_high', 'excess', 'empirical_tail']])
        display(sites.loc[(sites.guide_id == r.guide_id) & ~sites.intended,
                          ['chrom', 'site_start', 'site_end', 'strand', 'spacer_pam', 'pam_class', 'mismatches',
                           'mismatch_positions', 'position_score']].groupby('pam_class', sort=False).head(5))
        display(promoter.loc[(promoter.guide_id == r.guide_id) & ~promoter.is_target & ~promoter.intended_physical,
                             ['annotation_gene', 'matrix_gene', 'chrom', 'site_start', 'pam_class', 'mismatches',
                              'mismatch_positions', 'position_score', 'signed_distance']].groupby('pam_class', sort=False).head(8))
        display(coverage.loc[coverage.guide_id == r.guide_id,
                             ['measure', 'moved', 'with_either_pam_site', 'no_either_pam_site']])
