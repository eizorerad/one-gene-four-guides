"""Acquire the authorized KO file, verify published MD5, and export it once."""
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ogfg.io import load_yaml
from ogfg.run_record import RunRecord, write_json


def main():
    config = 'config/modality_transfer_v1.yml'
    spec = load_yaml(ROOT / config)
    sources = [config, spec['protocol'], spec['decision'], 'scripts/17_prepare_crisprko.py',
               'scripts/01_convert_rds.R', 'src/ogfg/io.py', 'src/ogfg/manifest.py', 'src/ogfg/run_record.py']
    metadata = 'data/raw/zenodo_21282294/record.json'
    with RunRecord('crisprko_prepare_v1', [metadata, spec['gmt']], sources, spec) as run:
        raw = ROOT / spec['raw_ko']
        raw.mkdir(exist_ok=True)
        files = json.loads((ROOT / metadata).read_text())['files']
        expected = next(x for x in files if x['key'] == 'K562_Day14_CRISPRko.Rds')
        assert (expected['size'], expected['checksum']) == (541837996, 'md5:2b5ca12acf94e6f4f0e5f2a9bf59ac41')
        downloads = {
            'K562_Day14_CRISPRko.Rds': 'https://zenodo.org/records/21282294/files/K562_Day14_CRISPRko.Rds?download=1',
            'K562_Day14_CRISPRko.csv': 'https://raw.githubusercontent.com/ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq/main/plot-cellcoverageperguide/CellCountsperGuide/K562_Day14_CRISPRko'}
        for name, url in downloads.items():
            dest = raw / name
            if not dest.exists():
                part = dest.with_name(dest.name + '.part')
                if part.exists():
                    raise RuntimeError(f'Inspect previous partial acquisition first: {part}')
                print(f'DOWNLOAD {name}', flush=True)
                subprocess.run(['curl', '-fSL', '--retry', '3', '--connect-timeout', '15', '--max-time', '600',
                                '-o', str(part), url], check=True, timeout=660)
                part.rename(dest)
        rds = raw / 'K562_Day14_CRISPRko.Rds'
        h = hashlib.md5()
        with rds.open('rb') as handle:
            for block in iter(lambda: handle.read(1 << 24), b''):
                h.update(block)
        assert rds.stat().st_size == expected['size'] and 'md5:' + h.hexdigest() == expected['checksum']
        for name in downloads:
            (raw / name).chmod(0o444)
        write_json(run.dir / 'acquisition.json', dict(urls=downloads, zenodo_metadata=metadata,
                   bytes=rds.stat().st_size, published_md5=expected['checksum'], observed_md5=h.hexdigest()))
        interim = ROOT / spec['interim']['CRISPRko']
        if interim.exists():
            raise RuntimeError(f'Export destination already exists; verify its provenance before reuse: {interim}')
        rscript = Path(sys.executable).parent / 'Rscript'
        command = [str(rscript), str(ROOT / 'scripts/01_convert_rds.R'), str(rds), str(interim), str(ROOT / spec['gmt'])]
        with (run.dir / 'conversion.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        print((interim / 'object_summary.txt').read_text(), flush=True)
        external = [str(p.relative_to(ROOT)) for p in [*(raw / n for n in downloads), *sorted(interim.iterdir())]]
        run.finish(dict(conversion_argv=command,
                   r_version=subprocess.check_output([str(rscript), '--version'], text=True).strip(),
                   conversion_peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss), external)


if __name__ == '__main__':
    main()
