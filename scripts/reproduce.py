"""Verify the versioned package and reproduce its essential reported results."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import platform
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from proselector.reproduction import reproduce_distance, reproduce_order
from proselector import __version__


def integrity():
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = ROOT/'RELEASE_MANIFEST.json'
    if manifest.exists():
        declared = json.loads(manifest.read_text())['files']
        for name, digest in declared.items():
            path = (ROOT/name).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != digest:
                raise ValueError(f'Release integrity check failed: {name}')
        return {'manifest_files': len(declared)}
    entries = json.loads((ROOT/'results/export_provenance.json').read_text())['files']
    for item in entries:
        path = (ROOT/item['file']).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != item['sha256']:
            raise ValueError(f'Export integrity check failed: {item["file"]}')
    return {'exported_files': len(entries)}


def main():
    if not __debug__:
        raise RuntimeError('Do not run scientific verification with Python -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Optional JSON report; use outputs/ or an external path')
    args = parser.parse_args()
    start = time.monotonic()
    result = {'status': 'passed', 'version': __version__, 'python': platform.python_version(), 'integrity': integrity()}
    print('Reconstructing full36 selections, paired intervals, reuse and library omissions...', flush=True)
    result['order'] = reproduce_order(ROOT)
    print('Checking combined-seed distance and direct-predictor results...', flush=True)
    result['distance'] = reproduce_distance(ROOT)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        runpy.run_path(str(ROOT/'scripts/check_gb1.py'), run_name='__main__')
        runpy.run_path(str(ROOT/'scripts/check_results.py'), run_name='__main__')
    result['primary_seed_contrasts'] = 4032
    result['igps_and_trpb_saved_result_checks'] = 'passed'
    result['seconds'] = time.monotonic()-start
    result['scope'] = ('Full36 selection from saved scores and measurements; conditional paired-parent bootstrap; '
                       'distance reconstruction from saved parent outcomes; supporting result checks. '
                       'No neural retraining, fresh inference or independent assay replication.')
    if args.report:
        destination = args.report.resolve()
        if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT/'outputs'):
            raise ValueError('Write the report under outputs/ or outside the package')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
