"""Archive a clean committed checkout, then verify the extracted code/data."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='1.0.0')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable), help='Interpreter with CPU reproduction dependencies')
    args = parser.parse_args()
    if git('status', '--porcelain').strip():
        raise RuntimeError('Commit the reviewed changes before building a release')
    if not args.version.replace('.', '').isdigit():
        raise ValueError('Use a numeric dotted release version')
    if f'version = "{args.version}"' not in (ROOT/'pyproject.toml').read_text():
        raise ValueError('Package and release versions differ')
    commit = git('rev-parse', 'HEAD').decode().strip()
    timestamp = int(git('show', '-s', '--format=%ct', 'HEAD'))
    stamp = datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).timetuple()[:6]
    files = [Path(p.decode()) for p in git('ls-files', '-z').split(b'\0') if p]
    entries = {}
    for name in files:
        path = ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f'Unexpected archive path: {name}')
        if name.match('weights/gb1/*.pt'):
            with path.open('rb') as stream:
                if stream.read(42).startswith(b'version https://git-lfs.github.com/spec/'):
                    raise ValueError(f'Run git lfs pull before packaging {name}')
        entries[name.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'version': args.version, 'commit': commit, 'files': entries,
                'scope': 'Essential code/data and saved-score reproduction; excludes manuscript and external pretrained backbone.'}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = f'ProSelector-v{args.version}-code-data'
    archive = output/(stem+'.zip')
    if archive.exists():
        raise FileExistsError(archive)
    prefix = f'ProSelector-v{args.version}/'
    with tempfile.TemporaryDirectory(prefix='proselector-release-') as temporary:
        temp = Path(temporary)
        candidate = temp/archive.name
        with zipfile.ZipFile(candidate, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name in sorted(entries):
                info = zipfile.ZipInfo(prefix+name, date_time=stamp)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                z.writestr(info, (ROOT/name).read_bytes())
            info = zipfile.ZipInfo(prefix+'RELEASE_MANIFEST.json', date_time=stamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, json.dumps(manifest, indent=2)+'\n')
        with zipfile.ZipFile(candidate) as z:
            z.extractall(temp/'extracted')
        checkout = temp/'extracted'/prefix
        report_path = temp/'verification.json'
        # Preserve a virtual environment's interpreter symlink. Resolving it
        # would silently select the base interpreter and its dependencies.
        subprocess.run([str(args.python.absolute()), '-B', 'scripts/reproduce.py', '--report', str(report_path)],
                       cwd=checkout, check=True)
        report = json.loads(report_path.read_text())
        if report['status'] != 'passed':
            raise RuntimeError('Extracted reproduction failed')
        # Read every extracted payload again after running the code.
        for name, digest in entries.items():
            if hashlib.sha256((checkout/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'Reproduction changed a released file: {name}')
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        report.update(version=args.version, commit=commit, archive_sha256=digest,
                      archive_bytes=candidate.stat().st_size, payload_files=len(entries),
                      extracted_reproduction='passed')
        archive.write_bytes(candidate.read_bytes())
        (output/(stem+'.verification.json')).write_text(json.dumps(report, indent=2)+'\n')
        (output/(stem+'.zip.sha256')).write_text(f'{digest}  {archive.name}\n')
    print(f'Verified release: {archive}')


if __name__ == '__main__':
    main()
