"""Validate source distribution, example configurations and a synthetic heat run."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    for line in (ROOT / 'SOURCE_SHA256SUMS.txt').read_text().splitlines():
        expected, name = line.split('  ', 1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Checksum mismatch: {name}')
    for folder in ('examples', 'examples_rc2'):
        for path in sorted((ROOT / folder).glob('*.json')):
            if 'engine' in json.loads(path.read_text()):
                run('-m', 'cryogeolab.project', 'validate', str(path))
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / 'column_heat'
        run('-m', 'cryogeolab.project', 'run', 'examples/column_heat.json', '--out', str(out))
        summary = json.loads((out / 'summary.json').read_text())
        if summary['engine'] != 'heat1d' or summary['version'] != '1.0.0':
            raise RuntimeError('Unexpected project engine or version')
        for name in ('summary.json', 'metrics.csv', 'fields.csv', 'ledger.csv'):
            if not (out / name).is_file():
                raise RuntimeError(f'Missing output: {name}')
    print('Source checksums, example validation and synthetic heat run passed.')


if __name__ == '__main__':
    main()
