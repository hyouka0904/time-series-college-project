"""Download the benchmark files used by the score table and the DWT/CNN matrix. Verify before replacing."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(url, path, expected, verify_only):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f'Existing file does not match the recorded SHA-256: {path}')
        return
    if verify_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    partial = path.with_name(path.name + '.part')
    with urlopen(url, timeout=120) as response, partial.open('wb') as out:
        copyfileobj(response, out, length=1024 * 1024)
    if digest(partial) != expected:
        raise ValueError(f'Checksum mismatch: {partial}')
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', action='store_true', help='include the seven pinned models')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name('replay_data.json').read_text())
    for name, expected in data['sha256'].items():
        base = ('https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/'
                if name.startswith('ETT-small/') else
                f"https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/{data['revision']}/")
        fetch(base + name, ROOT / 'dataset' / name, expected, args.verify_only)
        print('OK', name)
    if args.weights:
        models = json.loads(Path(__file__).with_name('weights.json').read_text())
        for model, meta in models.items():
            for name, expected in meta['sha256'].items():
                url = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{name}"
                path = ROOT / 'dataset/weights' / meta['repo'].split('/')[-1] / name
                fetch(url, path, expected, args.verify_only)
            print('OK', model)


if __name__ == '__main__':
    main()
