"""Fetch versioned public archives and verify the published input manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download_inputs(destination):
    manifest_path = Path(__file__).with_name('input_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    destination.mkdir(parents=True, exist_ok=True)
    for name, entry in manifest.items():
        path = destination / name
        if path.exists():
            if path.stat().st_size == entry['bytes'] and checksum(path) == entry['sha256']:
                print(f'Verified {name}', flush=True)
                continue
            raise ValueError(f'Existing file failed verification: {path}')
        temp = None
        try:
            with NamedTemporaryFile(dir=destination, prefix=f'.{name}.',
                                    suffix='.part', delete=False) as stream:
                temp = Path(stream.name)
                with urlopen(entry['url'], timeout=90) as remote:
                    size = 0
                    digest = hashlib.sha256()
                    while chunk := remote.read(2**20):
                        size += len(chunk)
                        if size > entry['bytes']:
                            raise ValueError(f'Download exceeded the manifest size: {name}')
                        stream.write(chunk)
                        digest.update(chunk)
            if size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
                raise ValueError(f'Download failed manifest verification: {name}')
            temp.replace(path)
            print(f'Downloaded and verified {name}', flush=True)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='Private directory for the original inputs')
    download_inputs(parser.parse_args().data)
