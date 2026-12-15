"""Download the original, public UCI CSV without changing its contents."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip'
EXPECTED_SHA256 = 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'


def verify_data(path):
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError('Dataset checksum mismatch. Restore the original CSV before reproducing results.')
    return actual


def download():
    destination = ROOT / 'data/Original dataset/online_shoppers_intention.csv'
    if destination.exists():
        verify_data(destination)
        print(f'Verified original data: {destination.name}')
        return destination
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    with ZipFile(io.BytesIO(archive)) as zipped:
        csv_bytes = zipped.read('online_shoppers_intention.csv')
    if hashlib.sha256(csv_bytes).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Downloaded dataset differs from the version used in this project.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(csv_bytes)
    metadata = {
        'source_url': URL,
        'dataset_doi': '10.24432/C5F88Q',
        'license': 'CC BY 4.0',
        'sha256': hashlib.sha256(csv_bytes).hexdigest(),
        'modifications': 'None; original CSV bytes retained.'
    }
    (ROOT / 'data/source.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Downloaded {len(csv_bytes):,} bytes from UCI.')
    return destination


if __name__ == '__main__':
    download()
