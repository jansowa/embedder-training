"""Safely unpack the user-provided FAQ transfer and verify its supplied checksums."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now


def main():
    source = ROOT / 'datasets/transfer/transfer-5070-faq-20261112.tar.gz'
    expected = '82162e87db0a08316435ee6cb5c861312599a88b89a20742a8471e4b7c434ff7'
    if digest(source) != expected:
        raise ValueError('FAQ archive checksum mismatch')
    target = ROOT / 'datasets/transfer/faq-20261112'
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            path = (target / member.name).resolve()
            if not path.is_relative_to(target.resolve()) or member.issym() or member.islnk():
                raise ValueError('Unsafe transfer member: ' + member.name)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as incoming, path.open('wb') as out:
                        shutil.copyfileobj(incoming, out)
            else:
                raise ValueError('Unsupported transfer member')
    subprocess.run(['/usr/bin/sha256sum', '-c', 'SHA256SUMS'], cwd=target, check=True)
    rows_path = target / 'rows/webfaq-kd-v1-60k-mined.jsonl'
    count = 0
    with rows_path.open() as handle:
        first = None
        for line in handle:
            row = json.loads(line)
            first = first or row
            count += 1
    if count != 60000:
        raise ValueError('Expected exactly 60000 FAQ rows')
    record = {'time': now(), 'archive': str(source), 'archive_sha256': expected,
              'target': str(target), 'rows': count, 'rows_sha256': digest(rows_path),
              'first_row_keys': list(first), 'checksum_check': 'sha256sum -c SHA256SUMS passed'}
    save_json(EXP / 'results/data/faq-transfer-verified-20261113.json', record)
    print(json.dumps(record, indent=2), flush=True)
    print(json.dumps(first, ensure_ascii=False)[:5500], flush=True)


if __name__ == '__main__':
    main()
