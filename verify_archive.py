"""Check package integrity using the frozen SHA-256 manifest."""
from pathlib import Path
import hashlib
root = Path(__file__).resolve().parent
for line in (root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    digest, name = line.split('  ', 1)
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f'Checksum mismatch: {name}')
print('All package checksums passed.')
