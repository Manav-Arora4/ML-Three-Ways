"""Phase 0: data preparation is reproducible."""
import hashlib

from common.config import data_dir
from common.prepare_data import main as prepare


def _digest():
    h = hashlib.sha256()
    for f in sorted(data_dir().rglob("*.csv")):
        if not f.name.startswith("mnist"):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def test_prepare_data_is_deterministic():
    prepare([])
    first = _digest()
    prepare([])
    assert _digest() == first
