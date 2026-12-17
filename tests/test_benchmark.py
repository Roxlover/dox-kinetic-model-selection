import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "benchmark"))
from twin import seed_of


def test_twin_seed_is_stable_across_processes():
    """Per-curve seeds must not depend on Python's salted hash()."""
    code = ("import sys; sys.path.insert(0, r'%s'); from twin import seed_of; print(seed_of('Bao2025', '1'))"
            % (ROOT / "scripts" / "benchmark"))
    other = int(subprocess.check_output([sys.executable, "-c", code]).decode().strip())
    assert other == seed_of("Bao2025", "1")
    assert seed_of("Bao2025", "1") != seed_of("Bao2025", "2")
