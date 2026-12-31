"""The side files that the released programs read must be part of the repository, not only of one folder on one machine."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_side_files_are_not_ignored():
    files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "crossdate" / "release").rglob("*.npz")]
    assert "crossdate/release/paper_end.npz" in files and "crossdate/release/vote/split_all.npz" in files
    if (ROOT / ".git").exists():
        ignored = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=ROOT, capture_output=True, text=True).stdout.split()
        assert not ignored
