"""The folder of a run. Every step writes one file there, and what is done isn't done again.

`made.json` keeps a key for every file: its settings, the files it was read from, and the keys of the steps before it. A step whose key is still the same
is left as it is. If a setting or an input has changed, the step is done anew, and so is everything that rests on it. Runs that differ only in later steps
can share the first ones: what another folder has under the same key is taken over from there, and a step that was cut off there goes on here. Steps with a
number, such as other_1 and other_2, are found under any number. A folder can also be carried to another machine and goes on there, because files are told
apart by what is in them, not by their place.

The program itself is not in the key. Whoever has changed it names the first step that has to be made anew.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ENDS = 1 << 16                                                 # so many bytes of a file are looked at, at its beginning and at its end


class Folder:
    def __init__(self, path, share=(), anew=None, out=print):
        """share: the folders of other runs. anew: this step and all that follow are made anew, whatever is there already"""
        self.path, self.anew, self.out, self.since, self.passed = Path(path), anew, out, time.time(), set()
        self.others = [Folder(f) for f in share if Path(f, "made.json").exists()]
        self.path.mkdir(parents=True, exist_ok=True)
        self.keys = json.loads(self._made.read_text("utf-8")) if self._made.exists() else {}

    @property
    def _made(self) -> Path:
        return self.path / "made.json"

    def __getitem__(self, name: str) -> Path:
        return self.path / f"{name}.npz"

    def part(self, name: str) -> Path:
        """Where the step `name` keeps what it has so far, to go on from it"""
        return self[f"{name}.part"]

    def _has(self, name: str, key: str) -> bool:
        return self.keys.get(name) == key and self[name].exists()

    def say(self, text) -> None:
        line = f"[{time.time() - self.since:7.0f} s] {text}"
        self.out(line, flush=True)
        with open(self.path / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%d %b %H:%M:%S')} {line}\n")

    def step(self, name: str, make, after=(), files=(), **settings) -> Path:
        """The file of the step `name`. make(path) writes it, unless it is there already. after: names of the steps it rests on. files: what it reads
        beside them. settings: everything else that it depends on"""
        rests_on = settings, [self.keys[k] for k in after], [_name(f) for f in files]
        key, path, begun = _key(name, *rests_on), self[name], f"{name}.part"
        if self.anew and f"{name}_".startswith(f"{self.anew}_"):                    # solution_1 is a part of the solution
            self._note({k: None for k in self.keys if k not in self.passed})
            self.others, self.anew = [], None
        self.passed.add(name)
        if self._has(name, key):
            self.say(f"{path.name} is there already")
            return path
        done = next((f[k] for f in (*self.others, self) for k in f.keys if _word(k) == _word(name) and f._has(k, _key(k, *rests_on))), None)
        cut_off = next((f for f in self.others if f._has(begun, key)), None)
        if not done and cut_off and not self._has(begun, key):
            shutil.copyfile(cut_off.part(name), self.part(name))
            self.say(f"{path.name} goes on from what {cut_off.path} has of it")
        self._note({name: None, begun: key})                   # until the new file is there, no key vouches for the old one
        new = path.with_suffix(".new.npz")
        if done:
            new.unlink(missing_ok=True)
            _link(done, new)
            self.say(f"{path.name} is taken over from {done.parent if done.name == path.name else done}")
        else:
            since = time.time()
            make(new)
            self.say(f"{path.name} is made: {time.time() - since:,.0f} s, {new.stat().st_size / 1e6:,.0f} MB on disk{_memory()}")
        os.replace(new, path)
        self.part(name).unlink(missing_ok=True)
        self._note({name: key, begun: None})
        return path

    def _note(self, keys: dict) -> None:
        """New keys for some names; None takes the name out"""
        self.keys = {k: v for k, v in (self.keys | keys).items() if v is not None}
        new = self.path / "made.new.json"                      # a run that ends in the middle of this line still leaves a whole file
        new.write_text(json.dumps(self.keys, indent=1), "utf-8")
        os.replace(new, self._made)


def _key(name: str, *rests_on) -> str:
    return hashlib.sha256(json.dumps([name, *rests_on], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _word(name: str) -> str:
    """The name of a step without its number"""
    return name.rstrip("0123456789")


def _memory() -> str:
    """The most memory that this process has held at any time until now; nothing where the system keeps no such figure (Windows)"""
    try:
        import resource
    except ImportError:
        return ""
    most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return f", {most / 1e9:.1f} GB of memory at most so far"


def _link(old: Path, new: Path) -> None:
    """The same file under a second name, or a copy where the disk can't do that"""
    try:
        os.link(old, new)
    except OSError:
        shutil.copyfile(old, new)


def _name(path) -> list:
    """What tells one file from another: its name, its size and a checksum of its ends. The inputs are short texts, or zip files like .npz and .ckpt, which
    end with the checksums of all their parts. So nothing in them can change unseen"""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        ends = f.read(ENDS)
        f.seek(max(size - ENDS, 0))
        ends += f.read(ENDS)
    return [Path(path).name, size, hashlib.sha256(ends).hexdigest()[:16]]
