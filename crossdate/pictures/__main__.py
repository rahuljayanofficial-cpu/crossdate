"""python -m crossdate.pictures cut|flat|outer|places ...    (each with --help)"""
from __future__ import annotations

import argparse
import importlib

COMMANDS = {
    "places": "choose places by a rule: the outer part of every fifth line that people marked",
    "cut": "a slice through the wall of the scroll with the turns of two unrollings on the same crop",
    "flat": "a place laid flat, 30 x 30 mm, read from the scan along two unrollings",
    "outer": "the outer half as one strip: on a sheet, between two sheets, or can't be told",
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m crossdate.pictures", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Pictures of two unrollings side by side.\n\n" + "\n".join(f"  {k:8}{v}" for k, v in COMMANDS.items()))
    p.add_argument("command", choices=list(COMMANDS), help="followed by its own arguments; `cut --help` lists them")
    p.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    importlib.import_module(f"{__package__}.{a.command}").main(a.rest)


if __name__ == "__main__":
    main()
