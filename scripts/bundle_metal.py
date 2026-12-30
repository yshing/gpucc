#!/usr/bin/env python3
"""
Expands local #include "..." directives in Metal shaders into a single
self-contained .metal source file (since newLibraryWithSource: has no FS).
Leaves #include <...> untouched and respects #pragma once.
"""
import argparse
import os
import re
import sys

INC_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"\s*$')
PRAGMA_ONCE_RE = re.compile(r'^\s*#\s*pragma\s+once\s*$')


def resolve_include(name, cur_dir, inc_dirs):
    cand = os.path.join(cur_dir, name)
    if os.path.isfile(cand):
        return os.path.realpath(cand)
    for d in inc_dirs:
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return os.path.realpath(cand)
    raise FileNotFoundError(f"Cannot resolve #include \"{name}\" from {cur_dir} (dirs={inc_dirs})")


def expand_file(path, inc_dirs, seen_once, out_lines, emit_line_directives=True):
    rpath = os.path.realpath(path)
    cur_dir = os.path.dirname(rpath)
    with open(rpath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if emit_line_directives:
        out_lines.append(f'#line 1 "{os.path.basename(rpath)}"\n')

    for lineno, line in enumerate(lines, 1):
        if PRAGMA_ONCE_RE.match(line):
            if rpath in seen_once:
                return
            seen_once.add(rpath)
            if emit_line_directives:
                out_lines.append("\n")
            continue
        m = INC_RE.match(line)
        if m:
            inc_path = resolve_include(m.group(1), cur_dir, inc_dirs)
            if inc_path in seen_once:
                out_lines.append("\n")
                continue
            expand_file(inc_path, inc_dirs, seen_once, out_lines, emit_line_directives)
            if emit_line_directives:
                out_lines.append(f'#line {lineno + 1} "{os.path.basename(rpath)}"\n')
        else:
            out_lines.append(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("-I", action="append", default=[], dest="inc_dirs")
    ap.add_argument("--no-line", action="store_true")
    args = ap.parse_args()

    out_lines = []
    seen_once = set()
    expand_file(args.input, args.inc_dirs, seen_once, out_lines, not args.no_line)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.writelines(out_lines)


if __name__ == "__main__":
    main()
