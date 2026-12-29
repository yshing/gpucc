#!/usr/bin/env python3
"""
Static recursion checker for bundled Apple Metal (.metal) shaders.
Metal SILENTLY MISCOMPILES recursive device functions at runtime on Apple Silicon!
This script parses all function definitions and call sites in each .metal file,
runs iterative Tarjan SCC detection, and fails with exit code 1 if ANY direct or
mutual recursion cycle exists.
"""
import re
import sys

KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "return",
    "sizeof", "alignof", "static_assert", "decltype", "typedef", "struct",
    "union", "enum", "class", "namespace", "using", "template", "typename",
    "const", "constexpr", "volatile", "inline", "static", "extern", "kernel",
    "vertex", "fragment", "device", "thread", "threadgroup", "constant",
    "metal", "as_type", "static_cast", "reinterpret_cast", "const_cast",
    "threadgroup_barrier", "simd_ballot", "simd_shuffle", "simd_any", "simd_all",
    "atomic_fetch_add_explicit", "atomic_fetch_sub_explicit",
    "atomic_fetch_or_explicit", "atomic_fetch_and_explicit",
    "atomic_fetch_xor_explicit", "atomic_fetch_max_explicit",
    "atomic_fetch_min_explicit", "atomic_exchange_explicit",
    "atomic_compare_exchange_weak_explicit",
    "atomic_compare_exchange_strong_explicit",
    "atomic_load_explicit", "atomic_store_explicit", "atomic_thread_fence",
    "popcount", "clz", "ctz", "fma", "select", "min", "max", "clamp",
    "uint", "int", "float", "bool", "char", "uchar", "short", "ushort",
    "ulong", "long", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint2", "uint3", "uint4",
    "int2", "int3", "int4", "uchar4", "float4", "size_t",
}


def strip_comments_and_strings(src: str) -> str:
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            i += 2
            while i < n and src[i] != '\n':
                i += 1
            out.append(' ')
        elif c == '/' and i + 1 < n and src[i + 1] == '*':
            i += 2
            while i + 1 < n and not (src[i] == '*' and src[i + 1] == '/'):
                if src[i] == '\n':
                    out.append('\n')
                i += 1
            i += 2
            out.append(' ')
        elif c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    if src[i] == '\n':
                        out.append('\n')
                    i += 1
            out.append(' ')
        elif c == '#' and (i == 0 or src[i - 1] == '\n'):
            while i < n and src[i] != '\n':
                if src[i] == '\\' and i + 1 < n and src[i + 1] == '\n':
                    out.append('\n')
                    i += 2
                else:
                    i += 1
            out.append('\n')
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching(text, open_idx, open_ch, close_ch):
    depth = 1
    i = open_idx + 1
    n = len(text)
    while i < n and depth > 0:
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
        i += 1
    return i - 1 if depth == 0 else -1


def extract_functions(clean_src: str):
    """
    Returns dict: name -> list of (line_no, body_str)
    Handles both free functions and struct member methods (note: groups overloads/same-name
    methods conservatively by name, which is safe; if two distinct structs share a benign
    helper name that triggers a false positive, qualify it).
    """
    funcs = {}
    i = 0
    n = len(clean_src)
    # Match: <ident> ( ... ) [const] [[[attr]]] {
    # Skip control statements and constructors inside initializer lists
    while i < n:
        brace_idx = clean_src.find('{', i)
        if brace_idx == -1:
            break
        # Look backwards from brace_idx for ')'
        j = brace_idx - 1
        while j >= 0 and clean_src[j].isspace():
            j -= 1
        # Skip optional [[...]] attribute before '{'
        while j >= 1 and clean_src[j] == ']':
            # Find matching '['
            k = j - 1
            bd = 1
            while k >= 0 and bd > 0:
                if clean_src[k] == ']': bd += 1
                elif clean_src[k] == '[': bd -= 1
                k -= 1
            j = k
            while j >= 0 and clean_src[j].isspace():
                j -= 1
        # Skip optional 'const' / 'noexcept' / 'override'
        changed = True
        while changed:
            changed = False
            for kw in ("const", "noexcept", "override"):
                if j + 1 >= len(kw) and clean_src[j - len(kw) + 1:j + 1] == kw:
                    prev = clean_src[j - len(kw)] if j - len(kw) >= 0 else ' '
                    if not (prev.isalnum() or prev == '_'):
                        j -= len(kw)
                        while j >= 0 and clean_src[j].isspace():
                            j -= 1
                        changed = True

        # Check if this is a function header (ends with ')')
        if j >= 0 and clean_src[j] == ')':
            # Walk back to matching '('
            depth = 1
            k = j - 1
            while k >= 0 and depth > 0:
                if clean_src[k] == ')': depth += 1
                elif clean_src[k] == '(': depth -= 1
                k -= 1
            open_p = k + 1
            if open_p > 0:
                # Look before '(' for function identifier
                m = open_p - 1
                while m >= 0 and clean_src[m].isspace():
                    m -= 1
                # Skip template args on fn name if any
                if m >= 0 and clean_src[m] == '>':
                    td = 1; m -= 1
                    while m >= 0 and td > 0:
                        if clean_src[m] == '>': td += 1
                        elif clean_src[m] == '<': td -= 1
                        m -= 1
                    while m >= 0 and clean_src[m].isspace():
                        m -= 1
                end_nm = m + 1
                while m >= 0 and (clean_src[m].isalnum() or clean_src[m] == '_'):
                    m -= 1
                name = clean_src[m + 1:end_nm]
                # Ensure not a keyword, macro, or constructor initializer ': foo(x) {'
                if name and name not in KEYWORDS and name[0].isalpha() or (name and name[0] == '_'):
                    if name not in KEYWORDS:
                        # Check character before name isn't '.' or '->' or ':' (constructor init list)
                        b = m
                        while b >= 0 and clean_src[b].isspace():
                            b -= 1
                        prev_ch = clean_src[b] if b >= 0 else ';'
                        # Skip if this is a C++ control statement or assignment or return
                        if prev_ch not in (',', '=', '!', '?', ':', '(', '[', '+', '-', '*', '/', '|', '&', '^', '%', '<', '>'):
                            end_brace = find_matching(clean_src, brace_idx, '{', '}')
                            if end_brace != -1:
                                # Ignore struct/class/enum definitions
                                body = clean_src[brace_idx + 1:end_brace]
                                lineno = clean_src.count('\n', 0, brace_idx) + 1
                                # Verify it looks like a function (not `if (x) {` already filtered, and not a `for`)
                                # Also check there's a return type or `kernel` or constructor before name
                                prefix_start = max(0, m - 80)
                                prefix = clean_src[prefix_start:m + 1].strip()
                                if prefix and not prefix.endswith(('return', 'else', 'do', 'case', 'delete', 'new')):
                                    # Check for `operator`
                                    funcs.setdefault(name, []).append((lineno, body))
        i = brace_idx + 1
    return funcs


CALL_RE = re.compile(r'(?<![\w.])([A-Za-z_]\w*)\s*(?:<[^>;()]*>)?\s*\(')
METHOD_CALL_RE = re.compile(r'(?:\.|->)\s*([A-Za-z_]\w*)\s*\(')


def check_file(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    clean = strip_comments_and_strings(raw)
    funcs = extract_functions(clean)
    names = set(funcs.keys())

    # Build call graph
    cg = {u: set() for u in names}
    # To avoid false positives from template/struct member collisions with the same name
    # as unrelated helpers, ignore calls preceded by `::` to std/metal
    for u, entries in funcs.items():
        for _, body in entries:
            for m in CALL_RE.finditer(body):
                v = m.group(1)
                if v in names and v not in KEYWORDS:
                    # Exclude declaration-like hits (e.g. `foo(int x)` inside body impossible in MSL except cast)
                    cg[u].add(v)
            for m in METHOD_CALL_RE.finditer(body):
                v = m.group(1)
                if v in names and v not in KEYWORDS:
                    cg[u].add(v)

    # Iterative Tarjan SCC
    index_counter = 0
    indices = {}
    lowlink = {}
    on_stack = set()
    stack = []
    cycles = []

    for root in sorted(names):
        if root in indices:
            continue
        call_stack = [(root, iter(sorted(cg[root])))]
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        stack.append(root)
        on_stack.add(root)
        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, iter(sorted(cg[w]))))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    scc = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc.append(w)
                        if w == v:
                            break
                    if len(scc) > 1 or v in cg[v]:
                        cycles.append(sorted(scc))
    return cycles


def main():
    if len(sys.argv) < 2:
        print("Usage: check_no_recursion.py <file1.metal> [file2.metal ...]", file=sys.stderr)
        sys.exit(2)
    failed = False
    for path in sys.argv[1:]:
        cycles = check_file(path)
        if cycles:
            failed = True
            print(f"[RECURSION DETECTED] {path}:", file=sys.stderr)
            for c in cycles:
                kind = "DIRECT" if len(c) == 1 else "MUTUAL"
                print(f"  {kind} cycle ({len(c)}): {', '.join(c)}", file=sys.stderr)
        else:
            print(f"[OK] {path}: 0 recursion cycles")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
