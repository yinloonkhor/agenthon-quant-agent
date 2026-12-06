"""Apply the line edits from BASE -> THEIRS onto OURS and write OUT (a three-way merge for files where both sides only
add or extend lines, e.g. two copies of a skill file edited in parallel). Line endings are kept byte for byte; it
stops with a message if a changed line's anchor is not found in OURS.

Usage: python tools/merge_lines.py BASE OURS THEIRS OUT
"""
import difflib
import sys


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    base, ours, theirs = (open(p, encoding="utf-8", newline="").read().splitlines(keepends=True) for p in sys.argv[1:4])
    result = list(ours)
    for tag, i1, i2, j1, j2 in reversed(difflib.SequenceMatcher(None, base, theirs, autojunk=False).get_opcodes()):
        if tag == "equal":
            continue
        new = theirs[j1:j2]
        if tag in ("replace", "delete"):
            old = base[i1:i2]
            for k in range(len(result) - len(old) + 1):
                if result[k:k + len(old)] == old:
                    result[k:k + len(old)] = new
                    break
            else:
                sys.exit(f"anchor not found for {tag} at base line {i1 + 1}: {old[0][:80]!r}")
        else:  # insert after base line i1 - 1
            anchor = base[i1 - 1] if i1 else None
            if anchor is not None and anchor not in result:
                sys.exit(f"insert anchor not found at base line {i1}: {anchor!r}")
            k = result.index(anchor) + 1 if anchor is not None else 0
            result[k:k] = new
    open(sys.argv[4], "w", encoding="utf-8", newline="").write("".join(result))
    print("ok", sys.argv[4], len(ours), "->", len(result))


if __name__ == "__main__":
    main()
