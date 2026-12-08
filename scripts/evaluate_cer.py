"""Measure normalized character error rate against a human transcript.

Usage: python scripts/evaluate_cer.py reference.txt baseline.txt candidate.txt
Use plain text exports with speaker labels disabled, not Markdown or timestamp files.
"""
import argparse
import json
from pathlib import Path
import unicodedata


def normalize(text: str) -> str:
    from opencc import OpenCC
    text = OpenCC("s2twp").convert(unicodedata.normalize("NFKC", text)).casefold()
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def distance(a: str, b: str) -> int:
    # Linear memory; quadratic time. Use short, manually verified excerpts.
    if len(b) > len(a):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("hypotheses", type=Path, nargs="+")
    args = parser.parse_args()
    ref = normalize(args.reference.read_text(encoding="utf-8-sig"))
    if not ref:
        parser.error("Reference is empty after normalization.")
    results = []
    for path in args.hypotheses:
        hyp = normalize(path.read_text(encoding="utf-8-sig"))
        edits = distance(ref, hyp)
        results.append({"file": str(path), "reference_chars": len(ref), "edit_distance": edits,
                        "cer": edits / len(ref)})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
