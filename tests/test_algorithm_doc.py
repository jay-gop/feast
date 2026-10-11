"""Documentation sync check for docs/algorithm.rst.

The algorithm page labels each step ([S1], [H4], [U7], ...) and the
driver marks the code carrying out each step with a comment carrying
the same label. This test compares the two label sets.

A failure here does NOT indicate a bug in the solver. It means the
documentation of the algorithm is out of date with the code (or a
step-label comment is missing from the code).
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "algorithm.rst"
CODE = [ROOT / "src" / "feast" / "driver.py"]

LABEL = re.compile(r"\[([A-Z])(\d+)\]")
# a range such as "**[R1]**–**[R6]**" or "[H1]–[H6]"
RANGE = re.compile(r"\[([A-Z])(\d+)\]\**\s*[–-]\s*\**\[\1(\d+)\]")


def _labels(text: str) -> set[str]:
    found = {f"{a}{n}" for a, n in LABEL.findall(text)}
    for a, lo, hi in RANGE.findall(text):
        found |= {f"{a}{k}" for k in range(int(lo), int(hi) + 1)}
    return found


def _code_labels() -> dict[str, set[str]]:
    out = {}
    for path in CODE:
        comments = "\n".join(
            line.split("#", 1)[1]
            for line in path.read_text().splitlines()
            if line.lstrip().startswith("#")
        )
        out[path.relative_to(ROOT).as_posix()] = _labels(comments)
    return out


def test_algorithm_doc_matches_code_labels():
    doc = _labels(DOC.read_text())
    per_file = _code_labels()
    code = set().union(*per_file.values())
    only_doc = sorted(doc - code)
    only_code = sorted(code - doc)
    assert not only_doc and not only_code, (
        "\n\nDOCUMENTATION OUT OF SYNC -- this is not a solver bug.\n"
        "The step labels in docs/algorithm.rst and the '# [X#]' step "
        "comments in "
        + ", ".join(per_file)
        + " no longer match.\n"
        f"  Labels only in docs/algorithm.rst: {only_doc or 'none'}\n"
        f"  Labels only in code comments:      {only_code or 'none'}\n"
        "If the algorithm changed, update docs/algorithm.rst to describe "
        "the new step and label the code with a matching comment. If only "
        "a comment moved or was deleted, restore it.\n"
    )
