"""Export a merged V2 scenario as one self-contained JSON file.

The V2 loader accepts YAML and JSON because JSON is a subset of YAML.  This
tool resolves ``extends`` chains and writes the merged object, so an external
system can consume and edit one JSON file without the YAML parent.

Example:
    py tools/export_scenario_json.py configs/deck_v2_4ac.yaml \
        output/v2/deck_v2_4ac_scenario.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deck_rl_v2.scenario import _load_yaml_with_inheritance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="V2 scenario YAML or JSON")
    parser.add_argument("target", help="output JSON path")
    args = parser.parse_args()

    raw = _load_yaml_with_inheritance(Path(args.source))
    target = Path(args.target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"{target} ({len(raw)} top-level fields)")


if __name__ == "__main__":
    main()
