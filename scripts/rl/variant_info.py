#!/usr/bin/env python
"""Print one reward-config field of an RL variant (configs/rl.yaml), e.g. for shell scripts:
  python scripts/rl/variant_info.py medtrace credit   ->  segment
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twi.config import CONFIG_DIR, load_yaml  # noqa: E402
from twi.rl.reward import RewardConfig, reward_config_for_variant  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("field", choices=RewardConfig.__dataclass_fields__)
    args = parser.parse_args()
    rl = load_yaml(Path(os.environ.get("TWI_CONFIG_DIR") or CONFIG_DIR) / "rl.yaml")
    try:
        config = reward_config_for_variant(rl, args.variant)
    except ValueError as error:
        parser.error(str(error))
    print(getattr(config, args.field))


if __name__ == "__main__":
    main()
