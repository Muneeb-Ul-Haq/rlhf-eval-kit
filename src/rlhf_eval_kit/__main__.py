"""Allow ``python -m rlhf_eval_kit``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
