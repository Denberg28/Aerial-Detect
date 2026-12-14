"""Allow launching via `python -m aerial_detect`."""

from aerial_detect.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
