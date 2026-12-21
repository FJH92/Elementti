"""Keep the original source command available for desktop and command line use."""

from elementti.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
