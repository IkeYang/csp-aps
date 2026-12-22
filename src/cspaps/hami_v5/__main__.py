"""Choose an isolated dataset before any module resolves V3/V4 paths."""
from pathlib import Path
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--synthetic",action="store_true")
    parser.add_argument("--state",type=Path)
    options, _ = parser.parse_known_args()
    if options.synthetic and "--help" not in sys.argv and "-h" not in sys.argv:
        from .synthetic import DAY, ensure, environment
        state = (options.state or Path("results/hami_v5/demo-runtime")).resolve()
        root = state/"synthetic-input"
        ensure(root)
        os.environ.update(environment(root))
        if options.state is None:
            sys.argv.extend(["--state",str(state)])
        if not any(x == "--day" or x.startswith("--day=") for x in sys.argv):
            sys.argv.extend(["--day", DAY])
    from .server import main as serve
    serve()


if __name__ == "__main__":
    main()
