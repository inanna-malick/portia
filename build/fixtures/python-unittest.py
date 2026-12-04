"""Run a Buck-owned unittest module list, optionally selecting test IDs."""

import argparse
import glob
import os
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filter", nargs="?")
    parser.add_argument("--exact", action="store_true")
    if "--" not in sys.argv[2:]:
        parser.error("expected Buck-owned modules followed by --")
    separator = sys.argv.index("--")
    modules = sys.argv[1:separator]
    args = parser.parse_args(sys.argv[separator + 1:])
    if args.filter == "" or (args.exact and args.filter is None):
        parser.error("a nonempty filter is required for case selection")

    # Preserve the repository-root imports of python -m unittest.
    sys.path[0] = os.getcwd()
    loader = unittest.TestLoader()
    if args.filter is not None:
        pattern = glob.escape(args.filter)
        loader.testNamePatterns = [pattern if args.exact else f"*{pattern}*"]
    suite = loader.loadTestsFromNames(modules)
    if args.filter is not None and suite.countTestCases() == 0:
        parser.error(f"no cases match {args.filter!r} in this suite")
    return not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    sys.exit(main())
