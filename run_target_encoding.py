"""Run all years and targets with leakage-safe target encoding."""
import sys
from benchmark import main

sys.argv[1:1] = ["--encoding", "target_encoding"]
main()
