"""Run all years and targets with categorical predictors dropped."""
import sys
from benchmark import main

sys.argv[1:1] = ["--encoding", "no_encoding"]
main()
