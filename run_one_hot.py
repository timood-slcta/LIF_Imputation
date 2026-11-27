"""Run all years and targets with one-hot encoding."""
import sys
from benchmark import main

sys.argv[1:1] = ["--encoding", "one_hot"]
main()
