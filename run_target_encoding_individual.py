"""Run individual target encoding for each selected categorical variable."""
import sys
from benchmark import main

sys.argv[1:1] = ["--encoding", "target_encoding_individual"]
main()
