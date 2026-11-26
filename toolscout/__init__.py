import os
import sys

# macOS: torch and LightGBM each load their own OpenMP runtime; with both multi-threaded in one process,
# experiments segfault (exit 139) once a LambdaMART model is loaded. One OpenMP thread avoids it.
# Must be set before either library is imported. Override by exporting OMP_NUM_THREADS yourself.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
