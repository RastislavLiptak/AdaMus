"""AdaMus: real-time control of generated music by focus detected in EEG."""

import logging
import os

# The Fourier transforms of scipy (ducc0) keep a pool of threads, which they stop before every
# fork and start again after it; a thread that misses the call to stop never ends, and the fork
# waits for it forever. A pool of spawned processes forks once for each of them, so a training
# hung now and then. The transforms here run in the thread that asks for them: the pool is left
# without threads. Read at the first transform of a process, and inherited by its children.
os.environ["DUCC0_NUM_THREADS"] = "1"

logging.getLogger(__name__).addHandler(logging.NullHandler())
