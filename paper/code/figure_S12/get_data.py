"""Download the public datasets used in this figure and attach the paper's per-cell metadata.

    python get_data.py                    # writes <repo>/data/public_h5ad/<table>.h5ad
    python get_data.py --notebook-inputs  # also writes the input files the notebooks of this folder read

See paper/code/public_data/prepare.py for details.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from public_data.prepare import notebook_inputs, prepare  # noqa: E402

DATASETS = ['rpe_lederer', 'vasa', 'aorta', 'breast_cancer']

if __name__ == "__main__":
    for name in DATASETS:
        prepare(name)
        if "--notebook-inputs" in sys.argv:
            notebook_inputs(name)
