# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Give an OpenVINO IR INT8 weights, in place: ``python gr00t_int8.py model.xml``.

Runs inside the ``nncf`` environment, as a script: the export worker's environment has no NNCF.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def compress(xml: Path) -> None:
    """Replace the IR at *xml* with one whose weights are symmetric INT8."""
    import nncf
    import openvino as ov

    model = nncf.compress_weights(ov.Core().read_model(xml), mode=nncf.CompressWeightsMode.INT8_SYM)
    # OpenVINO still reads the original weights while it saves, so write beside them first.
    with tempfile.TemporaryDirectory(dir=xml.parent) as directory:
        compressed = Path(directory) / xml.name
        ov.save_model(model, compressed)
        for suffix in (".bin", ".xml"):
            compressed.with_suffix(suffix).replace(xml.with_suffix(suffix))


if __name__ == "__main__":
    compress(Path(sys.argv[1]))
