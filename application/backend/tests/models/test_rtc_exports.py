# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Smoke-test the Runtime #497 contract used by RTC-capable Studio exports."""

import json

import numpy as np
import pytest


def test_rtc_graph_accepts_ordinary_prediction_with_runtime_defaults(tmp_path):
    import openvino as ov
    import openvino.opset13 as ops
    from physicalai.inference import InferenceModel

    if not hasattr(InferenceModel, "rtc_inputs"):
        pytest.skip("Requires Runtime #497; validate with the temporary integration until it is merged")
    parameters = [
        ops.parameter([1, 2], np.float32, name="state"),
        ops.parameter([1, 4, 2], np.float32, name="prev_chunk_left_over"),
        ops.parameter([], np.int64, name="inference_delay"),
        ops.parameter([], np.float32, name="max_guidance_weight"),
        ops.parameter([], np.int64, name="execution_horizon"),
    ]
    for parameter in parameters:
        parameter.output(0).set_names({parameter.get_friendly_name()})
    state, previous, delay, weight, horizon = parameters
    results = [
        ops.result(ops.add(state, ops.multiply(previous, weight))),
        ops.result(ops.add(delay, ops.constant(np.int64(0)))),
        ops.result(ops.add(horizon, ops.constant(np.int64(0)))),
    ]
    for result, name in zip(results, ["action", "delay_out", "horizon_out"], strict=True):
        result.output(0).set_names({name})
    ov.save_model(ov.Model(results, parameters, "rtc"), tmp_path / "model.xml")
    shapes = [[2], [4, 2], [], [], []]
    dtypes = ["float32", "float32", "int64", "float32", "int64"]
    features = [
        {
            "class_path": "physicalai.inference.data.features.InferenceFeature",
            "init_args": {
                "name": parameter.get_friendly_name(),
                "shape": shape,
                "dtype": dtype,
                "ftype": "STATE" if index == 0 else "COMMON",
            },
        }
        for index, (parameter, shape, dtype) in enumerate(zip(parameters, shapes, dtypes, strict=True))
    ]
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "policy_package",
                "version": "1.0",
                "policy": {"name": "toy"},
                "model": {
                    "artifacts": {"openvino": "model.xml"},
                    "input_features": features,
                    "runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
                },
            }
        )
    )
    with InferenceModel(tmp_path, backend="openvino", device="CPU") as model:
        ordinary = model({"state": np.array([[0.25, 0.5]], dtype=np.float32)})
        explicit = model(
            {
                "state": np.array([[0.25, 0.5]], dtype=np.float32),
                "prev_chunk_left_over": np.zeros((1, 4, 2), dtype=np.float32),
                "inference_delay": np.int64(0),
                "execution_horizon": np.int64(1),
                "max_guidance_weight": np.float32(1e-8),
            }
        )
    np.testing.assert_array_equal(ordinary["action"], explicit["action"])
