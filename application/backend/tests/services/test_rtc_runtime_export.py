# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock, patch

import pytest

from schemas.runtime_session import ExecutionConfig
from services.rtc_runtime_launcher import build_runtime
from services.runtime_export import policy_source_fragment, rtc_launcher_source, runtime_export_readme


def test_rtc_recipe_selects_runtime_execution_and_queue():
    source = policy_source_fragment(
        export_dir="./exports/openvino",
        backend="openvino",
        device="CPU",
        execution=ExecutionConfig(mode="rtc", execution_horizon=2),
        chunk_size=4,
    )
    args = source["init_args"]
    assert args["execution"]["class_path"] == "physicalai.runtime.RTCExecution"
    assert args["action_queue"]["class_path"] == "physicalai.runtime.RTCActionQueue"
    assert args["execution"]["init_args"]["chunk_size"] == 4
    document = {"init_args": {"robot": {"init_args": {"name": "test"}}, "action_source": source}}
    assert "run_rtc.py" in runtime_export_readme(document, unresolved=[])
    assert "runtime_session" not in rtc_launcher_source()


def test_runtime_recipe_rejects_horizon_larger_than_half_chunk():
    with pytest.raises(ValueError, match="half"):
        policy_source_fragment(
            export_dir="./exports/openvino",
            backend="openvino",
            device="CPU",
            execution=ExecutionConfig(mode="rtc", execution_horizon=3),
            chunk_size=4,
        )


def test_standalone_launcher_shares_one_tracker_between_model_and_executor():
    document = {
        "init_args": {
            "action_source": policy_source_fragment(
                export_dir="./exports/openvino",
                backend="openvino",
                device="CPU",
                execution=ExecutionConfig(mode="rtc", execution_horizon=2),
                chunk_size=4,
            )
        }
    }
    tracker = MagicMock()
    with (
        patch("services.rtc_runtime_launcher.RTCLatencyTracker", return_value=tracker),
        patch("services.rtc_runtime_launcher.InferenceModel") as model,
        patch("services.rtc_runtime_launcher.RTCExecution") as execution,
        patch("services.rtc_runtime_launcher.PolicySource"),
        patch("services.rtc_runtime_launcher.RobotRuntime"),
    ):
        build_runtime(document)
    assert model.call_args.kwargs["callbacks"] == [tracker]
    assert execution.call_args.kwargs["latency_tracker"] is tracker
