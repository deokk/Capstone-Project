import json

import pytest

from training_utils import resolve_device, runtime_details


def test_cpu_device_can_always_be_selected():
    device = resolve_device("cpu")
    assert device.type == "cpu"


def test_invalid_device_is_rejected():
    with pytest.raises(ValueError):
        resolve_device("h100")


def test_runtime_details_are_json_serializable():
    details = runtime_details(resolve_device("cpu"))
    assert details["device"] == "cpu"
    json.dumps(details)
