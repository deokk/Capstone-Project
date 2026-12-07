import pytest

from artifact_metadata import require_compatible_metadata, write_metadata


def test_metadata_round_trip(tmp_path):
    path = tmp_path / "metadata.json"
    written = write_metadata(path, "test_stage")
    loaded = require_compatible_metadata(path, "test_stage")
    assert loaded["config_signature"] == written["config_signature"]


def test_metadata_rejects_wrong_stage(tmp_path):
    path = tmp_path / "metadata.json"
    write_metadata(path, "first_stage")
    with pytest.raises(ValueError, match="Expected stage"):
        require_compatible_metadata(path, "second_stage")

