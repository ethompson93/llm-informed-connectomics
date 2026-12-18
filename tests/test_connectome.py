"""Tests for turning saved per-pair results into connectome matrices."""

import json

import numpy as np
import pytest

from llm_informed_connectomics.utils.connectome import (
    jsons_to_binary_connectome,
    jsons_to_probabilistic_connectome,
    load_pair_result,
)
from llm_informed_connectomics.utils.utils import get_region_pairs, save_result_to_json


def save(results_dir, pair, result) -> None:
    """Save a result the way the pipeline does: a json string inside a json file."""
    save_result_to_json(json.dumps(result), pair, results_dir)


def test_get_region_pairs() -> None:
    """Each unordered pair appears once, in region-list order."""
    assert get_region_pairs(["a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_load_pair_result_either_order(tmp_path) -> None:
    """A result saved in reversed order is still found."""
    save(tmp_path, ("b", "a"), {"connection": True})
    assert load_pair_result(tmp_path, ("a", "b")) == {"connection": True}


def test_load_pair_result_plain_json(tmp_path) -> None:
    """A result saved as plain json (not a json string) is also read."""
    (tmp_path / "a_b.json").write_text(json.dumps({"connection": False}))
    assert load_pair_result(tmp_path, ("a", "b")) == {"connection": False}


def test_load_pair_result_missing(tmp_path) -> None:
    """A missing file gives None."""
    assert load_pair_result(tmp_path, ("a", "b")) is None


def test_load_pair_result_exact_name_match(tmp_path) -> None:
    """'frontal' does not pick up the file for 'superiorfrontal'."""
    save(tmp_path, ("superiorfrontal", "insula"), {"connection": True})
    assert load_pair_result(tmp_path, ("frontal", "insula")) is None


def test_load_pair_result_reformats_names(tmp_path) -> None:
    """Spaces and slashes in region names match the saved file name."""
    pair = ("left V1/V2", "right area 4")
    save(tmp_path, pair, {"connection": True})
    assert (tmp_path / "leftV1-V2_rightarea4.json").is_file()
    assert load_pair_result(tmp_path, pair) == {"connection": True}


def test_binary_connectome(tmp_path) -> None:
    """Connections fill the upper triangle; missing and null results are NaN."""
    regions = ["a", "b", "c", "d"]
    save(tmp_path, ("a", "b"), {"connection": True})
    save(tmp_path, ("c", "a"), {"connection": False})  # reversed order
    save(tmp_path, ("a", "d"), None)  # null result
    save(tmp_path, ("b", "c"), {"true_prob": 0.4})  # no "connection" field
    save(tmp_path, ("b", "d"), {"connection": True})
    # no file is saved for c-d

    jsons_to_binary_connectome(tmp_path, regions)
    C = np.load(tmp_path / "connectome.npy")

    expected = np.array(
        [
            [0, 1, 0, np.nan],
            [0, 0, np.nan, 1],
            [0, 0, 0, np.nan],
            [0, 0, 0, 0],
        ]
    )
    np.testing.assert_array_equal(C, expected)


def test_probabilistic_connectome(tmp_path) -> None:
    """Edges are weighted by true_prob; results without it are NaN."""
    regions = ["a", "b", "c"]
    save(tmp_path, ("a", "b"), {"connection": True, "true_prob": 0.9})
    save(tmp_path, ("a", "c"), {"connection": False, "true_prob": 0.2})
    save(tmp_path, ("b", "c"), {"connection": True})

    jsons_to_probabilistic_connectome(tmp_path, regions)
    C = np.load(tmp_path / "connectome.npy")

    assert C[0, 1] == pytest.approx(0.9)
    assert C[0, 2] == pytest.approx(0.2)
    assert np.isnan(C[1, 2])
    np.testing.assert_array_equal(np.tril(C), np.zeros((3, 3)))
