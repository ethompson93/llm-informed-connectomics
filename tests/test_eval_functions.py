"""Tests for evaluating LLM answers against known connected and unconnected pairs."""

import json

import pandas as pd
import pytest

from llm_informed_connectomics.evaluation.eval_functions import (
    evaluate,
    get_accuracy,
    get_eval_stats,
    get_fn,
    get_fp,
)
from llm_informed_connectomics.utils.utils import save_result_to_json


def save(results_dir, pair, result) -> None:
    """Save a result the way the pipeline does: a json string inside a json file."""
    save_result_to_json(json.dumps(result), pair, results_dir)


def make_pairs(*pairs: tuple[str, str]) -> pd.DataFrame:
    """Build an evaluation set in the same format as the csv files in evals/."""
    return pd.DataFrame(pairs, columns=["region1", "region2"])


def test_evaluate_connected(tmp_path) -> None:
    """For connected pairs, True is correct and False is incorrect."""
    save(tmp_path, ("a", "b"), {"connection": True, "true_prob": 0.8})
    save(tmp_path, ("d", "c"), {"connection": False, "true_prob": 0.3})  # reversed
    pairs = make_pairs(("a", "b"), ("c", "d"))

    df, score = evaluate(tmp_path, pairs, connected=True, probabilistic=True)

    assert list(df["eval"]) == ["correct", "incorrect"]
    assert list(df["prob"]) == [0.8, 0.3]
    assert score == 0.5


def test_evaluate_unconnected(tmp_path) -> None:
    """For unconnected pairs, False and "don't know" are correct."""
    save(tmp_path, ("a", "b"), {"connection": False})
    save(tmp_path, ("a", "c"), {"connection": "don't know"})
    save(tmp_path, ("b", "c"), {"connection": True})
    pairs = make_pairs(("a", "b"), ("a", "c"), ("b", "c"))

    df, score = evaluate(tmp_path, pairs, connected=False)

    assert list(df["eval"]) == ["correct", "correct", "incorrect"]
    assert score == pytest.approx(2 / 3)


def test_evaluate_reasoning(tmp_path) -> None:
    """With reasoning=True, the model's reasoning is kept."""
    save(tmp_path, ("a", "b"), {"connection": True, "reasoning": "because"})
    df, _ = evaluate(tmp_path, make_pairs(("a", "b")), reasoning=True)
    assert df.loc[0, "reasoning"] == "because"


def test_rates() -> None:
    """Accuracy and error rates are fractions of all evaluated pairs."""
    df = pd.DataFrame(
        {
            "connected": [True, True, False, False],
            "eval": ["correct", "incorrect", "incorrect", "correct"],
        }
    )
    assert get_accuracy(df) == 0.5
    assert get_fp(df) == 0.25
    assert get_fn(df) == 0.25


def test_get_eval_stats(tmp_path) -> None:
    """Results from both sets are combined and labelled TP, TN, FP or FN."""
    connected_dir = tmp_path / "connected"
    unconnected_dir = tmp_path / "unconnected"
    connected_dir.mkdir()
    unconnected_dir.mkdir()

    save(connected_dir, ("a", "b"), {"connection": True, "true_prob": 0.9})
    save(connected_dir, ("a", "c"), {"connection": False, "true_prob": 0.4})
    save(unconnected_dir, ("b", "c"), {"connection": False, "true_prob": 0.1})
    save(unconnected_dir, ("b", "d"), {"connection": True, "true_prob": 0.7})

    df, runs, (fp, fn) = get_eval_stats(
        [connected_dir],
        [unconnected_dir],
        make_pairs(("a", "b"), ("a", "c")),
        make_pairs(("b", "c"), ("b", "d")),
    )

    assert runs == 1
    assert list(df["error type"]) == ["TP", "FN", "TN", "FP"]
    assert fp[0] == 0.25
    assert fn[0] == 0.25


def test_get_eval_stats_mismatched_runs(tmp_path) -> None:
    """Connected and unconnected results need the same number of runs."""
    with pytest.raises(ValueError, match="same number"):
        get_eval_stats([tmp_path, tmp_path], [tmp_path], make_pairs(), make_pairs())
