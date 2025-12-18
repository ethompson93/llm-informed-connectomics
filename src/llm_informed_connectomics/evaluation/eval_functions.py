"""Functions to evaluate LLM results against ground truth connectivity data from an atlas."""

import json

import numpy as np
import pandas as pd


def get_accuracy(df) -> float:
    """Calculate the accuracy, number of correct evaluations over total evaluations."""
    return len(df[df["eval"] == "correct"]) / len(df)


def get_fp(df) -> float:
    """Calculate the false positive rate."""
    N = len(df)
    return ((~df["connected"]) & (df["eval"] == "incorrect")).sum() / N


def get_fn(df) -> float:
    """Calculate the false negative rate."""
    N = len(df)
    return ((df["connected"]) & (df["eval"] == "incorrect")).sum() / N


def load_jsons(results_dir, pairs) -> list:
    """
    Loads the json results for each region pair from the results directory.

    Parameters
                 results_dir (path): path to the directory where the json files are stored
                 pairs (dataframe) : pandas dataframe with two columns denoting region pairs
    Returns
                 all_jsons (list) : list of json data for each region pair

    """
    N = len(pairs)
    all_jsons = []
    pairs = pairs.copy()
    pairs = pairs[["region1", "region2"]]
    for i in range(N):
        region1 = pairs.iloc[i, 0]
        region2 = pairs.iloc[i, 1]

        json_file_path = results_dir / f"{region1}_{region2}.json"
        if not json_file_path.is_file():
            json_file_path = results_dir / f"{region2}_{region1}.json"

        if json_file_path.is_file():
            with json_file_path.open(encoding="UTF-8") as file:
                json_string = file.read()
            try:
                data = json.loads(json.loads(json_string))
            except TypeError:
                data = json.loads(json_string)

        data["pair"] = [region1, region2]
        all_jsons.append(data)

    return all_jsons


def evaluate(
    results_dir, pairs, *, connected=True, probabilistic=False, reasoning=False
) -> tuple:
    """
    Evaluates the LLM results compared to an evaluation set.

    Parameters
                 results_dir (path): path to the directory where the json files are stored
                 pairs (dataframe) : pandas dataframe with two columns denoting region pairs
                 connected (boolean) : whether or not the pairs in the eval are connected
                 debug (boolean) : outputs the LLM reasoning for pairs that it gets wrong

    Returns
                 pairs (dataframe) : original dataframe with new "eval" column to say whether
                                     the LLM classified the pair correctly
                 score (float) : proportion of pairs correctly classified

    """
    # to do - add checks to see if results correspond to correct parcellation
    N = len(pairs)
    pairs = pairs.copy()
    pairs = pairs[["region1", "region2"]]
    for i in range(N):
        region1 = pairs.iloc[i, 0]
        region2 = pairs.iloc[i, 1]

        json_file_path = results_dir / f"{region1}_{region2}.json"
        if not json_file_path.is_file():
            json_file_path = results_dir / f"{region2}_{region1}.json"

        if json_file_path.is_file():
            with json_file_path.open(encoding="UTF-8") as file:
                json_string = file.read()
            try:
                data = json.loads(json.loads(json_string))
            except TypeError:
                data = json.loads(json_string)

            if (
                ("true" in str(data["connection"]).lower() and connected)
                or ("false" in str(data["connection"]).lower() and not connected)
                or ("don't know" in str(data["connection"]).lower() and not connected)
            ):
                pairs.loc[i, "eval"] = "correct"
            else:
                pairs.loc[i, "eval"] = "incorrect"

            if probabilistic:
                pairs.loc[i, "prob"] = data["true_prob"]

            if reasoning:
                pairs.loc[i, "reasoning"] = data["reasoning"]

        else:
            print("results file does not exist")

    score = (pairs["eval"] == "correct").sum() / N
    return pairs, score


def get_eval_stats(
    connected_files,
    non_connected_files,
    top_connections,
    non_connections,
    verbose=False,
) -> tuple:
    """Evaluate LLM results against ground truth connectivity data."""
    df = pd.DataFrame()
    if len(connected_files) != len(non_connected_files):
        error = "should have same number of results directories for connections and non-connections"
        raise ValueError(error)
    runs = len(connected_files)

    for run in range(runs):
        df_top, _score_top = evaluate(
            results_dir=connected_files[run],
            pairs=top_connections,
            connected=True,
            probabilistic=True,
            reasoning=False,
        )
        df_top["connected"] = True
        df_top["run"] = run
        df = pd.concat((df, df_top))

        df_non, _score_non = evaluate(
            results_dir=non_connected_files[run],
            pairs=non_connections,
            connected=False,
            probabilistic=True,
            reasoning=False,
        )
        df_non["connected"] = False
        df_non["run"] = run
        df = pd.concat((df, df_non))

    accuracies = df.groupby("run").apply(get_accuracy)
    FP = df.groupby("run").apply(get_fp)
    FN = df.groupby("run").apply(get_fn)

    if verbose:
        print(
            f"accuracy = {round(accuracies.mean(), 3)} +/- {round(accuracies.std(), 3)}"
        )
        print(f"FP = {round(FP.mean(), 3)} +/- {round(FP.std(), 3)}")
        print(f"FN = {round(FN.mean(), 3)} +/- {round(FN.std(), 3)}")

    error_rates = [FP, FN]

    df["error type"] = np.where(
        (df["connected"]) & (df["eval"] == "correct"),
        "TP",
        np.where(
            (~df["connected"]) & (df["eval"] == "correct"),
            "TN",
            np.where(
                (~df["connected"]) & (df["eval"] == "incorrect"),
                "FP",
                np.where(
                    (df["connected"]) & (df["eval"] == "incorrect"),
                    "FN",
                    "Undefined",
                ),
            ),
        ),
    )
    return df, runs, error_rates


def consistent_incorrect(df) -> pd.DataFrame:
    """Identify region pairs where the majority vote was consistently incorrect."""
    majority_vote = df.groupby(["region1", "region2"])["eval"].agg(
        lambda x: x.mode().iloc[0]
    )

    # Merging majority vote back to the original dataframe
    df_merged = pd.merge(
        df, majority_vote, on=["region1", "region2"], suffixes=("", "_majority")
    )

    # Filtering rows where majority vote is consistently incorrect
    incorrect_pairs = df_merged[
        (df_merged["eval"] != "correct") & (df_merged["eval_majority"] != "correct")
    ]

    # Extracting unique region pairs
    incorrect_region_pairs = incorrect_pairs[
        ["region1", "region2", "connected"]
    ].drop_duplicates()

    print("Region pairs where majority vote was consistently incorrect:")
    return incorrect_region_pairs


def get_eval_stats_noprob(
    connected_files,
    non_connected_files,
    top_connections,
    non_connections,
    verbose=False,
) -> tuple:
    """Evaluate LLM results against ground truth connectivity data without probabilistic outputs."""
    df = pd.DataFrame()
    if len(connected_files) != len(non_connected_files):
        error = "should have same number of results directories for connections and non-connections"
        raise ValueError(error)
    runs = len(connected_files)

    for run in range(runs):
        df_top, _score_top = evaluate(
            results_dir=connected_files[run],
            pairs=top_connections,
            connected=True,
            probabilistic=False,
            reasoning=False,
        )
        df_top["connected"] = True
        df_top["run"] = run
        df = pd.concat((df, df_top))

        df_non, _score_non = evaluate(
            results_dir=non_connected_files[run],
            pairs=non_connections,
            connected=False,
            probabilistic=False,
            reasoning=False,
        )
        df_non["connected"] = False
        df_non["run"] = run
        df = pd.concat((df, df_non))

    accuracies = df.groupby("run").apply(get_accuracy)
    FP = df.groupby("run").apply(get_fp)
    FN = df.groupby("run").apply(get_fn)

    if verbose:
        print(
            f"accuracy = {round(accuracies.mean(), 3)} +/- {round(accuracies.std(), 3)}"
        )
        print(f"FP = {round(FP.mean(), 3)} +/- {round(FP.std(), 3)}")
        print(f"FN = {round(FN.mean(), 3)} +/- {round(FN.std(), 3)}")

    error_rates = [FP, FN]

    df["error type"] = np.where(
        (df["connected"]) & (df["eval"] == "correct"),
        "TP",
        np.where(
            (~df["connected"]) & (df["eval"] == "correct"),
            "TN",
            np.where(
                (~df["connected"]) & (df["eval"] == "incorrect"),
                "FP",
                np.where(
                    (df["connected"]) & (df["eval"] == "incorrect"),
                    "FN",
                    "Undefined",
                ),
            ),
        ),
    )
    return df, runs, error_rates
