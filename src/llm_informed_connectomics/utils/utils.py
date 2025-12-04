"""Utility functions for LLM informed connectomics project."""

import json
from collections.abc import Generator
from pathlib import Path

import numpy as np
from bct.utils import threshold_proportional
from jsonschema import validate
from jsonschema.exceptions import ValidationError


def reformat_names(region_pair) -> list:
    """Filter unwanted characters from region names"""
    region_pair = [region.replace("/", "-") for region in region_pair]
    return [region.replace(" ", "") for region in region_pair]


def save_result_to_json(res, region_pair, results_dir) -> None:
    """Saves output to a json file."""
    region_pair = reformat_names(region_pair)
    filename = f"{results_dir}/{region_pair[0]}_{region_pair[1]}.json"
    path = Path(filename)
    with path.open("w") as f:
        json.dump(res, f)


def get_region_pairs(region_list) -> list:
    """
    Finds all the unique pairs of regions in a list.
    Returns the pairs as a list of tuples.
    """
    pairs = []
    for i, region in enumerate(region_list):
        for j, region_ in enumerate(region_list):
            if j > i:
                pairs.append((region, region_))
    return pairs


def get_pairs_from_eval(data_frame) -> list:
    """Gets the required list-of-tuples format for region pairs from a dataframe"""
    N = len(data_frame)
    return [
        (data_frame.iloc[i]["region1"], data_frame.iloc[i]["region2"]) for i in range(N)
    ]


def batch_list(input_list, batch_size) -> Generator:
    """Yield successive batches of batch_size from input_list."""
    for i in range(0, len(input_list), batch_size):
        yield input_list[i : i + batch_size]


def is_valid_json_output(json_str, schema) -> bool:
    """Check if the json is valid according the schema."""
    # Load the string into a Python dictionary
    data = json.loads(json_str)
    try:
        # Validate the data against the schema
        validate(instance=data, schema=schema)
    except ValidationError:
        return False
    else:
        return True


def pairs_from_bool_array(array, region_list) -> tuple:
    """
    Takes as input a boolean array, returns the indices of the true entries,
    and the corresponding region pairs according to the region list.
    """
    indices = np.array(np.where(np.triu(array)))
    pairs = [
        (region_list[indices[0, i]], region_list[indices[1, i]])
        for i in range(indices.shape[1])
    ]
    index_tuples = [(indices[0, i], indices[1, i]) for i in range(indices.shape[1])]
    return pairs, index_tuples


def update_message(conversation_data, index, new_content) -> None:
    """Updates the content of a message in the conversation data."""
    conversation_data["conversation"][index]["content"] = new_content


def insert_regions(conversation_data, regions, index) -> None:
    """Inserts the region names into the content of a prompt."""
    # check region length
    if len(regions) != 2:
        msg = "Regions must be a list of length 2"
        raise ValueError(msg)
    old_content = conversation_data["conversation"][index]["content"]
    new_content = old_content.format(region1=regions[0], region2=regions[1])
    update_message(conversation_data, index, new_content)


def insert_region(conversation_data, region: str, index) -> None:
    """Inserts the region name into the content of a prompt."""
    old_content = conversation_data["conversation"][index]["content"]
    new_content = old_content.format(region=region)
    update_message(conversation_data, index, new_content)


def get_unconnected_pairs(connectome, region_list, thr_abs=None, thr_prop=None) -> list:
    """
    Returns the unconnected region pairs in the connectome.
    Can be used to check for false negatives.
    """
    # set diagonal to nan so not included
    connectome = np.copy(connectome)
    np.fill_diagonal(connectome, np.nan)

    # throw an error if both thr_abs and thr_prop are set
    if thr_abs is not None and thr_prop is not None:
        msg = "can only use one type of threshold"
        raise ValueError(msg)

    # thr_abs is an absolute threshold,
    # ie. thresholding below a minimum number of streamlines
    # anything below thr_abs is assumed "unconnected"
    if thr_abs is not None:
        pairs, _ = pairs_from_bool_array(connectome < thr_abs, region_list)
        return pairs

    # thr_prop is a proportional threshold,
    # ie. assuming lowest 10% of connections are unconnected
    # if thr_prop = 0.1, returns the pairs in the lowest 10% of connectivity weights
    if thr_prop is not None:
        p = 1 - thr_prop
        thresholded_mat = threshold_proportional(connectome, p)
        np.fill_diagonal(thresholded_mat, np.nan)
        pairs, _ = pairs_from_bool_array(thresholded_mat == 0, region_list)
        return pairs

    # if no threshold is given, just return pairs with zero entries
    pairs, _ = pairs_from_bool_array(connectome == 0, region_list)
    return pairs
