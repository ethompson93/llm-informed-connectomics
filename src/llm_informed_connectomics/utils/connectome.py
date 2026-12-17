"""Convert saved LLM results (one json file per region pair) into connectome matrices."""

import json
from pathlib import Path

import numpy as np

from llm_informed_connectomics.utils.utils import get_region_pairs, reformat_names


def load_pair_result(json_dir, pair) -> dict | None:
    """
    Load the saved result for one region pair.

    Results are saved as "<region1>_<region2>.json" (see save_result_to_json), in
    either order depending on whether the run was reversed, so both are tried.
    The file name must match exactly: matching on parts of names would let e.g.
    "frontal" pick up the file for "superiorfrontal".

    Returns the result as a dict, or None if the file is missing or the result
    is null.
    """
    json_dir = Path(json_dir)
    region1, region2 = reformat_names(pair)
    for name in (f"{region1}_{region2}.json", f"{region2}_{region1}.json"):
        path = json_dir / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            # results are usually saved as a json string inside the json file
            if isinstance(data, str):
                data = json.loads(data)
            return data
    print(f"{pair} missing json file")
    return None


def jsons_to_binary_connectome(json_dir, region_list) -> None:
    """
    Read the json files in a directory and convert the results into a connectome prior matrix,
    with rows and columns ordered according to the region list.
    jsons must contain field "connection", which gives connectome edge weights.
    Pairs with a null result or no "connection" field are set to NaN.
    """
    all_region_pairs = get_region_pairs(region_list)
    N = len(region_list)

    # read the results in from the json files and convert to connectome
    C = np.zeros((N, N))
    for p in all_region_pairs:
        connectome_index = (region_list.index(p[0]), region_list.index(p[1]))
        data = load_pair_result(json_dir, p)
        if data is None:
            # missing file (already reported) or null result
            C[connectome_index] = np.nan
        elif "connection" in data:
            C[connectome_index] = data["connection"] + 0
        else:
            print(f"{p} has no 'connection' field")
            C[connectome_index] = np.nan

    np.save(f"{json_dir}/connectome.npy", C)


def jsons_to_probabilistic_connectome(json_dir, region_list) -> None:
    """
    Read the json files in a directory and convert the results into a connectome prior matrix,
    with rows and columns ordered according to the region list.
    jsons must contain field "true_prob", which gives the probability of a connection.
    The true_prob field is used to weight the connectome edges.
    Pairs with a null result or no "true_prob" field are set to NaN.
    """
    all_region_pairs = get_region_pairs(region_list)
    N = len(region_list)

    # read the results in from the json files and convert to connectome
    C = np.zeros((N, N))
    for p in all_region_pairs:
        connectome_index = (region_list.index(p[0]), region_list.index(p[1]))
        data = load_pair_result(json_dir, p)
        if data is None:
            C[connectome_index] = np.nan
        elif "true_prob" in data:
            C[connectome_index] = data["true_prob"]
        else:
            print(f"{p} has no 'true_prob' field")
            C[connectome_index] = np.nan

    np.save(f"{json_dir}/connectome.npy", C)
