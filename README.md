# llm_informed_connectomics

[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Tests status][tests-badge]][tests-link]
[![Linting status][linting-badge]][linting-link]
[![Documentation status][documentation-badge]][documentation-link]
[![License][license-badge]](./LICENSE.md)

<!-- prettier-ignore-start -->
[tests-badge]:              https://github.com/ethompson93/llm-informed-connectomics/actions/workflows/tests.yml/badge.svg
[tests-link]:               https://github.com/ethompson93/llm-informed-connectomics/actions/workflows/tests.yml
[linting-badge]:            https://github.com/ethompson93/llm-informed-connectomics/actions/workflows/linting.yml/badge.svg
[linting-link]:             https://github.com/ethompson93/llm-informed-connectomics/actions/workflows/linting.yml
[documentation-badge]:      https://github.com/ethompson93/llm-informed-connectomics/actions/workflows/docs.yml/badge.svg
[documentation-link]:       https://github.com/ethompson93/llm-informed-connectomics/actions/workflows/docs.yml
[license-badge]:            https://img.shields.io/badge/License-MIT-yellow.svg
<!-- prettier-ignore-end -->

Code for generating connectome priors with large language models (LLMs),
accompanying the preprint
[Connectomics Informed by Large Language Models](https://arxiv.org/abs/2511.05383) (currently under review).

This project is developed using a template from
[Centre for Advanced Research Computing](https://ucl.ac.uk/arc), University
College London.

## About

Tractography suffers from a sensitivity-specificity tradeoff.
Neuroanatomy knowledge is commonly used to guide tractography when mapping individual bundles, but this is tricky to replicate for connectomics where there are thousands of potential region pairs to consider. LLMs provide a route to generate connectome priors automatically, using the knowledge of white matter connectivity they have learned from scientific literature.

In this project we use LLMs to
generate quantitative connectivity priors: for each pair of brain regions in a
parcellation, the LLM is queried whether the two regions are structurally connected.
The results are saved in a json format, and used to generate a quantitative connectome prior.

This codebase can:

- query OpenAI, Anthropic or Groq models, using one of three prompting
  strategies (`minimal_prompt`, `reasoning_prompt` or
  `chain_of_thought_prompt`);
- evaluate the LLM's answers against a reference set of connected and
  unconnected region pairs drawn from the ORG tractography atlas, for the
  Desikan-Killiany-Tourville (DKT) and HCP-MMP parcellations;
- generate priors for every region pair in a parcellation.

### Repository structure

```text
evals/                      Evaluation sets (DKT, HCP_MMP)
parcellations/              Parcellation region lists
src/llm_informed_connectomics/
├── api/                    API clients for OpenAI, Anthropic and Groq
├── core/                   Config (prompts, model settings) and Processor (runs queries)
├── evaluation/             Accuracy and error-rate calculations
├── prompts/                Prompt templates (JSON)
├── scripts/                Entry-point scripts (run_eval.py, generate_connectome_priors.py)
└── utils/                  Helper functions
```

## Getting Started

### Prerequisites

<!-- Any tools or versions of languages needed to run code. For example specific Python or Node versions. Minimum hardware requirements also go here. -->

`llm-informed-connectomics` requires Python 3.10&ndash;3.13.

You will also need an API key for the LLM provider you want to use, set as an
environment variable:

```sh
export OPENAI_API_KEY=...      # for OpenAI models
export ANTHROPIC_API_KEY=...   # for Anthropic models
export GROQ_API_KEY=...        # for models served by Groq
```

Connection probabilities (`true_prob`) are calculated from token
log-probabilities, which only the OpenAI API returns. With Anthropic or Groq
models you get yes/no answers only.

### Installation

<!-- How to build or install the application. -->

We recommend installing in a project specific virtual environment created using
a environment management tool such as
[Conda](https://docs.conda.io/projects/conda/en/stable/). To install the latest
development version of `llm-informed-connectomics` using `pip` in the currently active
environment run

```sh
pip install git+https://github.com/ethompson93/llm-informed-connectomics.git
```

Alternatively create a local clone of the repository with

```sh
git clone https://github.com/ethompson93/llm-informed-connectomics.git
```

and then install in editable mode by running

```sh
pip install -e .
```

### Usage

The scripts in `src/llm_informed_connectomics/scripts/` are the main entry
points. Choose the prompt type, parcellation, API and model with command-line
options, for example:

```sh
python src/llm_informed_connectomics/scripts/run_eval.py \
    --parcellation HCP_MMP --model gpt-4.1 --prompt-type reasoning_prompt
```

Both scripts accept:

| Option              | Default                                  | Description                                                          |
| ------------------- | ---------------------------------------- | -------------------------------------------------------------------- |
| `--parcellation`    | `DKT` (eval), `test_labels` (connectome) | Evaluation set in `evals/`, or parcellation CSV in `parcellations/`  |
| `--api-type`        | `OpenaiAPI`                              | `OpenaiAPI`, `AnthropicAPI` or `GroqAPI`                             |
| `--model`           | `gpt-4o`                                 | Model name to query                                                  |
| `--temperature`     | `0`                                      | Sampling temperature (ignored for Anthropic, which uses its default) |
| `--prompt-type`     | `minimal_prompt`                         | `minimal_prompt`, `reasoning_prompt` or `chain_of_thought_prompt`    |
| `--prompt-filename` | none                                     | JSON file of custom prompts, used instead of the built-in ones.      |
| `--results-dir`     | `results/eval` or `results/connectome`   | Root folder for results                                              |

`run_eval.py` also takes `--regions-reversed`, to ask about each region pair
in reverse order. Run either script with `--help` to see every option.

#### Evaluating an LLM against the reference set

To evaluate performance we generated sets of 50 connected and 50 unconnected region pairs from the [ORG tractography atlas](https://dmri.slicer.org/atlases/).

```sh
python src/llm_informed_connectomics/scripts/run_eval.py
```

This queries the LLM for every region pair in `evals/<parcellation>/` and
prints the accuracy. The LLM's answers, the settings used and an
`evaluation_results.csv` summary are saved to
`results/eval/<parcellation>/<prompt_type>/<model>/<timestamp>/`.

#### Generating connectome priors

```sh
python src/llm_informed_connectomics/scripts/generate_connectome_priors.py --parcellation DesikanKilliany
```

This queries the LLM for every pair of regions in a parcellation, once with
each region order, and saves the resultant connectome priors to
`results/connectome/<parcellation>/<prompt_type>/<model>/`.

#### Using the package in your own code

```python
import asyncio
from pathlib import Path

from llm_informed_connectomics.core.config import Config
from llm_informed_connectomics.core.processor import Processor

config = Config(
    api_type="OpenaiAPI",
    model="gpt-4o",
    temperature=0,
    prompt_type="minimal_prompt",
    results_path="results/eval/DKT/minimal_prompt",
)
processor = Processor(config)
asyncio.run(processor.run_evaluation(Path("evals/DKT"), "my_run"))
```

To use your own prompts, pass the path to a JSON file in the same format as
those in `src/llm_informed_connectomics/prompts/` as `prompt_filename`.

#### Model availability

Some of the models used in the manuscript are now retired.
Models we have tested that are compatible with the codebase as of December 2026: `gpt-4.1`, `gpt-4o`, `gpt-5.1-2025-11-13`, `claude-sonnet-4-6`, `claude-opus-4-8`, `claude-opus-5`.

We are working to make the code compatible with newer models through the API, and open-weight models run locally. Watch this space!

#### Uncertainty prompt variants

Each prompt type also has an uncertainty prompt variant (UPV), in the files
ending `_UPV.json` in `src/llm_informed_connectomics/prompts/`. These use the
same conversation as the standard prompt, but tell the model to answer False
if it doesn't know. To use one, keep the matching `--prompt-type` and pass the
file with `--prompt-filename`, for example:

```sh
python src/llm_informed_connectomics/scripts/run_eval.py \
    --prompt-type reasoning_prompt \
    --prompt-filename src/llm_informed_connectomics/prompts/reasoning_prompt_UPV.json
```

## Citation

If you use this code, please cite:

```bibtex
@misc{thompson2025connectomics,
  title         = {Connectomics Informed by Large Language Models},
  author        = {Thompson, Elinor and He, Tiantian and Schroder, Anna and
                   Abdulaal, Ahmed and Sargood, Alec and Soskic, Sonja and
                   Tregidgo, Henry F. J. and Alexander, Daniel C.},
  year          = {2025},
  eprint        = {2511.05383},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2511.05383},
  url           = {https://arxiv.org/abs/2511.05383}
}
```

## Acknowledgements

This work was funded by Wellcome Trust, and supported by compute credits from a Cohere For AI Research Grant and the OpenAI Researcher Access Program.
