# Sources and scope

The study adapts [Lauffer et al. (2026)](https://proceedings.mlr.press/v306/lauffer26a.html). Retail questions were adapted for synthetic records. The agent sees the public documents and visible database. Grader answers and hidden states are separate.

Training used [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). Inference uses the [MLX 4-bit conversion](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit). See [Apache 2.0](APACHE-2.0.txt). The evaluation environment uses [SQLGlot 27.28.1](https://pypi.org/project/sqlglot/27.28.1/).

Stage one consists of 128 synthetic retail tasks and verified tool trajectories adapted from 80 [Spider](https://yale-lily.github.io/spider) questions (Yu et al., 2018) and 48 [BIRD](https://bird-bench.github.io/) questions (Li et al., 2023, [training data](https://huggingface.co/datasets/birdsql/bird23-train-filtered)). The benchmark-derived portions are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include output instructions, tool calls, execution feedback, tokenization and loss masks. The local restoration step uses a [pinned Spider archive](https://huggingface.co/datasets/HAL-9001/spider-databases/tree/4a01bbac6520cd35b216db9e1724e5e1ada60aa4). It checks the two database hashes before querying them.

Stage two uses the same 42 questions in each arm. The Drive archive supplies the second-stage inputs and adapters. The original expert collection service and raw company logs are excluded.
