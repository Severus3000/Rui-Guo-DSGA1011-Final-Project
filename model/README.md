# Evaluation

Install the [Drive assets](../README.md#install-data-and-weights-for-further-checks) first. Run the following commands from the repository root with Python 3.12 and Docker Desktop running. The MySQL container uses synthetic data and has no external network.

## Set up the evaluation environment

Create the environment once. Keep it active for both checks.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install sqlglot==27.28.1
```

## Recheck SQL without a model

```sh
docker pull mysql@sha256:f90d1aeb92a5c7b3a4178a3052d8bc27b1f52a811aacb27b619c10b778b9f281
python model/rescore.py --split test
python model/rescore.py --split dev
```

Each command checks two saved outcomes and verifies the paired starts in that split. Add `--all` to each command to regrade the 840 test and 1,050 development outcomes. Identical SQL for one question is graded once. Missing submissions count as failures. The grader compares ordered results against the expected answer on all three database states. The additional six-state analysis uses archived checks in [audit.py](../audit.py) and [verify.py](../verify.py).

## Generate new SQL

Use an Apple Silicon Mac. The pinned MLX base model requires a separate download of about 6 GB. Keep Docker running.

```sh
python -m pip install -r model/requirements.txt
hf download mlx-community/Qwen3.5-9B-4bit --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53 --local-dir model/base
python model/evaluate.py --base model/base --out runs/quick
cat runs/quick/comparison.json
```

The default OEC example uses seed 73000. T04 passed and T21 failed in the report run. A failed answer is a valid outcome. Fresh generations may vary. Use a new output directory for each run or add `--resume` to continue an interrupted run.

```sh
python model/evaluate.py --base model/base --split dev --arm mixed --seed 163000 --all --out runs/dev-mixed
python model/evaluate.py --base model/base --split test --arm oec_matched --correct --out runs/paired
```

The three main arms are `full`, `oec_matched` and `mixed`. The auxiliary `stage1` baseline has test references only at 73000, 83000 and 93000. The paired panel reuses nine incorrect starts from the main runs. The `--correct` option runs the five development or four test alternatives and verifies the initial prompt hashes. Only the original pass/fail verdict is compared for these alternatives.

## Run both splits and summarize

```sh
PAIRED=1 bash model/run_all.sh model/base runs/experiment
python model/summarize.py runs/experiment --paired
```

This runs 1,890 main episodes and 270 correct starts. Omit both `PAIRED=1` and `--paired` to skip Table 4. The summary writes CSVs inside the run folder and keeps archived outcomes separate. Tables 1 and 5 always describe the fixed training set.

To evaluate newly trained adapters, copy the [converted](../training/README.md) directory to the Mac. Set `ADAPTERS=/path/to/mlx` before the batch command using a new output directory, or add `--adapter /path/to/mlx/full --arm full` to a single run.

The [MySQL runtime](runtime/) uses the schemas and error policy in this repository. The agent sees public documents and tool feedback from state A. Grading uses all three states.
