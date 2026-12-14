# Learning from Expert Takeovers in a Retail Text-to-SQL Agent

Rui Guo · NYU DS-GA 1011 · Fall 2026

This project adapts [Lauffer et al. (2026)](https://proceedings.mlr.press/v306/lauffer26a.html) to retail text-to-SQL. The same first-stage model learns from full expert demonstrations, on-policy expert corrections (OEC), or a mixture of both.

## Check the report in one command

[Download the source ZIP](https://github.com/Severus3000/Rui-Guo-DSGA1011-Final-Project/archive/refs/heads/main.zip), extract it and run this command from the repository root with Python 3.10 or later.

```sh
python3 verify.py
```

Compare the output with [expected.txt](expected.txt). This offline check uses the Python standard library. It recomputes Tables 1–5 and four paired 95% confidence intervals from saved records. It also checks all 1,890 main verdicts against a second export. It does not run inference or execute SQL.

| Training | Dev success | Test success | Fresh test requests | Test handoffs |
|---|---:|---:|---:|---:|
| Full demonstrations | 61.1% | 44.6% | 106/200 | 19/80 |
| OEC | 68.0% | 46.1% | 109/200 | 20/80 |
| Mixed | 62.0% | 45.4% | 113/200 | 14/80 |

Each model has one checkpoint and ten inference seeds. The bootstrap resamples questions, keeping all ten seeds together. The test difference between OEC and full demonstrations was +1.43 percentage points (95% interval −7.86 to +10.71).

## Read the implementation

| Step | Entry points | Evidence |
|---|---|---|
| First-stage LoRA training | [Restore inputs](training/prepare.py) · [Train](training/stage1/train.py) | [Configuration](training/stage1/data-config.json) |
| Expert takeovers | [Select a student prefix](training/handoff.py) · [Filter demonstrations](training/select_examples.py) · [Mix](training/check_mixed.py) | [Actions](data/B_actions.csv) · [Selected trajectories](data/B94.csv) |
| Second-stage training | [Build batches and train](training/stage2/worker.py) · [Masked loss and gradients](training/shared/training.py) | [All 272 training updates across both stages](data/updates.csv) |
| Evaluation | [Convert PEFT to MLX](training/convert.py) · [Generate](model/evaluate.py) · [Agent](model/harness.py) · [Grade](model/scoring.py) | [Main outcomes](data/episodes.csv) · [Paired outcomes](data/A540.csv) |
| Analysis | [Tables and bootstrap](tables.py) · [Additional database audit](audit.py) | [Expected output](expected.txt) |

## Install data and weights for further checks

[Download the experiment assets from Google Drive (774 MiB)](https://drive.usercontent.google.com/uc?id=1kE6ppugI7lPamq_DAmRZqNq-EUa1YLoC&export=download) · [Drive file page](https://drive.google.com/file/d/1kE6ppugI7lPamq_DAmRZqNq-EUa1YLoC/view?usp=drivesdk)

No sign-in is required. If Drive shows a large-file warning, choose **Download anyway**. Keep the ZIP intact. From the GitHub source folder, adjust the path if needed.

```sh
python3.12 install_assets.py ~/Downloads/Rui-Guo-NLP-Experiment-Assets.zip
python3.12 training/select_examples.py
python3.12 training/check_mixed.py
python3.12 training/stage2/worker.py check training/parent
```

GitHub is the only source for code. The installer verifies the ZIP and all [34 assets](assets.json), including the adapters, tokenizer, training inputs, synthetic databases and evaluation records.

SHA-256 `26a3f98f0bc2450e5ccc53e4649ef9c855271a83befe9c6e1498e32761653ab1`

- [Training instructions](training/README.md) cover CPU checks, an A100 training run and conversion of new checkpoints. The public workflow starts from recorded demonstrations. It requires no expert-service credentials.
- [Evaluation instructions](model/README.md) cover MySQL rescoring without a model, fresh inference on Apple Silicon, and paired correct starts. Extra database sensitivity analyses use saved outcomes.
- [Sources and licenses](SOURCES.md) describe the synthetic environment, Spider, BIRD and the two base model revisions.
