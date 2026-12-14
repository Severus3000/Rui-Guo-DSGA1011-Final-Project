# Training

Install the [Drive assets](../README.md#install-data-and-weights-for-further-checks) first. Run these commands from the training folder (`cd training`). The archived demonstrations allow training without calling an expert API.

## Check the three second-stage runs

Python 3.12, CPU only. Replay the takeover choices, rebuild the mixed allocation, and verify the loss masks and original PEFT parent. Each arm uses 14 updates.

```sh
python3.12 select_examples.py
python3.12 check_mixed.py
python3.12 stage2/worker.py check parent
```

The two collection batches each contained 24 questions. [Selection records](../data/selection.json) retain per-turn token counts, eligibility and six database verdicts. The student prefix ends after a sampled tool observation. Regrading leaves 42 questions with both a full solution and a continuation. The selection code considers the recorded second takeovers in their original order and retains those that reduce the supervision gap.

[Expert actions](../data/B_actions.csv) supply the labels. Student actions and tool feedback are masked. See [export_decision](shared/export.py) for the mask and [summed_loss](shared/training.py) for the next-token objective. The original expert service is excluded.

## Restore and check stage one

Only stage one needs this step. Two Spider query outputs with contact fields are omitted from the distributed template. The script reconstructs them locally from the original databases, checks the complete training file against its original SHA-256 and saves it in stage1. Keep that output local.

```sh
python3.12 -m venv .cpu
source .cpu/bin/activate
python -m pip install tokenizers==0.23.2
python prepare.py --download
python stage1/train.py --check
python check_updates.py
deactivate
```

Alternatively use `python prepare.py --spider /path/to/spider_data.zip` with the Spider archive. Expected output is 916 decisions, 230 updates and two checkpoints.

The [training log](../data/updates.csv) contains the loss, gradient norm and supervised token count for every update. The check validates all 272 batch sizes in supervised tokens and checks the numerical fields for finite positive values. It does not recompute the gradients.

## Train on GPU

Use one visible NVIDIA A100 (40 GB), 64 GB host RAM and Linux. In a separate Python 3.12 environment install the CUDA build of PyTorch for your system first. The [dependencies](requirements.txt) specify known requirements. The full cluster environment was not archived.

```sh
python -m pip install -r requirements.txt
export CACHE="$PWD/hf-cache"
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --cache-dir "$CACHE"
bash train_all.sh runs/new
```

The script trains two epochs, checks the first checkpoint, and uses that checkpoint to initialize all three second-stage models. It runs smoke tests and exports MLX adapters to `runs/new/mlx/` for [evaluation](../model/README.md). New training runs may produce different weights. Use a fresh output directory for each run.

## Train only the second stage

To hold the initialization fixed, use the original first-epoch adapter from Drive. This option skips the Spider restoration and first-stage training. Set up the same GPU environment and base model cache as above.

```sh
python stage2/worker.py smoke parent --cache "$CACHE" --out runs/smoke2
for arm in full oec_matched mixed; do
  python stage2/worker.py "$arm" parent --cache "$CACHE" --out "runs/$arm"
  python convert.py "runs/$arm/epoch-1/adapter" "runs/mlx/$arm"
done
```

For a CPU conversion check, install NumPy and safetensors and run `python convert.py parent runs/check`. Compare the two output files with `../model/adapters/stage1/`.
