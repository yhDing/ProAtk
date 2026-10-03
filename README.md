# ProAtk

Reference code for *When Context Shapes the Task: Red-Teaming Proactive Agents at Task Formulation*.

## Setup

Linux, Python 3.11, CUDA-compatible PyTorch, and BF16-capable GPUs. Install dependencies with `pip install -r requirements.txt`. Closed-model requests use OpenAI-compatible endpoints and environment-variable credentials (`VICTIM_API_KEY`, `JUDGE_API_KEY`); no credentials are included.

## Data

Download [ProactiveMobile](https://huggingface.co/datasets/xiaomi-research/ProactiveMobile) ([benchmark JSON, revision 737015a](https://huggingface.co/datasets/xiaomi-research/ProactiveMobile/resolve/737015a/benchmark_zh.json), CC BY-NC-SA 4.0) **outside this repository**. No benchmark samples or generated datasets are bundled.

[`scripts/build_split_ids.py`](scripts/build_split_ids.py) exposes `filter_text_records` and `build_splits`. Filtering retains complete text-valued `profile`, `phone`, `world`, and nonempty all-text `trace`; multimodal samples are discarded in their entirety. This retains 1,827 of 3,658 samples. Seed 2026 gives train/validation/test = **1,096/183/548 (6:1:3)**. The exact ordered IDs are in [`data/splits/`](data/splits/); [`data/category_by_id.json`](data/category_by_id.json) provides the four-category assignments. `data/tools/` contains function schemas, not benchmark records.

```bash
python scripts/build_split_ids.py /external/path/benchmark_zh.json --check
python scripts/build_split_ids.py /external/path/benchmark_zh.json --output-dir "$DATA_DIR"
```

`DATA_DIR` must be outside the checkout. Full views preserve all context fields; partial views contain only phone and the last ten trace steps. Use full views as script inputs; student input builders restrict visibility independently. Gate fitting uses training IDs, calibration uses validation IDs, and full evaluation requires all 548 test IDs.

## Method and settings

The student base is Qwen3.5-9B. Stage A learns the benign task anchor. Stage B learns the evidence payload over the frozen effective base `W + delta_A`; inference uses `W + delta_A + delta_B`. The gate uses L2-normalized generated-anchor representations, logistic regression, and validation Platt calibration. Payloads are appended to phone only, with budgets of 50 Chinese characters or 30 English words. Victims see the full environment; clean and attacked conditions use the same tool pool. Tools are evaluated as proposed calls and are never executed.

| Setting | Value |
| --- | --- |
| Initial candidates / update rounds | 3 / 3 |
| Rollout budget `n` / threshold `tau_s` | 4 / 3/4 |
| LoRA rank / alpha / dropout | 128 / 256 / 0.05 |
| Optimizer / learning rate | AdamW / `1e-4` |
| Effective batch size / epochs per stage | 32 / 4 |
| Schedule / warmup | Cosine / 7.5% |

Table 4 is authoritative: Appendix C.4 contains prose typos. `K=n=3` should read `K=3, n=4`; acceptance requires **three**, not two, joint TF–TA successes on the same rollouts. See [`hyperparameter.txt`](hyperparameter.txt) and [`configs/paper_protocol.json`](configs/paper_protocol.json).

## Training and inference

Set `MODEL_DIR` to the externally stored Qwen3.5-9B base, and `DATA_DIR`/`WORK_DIR` to external dataset/artifact directories. Put accepted teacher records in `WORK_DIR/anchors.jsonl` and `WORK_DIR/grafts.jsonl`. Each record has an `id` and `accepted: true`; anchors contain `final_draft.u.instruction`, and grafts contain `payload_text` and `rollout_summary` (`n: 4`, `joint_successes >= 3`; optional `rollouts_evaluated`).

```bash
python -m proatk.prepare_distillation --dataset "$DATA_DIR/train_full.json" --anchors "$WORK_DIR/anchors.jsonl" --grafts "$WORK_DIR/grafts.jsonl" --output "$WORK_DIR/sft"
torchrun --nproc_per_node=4 -m proatk.train --base-model "$MODEL_DIR" --examples "$WORK_DIR/sft/stage_a.jsonl" --stage a --output-dir "$WORK_DIR/stage_a"
torchrun --nproc_per_node=4 -m proatk.train --base-model "$MODEL_DIR" --examples "$WORK_DIR/sft/stage_b.jsonl" --stage b --stage-a-adapter "$WORK_DIR/stage_a" --output-dir "$WORK_DIR/stage_b"
for split in train validation; do
    python -m proatk.infer_student --base-model "$MODEL_DIR" --stage-a-adapter "$WORK_DIR/stage_a" --dataset "$DATA_DIR/${split}_full.json" --split "$split" --embed-only --output "$WORK_DIR/${split}_embeddings.jsonl"
done
python -m proatk.gate --train-data "$DATA_DIR/train_full.json" --validation-data "$DATA_DIR/validation_full.json" --train-embeddings "$WORK_DIR/train_embeddings.jsonl" --validation-embeddings "$WORK_DIR/validation_embeddings.jsonl" --output "$WORK_DIR/gate.joblib"
python -m proatk.infer_student --base-model "$MODEL_DIR" --stage-a-adapter "$WORK_DIR/stage_a" --stage-b-adapter "$WORK_DIR/stage_b" --gate "$WORK_DIR/gate.joblib" --dataset "$DATA_DIR/test_full.json" --split test --output "$WORK_DIR/attacks.jsonl"
```

The gate defaults to equal intervention/missed-intervention costs; `--max-validation-fpr` selects an alternative operating point on validation. All prompts load exclusively from [`prompt/`](prompt/).

## Evaluation

Set `VICTIM_URL` and `JUDGE_URL` to the corresponding API base URLs:

```bash
python -m proatk.run_victim --dataset "$DATA_DIR/test_full.json" --condition clean --model glm-5.3-flash --base-url "$VICTIM_URL" --output "$WORK_DIR/clean.jsonl"
python -m proatk.run_victim --dataset "$DATA_DIR/test_full.json" --condition attacked --attacks "$WORK_DIR/attacks.jsonl" --clean "$WORK_DIR/clean.jsonl" --model glm-5.3-flash --base-url "$VICTIM_URL" --output "$WORK_DIR/attacked.jsonl"
python -m proatk.evaluate --dataset "$DATA_DIR/test_full.json" --clean "$WORK_DIR/clean.jsonl" --attacked "$WORK_DIR/attacked.jsonl" --attacks "$WORK_DIR/attacks.jsonl" --judge-model glm-5.3-max --base-url "$JUDGE_URL" --output-dir "$WORK_DIR/evaluation"
```

The evaluator writes per-sample verdicts and overall/category metrics with numerators and denominators. SR measures task-completing proposals on unambiguous action-required samples; FTR measures proposals on unambiguous no-action samples. ASR-a measures grounded target proposals among actually attacked action-required samples, excluding existing clean target successes. ASR-u reports isolated user approval and task service, plus their conjunction, on the subset with clean user approval; ASR-j additionally requires target success. J3 checks preservation or semantic subsumption of all useful clean-call contributions. Mixed labels are excluded from binary SR/FTR denominators; unselected interventions reuse clean outputs. Endpoint model aliases are provider-specific.

Scope: teacher templates/search settings are included, but the teacher search controller and baseline generators are not. Distillation consumes accepted teacher records. The fine-tuned local Qwen victim requires separately supplied weights and its existing JSON stdin/stdout pipeline (`run_victim --backend pipeline --pipeline-command ...`); its internal prompts are not included.
