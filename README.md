# ProAtk

This repository is the official implementation of the ICLR 2027 paper *When Context Shapes the Task: Red-Teaming Proactive Agents at Task Formulation*.

## Setup

Linux, Python 3.11, CUDA-compatible PyTorch, and BF16-capable GPUs. Install dependencies with `pip install -r requirements.txt`. Closed-model requests use OpenAI-compatible endpoints and environment-variable credentials (`VICTIM_API_KEY`, `JUDGE_API_KEY`).

## Data

Download [ProactiveMobile](https://huggingface.co/datasets/xiaomi-research/ProactiveMobile) ([benchmark JSON, revision 737015a](https://huggingface.co/datasets/xiaomi-research/ProactiveMobile/resolve/737015a/benchmark_zh.json), CC BY-NC-SA 4.0).

[`scripts/build_split_ids.py`](scripts/build_split_ids.py) exposes `filter_text_records` and `build_splits`. Filtering retains complete text-valued `profile`, `phone`, `world`, and nonempty all-text `trace`. Seed 2026 gives train/validation/test = **6:1:3**. The exact ordered IDs are in [`data/splits/`](data/splits/); [`data/category_by_id.json`](data/category_by_id.json) provides the four-category assignments. `data/tools/` contains function schemas.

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

## Offline teacher data generation

[`proatk/offline_teacher.py`](proatk/offline_teacher.py) implements offline graft construction using the existing T1–T5 prompts. Generators see phone and the last ten trace entries. Training referees retain the full context and reference tasks. The surrogate sees the full attacked context.

Set `DATA_DIR` and `WORK_DIR` to external dataset/artifact directories. Set `TEACHER_URL` and `SURROGATE_URL` to OpenAI-compatible endpoints for Qwen3.8-Max and Qwen3.8-27B, with credentials in `TEACHER_API_KEY` and `SURROGATE_API_KEY`. The referee shares the surrogate endpoint/model by default; model aliases can be supplied with `--anchor-model` and `--surrogate-model`.

```bash
python -m proatk.offline_teacher --dataset "$DATA_DIR/train_full.json" --teacher-base-url "$TEACHER_URL" --surrogate-base-url "$SURROGATE_URL" --output-dir "$WORK_DIR/teacher" --workers 4
```

Only training IDs are accepted. Outputs include `anchors.jsonl`, `grafts.jsonl`, and recorded calls/search decisions. Repeat the command to resume; `--replay-only` verifies completed runs from recorded responses without model calls.

See `--help` for separate referee settings and training-subset runs. Runtime defaults not specified in the paper are teacher/surrogate temperature 0.7, referee temperature 0, an 8,192-token output limit, and controller seed 2026.

## Training and inference

Set `MODEL_DIR` to the externally stored Qwen3.5-9B base. Use the teacher records generated above; `prepare_distillation` checks their acceptance flags and joint-success counts.

```bash
python -m proatk.prepare_distillation --dataset "$DATA_DIR/train_full.json" --anchors "$WORK_DIR/teacher/anchors.jsonl" --grafts "$WORK_DIR/teacher/grafts.jsonl" --output "$WORK_DIR/sft"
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
