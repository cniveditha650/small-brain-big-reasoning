# Technical Report
## Small Brain, Big Reasoning — Innov-AI-tion 2027

## 1. Objective
Develop a compact reasoning model within the competition's parameter constraints. The selected base model was Qwen3-1.7B, with supervised fine-tuning using LoRA adapters.

## 2. Model and Training
- Base model: Qwen3-1.7B
- Parameter count: 1,720,574,976
- Fine-tuning: LoRA supervised fine-tuning
- Final training dataset: 50,000 examples
- Final training loss: 0.078252
- Training duration: approximately 10 hours
- Training throughput: 451.65 tokens/second
- Mean sequence length: 326.82 tokens
- Maximum sequence length: 1,024 tokens
- Truncated examples: 5
- Total training tokens: 16,341,011
- Final adapter size: approximately 34.9 MB

## 3. Dataset-Size Experiments

| Training examples | Labelled DEV accuracy |
|---:|---:|
| 2,000 | 30.80% |
| 8,000 | 53.60% |
| 16,000 | 58.30% |
| 32,000 | 64.80% |
| 50,000 | **72.00%** |

Note: An earlier 8K experiment was reported at 55.8%. A later recorded/reproduced result was 53.6%; this report uses the latter and does not combine the two runs.

## 4. Final Labelled DEV Results

The final 50K model achieved 720 correct answers out of 1,000.

| Reasoning family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Arithmetic | 109 | 125 | 87.2% |
| Blood relations | 110 | 125 | 88.0% |
| Calendar | 71 | 125 | 56.8% |
| Coding | 66 | 125 | 52.8% |
| Direction | 123 | 125 | 98.4% |
| Scheduling | 69 | 125 | 55.2% |
| Seating | 71 | 125 | 56.8% |
| Series | 101 | 125 | 80.8% |
| **Overall** | **720** | **1000** | **72.00%** |

## 5. Difficulty Analysis

| Difficulty | Correct | Total | Accuracy |
|---|---:|---:|---:|
| D1 | 248 | 286 | 86.71% |
| D2 | 245 | 340 | 72.06% |
| D3 | 227 | 374 | 60.70% |

## 6. Inference Configuration
The final inference script is `solve_50k_patched_FINAL.py`.

- Base model: Qwen3-1.7B
- Adapter: Experiment 5 50K
- Thinking mode: Disabled
- Maximum generation length: 1,024 tokens
- Inference execution: Single GPU
- Output follows the competition's answer extraction convention.

The script was checked against the official starter inference script. The documented modifications were the model and adapter paths and a PEFT/TorchAO compatibility workaround.

## 7. Inference Smoke Test

The final script was run on the 1,000-question `dev_unlabeled` file using one NVIDIA Tesla T4.

| Metric | Result |
|---|---:|
| Questions processed | 1,000 |
| Non-empty outputs | 1,000 |
| Empty outputs | 0 |
| Runtime | 916.2 seconds |
| Mean generated tokens | 165 |
| Validator | VALID |

This is an inference and formatting test only. Since `dev_unlabeled` has no gold answers, no accuracy value can be calculated from this run.

## 8. Artifact Integrity
The final adapter SHA256 was verified against the recorded expected hash:

`da0dad5bb08b3fcd110265bfa00e84e472d6988907f7e01ff5bebc30e8641be5`

The adapter in the main Experiment 5 folder and the adapter in checkpoint 1563 both matched this hash.

The final inference script was separately copied to `solve_50k_patched_FINAL.py`.

## 9. Final Decision
The 50K model was selected and frozen because it achieved the strongest recorded labelled DEV accuracy among the listed dataset-size experiments.

No further training or inference tuning is included in this frozen configuration.

## 10. Limitations
- Labelled DEV accuracy is not the hidden competition score.
- Accuracy on `dev_unlabeled` is unknown.
- The one-T4 smoke test verifies successful execution, not performance on the organiser's final hardware.
- No claims are made about hidden-test generalisation without its labels.

## 11. Conclusion
The final Qwen3-1.7B model fine-tuned on 50K examples achieved 72.00% labelled DEV accuracy. Its inference script processed all 1,000 unlabeled test questions, generated non-empty outputs, and passed the supplied validator. The final adapter hash was verified and the model configuration was frozen for submission.
