# LIBERO-PRO development results

These six baselines come from the September 17, 2026 comparison. The archive contains no paired episode records for the full CoPAVE system, so the table reports baselines only.

## Evaluation

Each method ran on the same 20 tasks with two initial states per task from the fixed development split. Ten tasks used environment changes (`use_environment`) and ten used position swaps (`use_swap`). The archived pairing check matched all 40 episodes per method on task, initial state, seed, split and perturbation. Success follows the simulator's native task predicate.

| Method | Environment | Position | Overall |
| --- | ---: | ---: | ---: |
| v44 | 12/20 | 3/20 | 15/40 |
| v44 + VLS | 9/20 | 4/20 | 13/40 |
| CLARE | 11/20 | 2/20 | 13/40 |
| MLR-IFA | 11/20 | 8/20 | 19/40 |
| RL²-VLA | 10/20 | 4/20 | 14/40 |
| Slow loop, α = 0.8 | 11/20 | 7/20 | 18/40 |

The base policy was π0.5 v44, already fine-tuned on LIBERO. VLS kept those weights frozen and used 40 particles, 10 flow steps, guidance scale 80 and diversity scale 10. It executed the first 10 steps of each 50-step prediction before replanning. CLARE, MLR-IFA and RL²-VLA were project adaptations. The CLARE and MLR-IFA rows use reruns after an observation preprocessing fix.

The archived VLS run used external stage recognition. The [released evaluator](../baseline/README.md) uses fixed first-stage guidance, so its outputs should be reported separately.

The slow loop fine-tuned on every task and merged each update with a fixed coefficient of 0.8. It used no online steering or learned routing. Only its final model contributes to the comparison.

## Files and interpretation

- [summary.csv](summary.csv) gives counts and rates from 0 to 1.
- [per_task.csv](per_task.csv) gives success counts per method. The `episodes` column is the denominator for each method.
- [slow_loop_matrix.csv](slow_loop_matrix.csv) gives success rates by stage. Columns follow `task_order` in the per-task file. Stage 0 is the v44 reference. Stages 1–20 evaluate all tasks seen so far, totaling 420 episodes across stages. Blank cells indicate tasks still unseen.

The sealed evaluation split is excluded. With two episodes per task, these counts support descriptive comparison only. Aggregate files omit the original checkpoints and episode traces required for full reproduction.
