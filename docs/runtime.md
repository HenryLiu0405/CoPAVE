# CoPAVE runtime and experiment settings

## Which configuration is active?

[`main.py`](../main.py) hosts the rollout loop. The default [Hydra configuration](../configs/config.yaml) enables VLS and leaves `mode_gate.enabled` off. Running the entry point alone does not evaluate CoPAVE.

The [formal driver](../scripts/run_full_experiment.py) enables the learned verifier, requires one complete task rollout before expansion and applies the [experiment settings](../configs/candidate_experiment.json). The [steering profile loader](../mode_gate/campaign.py) reads the archived baseline settings. The [fixed-budget contract](../mode_gate/experiment_contract.py) defines label semantics. A budget of 50 is a ceiling on physical retry chunks.

| Component | Archived setting |
| --- | --- |
| Policy | π0.5 v44 fine-tuned on LIBERO, 10 flow steps, 50-step prediction, 10-step execution chunk |
| Steering | 40 particles, effective guidance scale 80, diversity scale 10, no increase on retries |
| Decision | Argmax over RE-STEER and EXPANSION. The planner does not rank particles. |
| Retry limit | At most 50 chunks of 10 steps, subject to the native task horizon |
| Policy update | Apply a stored delta or fine-tune the active parent. A uniform α of 0.8 applies to language, vision and action. |
| Fine-tuning data | 50% new, 25% previously accepted, 25% replay. Without prior accepted data, 50% new and 50% replay. |

The historical VLS template specified guidance scale 40. The LIBERO adapter used 80 at sampling time. The formal configuration follows the effective value. A change of task stage does not replenish the retry budget.

## How a decision becomes evidence

The [verifier](../mode_gate/verifier.py) receives a frozen 2,048-dimensional joint image and instruction feature, a sequence for every candidate, the executed history and two budget values. Each trajectory step has 15 entries covering the action, end-effector position, quaternion and gripper. A shared GRU encodes each path. Mean and max pooling summarize the set of paths. A separate GRU summarizes execution history.

A proposal and the controller's actual action are recorded separately. If the verifier proposes expansion early, continuing the original rollout consumes no retry chunks. Native success under the same policy within the original horizon can correct that proposal to RE-STEER. Only observed exhaustion of the remaining retries supports automatic EXPANSION feedback. A later policy's success cannot label the earlier decision by itself.

The [feedback records](../mode_gate/verifier_feedback.py) preserve policy identity and the decision context. Later evidence enters supervision only. [Verifier training](../mode_gate/verifier_training.py) and [policy promotion](../mode_gate/promotion.py) have separate review steps.

## External requirements

- **Simulation.** The experiment code assumes Linux, CUDA, MuJoCo, robosuite and EGL. The simulator display and policy GPU may have different device indices. Review [the LIBERO settings](../configs/backend/libero.yaml), worker arguments and [verifier settings](../configs/verifier_online.json) before allocating hardware.
- **Policy.** The project used a [modified LeRobot checkout](https://github.com/Treeeplanter/lerobot/tree/910e5c6e4b22ae2c5173373133899a5e287ac322) under `third_party/lerobot`. It needs the LIBERO-tuned v44 checkpoint, matching observation and action normalization, and a compatible PaliGemma tokenizer. See [policy settings](../configs/policy.yaml).
- **Benchmark.** The original dependency list referenced [LIBERO-PRO](https://github.com/Treeeplanter/LIBERO-PRO/tree/6adba85c03663a7dac0df22ae54dbcf069f55623). This reference alone cannot establish the exact simulator state used for every archived run. The [baseline package](../baseline/README.md) includes the development contexts and seeds. The matching initial state assets and perturbation resources must be supplied separately.
- **Perception.** The [asset manifest](../configs/perception_assets.json) records the DINOv2 source and weight checks used by the experiment. The archived CALVIN and RDT paths have separate dependencies and do not contribute to the reported table.
- **Learning.** Formal operation requires a reviewed verifier, an active policy registry, demonstration and replay banks, the baseline runtime files, and a separately configured planner queue. The planner reviews evidence and selects training data. It is distinct from the VLM that generates guidance code.

## Model configuration and private data

**Planner.** Set the model and reasoning effort in the private `configs/planner_account.json` profile. The [profile loader](../mode_gate/planner_account.py) requires `schema_version` set to `codex-top-level-planner-v1`, `auth_mode` set to `chatgpt`, an existing `planner_thread_id`, an absolute `queue_root`, positive `timeout_seconds`, and explicit `model` and `reasoning_effort` values. The semantic planner, visual recognition and ticket planner inherit the profile. Explicit model or effort settings in YAML must match it. No alternate provider is selected if a check fails.

**Reward generator.** Set `COPAVE_REWARD_MODEL` to a compatible chat model or deployment name for online generation. An explicit `perception.vlm_agent.model` or baseline `reward_model` takes precedence. Supply `OPENAI_API_KEY` and any `AZURE_OPENAI_BASE_URL` override through the environment or the ignored `.env` file. Keep credentials out of YAML and command-line overrides. Offline planning and cached reward loading require no online model selection.

**Logs.** CoPAVE filters credential fields, service URLs and private planner identifiers from diagnostic output and saved configuration copies. Hydra's automatic per-run configuration dump is disabled. Keep run directories private. Queue messages, review evidence, generated programs, camera inputs and paths used to resume an experiment can still contain private data. Check older files and third-party logs separately before sharing.

## Running trusted research code

The rollout entry point can load credentials from `.env`. With guidance enabled, scene images and instructions may be sent to the configured model service and incur charges. The [guidance loader](../utils/guidance_utils.py) executes generated Python. Its validation checks do not isolate that code. Review generated functions and load only trusted checkpoints in an isolated simulation environment. The formal driver can start training workers and write checkpoints.

## Scope of this snapshot

Paths under `./workspace/` indicate external assets. Resolve them against a local installation before using the historical scripts. Some workers require absolute paths. The archive excludes machine-specific environment definitions, task identities and `configs/planner_account.json`. An unconfigured reviewer cannot approve evidence. The model and simulator have separate GPU dependencies from the [CPU test environment](../requirements-test.txt).

The [development results](../results/README.md) can be inspected without any of these services. Reproducing the reported runs also requires the external assets and historical model services.
