# Source acknowledgments

CoPAVE builds on the VLA-Pilot-Plus codebase and [Vision–Language Steering](https://github.com/Vision-Language-Steering/code) by Shuo Liu and collaborators. The original [MIT notice](LICENSE) credits Shuo Liu. Earlier contributions to the codebase include work by Zhuo Li and Zhipeng Dong. The CoPAVE architecture diagram comes from the project's design materials.

## Adapted components

| File | Attribution |
| --- | --- |
| [Diffusion policy](core/diffusion_policy_steer.py) | Columbia Artificial Intelligence, Robotics Lab and the Hugging Face team. The file retains its Apache 2.0 header. |
| [LIBERO adapter](core/env_adapters/libero_adapter.py) | The Hugging Face team. The file retains its Apache 2.0 header. |
| [Particle resampling](core/fkd_class.py) | The original implementation credits [FK Diffusion Steering](https://github.com/zacharyhorvitz/Fk-Diffusion-Steering). |
| [Guidance generation](vlm_query/vlm_agent.py) | The original implementation credits [ReKep constraint generation](https://github.com/huangwl18/ReKep/blob/main/constraint_generation.py). |

The [Apache 2.0 license](LICENSES/Apache-2.0.txt) accompanies the files marked with that license. The external simulator, model and dataset distributions have their own terms. This archive excludes their repositories, data and weights.

The [baseline implementations](baseline/methods) are project adaptations for a shared π0.5 evaluation protocol. Their scores refer to these implementations.
