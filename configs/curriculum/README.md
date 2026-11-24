# Final runs

Every run uses the `final*.yaml` curriculum from scratch. Old trial curricula are in `_archive/`.

| PC | Run | Config | Algorithm | Seeds |
| --- | --- | --- | --- | --- |
| Ethan | MAPPO (main) | `final.yaml` | `heist_mappo` | 1, 2, 3 |
| Ethan | No communication | `final_no_communication.yaml` | `heist_mappo` | 1, 2, 3 |
| Ethan | Memoryless | `final.yaml` | `heist_mappo_memoryless` | 1 |
| Ethan | No alarm penalty | `final_no_alarm_penalty.yaml` | `heist_mappo` | 1 |
| Aiden | IA2C | `final.yaml` | `heist_ia2c` | 1, 2, 3 |
| Aiden | MAA2C | `final.yaml` | `heist_maa2c` | 1, 2, 3 |
| Aiden | Full-duplex | `final_full_duplex.yaml` | `heist_mappo` | 1, 2, 3 |

Run: `python -m heist_env.curriculum --algorithm <algorithm> --config configs/curriculum/<config> --seeds <seeds>`

Evaluate each run's `8_full` folder with `configs/eval/final.yaml` (commands in `final.yaml`).
