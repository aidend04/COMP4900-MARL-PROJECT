# Archived curricula

Trial curricula kept for reference. The final runs use `configs/curriculum/final*.yaml`;
`configs/curriculum/heist.yaml` stays in place as the driver's default and the tests' fixture.
Their runs are in `outputs/_archive/curriculum/`.

| File | Run name | What it tried |
| --- | --- | --- |
| `eight_stage_v1.yaml` | `eight_stage_v1` | The first eight-stage layout |
| `slow_guard.yaml` | `nine_stage_slow_guard_v1` | Nine stages with a blind guard (sight 0) and patrol 0.1; unavoidable alarms in the hall-alarm stages |
| `still_guard_first.yaml` | `eight_stage_still_guard_v1` | No blind guard, still guard first, caught -1.5 and steal 0, no forced unavoidable alarms |
| `eight_stage_still_guard_v2.yaml` | `eight_stage_still_guard_v2` | v1 plus catch gates on guard_still and guard_slow; became `final.yaml` |
