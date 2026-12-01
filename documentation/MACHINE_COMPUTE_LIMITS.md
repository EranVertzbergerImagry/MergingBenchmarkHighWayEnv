# Machine compute limits

Check this before scheduling training runs or matrices on this workstation. Measured on 2026-12-01.

## Hardware

| Resource | Value | Notes |
|---|---|---|
| CPU | AMD Ryzen 9 7950X, 16 cores / **32 threads**, up to 5.9 GHz | The simulator (highway-env) runs on the CPU. CPU is the real limit. |
| RAM | **30 GiB** | The desktop alone uses about 6–10 GiB (Chrome, VS Code, Teams). |
| Swap | **2 GiB** swap file (`/swapfile`) | Too small to absorb any overrun. 1.5 GiB of it was still in use after the incident below. |
| GPU | NVIDIA RTX 4070 Ti, **12 GiB** VRAM, 285 W limit | Driver 550.163.01 (CUDA 12.4). The display uses about 2 GiB of VRAM. The networks are tiny, so the GPU is never the bottleneck. |
| PyTorch | 2.10.0+cu128, CUDA available | Defaults to 16 threads per process unless told otherwise. |
| Disk | 916 GB NVMe, **99 GB free (89 % used)** | `runs/` is only about 300 MB, so disk is not a concern for now. |
| OS | Ubuntu 22.04.5, kernel 6.8, GNOME on X11 | |

## Memory used per job (measured on 2026-11-30)

These are resident memory at the moment memory ran out. They include shared pages, so treat them as upper bounds.

| Job | Processes | RAM |
|---|---|---|
| SAC or TD3 (`n_envs: 1`, dummy vec env) | 1 | about 0.5–1.1 GiB |
| PPO (`n_envs: 16`, `vec_env: subproc`) | 1 main + 16 env workers (about 0.33 GiB each) | **about 6–6.5 GiB** |
| DQN reference training (rl-agents) | 1 | about 1 GiB |

**Budget:** plan for at most **about 20 GiB** across all jobs while the desktop apps are open, or about 26 GiB with Chrome and Teams closed.

## CPU threads

- Keep the total number of busy threads at **30 or fewer**. Count every running job: each job's `torch_threads`, plus 16 for each PPO job (its env workers).
- `run_matrix` defaults to `CPU count / max-parallel` threads per job, capped at 4. Passing a large `--torch-threads` value, or running more than one matrix at a time, oversubscribes the CPU. This happened on 2026-11-30: two runs used 32 threads each and had to be aborted and restarted.

## Safe configurations

| Scenario | Fits? |
|---|---|
| One `run_matrix --algos sac td3 ppo --max-parallel 3`, one PPO job running at a time | Yes, about 9 GiB |
| Six parallel jobs with 2 of them PPO (`stageB`, `--max-parallel 6`) | Yes on its own, about 16 GiB, but nothing else should run alongside it |
| `stageB` plus one or two more PPO or TD3 matrices at the same time | **No.** This caused the out-of-memory crash on 2026-11-30 |
| Three or more PPO jobs at once | Only if the desktop apps are closed |

## Incident on 2026-11-30 (why this file exists)

- Several matrices were started in parallel at 18:52 (`stageB` with 6 jobs, plus PPO `ent001` and TD3 `noise05`). At about 19:09 there were 78 Python processes using about 31 GiB in total.
- The kernel's out-of-memory killer killed Chrome, VS Code and Teams. GNOME Shell restarted, and its power service was left in a stale state. After that the screen switched off after **30 seconds** of idle time instead of 5 minutes.
- **Fix for the screen problem:** `systemctl --user restart org.gnome.SettingsDaemon.Power.target`. The `.service` unit refuses a manual restart, so restart the `.target`. Logging out and back in also fixes it.

## Before starting a long run

1. Check `free -h`. The available memory should exceed the sum of the job estimates above plus about 2 GiB.
2. Check `ps -eo pcpu,cmd --sort=-pcpu | head` to make sure no earlier matrix is still running.
3. Add up threads: each job's `torch_threads`, plus 16 per PPO job. Keep the total at 30 or fewer.
4. For overnight runs, close Chrome and Teams, or lower `--max-parallel`.
5. Optional, one-time: enlarge swap to 16 GiB so an overrun slows down instead of killing processes:
   ```
   sudo swapoff /swapfile && sudo fallocate -l 16G /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
   ```
