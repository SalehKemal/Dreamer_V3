"""
Benchmark for the training loop and environment stepping.

Usage:
    python bench.py                 # train-step + env-step timing
    python bench.py --train 50      # number of timed gradient steps
    python bench.py --env 0         # skip env timing

Replay buffers are filled with synthetic data, so the train timing measures
only the learner (sampling + world model + actor/critic updates).
"""
import argparse
import time
import Dreamer_main as M  # first: sets MUJOCO_GL before dm_control is imported
import numpy as np
import torch

import utils as U
import enviroments as E


def fill_buffers(agent, n_per_buffer):
    g = torch.Generator().manual_seed(0)
    for buf in agent.buffers:
        n = n_per_buffer
        buf.images[:n] = torch.randint(0, 256, (n, *buf.image_shape), dtype=torch.uint8, generator=g)
        buf.actions[:n] = torch.rand((n, *buf.action_shape), generator=g) * 2 - 1
        buf.rewards[:n] = torch.rand((n, 1), generator=g)
        buf.continues[:n] = 1.0
        buf.latents[:n] = 0.0
        buf.recurr[:n] = 0.0
        buf.is_start[:n] = 0.0
        buf.is_start[::500] = 1.0
        buf.is_last[:n] = 0.0
        buf.is_last[499::500] = 1.0
        buf.idx = n


def time_train(agent, n_warm, n_steps):
    for _ in range(n_warm):
        M.train_agent(agent)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        M.train_agent(agent)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_steps


def time_env(agent, cfg, n_calls, steps_size=8):
    envs = E.build_envs(agent, cfg.num_envs, seed=True)
    try:
        agent.initalize_env(envs)
        agent.env_steps(envs, steps_size)  # warm up
        torch.cuda.synchronize()
        s0 = agent.total_envsteps
        t0 = time.perf_counter()
        for _ in range(n_calls):
            agent.env_steps(envs, steps_size)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return (agent.total_envsteps - s0) / dt
    finally:
        envs.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=50)
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--env", type=int, default=200)
    p.add_argument("--precision", default=None, help="override config: bf16 or fp32")
    p.add_argument("--deterministic", type=int, default=None, help="override config: 0 or 1")
    args = p.parse_args()

    cfg = U.load_cfg("config.yaml")
    if args.precision is not None:
        cfg.precision = args.precision
    if args.deterministic is not None:
        cfg.deterministic = bool(args.deterministic)
    U.set_seed(deterministic=cfg.get("deterministic", True))
    M.cfg = cfg
    agent = M.create_agent(cfg)
    fill_buffers(agent, 5000)

    t_compile = time.perf_counter()
    sec = time_train(agent, args.warm, args.train)
    print(f"warmup+train wall: {time.perf_counter() - t_compile:.1f}s")
    print(f"train step: {sec * 1000:.1f} ms  ({1 / sec:.2f} grad steps/s)")
    print(f"peak GPU mem: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    if args.env > 0:
        sps = time_env(agent, cfg, args.env)
        print(f"env sampling: {sps:.0f} env steps/s (incl. action repeat)")
