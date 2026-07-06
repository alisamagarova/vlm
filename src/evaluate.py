"""
Прогоняет три метода (random / world_model_reward / world_model_vlm) на
фиксированном наборе seed'ов, считает success rate и return, сохраняет GIF
пары эпизодов для визуализации.
"""
import argparse
import json
import time

import numpy as np
import torch
import imageio

from env_wrapper import GridWorldEnv
from world_model import RSSM
from vlm_scorer import ProxyVLMScorer
from baselines import RandomAgent, WorldModelAgent

TEXT_GOAL = "agent at the green goal"


def run_episode(agent, seed, max_steps, record=False):
    env = GridWorldEnv(seed=seed, max_steps=max_steps)
    frame, info = env.reset(seed=seed)
    agent.reset()
    total_reward = 0.0
    frames = [env.render_rgb()] if record else None
    success = False
    for t in range(max_steps):
        action = agent.act(frame)
        frame, r, done, info = env.step(action)
        total_reward += r
        if record:
            frames.append(env.render_rgb())
        if done:
            success = info.get("success", False)
            break
    env.close()
    return total_reward, success, frames


def evaluate(agent, seeds, max_steps, gif_path=None, n_gif_episodes=2):
    returns, successes = [], []
    for i, seed in enumerate(seeds):
        record = gif_path is not None and i < n_gif_episodes
        ret, succ, frames = run_episode(agent, seed, max_steps, record=record)
        returns.append(ret)
        successes.append(succ)
        if record:
            imageio.mimsave(f"{gif_path}_ep{i}.gif", frames, fps=4)
    return {
        "success_rate": float(np.mean(successes)),
        "mean_return": float(np.mean(returns)),
        "returns": returns,
        "successes": successes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="../results/rssm.pt")
    ap.add_argument("--n-episodes", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--n-candidates", type=int, default=48)
    ap.add_argument("--n-elite", type=int, default=8)
    ap.add_argument("--n-iters", type=int, default=2)
    ap.add_argument("--out", type=str, default="../results/results.json")
    ap.add_argument("--gif-dir", type=str, default="../results/gifs")
    ap.add_argument("--method", type=str, default="all",
                     choices=["all", "random", "world_model_reward", "world_model_vlm"])
    args = ap.parse_args()

    seeds = list(range(args.seed0, args.seed0 + args.n_episodes))
    print(f"evaluating on {args.n_episodes} episodes, seeds {seeds[0]}..{seeds[-1]}, "
          f"max_steps={args.max_steps}, method={args.method}")

    model = RSSM()
    model.load_state_dict(torch.load(args.checkpoint))
    model.eval()
    scorer = ProxyVLMScorer()

    results = {}

    if args.method in ("all", "random"):
        print("\n=== Random ===")
        t0 = time.time()
        agent = RandomAgent(seed=1)
        results["random"] = evaluate(agent, seeds, args.max_steps,
                                      gif_path=f"{args.gif_dir}/random")
        print(results["random"]["success_rate"], "time", time.time() - t0)

    if args.method in ("all", "world_model_reward"):
        print("\n=== World model planning (no VLM, reward-head only) ===")
        t0 = time.time()
        agent = WorldModelAgent(model, objective="reward", seed=2, horizon=args.horizon,
                                 n_candidates=args.n_candidates, n_elite=args.n_elite,
                                 n_iters=args.n_iters)
        results["world_model_reward"] = evaluate(agent, seeds, args.max_steps,
                                                  gif_path=f"{args.gif_dir}/wm_reward")
        print(results["world_model_reward"]["success_rate"], "time", time.time() - t0)

    if args.method in ("all", "world_model_vlm"):
        print("\n=== World model planning + VLM scoring ===")
        t0 = time.time()
        agent = WorldModelAgent(model, objective="vlm", seed=3, horizon=args.horizon,
                                 n_candidates=args.n_candidates, n_elite=args.n_elite,
                                 n_iters=args.n_iters, vlm_scorer=scorer, text_goal=TEXT_GOAL)
        results["world_model_vlm"] = evaluate(agent, seeds, args.max_steps,
                                               gif_path=f"{args.gif_dir}/wm_vlm")
        print(results["world_model_vlm"]["success_rate"], "time", time.time() - t0)

    meta = {
        "n_episodes": args.n_episodes, "max_steps": args.max_steps,
        "seeds": seeds, "text_goal": TEXT_GOAL,
        "planner": "CEM", "horizon": args.horizon,
        "n_candidates": args.n_candidates, "n_elite": args.n_elite, "n_iters": args.n_iters,
    }
    out_path = args.out if args.method == "all" else args.out.replace(".json", f"_{args.method}.json")
    with open(out_path, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)
    print(f"\nsaved results to {out_path}")

    print("\n=== SUMMARY ===")
    for k, v in results.items():
        print(f"{k:22s}  success_rate={v['success_rate']:.3f}  mean_return={v['mean_return']:.3f}")


if __name__ == "__main__":
    main()
