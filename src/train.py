"""Собирает данные случайной политикой и обучает RSSM world model."""
import time
import argparse
import torch

from env_wrapper import GridWorldEnv
from world_model import RSSM, collect_random_episodes, train_rssm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=150)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--n-epochs", type=int, default=60)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kl-weight", type=float, default=0.3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", type=str, default="../results/rssm.pt")
    args = ap.parse_args()

    torch.manual_seed(0)

    t0 = time.time()
    print(f"collecting {args.n_episodes} random episodes...")
    episodes = collect_random_episodes(
        lambda seed: GridWorldEnv(seed=seed, max_steps=args.max_steps),
        n_episodes=args.n_episodes, max_steps=args.max_steps, seed0=args.seed0,
    )
    n_success = sum(1 for e in episodes if e["rewards"].sum() > 0)
    print(f"collected in {time.time()-t0:.1f}s, "
          f"{n_success}/{len(episodes)} reached goal by chance")

    model = RSSM()
    t0 = time.time()
    history = train_rssm(
        model, episodes, n_epochs=args.n_epochs, seq_len=args.seq_len,
        batch_size=args.batch_size, lr=args.lr, kl_weight=args.kl_weight,
    )
    print(f"training done in {time.time()-t0:.1f}s")

    torch.save(model.state_dict(), args.out)
    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
