"""
Компактная RSSM (Recurrent State-Space Model) в стиле PlaNet/Dreamer.

Состояние в каждый момент времени -- пара (h, z):
  h -- детерминированная рекуррентная часть (GRU),
  z -- стохастическая латента (диагональный гауссиан).

  h_t        = GRUCell(h_{t-1}, [z_{t-1}, one_hot(a_{t-1})])
  prior:      z_t ~ N(mu_prior(h_t), sigma_prior(h_t))          -- не видит o_t
  posterior:  z_t ~ N(mu_post(h_t, embed(o_t)), sigma_post(...)) -- видит o_t, только при обучении

Decoder восстанавливает кадр из (h_t, z_t); reward-голова предсказывает
скалярную награду из (h_t, z_t) -- используется ТОЛЬКО для baseline
"world model без VLM".

Обучение: на случайных роллаутах максимизируем ELBO-подобный лосс
(реконструкция + предсказание награды - KL(posterior || prior)).

Планирование (imagination): стартуя из текущего posterior-состояния,
разворачиваем PRIOR-переходы под кандидатные последовательности действий
(будущие кадры ещё не известны), декодируем каждый шаг для VLM-скоринга.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_wrapper import N_ACTIONS, FRAME_HW

DEVICE = torch.device("cpu")


class Encoder(nn.Module):
    def __init__(self, embed_dim=128):
        super().__init__()
        # 48x48x3 -> 24 -> 12 -> 6 -> 3
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.ReLU(),   # 24
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),  # 12
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 6
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 3
        )
        self.fc = nn.Linear(32 * 3 * 3, embed_dim)

    def forward(self, img_chw):
        x = self.net(img_chw)
        x = x.flatten(1)
        return F.relu(self.fc(x))


class Decoder(nn.Module):
    def __init__(self, state_dim, embed_dim=128):
        super().__init__()
        self.fc = nn.Linear(state_dim, 32 * 3 * 3)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 6
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 12
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),  # 24
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1), nn.Sigmoid(),  # 48
        )

    def forward(self, state):
        x = F.relu(self.fc(state))
        x = x.view(-1, 32, 3, 3)
        return self.net(x)


class RSSM(nn.Module):
    def __init__(self, h_dim=128, z_dim=16, embed_dim=128, n_actions=N_ACTIONS):
        super().__init__()
        self.h_dim, self.z_dim = h_dim, z_dim
        self.n_actions = n_actions

        self.encoder = Encoder(embed_dim)
        self.decoder = Decoder(h_dim + z_dim, embed_dim)

        self.gru = nn.GRUCell(z_dim + n_actions, h_dim)

        self.prior_net = nn.Sequential(
            nn.Linear(h_dim, h_dim), nn.ReLU(),
            nn.Linear(h_dim, 2 * z_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(h_dim + embed_dim, h_dim), nn.ReLU(),
            nn.Linear(h_dim, 2 * z_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(h_dim + z_dim, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def init_state(self, batch_size=1):
        h = torch.zeros(batch_size, self.h_dim, device=DEVICE)
        z = torch.zeros(batch_size, self.z_dim, device=DEVICE)
        return h, z

    def prior(self, h):
        mu, log_std = self.prior_net(h).chunk(2, dim=-1)
        std = F.softplus(log_std) + 1e-3
        return mu, std

    def posterior(self, h, embed):
        mu, log_std = self.post_net(torch.cat([h, embed], dim=-1)).chunk(2, dim=-1)
        std = F.softplus(log_std) + 1e-3
        return mu, std

    def step_deterministic(self, h, z, action_onehot):
        return self.gru(torch.cat([z, action_onehot], dim=-1), h)

    def observe_step(self, h_prev, z_prev, action_onehot, embed_t):
        """Один шаг с реальным наблюдением -> посчитать prior и posterior."""
        h = self.step_deterministic(h_prev, z_prev, action_onehot)
        prior_mu, prior_std = self.prior(h)
        post_mu, post_std = self.posterior(h, embed_t)
        z = post_mu + post_std * torch.randn_like(post_std)
        return h, z, (prior_mu, prior_std), (post_mu, post_std)

    def imagine_step(self, h_prev, z_prev, action_onehot):
        """Шаг без наблюдения (для планирования): используем prior."""
        h = self.step_deterministic(h_prev, z_prev, action_onehot)
        mu, std = self.prior(h)
        z = mu + std * torch.randn_like(std)
        return h, z

    def decode(self, h, z):
        return self.decoder(torch.cat([h, z], dim=-1))

    def predict_reward(self, h, z):
        return self.reward_head(torch.cat([h, z], dim=-1)).squeeze(-1)


def action_to_onehot(a_idx, n_actions=N_ACTIONS, batch_size=1):
    oh = torch.zeros(batch_size, n_actions, device=DEVICE)
    oh[torch.arange(batch_size), a_idx] = 1.0
    return oh


def kl_divergence_gaussian(mu1, std1, mu2, std2):
    # KL(N(mu1,std1) || N(mu2,std2)), по элементам, потом сумма по последней оси
    var1, var2 = std1 ** 2, std2 ** 2
    kl = torch.log(std2 / std1) + (var1 + (mu1 - mu2) ** 2) / (2 * var2) - 0.5
    return kl.sum(dim=-1)


def collect_random_episodes(env_factory, n_episodes, max_steps, seed0=0):
    """Собирает эпизоды со случайной политикой для обучения world model."""
    episodes = []
    for ep in range(n_episodes):
        env = env_factory(seed=seed0 + ep)
        frame, info = env.reset(seed=seed0 + ep)
        frames, actions, rewards = [frame], [], []
        rng = np.random.RandomState(seed0 + ep)
        for t in range(max_steps):
            a = rng.randint(N_ACTIONS)
            frame, r, done, info = env.step(a)
            frames.append(frame)
            actions.append(a)
            rewards.append(r)
            if done:
                break
        env.close()
        episodes.append({
            "frames": np.stack(frames),          # (T+1, H, W, 3)
            "actions": np.array(actions),         # (T,)
            "rewards": np.array(rewards, dtype=np.float32),  # (T,)
        })
    return episodes


def train_rssm(model: RSSM, episodes, n_epochs=20, seq_len=16, batch_size=8,
               lr=1e-3, kl_weight=0.3, log_every=5, verbose=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Собираем все возможные подпоследовательности длины seq_len
    sequences = []
    for ep in episodes:
        T = len(ep["actions"])
        if T < 2:
            continue
        L = min(seq_len, T)
        for start in range(0, max(1, T - L + 1), max(1, L // 2)):
            end = min(start + L, T)
            if end - start < 2:
                continue
            sequences.append({
                "frames": ep["frames"][start:end + 1],
                "actions": ep["actions"][start:end],
                "rewards": ep["rewards"][start:end],
            })
    if verbose:
        print(f"training sequences: {len(sequences)}")

    history = []
    rng = np.random.RandomState(0)
    for epoch in range(n_epochs):
        rng.shuffle(sequences)
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_kl = 0.0
        n_batches = 0
        for bstart in range(0, len(sequences), batch_size):
            batch = sequences[bstart:bstart + batch_size]
            if not batch:
                continue
            L = min(s["actions"].shape[0] for s in batch)
            if L < 1:
                continue

            frames = torch.tensor(
                np.stack([s["frames"][:L + 1] for s in batch]), dtype=torch.float32
            ).permute(0, 1, 4, 2, 3)  # (B, T+1, C, H, W)
            actions = torch.tensor(
                np.stack([s["actions"][:L] for s in batch]), dtype=torch.long
            )
            rewards = torch.tensor(
                np.stack([s["rewards"][:L] for s in batch]), dtype=torch.float32
            )
            B = frames.shape[0]

            h, z = model.init_state(B)
            recon_loss = 0.0
            kl_loss = 0.0
            reward_loss = 0.0
            embeds = [model.encoder(frames[:, t]) for t in range(L + 1)]

            for t in range(L):
                a_oh = action_to_onehot(actions[:, t], batch_size=B)
                h, z, (p_mu, p_std), (q_mu, q_std) = model.observe_step(
                    h, z, a_oh, embeds[t + 1]
                )
                recon = model.decode(h, z)
                target = frames[:, t + 1]
                # Взвешиваем реконструкцию по "насыщенности" целевого пикселя
                # (max(RGB)-min(RGB)): стены/пол в MiniGrid почти серые
                # (низкая насыщенность), а агент и цель -- яркие насыщенные
                # цвета. Без этого веса маленький движущийся агент (мало
                # пикселей) тонет в обычном MSE, доминируемом фоном -- см.
                # REPORT.md, раздел "Failure modes".
                sat = target.max(dim=1, keepdim=True).values - target.min(dim=1, keepdim=True).values
                pix_weight = 1.0 + 8.0 * sat
                recon_loss = recon_loss + (pix_weight * (recon - target) ** 2).mean()
                kl_loss = kl_loss + kl_divergence_gaussian(q_mu, q_std, p_mu, p_std).mean()
                pred_r = model.predict_reward(h, z)
                reward_loss = reward_loss + F.mse_loss(pred_r, rewards[:, t])

            recon_loss = recon_loss / L
            kl_loss = kl_loss / L
            reward_loss = reward_loss / L
            loss = recon_loss + reward_loss + kl_weight * kl_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()

            epoch_loss += loss.item()
            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            n_batches += 1

        if n_batches == 0:
            continue
        avg = epoch_loss / n_batches
        history.append(avg)
        if verbose and (epoch % log_every == 0 or epoch == n_epochs - 1):
            print(f"epoch {epoch:3d}  loss={avg:.4f}  recon={epoch_recon/n_batches:.4f}  "
                  f"kl={epoch_kl/n_batches:.4f}")
    return history
