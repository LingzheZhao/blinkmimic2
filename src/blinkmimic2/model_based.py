"""The policy-independent pieces of blinkmimic2's model-based training loop: the world-model fit, the imagined rollout
under any policy, the GAE targets, the critic fit and the learning-rate schedule. wm_update and critic_fit step the
optimizers they are given; imag_step, imagine, wm_update and critic_fit draw from torch's global generator in
train.py's order."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .mdp import flatten_state, unflatten_state


def err_floor(J: int, device) -> torch.Tensor:
    """Per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)."""
    return torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                      torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(device)  # fmt: skip


def feet(robot) -> list[int]:
    """Tracked-body indices of the two ankle-roll links (the feet of the contact reward); [] for other robots."""
    return [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if robot.name in ("g1", "mjlab_g1") else []


def lr_at(it: int, lr: float, decay_iters: int, lr_end: float) -> float:
    """Cosine learning rate from lr at iteration 0 to lr * lr_end at ``decay_iters``, constant after."""
    if it >= decay_iters:
        return lr * lr_end
    t0 = 0
    if it < t0:
        return lr
    span = 0.97 if lr_end == 0.03 else 1.0 - lr_end  # literal kept: default bitwise unchanged
    return lr * (lr_end + span * 0.5 * (1 + math.cos(math.pi * (it - t0) / (decay_iters - t0))))


def wm_rollout(wm, normalize_xi, s, a, a_prev, xi):
    """Open-loop world-model rollout over windows (B, k, ...) from the flat first states s[:, 0]: the predicted states
    (tuple of (B, k, ...)) and the contact logits (B, k, 2), or None without ``contact_modes``."""
    S = unflatten_state(s[:, 0])
    preds, logits = [], []
    for j in range(a.shape[1]):
        S, c = wm.step_c(S, a[:, j], a_prev[:, j], normalize_xi(xi[:, j]))
        preds.append(S)
        logits.append(c)
    S_hat = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))  # (B, k, ...)
    return S_hat, torch.stack(logits, 1) if wm.contact_modes else None


def wm_err(wm, floor, S_hat, logits, s1, mask, weight=None, contact_bce=None):
    """Masked squared state error of a rollout normalized by the increments' std (at least ``floor``), summed over the
    window and averaged over the batch, and the per-window error of the last step (B,). ``contact_bce(logits, S1)``
    enters with weight 0 when logits are given."""
    std = torch.maximum(wm.inc_norm.std(), floor)
    S1 = unflatten_state(s1)
    e = (wm.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    loss = e
    if logits is not None:
        loss = loss + 0.0 * contact_bce(logits, S1)
    if weight is not None:
        loss = loss * weight.unsqueeze(-1)
    return (loss * mask).sum() / s1.shape[0], e[:, -1]


def _mirror_windows(mirror, w: dict, n: int) -> dict:
    """Replace the first n windows by their mirror images (states, actions, sim context)."""
    out = dict(w)
    ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
    for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
        out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    return out


def wm_update(wm, opt, buffer, mirror, batch: int, window: int, mirror_share: float, rollout, err):
    """One world-model step on ``batch`` buffer windows of ``window`` transitions, the first ``int(batch *
    mirror_share)`` of them mirrored. ``rollout(s, a, a_prev, xi)`` and ``err(S_hat, logits, s1, mask, weight)`` are
    wm_rollout and wm_err with their first arguments bound. Returns the loss per window step and the masked mean error
    of the last step."""
    w = buffer.sample_windows(batch, window)
    w = _mirror_windows(mirror, w, int(batch * mirror_share))
    S_hat, logits = rollout(w["s"], w["a"], w["a_prev"], w["xi"])
    loss, e_last = err(S_hat, logits, w["s1"], w["mask"], None)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    opt.step()
    m = w["mask"][:, -1]
    return loss.detach() / window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def sample_valid_starts(buffer, B: int, hist: int, horizon: int, motion):
    """B imagination starts with ``horizon`` frames left in their clip, and their observation history rows: one draw
    of 2B candidates, the valid ones first in draw order, the first B kept (invalid ones only when fewer than B
    candidates are valid)."""
    s, h = buffer.sample_starts(2 * B, hist, 0.0, 0.5)
    f = s["f"]
    ok = f + horizon <= motion.clip_end[motion.clip_id[f]]
    idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
    return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}


def imag_step(policy, wm, mdp, S, o_hist, a_prev, f, xi, xi_n):
    """One imagined control: a = policy(o_hist, f, S), the world model's next state, the next frame and the next noisy
    observation appended to the history. ``policy`` gets the observation history (B, hist, obs_dim), the reference rows
    f (B,) of the current control and the state tuple, and returns the action (B, J). Returns (S1, a, o_hist1, f1)."""
    a = policy(o_hist, f, S)
    S1 = wm.step(S, a, a_prev, xi_n)
    f1 = f + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1


def imagine(policy, wm, mdp, S, o_hist, a_prev, f, xi, xi_n, horizon: int):
    """``horizon`` imag_step calls from S. Returns the lists of the reached states, the actions, the previous actions
    (a_prev first) and the reached frames, each of length ``horizon``."""
    Ss, As, Aps, Fs = [], [], [], []
    for _ in range(horizon):
        Aps.append(a_prev)
        S, a, o_hist, f = imag_step(policy, wm, mdp, S, o_hist, a_prev, f, xi, xi_n)
        a_prev = a
        Ss.append(S), As.append(a), Fs.append(f)
    return Ss, As, Aps, Fs


def gae_targets(V, rews, dones, gamma: float, lam: float):
    """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
    R = V[-1]
    targets = []
    for t in range(rews.shape[0] - 1, -1, -1):
        R = rews[t] + gamma * (1 - dones[t]) * ((1 - lam) * V[t + 1] + lam * R)
        targets.append(R)
    return torch.stack(targets[::-1])


def critic_fit(critic, opt, X, rews, dones, vmax: float, epochs: int, minibatches: int, targets, loss, counts):
    """GAE(lambda) targets over imagined transitions and critic regression epochs. X (H+1, B, in_dim) are the critic
    inputs; values and targets are clamped to ``vmax``. ``targets(V, rews, dones)`` and ``loss(X, Y)`` compute the
    targets and the regression loss; ``counts`` (3,) accumulates the clamped share of the values, that of the targets
    and the number of fits. Returns the loss of the last minibatch."""
    dev = X.device
    v_loss = torch.zeros((), device=dev)
    critic.norm.update(X)
    with torch.no_grad():
        Vx = critic(X)
        counts[0].add_((Vx > vmax).float().mean())
        Vx = Vx.clamp(max=vmax)
        Y = targets(Vx, rews, dones)  # (H, B)
        counts[1].add_((Y > vmax).float().mean())
        counts[2].add_(1.0)
        Y = Y.clamp(max=vmax)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), Y.reshape(-1)
    n = Xf.shape[0]
    mb = n // minibatches
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            v_loss = loss(Xf[idx], Yf[idx])
            opt.zero_grad(set_to_none=True)
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
    return v_loss
