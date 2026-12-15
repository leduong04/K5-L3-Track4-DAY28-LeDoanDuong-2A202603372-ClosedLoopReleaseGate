"""ST2 · Săn biên va chạm hiếm bằng Cross-Entropy Method (CEM) (stretch, bonus +5).

Tìm tổ hợp (v_init, gap_cut, extra_delay_s) nguy hiểm nhất làm PercMLP_plus
va chạm hoặc min_ttc < 0,4 s với ngân sách 120 lượt gọi lib.sim.run_episode,
đối chiếu với lấy mẫu Monte Carlo đều (cùng ngân sách).
"""
from __future__ import annotations


def _danger_score(episode) -> float:
    """Điểm nguy hiểm: va chạm = 2.0; nếu không, càng gần va chạm càng cao."""
    import numpy as np

    if bool(episode.get("collided", False)):
        return 2.0
    gaps = np.asarray(episode.get("gaps_m", []), dtype=float)
    ego = np.asarray(episode.get("ego_speeds", []), dtype=float)
    lead = np.asarray(episode.get("lead_speeds", []), dtype=float)
    if gaps.size == 0:
        return 0.0
    v_close = ego - lead
    closing = v_close > 1e-6
    if not np.any(closing):
        return 0.0
    min_ttc = float(np.min(gaps[closing] / v_close[closing]))
    return float(max(0.0, 0.4 - min_ttc)) + (0.1 if min_ttc < 0.4 else 0.0)


def _sample(rng, mean, std, pop):
    import numpy as np

    x = rng.normal(loc=np.asarray(mean, dtype=float), scale=np.asarray(std, dtype=float), size=(pop, 3))
    x[:, 0] = np.clip(x[:, 0], 1.4, 2.0)       # v_init
    x[:, 1] = np.clip(x[:, 1], 1.0, 3.4)       # gap_cut
    x[:, 2] = np.clip(x[:, 2], 0.0, 0.8)       # extra_delay_s (mở rộng tới 0,8 s theo STRETCH.md)
    return x


def _evaluate(run_episode_fn, planner, params):
    sc = {"v_init": float(params[0]), "t_cut": 2.0, "gap_cut": float(params[1]), "v_lead": 0.05}
    ep = run_episode_fn(planner, sc, follower_mode="reactive", extra_delay_s=float(params[2]))
    return _danger_score(ep), ep


def cem_hunt(planner="PercMLP_plus", budget=120, seed=0, elite_frac=0.25, run_episode_fn=None):
    """CEM với ngân sách budget lượt gọi mô phỏng. Trả về best + lịch sử elite."""
    import numpy as np

    if run_episode_fn is None:
        from lib.sim import run_episode as run_episode_fn

    rng = np.random.default_rng(seed)
    mean = np.array([1.7, 2.2, 0.20], dtype=float)
    std = np.array([0.35, 1.1, 0.35], dtype=float)
    best = None
    history = []
    used = 0
    gen = 0
    pop = 20
    collision_hits = 0
    while used < budget:
        n = min(pop, budget - used)
        samples = _sample(rng, mean, std, n)
        scored = []
        for params in samples:
            score, ep = _evaluate(run_episode_fn, planner, params)
            if bool(ep.get("collided", False)):
                collision_hits += 1
            scored.append((score, params, ep))
            used += 1
        scored.sort(key=lambda t: t[0], reverse=True)
        elite_n = max(1, int(round(elite_frac * n)))
        elites = np.stack([p for _, p, _ in scored[:elite_n]])
        if best is None or scored[0][0] > best["danger"]:
            s, p, ep = scored[0]
            best = {"params": [float(p[0]), float(p[1]), float(p[2])], "danger": float(s),
                    "collided": bool(ep.get("collided", False))}
        history.append({"generation": gen, "best_danger": float(scored[0][0]),
                        "elite_mean": [float(v) for v in elites.mean(axis=0)]})
        mean = elites.mean(axis=0)
        new_std = elites.std(axis=0)
        std = np.clip(new_std, [0.03, 0.08, 0.04], [0.4, 1.2, 0.4])
        gen += 1
    return {"best": best, "history": history, "n_evals": int(used),
            "collision_hits": int(collision_hits), "planner": planner}


def monte_carlo_baseline(planner="PercMLP_plus", budget=120, seed=0, run_episode_fn=None):
    """Lấy mẫu đều (uniform) cùng ngân sách để đối chiếu."""
    import numpy as np

    if run_episode_fn is None:
        from lib.sim import run_episode as run_episode_fn

    rng = np.random.default_rng(seed)
    best = None
    hits = 0
    for _ in range(int(budget)):
        params = np.array([rng.uniform(1.4, 2.0), rng.uniform(1.0, 3.4), rng.uniform(0.0, 0.8)])
        score, ep = _evaluate(run_episode_fn, planner, params)
        if bool(ep.get("collided", False)):
            hits += 1
        if best is None or score > best[0]:
            best = (score, params, ep)
    return {"best": {"params": [float(best[1][0]), float(best[1][1]), float(best[1][2])],
                      "danger": float(best[0]), "collided": bool(best[2].get("collided", False))},
            "collision_hits": int(hits), "n_evals": int(budget), "planner": planner}


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cem = cem_hunt(seed=0)
    mc = monte_carlo_baseline(seed=0)
    print("CEM:", cem["best"], "collisions:", cem["collision_hits"], "evals:", cem["n_evals"])
    print("MC :", mc["best"], "collisions:", mc["collision_hits"])
