"""ST1 · Scene-Cluster Bootstrap vs frame/episode bootstrap (stretch, bonus +5).

So sánh độ rộng khoảng tin cậy 95% giữa:
  - episode bootstrap: resample từng lượt chạy độc lập (giả định độc lập, thường hẹp giả tạo);
  - scene-cluster bootstrap: resample cả cụm cảnh (cluster_id) có hoàn lại,
    tái sử dụng hàm CP4 ``scene_cluster_bootstrap_ci``.
"""
from __future__ import annotations


def episode_bootstrap_ci(ep_success, n_boot=400, seed=0, alpha=0.05):
    """Bootstrap từng lượt độc lập: mỗi lượt bootstrap là mẫu có hoàn lại kích thước N từ N lượt."""
    import numpy as np

    values = np.asarray(ep_success, dtype=float).ravel()
    n = values.size
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(values[idx]))
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (float(lo), float(hi))


def compare_bootstrap_widths(ep_success, cluster_ids, n_boot=400, seed=0, alpha=0.05):
    """Trả về dict gồm CI episode, CI cluster và độ rộng của cả hai."""
    import numpy as np

    from starter.diagnosis import scene_cluster_bootstrap_ci

    values = np.asarray(ep_success, dtype=float).ravel()
    ep_lo, ep_hi = episode_bootstrap_ci(values, n_boot=n_boot, seed=seed, alpha=alpha)
    cl_lo, cl_hi = scene_cluster_bootstrap_ci(values, cluster_ids, n_boot=n_boot, seed=seed, alpha=alpha)
    return {
        "episode_bootstrap_95": [float(ep_lo), float(ep_hi)],
        "cluster_bootstrap_95": [float(cl_lo), float(cl_hi)],
        "episode_width": float(ep_hi - ep_lo),
        "cluster_width": float(cl_hi - cl_lo),
        "width_ratio_cluster_over_episode": float((cl_hi - cl_lo) / (ep_hi - ep_lo)) if (ep_hi - ep_lo) > 0 else float("inf"),
        "n_episodes": int(values.size),
        "n_clusters": int(len(np.unique(np.asarray(cluster_ids)))),
        "mean_success": float(np.mean(values)) if values.size else 0.0,
    }


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lib.io import load_pack
    from lib import sim

    pack = load_pack(Path(__file__).resolve().parents[1] / "data" / "my_data")
    S = pack.scenarios
    sc_list = [
        {"v_init": float(S["v_init"][i]), "t_cut": float(S["t_cut"][i]),
         "gap_cut": float(S["gap_cut"][i]), "v_lead": float(S["v_lead"][i]),
         "gap_rear": float(S["gap_rear"][i])}
        for i in range(len(S["v_init"]))
    ]
    patched = np.array([
        sim.run_episode("PercMLP_plus", sc_list[i],
                        det_detect_delay_s=float(S["v2_patched_delay"][i]),
                        det_missed=bool(S["v2_patched_missed"][i]))["success"]
        for i in range(len(sc_list))
    ], dtype=float)
    print(compare_bootstrap_widths(patched, S["cluster_id"], n_boot=400, seed=13))
