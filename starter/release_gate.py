"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).
    """
    # B4: tụt hiệu năng phải mang dấu dương: 0,90 -> 0,58 cho drop = +0,32.
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Các trường trong `evidence`:
        - `manifest_valid`          (bool)
        - `replay_within_tol`       (bool)
        - `frame_drop_rate`         (float)
        - `min_slice_delta`         (float, ví dụ -0.07 nghĩa là có lát cắt tụt 7 điểm %)
        - `closed_loop_wilson_low`  (float, cận dưới 95 % Wilson của tỷ lệ thành công vòng kín)
        - `reactive_grid_crash_rate`(float, tỷ lệ ô va chạm trên lưới kịch bản với tác nhân phản ứng)
        - `stress_200ms_success`    (float, tỷ lệ thành công vòng kín khi cộng thêm 200 ms độ trễ)

    Sáu quy tắc cần kiểm tra (theo đúng tên khoá):
        - `R1_replay_reproducible`: `manifest_valid and replay_within_tol`
        - `R2_realtime_latency`   : `frame_drop_rate <= thresholds["max_frame_drop_rate"]`
        - `R3_slice_non_regression`: `min_slice_delta >= -thresholds["max_slice_regression"]`
        - `R4_closed_loop_wilson` : `closed_loop_wilson_low >= thresholds["min_wilson_low"]`
        - `R5_scenario_grid_safety`: `reactive_grid_crash_rate <= thresholds["max_grid_crash_rate"]`
        - `R6_latency_robustness` : `stress_200ms_success >= thresholds["min_stress_200ms_success"]`

    Quy tắc ra quyết định `decision`:
        1. `"ROLLBACK"` (chặn khẩn cấp) nếu suy giảm nghiêm trọng:
           `min_slice_delta < thresholds["rollback_slice_delta"]` HOẶC
           `reactive_grid_crash_rate > thresholds["rollback_crash_rate"]`.
        2. `"PROMOTE"` nếu không rơi vào ROLLBACK và **cả 6 quy tắc đều True**.
        3. `"HOLD"` trong các trường hợp còn lại (giữ lại để bổ sung dữ liệu / chạy bóng).

    Trả về `{"passed_all": bool, "rules": dict[str, bool], "failed_rules": list[str], "decision": str}`.
    """
    rules = {
        "R1_replay_reproducible": bool(evidence.get("manifest_valid")) and bool(evidence.get("replay_within_tol")),
        "R2_realtime_latency": float(evidence["frame_drop_rate"]) <= float(thresholds["max_frame_drop_rate"]),
        "R3_slice_non_regression": float(evidence["min_slice_delta"]) >= -float(thresholds["max_slice_regression"]),
        "R4_closed_loop_wilson": float(evidence["closed_loop_wilson_low"]) >= float(thresholds["min_wilson_low"]),
        "R5_scenario_grid_safety": float(evidence["reactive_grid_crash_rate"]) <= float(thresholds["max_grid_crash_rate"]),
        "R6_latency_robustness": float(evidence["stress_200ms_success"]) >= float(thresholds["min_stress_200ms_success"]),
    }
    failed_rules = [name for name, passed in rules.items() if not passed]
    passed_all = len(failed_rules) == 0
    rollback = (
        float(evidence["min_slice_delta"]) < float(thresholds["rollback_slice_delta"])
        or float(evidence["reactive_grid_crash_rate"]) > float(thresholds["rollback_crash_rate"])
    )
    if rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"
    return {
        "passed_all": bool(passed_all),
        "rules": rules,
        "failed_rules": failed_rules,
        "decision": decision,
    }


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Mỗi mục `candidate_reports[name]` có dạng:
        `{"gate": <kết quả từ evaluate_release_gate>, "closed_loop_wilson_low": float}`.

    Quy tắc:
        - Nhóm đạt cổng (`promoted`): các ứng viên có `gate["decision"] == "PROMOTE"`.
        - Nếu có ít nhất 1 ứng viên đạt cổng: chọn ứng viên có `closed_loop_wilson_low` cao nhất
          (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái tên ứng viên), đặt `action = "PROMOTE"`.
        - Nếu KHÔNG có ứng viên nào đạt cổng: giữ nguyên bản đang chạy `selected_candidate = "keep_v1"`,
          đặt `action = "HOLD_ALL"`.

    Trả về dict:
        `{"selected_candidate": str, "action": str, "promoted_candidates": list[str], "blocked_candidates": list[str]}`.
    """
    promoted = [
        name for name, report in candidate_reports.items()
        if (report.get("gate") or {}).get("decision") == "PROMOTE"
    ]
    blocked = [name for name in candidate_reports if name not in promoted]
    if not promoted:
        return {
            "selected_candidate": "keep_v1",
            "action": "HOLD_ALL",
            "promoted_candidates": promoted,
            "blocked_candidates": blocked,
        }
    def _wilson(name: str) -> float:
        report = candidate_reports[name]
        if "closed_loop_wilson_low" in report:
            return float(report["closed_loop_wilson_low"])
        return float((report.get("evidence") or {}).get("closed_loop_wilson_low", 0.0))
    max_wilson = max(_wilson(name) for name in promoted)
    tied = sorted(name for name in promoted if abs(_wilson(name) - max_wilson) <= 1e-12)
    return {
        "selected_candidate": tied[0],
        "action": "PROMOTE",
        "promoted_candidates": promoted,
        "blocked_candidates": blocked,
    }


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Mục tiêu thực chiến: `PercMLP` bị trần phanh yếu nên va chạm ở các ca cắt ngang sát.
    Thay vì bỏ hẳn `PercMLP`, hãy chọn cặp `(shield_ttc_s, shield_brake)` trên tập `tuning_scenarios`
    sao cho khi chạy `run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)`:
        1. Tỷ lệ va chạm (`collision_rate`) thấp nhất (lý tưởng = `0.0`).
        2. Trong các cặp đạt `collision_rate` nhỏ nhất, tối đa hoá điểm trung bình (`mean_score`, trong đó
           mỗi lượt không va chạm tính `progress * (0.8 ** near_misses) * (0.9 ** hard_brakes)` và va chạm = `0.0`)
           để tránh đặt `shield_ttc_s` quá lớn làm robot phanh gắt liên tục!

    Gợi ý không gian tìm kiếm: `shield_ttc_s` trong `[0.8, 1.1, 1.4, 1.8, 2.4]`, `shield_brake` trong `[1.6, 2.0, 2.3]`.
    Quy tắc hoà: nếu hai cặp có cùng `collision_rate` và cùng `mean_score` (chênh không quá `1e-9`), giữ cặp xuất hiện
    TRƯỚC khi duyệt lưới (vòng ngoài `shield_ttc_s` tăng dần, vòng trong `shield_brake` tăng dần).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_episode`), để bạn không phải đoán:
        - Lá chắn chỉ chạy khi bộ nhận thức đang thấy vật cản; TTC cảm nhận = `obs_gap / (v_ego - obs_v_lead)`.
          Khi TTC cảm nhận `< shield_ttc_s`, lệnh gia tốc bị ép `min(lệnh, -shield_brake)` (m/s²).
        - Lệnh còn đi qua hàng đợi độ trễ (mặc định cơ sở 0,10 s) trước khi robot thực thi.
        - Một lượt bị tính 1 lần `hard_brake` mỗi khi gia tốc thực thi xuống dưới `-1.95` m/s² (chuỗi bước liên tục
          chỉ tính 1 lần); do đó `shield_brake` = 1.6 không bao giờ gây `hard_brake`, còn 2.0 và 2.3 thì có.
        - Một lượt bị tính 1 lần `near_miss` khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.75` s.
        - Tham số `shield_brake` mặc định của `run_episode` là `2.2`, không nằm trong lưới `[1.6, 2.0, 2.3]`.
        - Mỗi lượt chạy dài 220 bước (11,0 s, dt = 0,05 s); đích `x_goal = 12.5` m; `success` cần `progress >= 0.78`.
    Trả về dict:
        `{"shield_ttc_s": float, "shield_brake": float, "tuning_collision_rate": float, "tuning_mean_score": float}`.
    """
    shield_grid = [(ttc, brk) for ttc in (0.8, 1.1, 1.4, 1.8, 2.4) for brk in (1.6, 2.0, 2.3)]
    best = None  # (ttc, brake, collision_rate, mean_score)
    for ttc_s, brake in shield_grid:
        collisions = 0
        score_sum = 0.0
        for sc in tuning_scenarios:
            ep = run_episode_fn(
                "PercMLP", sc, follower_mode="reactive",
                shield_ttc_s=float(ttc_s), shield_brake=float(brake),
            )
            if bool(ep.get("collided", False)):
                collisions += 1
                ep_score = 0.0
            else:
                ep_score = (
                    float(ep.get("progress", 0.0))
                    * (0.8 ** int(ep.get("near_misses", 0)))
                    * (0.9 ** int(ep.get("hard_brakes", 0)))
                )
            score_sum += float(ep_score)
        n = len(tuning_scenarios)
        crash_rate = float(collisions / n) if n else 0.0
        mean_score = float(score_sum / n) if n else 0.0
        if best is None:
            best = (float(ttc_s), float(brake), crash_rate, mean_score)
            continue
        _, _, best_crash, best_score = best
        better_crash = crash_rate < best_crash - 1e-12
        tie_crash_better_score = (
            abs(crash_rate - best_crash) <= 1e-9 and mean_score > best_score + 1e-9
        )
        if better_crash or tie_crash_better_score:
            best = (float(ttc_s), float(brake), crash_rate, mean_score)
    assert best is not None
    return {
        "shield_ttc_s": float(best[0]),
        "shield_brake": float(best[1]),
        "tuning_collision_rate": float(best[2]),
        "tuning_mean_score": float(best[3]),
    }


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói kịch bản ẩn (`t4d28-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống thực tế khắc nghiệt ngoài phân phối mẫu: mặt đường ướt giảm hiệu lực phanh, độ trễ
        tín hiệu cao & dao động, nhiễu đo khoảng cách, rớt khung cảm biến, người đi bộ dừng đột ngột giữa đường,
        và hành lang dài yêu cầu giữ đúng tốc độ tiến độ (không được đi bò rùa để né va chạm!).

    Đầu vào `obs` (dict tại mỗi bước 0,05 s):
        - `v_ego`        : float, vận tốc hiện tại của robot (m/s)
        - `v_cruise`     : float, vận tốc hành trình mục tiêu (m/s)
        - `obs_gap`      : float | None, khoảng hở đo được tới vật cản phía trước (m), `None` nếu đường trống
        - `obs_v_lead`   : float | None, vận tốc ước lượng của vật cản phía trước (m/s)
        - `obs_age_s`    : float, tuổi của khung cảm biến gần nhất (s; > 0 nếu vừa bị rớt khung)
        - `est_delay_s`  : float, độ trễ hệ thống ước lượng (s)
        - `road_wet`     : bool, True nếu mặt đường đang ướt (hiệu lực phanh thực tế bị giảm)
        - `base_perc_cmd`: float, lệnh gia tốc mà `PercMLP` đề xuất

    Đầu ra:
        - `a_cmd` (float) trong đoạn `[-2.4, +1.0]` m/s² (giá trị ngoài đoạn bị cắt về đoạn này).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_custom_policy_episode`; không phải lời giải):
        - Lệnh đi qua hàng đợi độ trễ `est_delay_s` rồi mới thực thi; lệnh phanh (âm) bị nhân với `brake_eff`
          của kịch bản (mặc định `1.0`; nhỏ hơn 1 nghĩa là phanh thực tế yếu đi, `road_wet` chỉ là cờ báo cho bạn).
        - `hard_brake` được tính 1 lần mỗi khi gia tốc THỰC THI (sau nhân `brake_eff`) xuống dưới `-1.95` m/s².
        - `near_miss` được tính 1 lần mỗi khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.70` s.
        - Mỗi lượt dài 220 bước (11,0 s, dt = 0,05 s); `x_goal` mặc định 12.5 m; `success` cần `progress >= 0.80`.

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        Không va chạm + hoàn thành tiến độ lộ trình + hạn chế suýt va (`near_miss`) và phanh giật (`hard_brake`).
    """
    v_ego = float(obs.get("v_ego", 0.0) or 0.0)
    v_cruise = float(obs.get("v_cruise", 1.65) or 1.65)
    v_ego = max(0.0, v_ego)
    v_cruise = float(np.clip(v_cruise, 0.4, 2.6))

    delay_s = float(obs.get("est_delay_s", 0.10) or 0.0)
    delay_s = float(np.clip(delay_s, 0.0, 0.60))
    age_s = float(obs.get("obs_age_s", 0.0) or 0.0)
    age_s = float(np.clip(age_s, 0.0, 1.0))
    road_wet = bool(obs.get("road_wet", False))

    # Đường trống: bám tốc độ hành trình, tránh tăng tốc/thắng gắt không cần thiết.
    if obs.get("obs_gap") is None:
        return float(np.clip(0.85 * (v_cruise - v_ego), -0.90, 0.95))

    obs_gap = float(obs.get("obs_gap"))
    obs_v_lead = obs.get("obs_v_lead")
    v_lead = 0.0 if obs_v_lead is None else max(0.0, float(obs_v_lead))

    # --- Bù trễ / khung cũ / nhiễu / ướt: dự đoán khoảng hở an toàn (stateless) ---
    # Khung càng cũ hoặc trễ càng lớn, vật cản có thể đã tiến gần hơn so với số đo.
    horizon = age_s + delay_s
    v_close_raw = max(0.0, v_ego - v_lead)
    # Vật cản phía trước có thể đã phanh/dừng trong lúc khung bị cũ: hạ tốc độ lead hiệu dụng.
    v_lead_eff = max(0.0, v_lead - min(v_lead, 1.1 * age_s))
    v_close = max(0.0, v_ego - v_lead_eff)
    noise_margin = 0.10 + 0.30 * age_s + 0.18 * delay_s + (0.12 if road_wet else 0.0)
    gap_pred = obs_gap - 0.55 * v_close_raw * horizon - noise_margin
    gap_pred = float(np.clip(gap_pred, 0.08, 60.0))

    # --- IDM giữ khoảng cách: s0 + headway + hạng tử tiếp cận, tăng khi ướt/trễ ---
    a_max = 0.85
    b_comf = 1.05 if road_wet else 1.35
    s0 = (1.02 if road_wet else 0.82) + 0.35 * delay_s + 0.55 * age_s
    time_headway = (1.00 if road_wet else 0.82) + 0.45 * delay_s + 0.45 * age_s
    dv = v_ego - v_lead_eff
    s_star = s0 + max(0.0, v_ego * time_headway + (v_ego * dv) / (2.0 * float(np.sqrt(a_max * b_comf))))
    free_term = 1.0 - (max(v_ego, 0.0) / max(v_cruise, 0.1)) ** 4
    a_cmd = a_max * (float(free_term) - (s_star / max(gap_pred, 0.08)) ** 2)

    # Trần tốc độ bám theo xe trước: giảm tốc tiếp cận theo kiểu mũ để không lao sát rồi phanh gắt.
    v_des_follow = v_lead_eff + 0.55 * max(gap_pred - s_star, 0.0) + 0.18 * max(gap_pred, 0.0) * 0.0
    a_follow = 1.15 * (v_des_follow - v_ego)
    a_cmd = min(float(a_cmd), float(a_follow))

    # --- Lá chắn TTC khẩn cấp ---
    ttc = (gap_pred / v_close) if v_close > 1e-4 else float("inf")
    ttc_thr = 1.12 + 0.55 * delay_s + 0.65 * age_s + (0.28 if road_wet else 0.0)
    emergency = False
    if ttc < ttc_thr:
        a_req = (v_close * v_close) / (2.0 * max(gap_pred - 0.35, 0.18))
        # Khô: giữ lệnh >= -1,90 để gia tốc thực thi không xuống dưới ngưỡng hard_brake (-1,95)
        # trong ca thường. Chỉ vượt trần này khi biên dừng sau trễ thực sự thiếu hụt
        # (a_req quá cao): lúc đó tránh va chạm quan trọng hơn một lần hard_brake.
        # Ướt: brake_eff < 1 làm lệnh bị nhân yếu đi nên cho phép lệnh tới -2,35.
        #Ướt luôn được phép phanh mạnh vì lệnh sau nhân brake_eff hiếm khi xuống dưới -1,95.
        dry_ok = bool(road_wet) or a_req <= 2.30
        brake_cap = 2.35 if (road_wet or not dry_ok) else 1.90
        emergency = not dry_ok
        shield_brake = float(np.clip(max(1.35 * a_req, 1.05), 0.0, brake_cap))
        if ttc < 0.45 and a_req > 2.30:
            shield_brake = 2.35
            emergency = True
        a_cmd = min(float(a_cmd), -shield_brake)

    # Trần phanh thường phía trên cả IDM: không để lệnh thường xuống dưới -1,90 trên đường khô.
    if not road_wet and not emergency:
        a_cmd = max(float(a_cmd), -1.90)

    return float(np.clip(a_cmd, -2.4, 1.0))
