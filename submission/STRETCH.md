# Phần mở rộng (Stretch) · Lab Day 28

- MSHV: 2A202603372
- Mã nguồn: `stretch/cluster_bootstrap.py` (ST1), `stretch/cem_hunter.py` (ST2)

## ST1 (+5) · Bootstrap theo cụm cảnh so với bootstrap theo lượt

- Trên 60 kịch bản của dữ liệu MSHV 2A202603372, cấu hình đã vá (`PercMLP_plus` + det-v2 đã vá) đạt tỷ lệ thành công 59/60 = 0,983.
- Khoảng tin cậy 95% bootstrap theo lượt độc lập (episode bootstrap): [0,950; 1,000], độ rộng 0,0504.
- Khoảng tin cậy 95% scene-cluster bootstrap (15 cụm cảnh, tái sử dụng `scene_cluster_bootstrap_ci` ở CP4, seed 13): [0,950; 1,000], độ rộng 0,0500; tỉ lệ độ rộng cụm/từng lượt = 0,99.
- Nhận xét trung thực: với tỉ lệ thành công gần trần 1,0 và chỉ 1 lượt trượt, hai khoảng gần như trùng nhau; lợi thế của cluster bootstrap thể hiện khi tỉ lệ ở giữa và các lượt trong cùng cảnh tương quan mạnh (ví dụ kiểm thử đơn vị CP4 với 10 cụm toàn đạt/toàn trượt cho độ rộng cụm 0,55 so với Wilson hẹp hơn nhiều).

## ST2 (+5) · Săn biên va chạm bằng Cross-Entropy Method (CEM)

- Không gian tìm kiếm: `(v_init ∈ [1,4; 2,0] m/s, gap_cut ∈ [1,0; 3,4] m, extra_delay_s ∈ [0; 0,8] s)`, vật cản `t_cut = 2,0 s, v_lead = 0,05 m/s`, planner `PercMLP_plus`, tác nhân sau phản ứng (reactive). Ngân sách 120 lượt gọi `run_episode` cho cả CEM (quần thể 20/thế hệ, 6 thế hệ, elite 25%) và Monte Carlo đều.
- CEM tìm thấy điểm va chạm ngay từ thế hệ 0 và đạt 90/120 lượt trúng va chạm; điểm nguy hiểm nhất: `v_init = 2,00 m/s, gap_cut = 1,00 m, extra_delay_s = 0,73 s`. Phân phối elite hội tụ về `gap_cut` nhỏ (≈1,4–1,6 m) và `extra_delay_s` lớn (≈0,74–0,76 s).
- Monte Carlo đều (cùng ngân sách 120) cũng tìm thấy va chạm (điểm nhất `v_init = 1,91 m/s, gap_cut = 1,08 m, extra_delay_s = 0,58 s`) nhưng chỉ 20/120 lượt trúng va chạm.
- Kết luận: CEM hiệu quả hơn khoảng 4,5 lần theo tỉ lệ trúng va chạm (90 so với 20 trên cùng ngân sách) và hội tụ nhanh về vùng nguy hiểm; cả hai phương pháp đều xác nhận trục nguy hiểm chính là `gap_cut` nhỏ, và `extra_delay_s` chỉ phát huy tác dụng khi mở rộng tới 0,4–0,8 s (ở dải ≤ 0,2 s đường cong stress của lab phẳng).