# Bằng chứng chạy bài — Day18 Track3

Các file trong thư mục là output trực tiếp từ lần chạy cuối:

- `frozen-check.txt`: kiểm tra checksum file được bảo vệ.
- `pytest-core.txt`: full suite core, gồm autograder, hạ tầng và student tests.
- `pytest-student.txt`: chạy riêng chín test cá nhân, gồm B1/B2, provider fake và ablation.
- `pytest-smoke.txt`: smoke checks của hạ tầng và dữ liệu.
- `benchmark.txt`: hai lần chạy benchmark offline; cuối file ghi xác nhận hai output giống nhau.
- `benchmark-before.txt`: log benchmark trước vòng cải tiến, được giữ nguyên để đối chiếu.
- `ablation.txt`: profile selective/full và compaction thresholds 300/600/1200, mỗi lần với state sạch.

- `generalization-offline.json`: paraphrase, correction, stale-memory, and out-of-benchmark offline probes.
- `live-evaluation-preflight.json` and `live-evaluation.json`: model/pricing preflight and sanitized rate-limited smoke evidence; the prior ambiguous attempt remains recorded.
- `pytest-b3-live-final.txt`, `frozen-b3-live-final.txt`, and `git-diff-check-b3-live-final.txt`: final verification records.
- `pytest-b3-final.txt` and `frozen-b3-final.txt`: earlier pre-smoke verification snapshots; newer final logs are listed above.
Không sửa tay log, commit API key, hồ sơ người dùng thật hoặc môi trường ảo. Kết quả của phần live nếu có phải tách riêng, loại secret và ghi rõ môi trường/commit.
