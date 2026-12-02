# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyen Hoang Viet
- MSSV: 2A202603487
- Repo/commit: workspace Lab_Day18; chưa tạo commit theo yêu cầu giữ nguyên Git history.
- Môi trường: Windows, Python 3.12; core chạy offline, không dùng API key, GPU, Redis hay vector database.
- Lệnh kiểm tra: `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q`, `python lab/tools/test_lab.py lab/tests/student -q`, `python lab/src/benchmark.py`.

## Mục tiêu và kiến thức trọng tâm

Lab so sánh ba lớp memory của agent: hội thoại gần đây theo thread, summary compact theo thread và hồ sơ bền vững theo user. Baseline chỉ có lớp hội thoại; Advanced kết hợp cả ba. `estimate_tokens` dùng chung estimator ký tự xấp xỉ `ceil(len(text)/4)`, nên các số token dưới đây dùng để so sánh tương đối, không phải hóa đơn API.

`UserProfileStore` bảo vệ đường dẫn và lưu các field ổn định trong `User.md`. Extractor nhận diện fact, sửa nơi ở/nghề theo câu đính chính, chuẩn hóa preference thành các facet ngắn và không nhận các địa danh lịch sử nếu câu không khẳng định nơi ở hiện tại. Advanced nạp toàn bộ profile ở lượt đầu thread mới; các lượt kế tiếp chỉ đưa vào field liên quan đến câu hỏi. Summary và recent messages vẫn theo thread và được tính vào prompt.

## Phân tích root cause và thay đổi

### Recall Standard ban đầu: 0.714

Chạy từng câu recall với đúng protocol benchmark cho thấy 7/14 câu không đạt trọn điểm: style bị lưu thành câu dài không chứa facet “ngắn gọn”; pet đã được lưu nhưng không được chọn khi câu hỏi hỏi “nuôi con gì”; parser nghề không bắt được câu chuyển từ backend engineer sang MLOps engineer. Một số câu tổng hợp kết hợp các lỗi này. Sau khi lưu facet style, mở rộng cue truy hồi pet và nhận diện vế nghề sau “chuyển sang”, Standard đạt 14/14 điểm câu theo scorer (`recall=1.000`).

### Prompt Standard ban đầu cao hơn Baseline 80.2%

Trước cải tiến Baseline xử lý 12146 prompt token, Advanced 21892, tức cao hơn 80.2%. Advanced gửi lại toàn bộ profile ở mọi lượt; phần này lặp cả trong các lượt không cần cá nhân hóa. Standard gồm nhiều thread ngắn nên không vượt ngưỡng compact 600, vì vậy compaction không giảm phần lặp đó. Mình rút gọn cách lưu preference và chỉ inject các field liên quan sau lượt đầu thread. Prompt sau cải tiến là 15451, cao hơn Baseline 27.2%.

### Compaction, stale memory và correction

Ngưỡng 600 không kích hoạt trên Standard (0 compaction) và kích hoạt 13 lần trên Stress theo benchmark cuối. Ablation 300 giảm prompt Stress thêm nhưng tăng lên 28 compactions; ngưỡng 1200 chỉ compact 3 lần nhưng để prompt tăng lên 12963. Giữ 600 vì cân bằng chi phí prompt với tần suất nén; ngưỡng là điểm kích hoạt, không phải giới hạn token cứng.

Profile có thể tăng kích thước do metadata confidence/recency; bytes metadata được tính trong memory growth. Correction explicit ghi đè field cũ. B2 chỉ làm giảm khả năng truy hồi với fact confidence thấp, chỉ được quan sát một lần và đã quá hạn lượt; fact vẫn còn trong file để có thể audit/reassert. Summary hiện vẫn là heuristic trích các message cũ, nên có thể bỏ fact episodic hoặc giữ một đoạn đã lỗi thời. Stress benchmark kiểm tra profile recall chứ chưa chứng minh bảo toàn mọi chi tiết trong summary.

## Benchmark Before / After

Before là implementation trước vòng cải tiến; After chạy code hiện tại và state tạm sạch cho từng suite.

### Standard

| Giai đoạn | Agent | Agent tokens | Prompt tokens | Recall | Quality | Memory growth | Compactions |
|---|---|---:|---:|---:|---:|---:|---:|
| Before | Baseline | 2626 | 12146 | 0.000 | 0.00 | 0 B | 0 |
| Before | Advanced | 3117 | 21892 | 0.714 | 3.57 | 391 B | 0 |
| After | Baseline | 2626 | 12146 | 0.000 | 0.00 | 0 B | 0 |
| After | Advanced | 2968 | 15451 | 1.000 | 5.00 | 973 B | 0 |

### Long-context Stress

| Giai đoạn | Agent | Agent tokens | Prompt tokens | Recall | Quality | Memory growth | Compactions |
|---|---|---:|---:|---:|---:|---:|---:|
| Before | Baseline | 2534 | 21487 | 0.000 | 0.00 | 0 B | 0 |
| Before | Advanced | 3056 | 8963 | 1.000 | 5.00 | 440 B | 15 |
| After | Baseline | 2544 | 21567 | 0.000 | 0.00 | 0 B | 0 |
| After | Advanced | 2825 | 8222 | 1.000 | 5.00 | 639 B | 13 |

Phần ablation là lượt đo riêng trong `lab/results/ablation.txt`; bảng Before / After dùng lần benchmark cuối trong `lab/results/benchmark.txt`.
Response quality là proxy lexical theo công thức `5 × recall_points` (0–5), không phải đánh giá ngữ nghĩa của model. Agent tokens cộng user/assistant, prompt tokens cộng context từng lượt, gồm recall; recall score là trung bình câu; memory growth đo byte hồ sơ; compactions cộng theo các thread. Hai lần chạy benchmark sau cải tiến cho output giống nhau. Log và ablation ở `lab/results/benchmark.txt` và `lab/results/ablation.txt`.

### Ablation

| Suite / biến thể | Recall | Prompt tokens | Compactions |
|---|---:|---:|---:|
| Standard, inject field liên quan | 1.000 | 15398 | 0 |
| Standard, inject full profile mọi lượt | 1.000 | 19961 | 0 |
| Stress, threshold 300 | 1.000 | 7293 | 28 |
| Stress, threshold 600 | 1.000 | 8010 | 12 |
| Stress, threshold 1200 | 1.000 | 12963 | 3 |

Selective injection giảm 4563 token (**22.9%**) so với inject toàn profile trong ablation Standard. Ở Stress, giảm 277 token (**3.3%**) vì summary/compaction đã hạn chế phần lịch sử lặp. Threshold 300 tiết kiệm 717 token so với 600 nhưng tạo thêm 16 lần compaction; recall theo benchmark không đổi, song episodic-summary fidelity cần đánh giá riêng.

## Bonus B1 / B2 / B3

- **B1 — Confidence threshold:** extractor gán confidence xác định 0.95 cho câu khẳng định rõ và 0.45 cho câu có hedge như “có lẽ”. `LabConfig.confidence_threshold` quyết định ghi profile. Test đối chứng threshold 0.9 từ chối fact hedge nhưng nhận fact rõ; threshold 0.4 nhận fact hedge. Không chỉ khai báo config: test kiểm tra nội dung profile thật.
- **B2 — Memory decay:** metadata theo dõi số lượt, lần quan sát gần nhất và tần suất. Fact confidence thấp, chỉ được xác nhận một lần sẽ bị loại khỏi active recall khi quá 20 lượt; lặp lại hoặc fact confidence cao được giữ. Test dùng mốc 2 lượt và so fact đơn lẻ với fact được nhắc lại để kiểm soát kết quả. Rủi ro còn lại là fact còn đúng nhưng ít được nhắc có thể giảm khả năng recall; fact không bị xóa khỏi hồ sơ.
- **B3 — Live mode (chưa hoàn tất):** runner dùng key `.env` trước process env; GET `/v1/models` xác nhận model `gpt-5.6-luna` có sẵn và giá chính thức $0.20/1M input, $1.20/1M output. Runtime, runner, Cost Guard và report đã đồng bộ; không ghi key vào evidence. Rubric B3: code/config và cost guard đã có, nhưng so sánh offline/live chưa thể hoàn thành. Live smoke gặp `HTTP 429 OpenAIRateLimitError` ngay request Baseline: 1 attempt, 0 response, không có usage hay cost xác nhận, latency 1.668s; không retry và không chạy full evaluation. Guard giữ reserve $0.00015985 cho request này; cộng reserve $0.000164 của request lịch sử chưa rõ billing, tổng reserve $0.00032385, còn $0.09967615 theo tính toán bảo thủ. Dự toán trước smoke là 330 request mới, 331 tính cả request lịch sử; $0.066034 chi phí mới dự kiến, $0.066198 gồm reserve lịch sử. Không có response thành công nên truncation chưa đo được; B3 chưa đủ evidence để nhận +4.

| Suite | Agent | Recall | Quality proxy (0-5) | Offline input/output token estimates | Offline P50/P95 (ms) | Memory bytes | Compactions | Live status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Standard | Baseline | 0.000 | 0.00 | 12146 / 1041 | 0.012 / 0.244 | 0 | 0 | Blocked at smoke |
| Standard | Advanced | 1.000 | 5.00 | 15451 / 1684 | 5.531 / 7.613 | 973 | 0 | Blocked at smoke |
| Stress | Baseline | 0.000 | 0.00 | 21567 / 173 | 0.050 / 0.807 | 0 | 0 | Blocked at smoke |
| Stress | Advanced | 1.000 | 5.00 | 8222 / 583 | 6.020 / 8.526 | 639 | 13 | Blocked at smoke |

Offline input is an agent estimator; output tokens use `o200k_base`; wall latency is measured local runtime. These estimates are not API usage or billing. Live input/output tokens, P50/P95, cost, memory growth and compactions are unavailable because smoke returned no response/usage.

### Generalization ngoài benchmark (offline-only)

| Probe | Baseline recall | Advanced recall | Ghi chú |
|---|---:|---:|---|
| Paraphrase tên | 0/1 | 1/1 | Advanced truy hồi được qua câu hỏi diễn đạt lại. |
| Correction nghề | 0/1 | 1/1 | Advanced durable profile keeps Product Manager across sessions after correction; Baseline has only thread-local history. |
| Fact confidence thấp sau 21 lượt | 0/1 | 0/1 | Không nhắc lại fact cũ; kết quả là offline heuristic, chưa đo được hành vi LLM. |
| Fact mới ngoài benchmark (tên thú cưng) | 0/1 | 1/1 | Advanced lưu/truy hồi fact chưa có trong dataset. |

Kết quả và câu trả lời đầy đủ ở `lab/results/generalization-offline.json`. Đây là phép thử mở rộng thủ công, không thay dataset chuẩn; quality vẫn là proxy lexical. Không có bằng chứng live để kết luận memory có cải thiện chất lượng ngữ nghĩa khi dùng LLM thật.

## Verification và giới hạn

Kiểm tra cuối: `python lab/tools/test_lab.py` **57 passed, 1 cache-permission warning**; `python lab/tools/check_frozen.py` **39/39 protected files match**; `git diff --check` exit 0 (CRLF advisory only); `python -m py_compile lab/tools/live_evaluation.py` passed. Live smoke used 1 attempt and received `HTTP 429 OpenAIRateLimitError`; no response/usage, no retries, and no full live benchmark/probes. The current attempt and prior unresolved attempt each have a conservative budget reserve in `lab/results/live-evaluation.json`. Truncation was not observable without a successful response. Remaining limits include regex/cue-based Vietnamese extraction, heuristic summary, substring recall proxy, and no semantic judge.

## AI và tài liệu tham khảo

Codex (ChatGPT) assisted with rubric review, log analysis, implementation, and verification; one smoke request was attempted after approval and rejected without response/usage, so live evaluation did not proceed. Model and pricing references use official OpenAI documentation; rubric source is `docs/RUBRIC.md`. Benchmark datasets remain unchanged under `lab/raw-data/`.
