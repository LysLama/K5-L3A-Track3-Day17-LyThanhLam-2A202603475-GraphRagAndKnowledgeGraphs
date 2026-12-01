# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Lý Thành Lâm · **MSSV:** 2A202603475 · **Provider / model:** `LLM_PROVIDER=openai` (Cloudflare Workers AI OpenAI-compatible endpoint), `MODEL_STRONG=@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `MODEL_FAST=@cf/mistralai/mistral-small-3.1-24b-instruct`

---

## 0. Đọc repo (mục 0.1)

1. **Tính công bằng của benchmark & cộng dồn token đa luồng (`kb/llm.py`, `kb/flat_rag.py`):**
   - Mọi hệ thống đều gọi chung hàm `llm.chat()` và `flat_rag.generate()` (cùng `MODEL_STRONG`, cùng `ANSWER_SYSTEM`, cùng `max_tokens=500`), chỉ khác nhau ở phần `context` đầu vào. `benchmark.run_one()` gọi `llm.reset_usage()` trước/sau mỗi câu và tách riêng chi phí của `judge` nên chỉ đo đúng chi phí hệ thống. Cache (`out/cache/llm_cache.jsonl`) phát lại `sec` gốc khi cache hit để độ trễ không bị bóp méo.
   - Mỗi thread giữ bộ đếm riêng trong `threading.local()` (`_local.usage`). Trong `llm.imap()` / `llm.pmap()`, mỗi worker reset bộ đếm cục bộ trước khi chạy và cộng dồn kết quả vào `parent = usage()` của thread cha qua `_merge(parent, child)` được bảo vệ bởi `_lock`.
2. **Metadata của `data/raw/*.md` (`kb/crawl.py`):**
   - Front-matter gồm: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (khi đọc bằng `read_page()` bổ sung `slug` và `markdown`).
   - Cách dùng: `section` dùng để loại so sánh cùng mục trong `find_near_duplicates()` (Part 4) và tạo cạnh `IN_SECTION` (Part 5); `prev/next` và `links` dùng cho `tool_follow_links()` (Part 3) và cạnh `NEXT`, `LINKS_TO` (Part 5); `symbols` tạo cạnh `MENTIONS`, `MEMBER_OF` tới `obj:<Object>`, hợp nhất nút trong `llm_layer` và tính cạnh `RELATED` ở `derived_layer` (Part 5).
3. **Phân loại câu hỏi (`data/questions.json`, 25 câu):**
   - Gồm 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - **Dự đoán trước khi chạy:** `flat` sẽ yếu ở `conflict` (`q11`), `multi_hop` (`q06`, `q17`, `q18`, `q23`), `cross_component` (`q09`, `q10`, `q14`) và `aggregation` (`q07`, `q21`) do cần gom bằng chứng từ nhiều trang hoặc nhận diện mâu thuẫn (đối chiếu ở mục 7).

---

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng cộng** | **110** |

- **Trang dài nhất:** `graph-nexus-timeline-js-api` (41,246 ký tự; thứ hai `graph-nexus-timeline-react-api`: 34,757 ký tự). **Trang ngắn nhất:** `examples-teammessages` (105 ký tự). Tổng dung lượng markdown: 443,612 ký tự (~111K token).
- **Số cặp gần trùng (Jaccard shingle 5 từ ≥ 0.5, khác section):** **16 cặp**, toàn bộ giữa `timeline-react-*` và `timeline-js-*` (cao nhất: `handling-time` 0.978, `time-zones` 0.967, `entities` 0.853; thấp nhất: `handling-events` 0.523).
- **Top API symbols (theo số trang xuất hiện):** `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options` / `Chart.setProperties` / `Chart.merge` / `Graph.neighbours` / `Chart.expand` (cùng 6 trang).
- **Nhận xét:** Có 3 đặc điểm khiến chunk-level retrieval dễ gặp khó: (1) **trùng lặp chéo nặng** giữa 21 trang `timeline-react` và 24 trang `timeline-js` làm loãng top-k chunk; (2) **thông tin rải nhiều trang** khi một câu hỏi kết nối hai tính năng hoặc tính năng với chính sách (ví dụ `combos` + `map-mode` ở `q09`, `aggregate-links` + `alpha-beta-features` ở `q17`, `deprecation-process` + `upgrading` ở `q18`); (3) **mâu thuẫn ẩn giữa các trang khác section** (PDF Export ở `features` vs `about/security` và `integrations/third-party-libraries`), khó lộ ra nếu top-k chỉ trúng một phía.

---

## 2. Chunking, BM25, RRF và Flat RAG

Cả 20/20 offline test trong `tests/test_offline.py` pass (`python -m pytest -q`). Thống kê chunking trên 110 trang: `fixed` tạo **499 chunks** (median 1,200 ký tự, max 1,200); `heading` tạo **808 chunks** (median 386 ký tự, max 3,577). So sánh top-6 gold-page recall trên toàn bộ 23 câu có gold (`fixed` trung bình **0.920**, đạt full gold 19/23; `heading` trung bình **0.935**, đạt full gold 20/23), tiêu biểu 6 câu:

| Câu hỏi | Loại | Gold page(s) | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|---|
| `q01` | `single_hop` | `graph-nexus-integrations-webgl` | Có (1.00) | Có (1.00) |
| `q06` | `multi_hop` | `self-links`, `graph-centrality` | Đủ 2/2 (1.00) | Đủ 2/2 (1.00) |
| `q09` | `cross_component` | `map-mode`, `combos` | 1/2 (0.50) | 1/2 (0.50) |
| `q11` | `conflict` | `pdf-export`, `security`, `third-party-libraries` | **2/3 (0.67)** — sót `pdf-export` | **Đủ 3/3 (1.00)** |
| `q18` | `multi_hop` | `deprecation-process`, `upgrading` | 1/2 (0.50) | 1/2 (0.50) |
| `q23` | `multi_hop` | `performance`, `combos`, `layout-basics` | Đủ 3/3 (1.00) | Đủ 3/3 (1.00) |

- **Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25:** Nhiều mục con rất ngắn (ví dụ `## Dependencies` trong `pdf-export` chỉ có 1 câu *"None. The PDF writer is built into Nexus..."*). Nếu dùng `fixed`, đoạn này bị lẫn vào cửa sổ 1,200 ký tự dài nên BM25 phạt độ dài tài liệu và trượt khỏi top-6 ở `q11`; với `heading`, breadcrumb `"PDF Export > Dependencies"` lặp lại đúng từ khóa truy vấn trong chunk ngắn nên kéo `pdf-export` vào top-6. Đồng thời `tokenize()` tách cả tên có dấu chấm và `camelCase` (`GraphNexus.webGLSupport()` → `graphnexus.webglsupport`, `web`, `gl`, `support`), giúp BM25 khớp được cả câu hỏi dùng tên hàm chính xác lẫn câu diễn đạt tự nhiên (*"WebGL support"*).

---

## 3. Agentic loop (*Sufficient Context*)

Hàm `judge()` dùng `llm.parse_json(..., default={})`, ép kiểu an toàn và luôn chuẩn hoá `action="answer"` khi `sufficient=True` hoặc gặp JSON/action không hợp lệ. Vòng lặp `answer()` dừng đúng 3 điều kiện: (1) judge chọn `answer`/`sufficient=True`, (2) `stuck` (tool không bổ sung chunk/trang mới), (3) hết `max_steps=4`.

| Câu | Loại | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---:|---|---|
| `q01` | `single_hop` | 1 | `answer()` | `sufficient=True` (bước 1) |
| `q23` | `multi_hop` | 4 | `open_page(about-performance)` → `open_page(basics-combos)` → `search(combos speed up layouts)` → `open_page(layout-basics)` | Hết `max_steps=4` |
| `q24` | `unanswerable` | 3 | `search(commercial Nexus license cost...)` → `search(commercial Nexus license pricing)` → `open_page(graph-nexus-commercial-license-cost-per-developer-seat)` | `stuck` (trang không tồn tại, không thêm evidence) |

*(Ghi chú thực nghiệm: trên toàn bộ 25 câu, controller `mistral-small-3.1-24b-instruct` ưu tiên `search` và `open_page` chứ không gọi `follow_links`, vì lượt `tool_search` mở đầu đã đưa sẵn các trang đích vào danh sách slug.)*

- **Chi phí so với `flat`:** `agentic` tốn trung bình **2.44 lời gọi LLM/câu** (tăng +1.44 lời gọi fast judge so với `flat` 1.0), **2,458 input / 100 output tokens** (so với `flat` 1,025 / 59), độ trễ **5.57s** (gấp 2.3× `flat` 2.41s), và chi phí **`$0.000963`/câu** (gấp **2.2×** `flat` `$0.000434`/câu), trong khi accuracy đạt 92% (thấp hơn `flat` 94%).

---

## 4. Compiled wiki + phát hiện mâu thuẫn

- **Dòng `CONFLICT:` tìm được** (trích nguyên văn từ `data/wiki/export.md` và `data/wiki/_lint.md`):
  > `CONFLICT: [graph-nexus-integrations-third-party-libraries] says PDF export needs PDFKit, while [graph-nexus-api, graph-nexus-features-pdf-export, site] say PDF export needs no dependency [graph-nexus-integrations-third-party-libraries] vs [graph-nexus-api, graph-nexus-features-pdf-export, site].`
- **Kiểm chứng trên trang gốc:** Xác nhận mâu thuẫn có thật 100%: `graph-nexus-features-pdf-export.md` (`## Dependencies`) ghi *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*, trong khi `graph-nexus-about-security.md` ghi *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."* và `graph-nexus-integrations-third-party-libraries.md` ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit."* Ngoài ra `_lint.md` ghi nhận tổng cộng 19 dòng (phát hiện thêm căng thẳng về `obfuscation-requirements` và `WCAG 2.0 vs 2.1`, nhưng cũng có một số dòng false-positive từ các phát biểu bổ sung nhau chứ không mâu thuẫn).
- **Chi phí index wiki (`out/index_costs.json`):** **132 lời gọi** (110 fast `page_notes` + 22 strong `compile_topic`), **194,171 token vào / 37,466 token ra**, 765.2s LLM time, **`$0.1077` USD** (đã loại 16 trang near-duplicate).

---

## 5. Knowledge graph 3 lớp

Tổng đồ thị đầy đủ (`out/graph.json`): **1,185 nodes**, **4,655 edges**. Chi phí index (`out/index_costs.json`): **110 lời gọi** strong, **118,749 token vào / 56,970 token ra**, 1,077.8s LLM time, **`$0.1631` USD**.

| Nhóm | Loại node / quan hệ | Số lượng | Lớp |
|---|---|---:|---|
| **Nodes (1,185)** | `Symbol` (266), `Page` (110), `Section` (11), `Object` (11) | 398 | `deterministic` |
| | `Feature` (189), `Option` (155), `Value` (117), `Method` (103), `Component` (83), `Library` (59), `Mode` (55), `Event` (26) | 787 | `llm` |
| **Edges (4,655)** | `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1,242 | `deterministic` |
| | `CONFIGURED_BY` (281), `REQUIRES` (250), `PART_OF` (236), `DEFAULT_IS` (99), `ALTERNATIVE_TO` (98), `INCOMPATIBLE_WITH` (67), `IGNORES` (50), `REPLACED_BY` (28) | 1,109 | `llm` |
| | `MENTIONED_IN` (1,364), `RELATED` (940) | 2,304 | `derived` |

- **Tỉ lệ triple bị loại (trên 1,181 raw LLM triples):** sai ontology/quan hệ **0.3%** (3), sai `evidence` **5.2%** (62), rỗng/self-loop **0.6%** (7); giữ lại **93.9%** (1,109 triples, trong đó 19 thực thể sai loại được chuẩn hoá về `Feature`).
- **3 triple hữu ích nhất:**
  1. `map mode -[INCOMPATIBLE_WITH]-> 3D view` `[graph-nexus-features-3d-view]` — *"map mode is always 2D"* (trả lời thẳng `q10`).
  2. `centrality metrics -[IGNORES]-> selfLinks` `[graph-nexus-features-self-links]` — *"don't consider self links in their calculations"* (trả lời thẳng `q06`).
  3. `Nexus -[REQUIRES]-> PDFKit` `[graph-nexus-about-security]` — *"requires importing PDFKit"* (tạo bằng chứng đối lập cho `q11`).
- **1 triple sai lọt qua bộ lọc và vì sao lọt:** `Chart.export -[REPLACED_BY]-> None` `[graph-nexus-features-pdf-export]` với evidence `"None. The PDF writer is built into Nexus"`. Triple này sai hoàn toàn về ngữ nghĩa (câu gốc trả lời mục `## Dependencies`, không hề nói `Chart.export` bị thay thế bởi `None`), nhưng vẫn lọt qua vì `REPLACED_BY` hợp lệ trong ontology và chuỗi evidence xuất hiện nguyên văn trên trang — cho thấy `evidence_ok()` chỉ kiểm tra **khớp chuỗi/từ vựng**, chưa kiểm tra **suy diễn ngữ nghĩa (entailment)**.

---

## 6. GraphRAG

- **Phân tích `q11` (mâu thuẫn PDF Export):** `seeds()` bắt được 5 thực thể (`ent:pdf export`, `ent:require`, `ent:export`, `ent:nexus`, `ent:party`) + 3 trang BM25. Sau `expand(hops=2)` với `HUB_DEGREE=40`, subgraph chứa **339 nodes, 784 edges** (79 trang được chạm tới). `textualize()` chọn 6 trang: `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-timeline-js-export`, `graph-nexus-timeline-react-export`, `graph-nexus-integrations-third-party-libraries`, `graph-nexus` — đạt **3/3 gold pages**, đưa hai trang mâu thuẫn chính lên hạng #1–#2 (trong khi `flat` top-6 đẩy `pdf-export` xuống hạng #6). Tuy nhiên ở bước sinh câu trả lời, do có thêm nhiều cạnh `timeline-*-export` và chỉ gắn 1 chunk/trang, generator vẫn chưa nêu rõ mâu thuẫn nên đạt `0.5`.
- **Ảnh hưởng khi bỏ hub cut-off (`HUB_DEGREE=∞`):** Ở `q11`, subgraph phình từ **339 nodes / 784 edges** lên **592 nodes / 2,012 edges** (gấp **2.6×** số cạnh), khiến `about-security` bị tụt hạng sau `timeline-js-export`. Trên trung bình 25 câu, subgraph nổ từ **346.3 nodes / 832.4 edges** lên **705.8 nodes / 2,201.2 edges** (kéo >59% đồ thị vào ngữ cảnh qua các siêu hub như `page:graph-nexus-api-signatures` bậc 211, `page:graph-nexus` bậc 148, `ent:timeline` bậc 108, `ent:nexus` bậc 92), làm nhiễu xếp hạng `MAX_FACTS=40`.

---

## 7. Benchmark

### Bảng chính (`out/benchmark.md`)

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 28% | 0% | 2.58 | 1.0 | 74 / 39 | 0.0001 | 0 |
| flat | **94%** | 93% | 2.41 | 1.0 | 1025 / 59 | 0.0004 | 0 |
| agentic | 92% | 92% | 5.57 | 2.4 | 2458 / 100 | 0.0010 | 0 |
| wiki | 76% | 85% | 2.03 | 1.0 | 1027 / 32 | 0.0004 | 0 |
| graph | 76% | 78% | 2.95 | 1.0 | 2193 / 57 | 0.0008 | 0 |
| hybrid | 90% | **100%** | 2.97 | 1.0 | 2366 / 56 | 0.0008 | 0 |

### Accuracy theo loại câu hỏi

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| `aggregation` (n=2) | 25% | 75% | 75% | 50% | 75% | **100%** |
| `conflict` (n=1) | 50% | 50% | 50% | **100%** | 50% | 50% |
| `cross_component` (n=3) | 0% | **100%** | **100%** | 33% | 67% | 67% |
| `multi_hop` (n=4) | 75% | **100%** | **100%** | 62% | 88% | **100%** |
| `single_hop` (n=13) | 23% | **96%** | 92% | 88% | 73% | 92% |
| `unanswerable` (n=2) | 0% | **100%** | **100%** | **100%** | **100%** | **100%** |

1. **Hệ thống thắng ở từng loại câu (đối chiếu mục 0.1):** Trái với dự đoán ban đầu, `flat` thắng hoặc đồng hạng nhất ở **4/6 nhóm** (`single_hop` 96%, `multi_hop` 100%, `cross_component` 100%, `unanswerable` 100%) nhờ tài liệu SDK chứa tên API/tính năng rất rõ ràng cho BM25+breadcrumb. Đúng như dự đoán ở mục 0.1, `wiki` là hệ thống **duy nhất đạt 100% ở `conflict` (`q11`)** vì bước biên dịch trước đặt hai nguồn mâu thuẫn cạnh nhau thành dòng `CONFLICT:`, còn `hybrid` đạt **100% gold-page recall** và thắng ở `aggregation` (100% ở `q07` + `q21`).
2. **Gold-page recall vs accuracy:** Recall cao là điều kiện cần nhưng **không đủ**. Có nhiều ca `recall = 1.0` nhưng điểm < 1.0: `flat/q11` (0.5 — đủ cả 3 trang nhưng generator chỉ chọn PDFKit mà bỏ qua mâu thuẫn), `wiki/q06,q07,q10` (0.0 — trang wiki có trích nguồn đúng nhưng bước nén tối đa 10 facts/trang làm rớt chi tiết quan trọng), `graph/q03` (0.5 — chạm đúng trang `layout-basics` nhưng `textualize()` chỉ lấy 1 chunk/trang nên mất đoạn giải thích `force-directed`), và `hybrid/q14` (0.0 — có đúng trang nhưng generator quá thận trọng nên từ chối trả lời).
3. **Điểm hoà vốn (Break-even):**
   - `wiki` (`$0.1077` index, `$0.000372`/q) tiết kiệm `$0.000061`/q so với `flat` (`$0.000434`/q) nhờ câu trả lời ngắn hơn (32 vs 59 output tokens) → hoà vốn sau **`0.1077 / 0.000061 ≈ 1,760` câu hỏi**, nhưng đánh đổi mất 18 điểm % accuracy.
   - `graph` (`$0.1631` index, `$0.000772`/q) và `hybrid` (`$0.1631` index, `$0.000820`/q) **đắt hơn `flat` trên chính mỗi câu hỏi** (+`$0.000338` và +`$0.000387`/q do thêm ~1,200 input tokens cho graph facts) → **không bao giờ hoà vốn về chi phí token so với `flat`**. Nếu so với `agentic` (`$0.000963`/q), `wiki` hoà vốn sau ~182 câu, `graph` sau ~851 câu, `hybrid` sau ~1,142 câu.
4. **Kiểm tra tay 5 câu của judge & thiên lệch cùng model:**
   - Kết quả kiểm tra tay: **đồng ý 3/5 (60%)** — đồng ý ở `flat/q11` (0.5), `wiki/q11` (1.0), `hybrid/q14` (0.0); **không đồng ý 2/5**: (i) `hybrid/q07` trả lời giống hệt `flat/q07` (đều sót `betweenness`) nhưng judge chấm `1.0` thay vì `0.5` (bất nhất nội bộ); (ii) `agentic/q07` trả lời đủ cả 3 độ đo nhưng judge phạt `0.5` vì bắt bẻ cụm `"ignores link direction"` so với `"not affected by link direction"` dù chính câu hỏi dùng từ `"ignores"`. Ngoài ra, `closed_book/q03` bỏ sót tên `"organic"` nhưng vẫn được judge chấm `1.0` — phản ánh thiên lệch tự ưu tiên / nới lỏng khi judge dùng chung model với generator (Zheng et al. 2023; Panickssery et al. 2024).
5. **Ý nghĩa thống kê (Bootstrap 95% CI, 1,000 lần, seed=42):**
   - `flat − hybrid`: +4.0 pp, 95% CI `[-4.0, +14.0]` pp (chứa 0 → **chưa đủ bằng chứng**).
   - `flat − agentic`: +2.0 pp, 95% CI `[0.0, +6.0]` pp (chứa 0 → **chưa đủ bằng chứng**).
   - `flat − graph`: +18.0 pp, 95% CI `[+6.0, +32.0]` pp (**có ý nghĩa**); `flat − wiki`: +18.0 pp, 95% CI `[+4.0, +36.0]` pp (**có ý nghĩa**); `hybrid − graph`: +14.0 pp, 95% CI `[+4.0, +26.0]` pp (**có ý nghĩa**); `flat − closed_book`: +66.0 pp, 95% CI `[+50.0, +82.0]` pp (**có ý nghĩa**). Với `n=25`, thường cần chênh lệch **≥ 14–18 điểm %** mới có ý nghĩa thống kê.
- **Giới hạn:** Cỡ mẫu nhỏ (`n=25`, đặc biệt `conflict` chỉ có `n=1` và `aggregation` `n=2`), chỉ chạy 1 lần (cached), judge dùng chung model với generator. Đơn giá Cloudflare Workers AI trong `.env` (`strong: 0.293/2.253`, `fast: 0.351/0.555` USD/1M tokens) là bảng giá công bố thực tế, không phải placeholder.

### Bonus (+5) — Global Summaries (Louvain + Map-Reduce, `kb/global_rag.py`)

Áp dụng `networkx.community.louvain_communities(resolution=1.0, seed=42)` trên đồ thị vô hướng bỏ cạnh cấu trúc tạo ra **45 cộng đồng** (kích thước TB 25.8 node); tóm tắt toàn bộ bằng `MODEL_FAST` tốn 45 calls (62,316 in / 12,200 out, **`$0.0286`**). Đo Global Search (Map-Reduce) trên 2 câu `aggregation`:
- `q07` (centrality direction): chạm 2 cộng đồng (`recall=1.0`), tổng hợp đủ cả Betweenness, PageRank, Closeness và EigenCentrality (judge chấm `0.5` do thêm Degree/Closeness từ `examples-centrality`), tốn 13 calls (`$0.00661`).
- `q21` (5 ngôn ngữ WebGL không hỗ trợ): chạm đúng cộng đồng chứa `webgl` (`recall=1.0`), nhưng việc nén mỗi cộng đồng xuống ≤ 180 từ làm rớt danh sách 17 ngôn ngữ chi tiết nên hệ thống từ chối trả lời (lưu ý: LLM judge chấm nhầm `1.0` vì hiểu lầm reference — thêm một bằng chứng lỗi của LLM-as-judge), tốn 13 calls (`$0.00637`).
- **Kết luận bonus:** Global Summaries giúp gom thông tin tổng quan xuyên trang (`q07`), nhưng đánh mất danh sách chi tiết dạng enum (`q21`) và đắt gấp **~15×** `flat` mỗi câu (`$0.0065` vs `$0.00043`), không phù hợp thay thế local retrieval cho câu hỏi kỹ thuật đặc tả.

---

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty (~100–500 trang giàu ký hiệu API), tôi sẽ chọn **Flat RAG với heading chunking + breadcrumb + tokenizer tách `camelCase`/API** làm hệ thống phục vụ truy vấn mặc định, kết hợp chạy **Compiled Wiki lint định kỳ (offline)** để phát hiện mâu thuẫn tài liệu."*

Lý do dựa trên số liệu ở mục 7: `flat` đạt accuracy cao nhất (**94%**), độ trễ thấp (**2.41s**), chi phí truy vấn rẻ nhất (**`$0.00043`/câu**) và **không tốn chi phí index (`$0`)** — chênh lệch với `agentic` (92%, đắt gấp 2.2×) và `hybrid` (90%, đắt gấp 1.9× + `$0.1631` index) chưa có ý nghĩa thống kê trên 25 câu. Tuy nhiên `flat` không tự phát hiện mâu thuẫn tài liệu (`q11`: 0.5), trong khi Compiled Wiki chỉ tốn **`$0.1077`** một lần để tìm chính xác mâu thuẫn PDF Export (`q11`: 1.0), rất xứng đáng dùng làm job QA mỗi khi phát hành bản docs mới. Chỉ nên bật thêm lớp `hybrid` GraphRAG khi yêu cầu bài toán đòi hỏi 100% gold-page recall cho các truy vấn đa bước/tổng hợp và chấp nhận chi phí gấp đôi trên mỗi truy vấn.
