# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trịnh Tuấn Phong · **MSSV:** 2A202603781 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=openai/gpt-4.1-mini`, `MODEL_FAST=openai/gpt-4o-mini`

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống đều gọi chung `llm.chat()` (`kb/llm.py:3-4`): cùng client, cùng `MODEL_STRONG`, cùng `max_tokens`, cùng cache; chỉ *context* đưa vào là khác. Judge cũng dùng một prompt và một model cho cả 6 hệ thống. Mỗi câu hỏi chạy trên một thread, bộ đếm token là `threading.local` nên các câu không lẫn số của nhau. **Token song song:** trong `pmap_iter` (`kb/llm.py:90-99`) mỗi worker `reset_usage()` khi bắt đầu, khi xong thì `_merge(parent, child)` cộng (có khoá `_lock`) vào bộ đếm của thread cha — nên lời gọi song song của agentic hay lúc build index vẫn được tính đủ vào câu/đợt đã sinh ra chúng.
2. **Metadata** (header YAML mỗi trang): `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. `title` → breadcrumb của `heading_chunks`; `section` → node `Section` + edge `IN_SECTION`; `next` → edge `NEXT` (`kb/graph_build.py:104`) và gợi ý "next page" trong tool `follow_links` (`kb/agentic_rag.py:69`); `links` → edge `LINKS_TO` (`kb/graph_build.py:113`) và danh sách trang của `follow_links`; `symbols` → node `Symbol` + edge `MENTIONS`/`MEMBER_OF` (`kb/graph_build.py:123`).
3. **Loại câu:** `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán trước khi chạy: flat thua ở `multi_hop`, `cross_component`, `aggregation` (top-6 chunk khó gom đủ thông tin rải trên nhiều trang) và `conflict` (flat chỉ thấy một phía rồi trả lời theo phía đó). Đối chiếu ở mục 7: chỉ đúng một phần — flat chỉ mất điểm ở `conflict` (`q11`) và `aggregation` (`q07`), còn `multi_hop`/`cross_component` vẫn đạt 100%.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41,246 chars, `timeline-js`) / `examples-teammessages` (105 chars, `examples`) · Số cặp gần trùng (khác section, Jaccard 5-shingle ≥ 0.5): 16 cặp (`timeline-js-*` ↔ `timeline-react-*`, cao nhất 0.98 ở `handling-time`) · Top symbol: `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` (6), `Chart.setProperties` (6), `Graph.neighbours` (6), `Chart.merge` (6), `Chart.options` (6).

Nhận xét (2–4 câu): 2 section timeline-js và timeline-react chiếm gần một nửa lượng tài liệu xong lại có 16 cặp trùng nhau khiến cho việc lãng phí vào các chunk trùng lặp. thứ 2 là độ chênh lệnh trang lớn  giữa 105 kí tự với 41, 246 kí tự khiến cho nếu chunk cứng sẽ có rất nhiều chunk nhỏ và ngược lại. thứ 3 là một số thông tin rải rác ở trên nhiều trang , khiến cho kiến thức về 1 tính năng giả sử được lấy top 6 chunk thì sẽ dễ bị sót. chính vì thế nên Flat RAG sẽ khó xử lý các câu multi-hop, cross-component và conflict.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q04` (`single_hop`) | `combos`, `layout-basics` (2) | 1.00 (2/2) | 1.00 (2/2) |
| `q06` (`multi_hop`) | `self-links`, `graph-centrality` (2) | 1.00 (2/2) | 1.00 (2/2) |
| `q09` (`cross_component`) | `map-mode`, `combos` (2) | 0.50 (1/2) | 0.50 (1/2) |
| `q10` (`cross_component`) | `3d-view`, `map-mode` (2) | 0.50 (1/2) | 0.50 (1/2) |
| `q11` (`conflict`) | `pdf-export`, `security`, `third-party-libraries` (3) | 0.67 (2/3) | **1.00 (3/3)** |
| `q14` (`cross_component`) | `timeline-react-migration`, `timeline-js-migration` (2) | 1.00 (2/2) | 1.00 (2/2) |
| `q17` (`multi_hop`) | `aggregate-links`, `alpha-beta-features` (2) | 1.00 (2/2) | 1.00 (2/2) |
| `q18` (`multi_hop`) | `deprecation-process`, `upgrading` (2) | 0.50 (1/2) | 0.50 (1/2) |
| `q23` (`multi_hop`) | `performance`, `combos`, `layout-basics` (3) | 1.00 (3/3) | 1.00 (3/3) |

*Thống kê toàn bộ 23 câu có gold:* Mean gold-page recall: `fixed = 0.920` vs `heading = 0.935` · Trung bình ký tự top-6 context: `fixed = 6,654` chars vs `heading = 3,673` chars (giảm ~45%) · Tổng số chunk: `fixed = 499` (median 1,200 chars) vs `heading = 808` (median 386 chars).

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25? Chunk `heading` rất ngắn (median 386 chars) nên thân chunk thường thiếu từ khoá chủ đề: chunk *"None. The PDF writer is built into Nexus…"* không có chữ "PDF export"/"dependencies", nhưng nhờ breadcrumb `PDF Export > Dependencies` đứng đầu nên BM25 vẫn khớp câu hỏi — đó là lý do `heading` đạt 3/3 gold ở `q11` trong khi `fixed` chỉ 2/3, và recall trung bình cao hơn (0.935 vs 0.920) dù context ít hơn ~45%. Tokenizer tách tên API: `chart.layout()` → `chart.layout`, `chart`, `layout`; `setProperties` → `setproperties`, `set`, `properties` (đã chạy thử `tokenize`), nên câu hỏi viết bằng lời thường ("which layout…") khớp được với code trong tài liệu, mà câu hỏi gõ đúng tên API vẫn khớp nguyên token.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer('')` | `sufficient=True` (đủ ngữ cảnh) |
| `q14` (nhiều bước; `gpt-4o-mini` chọn `search` thay vì `follow_links`) | 2 | `search('Nexus Timeline 2.0 differences between React and plain JavaScript migrations')` (`+2`) → `answer('')` | `sufficient=True` (đủ ngữ cảnh) |
| `q10` (nhiều bước, bị kẹt) | 2 | `search('3D view map mode interaction')` (`+1`) → `search('3D view map mode interaction details')` (`+0`) | Bị kẹt (`added=0`, `sufficient=False`) |
| `q24` (unanswerable) | 3 | `search('Nexus license cost per developer seat')` (`+1`) → `search('Nexus license cost')` (`+3`) → `search('Nexus commercial license price per developer seat')` (`+0`) | Bị kẹt (`added=0`, `sufficient=False`) → trả lời từ chối |

*Số liệu thô calls / tokens / cost (`flat` vs `agentic` trên 4 câu trên):*
- `q01`: flat `1 call (550 in / 47 out, $0.00030)` vs agentic `2 calls (902 in / 67 out, $0.00031)`
- `q10`: flat `1 call (1,103 in / 65 out, $0.00055)` vs agentic `3 calls (2,780 in / 149 out, $0.00079)`
- `q14`: flat `1 call (1,069 in / 80 out, $0.00056)` vs agentic `3 calls (3,223 in / 131 out, $0.00088)`
- `q24`: flat `1 call (906 in / 8 out, $0.00038)` vs agentic `4 calls (4,411 in / 105 out, $0.00103)`

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat? Trên 4 câu trace, agentic dùng 2–4 lời gọi thay vì 1, token vào gấp 1.6× (`q01`) tới 4.9× (`q24`), chi phí gấp 1.0–2.7×; câu tốn nhất là câu *không tìm thấy gì* (`q24` unanswerable, `q10` bị kẹt) vì vòng lặp cứ đổi query mà `added=0` — điều kiện dừng khi không có chunk mới là thứ chặn chi phí. Trên toàn benchmark: 2.4 calls, 1,984 vs 1,000 token vào (~2×), latency 4.71s vs 2.68s (+76%), $0.0006 vs $0.0005/câu, đổi lại chỉ +2% accuracy (đúng một câu: `q07` 0.5 → 1.0), CI bootstrap `[+0%, +6%]` chứa 0.

## 4. Compiled wiki

- Dòng `CONFLICT:` / mâu thuẫn tìm được (trích nguyên văn) và kết quả kiểm tra trên trang gốc:
  - Trong `data/wiki/_lint.md` (5 dòng; 1 dòng `CONFLICT:` thật ở `troubleshooting`):
    > `CONFLICT: Alpha features are "fully tested" [graph-nexus-about-alpha-beta-features] but are described as potentially unstable with breaking changes introduced without notice. This underscores that "fully tested" means tests exist but stability is not guaranteed.`
  - Mâu thuẫn PDF trong `data/wiki/dependencies-security.md` (mục `## Conflicts and caveats`, dòng 49–50 — không mang tiền tố `CONFLICT:` nên `_lint.md` bỏ lọt):
    > `The core Nexus library does not have dependencies, but PDF export functionality requires third-party libraries such as PDFKit and SVG-to-PDFKit to be imported. However, in some places, Nexus is said to support PDF export without extra dependencies, likely meaning the core API supports it but external libraries are still needed for full functionality [graph-nexus-about-security, graph-nexus-installing-using-graph-nexus-with-webpack, graph-nexus-installing-using-graph-nexus-with-plain-javascript].`
  - Đối chiếu trang gốc:
    - `data/raw/graph-nexus-features-pdf-export.md` (dòng 20): *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*
    - `data/raw/graph-nexus-about-security.md` (dòng 27): *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*
  - Nhận xét kiểm ✅ **Wiki bắt được cả mâu thuẫn có prefix và mâu thuẫn “ẩn” (không có prefix)**. Tuy nhiên, như ở câu `q11`, hệ thống lại hòa giải mâu thuẫn: giải thích “cả hai đều đúng” thay vì giữ nguyên trạng thái mâu thuẫn. Điều này khiến cho câu trả lời cuối cùng không phản ánh đúng độ không chắc chắn của tài liệu, mà lại cố gắng làm cho nó trở nên “dễ tiêu hóa” hơn. Việc hệ thống **không gắn tiền tố `CONFLICT:`** cho các mâu thuẫn trong `dependencies-security.md` cho thấy **bộ lọc tiền tố chưa đủ mạnh** để bắt hết tất cả các loại mâu thuẫn (những dòng không bắt đầu bằng `CONFLICT:` có thể đã bị bỏ sót). Mặc dù `_lint.md` đã phát hiện và đưa vào phần summary, nhưng bước xử lý sau đó (compile) lại không coi đó là xung đột thực sự cần được làm nổi bật.
- Chi phí index wiki (`out/index_costs.json`): `122` lời gọi (`100` enrich mới + `22` compile; 10 trang trước đó đã cache trong `out/page_notes.json`), `193,075` token vào / `42,970` token ra, `655.5s` LLM, chi phí `$0.0954` (`110` trang → `22` chủ đề, `16` trang gần trùng).

## 5. Knowledge graph

*Tổng quy mô:* `1,429` nodes · `4,221` edges · Chi phí index (`out/index_costs.json`): `100` calls mới (+10 trang cache trước), `109,495` in / `69,926` out, `1,002.6s`, `$0.1557`.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Nodes: `Page` (110), `Section` (11), `Symbol` (266), `Object` (11) | 398 | `deterministic` |
| Nodes: `Feature` (277), `Option` (268), `Value` (216), `Method` (90), `Component` (59), `Library` (50), `Event` (40), `Mode` (31) | 1,031 | `llm` |
| Edges: `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1,242 | `deterministic` |
| Edges: `CONFIGURED_BY` (406), `REQUIRES` (194), `DEFAULT_IS` (148), `PART_OF` (140), `IGNORES` (52), `ALTERNATIVE_TO` (46), `INCOMPATIBLE_WITH` (20), `REPLACED_BY` (11) | 1,017 | `llm` |
| Edges: `MENTIONED_IN` (1,424), `RELATED` (538) | 1,962 | `derived` |

- Tỉ lệ triple bị loại (trên tổng `1,064` triple LLM sinh ra, giữ lại `1,017` = `95.6%`): sai ontology `3.1%` (`33` triple), sai evidence `1.3%` (`14` triple), head/tail rỗng `0.0%` (`0`).
- 3 triple hữu ích nhất (trích từ `out/triples.jsonl`):
  1. `[graph-nexus-basics-map-mode]` `Map mode -[INCOMPATIBLE_WITH]-> open combos` (`"You can't open combos in map mode. Open combos in network mode are closed during..."`)
  2. `[graph-nexus-basics-events-basics]` `bind() -[REPLACED_BY]-> on()` (`"The Nexus events system using bind() was deprecated and is no longer supported."`)
  3. `[graph-nexus-about-accessibility]` `chart.key-down event -[REQUIRES]-> chart must be focussed` (`"In order for events bound to the Nexus chart or HTML element to fire, the chart..."`)
- 1 triple sai lọt qua bộ lọc, và vì sao lọt:
  - `[graph-nexus-about-accessibility]` `chart.serialize -[REQUIRES]-> text-to-speech system` (`"The output can be reused by a text reader or text-to-speech system."`) — sai nghĩa vì câu gốc chỉ nói output của `serialize` *có thể được dùng lại* bởi text-to-speech (quan hệ tuỳ chọn, chiều ngược lại), chứ `serialize` không *cần* TTS. Nó lọt vì cả hai bộ lọc chỉ kiểm hình thức: `Method -REQUIRES-> Feature` hợp lệ trong ontology, và `evidence_ok` (`kb/graph_build.py:62`) chỉ kiểm câu trích có nằm nguyên văn trong trang (đúng là có) — không kiểm câu đó có thực sự hàm ý quan hệ `REQUIRES` hay không.

## 6. GraphRAG

- `q11` (mâu thuẫn PDF):
  - Các trang lọt vào subgraph (`HUB_DEGREE=40`): `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-timeline-js-export`, `graph-nexus-timeline-react-export`, `graph-nexus-basics-architecture`, `graph-nexus-integrations-third-party-libraries` (đủ cả `3/3` trang gold; so với `flat` `heading` cũng đạt `3/3` và `fixed` đạt `2/3`).
  - Nhận xét chất lượng câu trả lời `q11`: dù context có đủ 3/3 trang gold (kể cả `pdf-export` nói "nothing extra to install"), graph trả lời *"Yes, PDF export in Nexus requires the third-party library PDFKit… not part of the core Nexus library"* và còn trích `[graph-nexus-features-pdf-export]` làm nguồn cho chính khẳng định ngược với trang đó → judge cho 0.5. Retrieval đã làm đủ phần việc; thiếu là ở bước sinh câu trả lời: prompt không yêu cầu nêu mâu thuẫn, nên model "hoà giải" thành một câu trả lời một phía.
- Bỏ hub cut-off (`HUB_DEGREE=40` vs `HUB_DEGREE=999999` trên `q11`):
  - `HUB_DEGREE=40`: `267` nodes, `507` edges.
  - Bỏ hub cut-off (`999999`): `468` nodes (`+75%`), `1,004` edges (`+98%`, gần gấp đôi); top-6 pages và câu trả lời giữ nguyên nhờ `_edge_score` + `MAX_FACTS=40` lọc lại ở bước `textualize`. Bỏ hub cut-off làm subgraph phình gần gấp đôi (267 → 468 nodes, 507 → 1,004 edges) do mở rộng tràn qua các super-node bậc cao không liên quan; hub cut-off giữ subgraph gọn, giảm chi phí duyệt/xếp hạng và tránh nhiễu mà vẫn giữ nguyên đầy đủ các trang gold.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md` (`25` câu · `MODEL_STRONG=openai/gpt-4.1-mini` · `MODEL_FAST=openai/gpt-4o-mini` · giá thực: strong `0.4/1.6`, fast `0.15/0.6` USD/1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 42% | 0% | 2.49 | 1.0 | 52 / 46 | 0.0001 | 0 |
| flat | 96% | 93% | 2.68 | 1.0 | 1000 / 85 | 0.0005 | 0 |
| agentic | 98% | 92% | 4.71 | 2.4 | 1984 / 117 | 0.0006 | 0 |
| wiki | 80% | 73% | 2.30 | 1.0 | 1749 / 79 | 0.0008 | 0 |
| graph | 92% | 77% | 2.24 | 1.0 | 2701 / 88 | 0.0012 | 0 |
| hybrid | 98% | 96% | 2.56 | 1.0 | 2880 / 90 | 0.0013 | 0 |

*Chi phí index một lần (`out/index_costs.json`):* `wiki`: 122 calls, 193,075 / 42,970 tokens, `$0.0954` · `graph`: 100 calls (+10 cache), 109,495 / 69,926 tokens, `$0.1557`.

*Bootstrap 95% CI (1,000 resamples, n=25):*
- `agentic - flat`: `+2.0%`, 95% CI `[+0.0%, +6.0%]` (chứa 0)
- `hybrid - flat`: `+2.0%`, 95% CI `[+0.0%, +6.0%]` (chứa 0)
- `flat - graph`: `+4.0%`, 95% CI `[+0.0%, +10.0%]` (chứa 0)
- `flat - wiki`: `+16.0%`, 95% CI `[+4.0%, +30.0%]` (**không chứa 0 — có ý nghĩa thống kê**)
- `hybrid - graph`: `+6.0%`, 95% CI `[+0.0%, +12.0%]` (chứa 0)

1. **Hệ thống thắng ở từng loại câu:**
   - `single_hop` (n=13), `multi_hop`, `unanswerable`: flat/agentic/hybrid hoà nhau ở 100% — một chunk đúng là đủ, thêm tầng chỉ tốn tiền. `wiki` thua rõ nhất ở `single_hop` (69%): bản tóm tắt làm mất chi tiết, ví dụ `q03` wiki trả lời layout mặc định là "auto" (đúng: organic, force-directed) và `q12` bịa "embedding custom fonts" (đúng: Helvetica, ký tự ngoài Latin-1 thành `?`).
   - `aggregation`: agentic và hybrid 100% vs flat 75%; khác biệt nằm ở `q07` — flat chỉ thấy PageRank và EigenCentrality, bỏ sót betweenness; agentic tìm thêm bước, hybrid gộp thêm trang từ graph nên đủ cả ba.
   - `conflict` (`q11`, n=1): chỉ wiki đạt 1.0 vì bước compile đã gộp hai phía vào cùng mục `## Conflicts and caveats` của `dependencies-security.md`, nên câu trả lời nhắc được "there is a noted discrepancy". Các hệ thống khác có đủ trang nhưng chọn một phía.
   - `cross_component`: graph là hệ duy nhất dưới 100% (83%) vì `q14` lấy về các trang `timeline-*-docs/getting-started/api` thay vì hai trang `*-migration` (recall 0.0) rồi trả lời "the documentation does not cover"; hybrid bù bằng BM25 nên lấy được cả hai trang migration và đạt 1.0.
   - Nhóm `multi_hop + cross_component + conflict`: flat 93.8% (7.5/8), graph 87.5%, hybrid 93.8% → graph/hybrid **không** hơn flat, không đạt điều kiện bonus.
2. **Recall có giải thích được accuracy không?** Chỉ một phần. Ở mức hệ thống thì có tương quan (hybrid recall 96% / acc 98%; wiki 73% / 80%), nhưng ở mức câu thì có nhiều ngoại lệ:
   - Recall cao mà vẫn sai: `q11` flat/graph/hybrid recall 1.0 nhưng 0.5 (có đủ trang, chọn một phía); `q07` flat recall 1.0 nhưng 0.5 (có trang nhưng bỏ sót betweenness); `wiki|q12` recall 1.0 nhưng 0.0 (trang wiki được tính là chứa gold nhưng nội dung tóm tắt đã sai).
   - Recall thấp mà vẫn đúng: `wiki|q11` recall 0.33 nhưng 1.0 — trang wiki đã gộp sẵn tri thức từ nhiều trang gốc nên "page recall" theo slug gốc đo thấp hơn thực tế.
   - `graph|q14` có recall 0.0 nhưng câu trả lời vẫn trích `[graph-nexus-timeline-js-migration]` và `[graph-nexus-timeline-react-migration]`: slug đó đến từ nguồn (`source`) của các fact trong subgraph, không phải từ top-6 pages — nên recall theo trang và trích dẫn trong câu trả lời có thể lệch nhau.
   → Recall là điều kiện cần, không đủ: phần lớn câu bị mất điểm do bước *đọc và tổng hợp* chứ không phải do *tìm*.
3. **Điểm hoà vốn:** coi phí index là chi phí cố định `C`, chênh lệch chi phí mỗi câu so với flat là `Δc = c_flat − c_sys`; hoà vốn sau `N = C / Δc` câu nếu `Δc > 0`. Ở đây `Δc < 0` cho mọi hệ thống có index: wiki $0.0008, graph $0.0012, hybrid $0.0013 so với flat $0.0005 (context lớn hơn: 1,749 / 2,701 / 2,880 so với 1,000 token vào). Vậy **không bao giờ hoà vốn** về chi phí — mỗi câu hỏi thêm chỉ làm khoản chênh tăng, chưa kể phí index $0.0954 (wiki) / $0.1557 (graph). Xét theo chất lượng cũng không bù lại: wiki −16% (có ý nghĩa thống kê), graph −4%, hybrid chỉ +2% (CI chứa 0) với giá ~2.6×/câu. Tính theo chi phí mỗi câu đúng: flat $0.00052, hybrid $0.00133, graph $0.00130, wiki $0.00100.
4. **Kiểm tra tay 5 câu — đồng ý với judge 4/5:**
   - `flat|q07` = 0.5 ✅ đúng PageRank và EigenCentrality, thiếu betweenness.
   - `flat|q11` = 0.5 ✅ nêu đúng PDFKit/SVG-to-PDFKit nhưng không nêu mâu thuẫn.
   - `wiki|q11` = 1.0 ✅ (hơi rộng tay) — có nêu "noted discrepancy" nhưng vẫn kết luận "generally… uses PDFKit"; chấp nhận được vì không chọn một phía một cách im lặng.
   - `wiki|q12` = 0.0 ✅ sai cả font lẫn cách xử lý ký tự Trung/Ả Rập.
   - `graph|q14` = 0.5 ❌ quá rộng tay: câu trả lời nói "documentation does not cover", trong khi đáp án là "giống hệt nhau, trang React trỏ về Migration Guide của JS" — đây là từ chối sai, nên là 0.0. Judge cho nửa điểm vì câu trả lời "không mâu thuẫn" với đáp án.
   - **Thiên lệch khi judge cùng model với generator:** *self-preference* — `gpt-4.1-mini` dễ chấm cao câu trả lời có văn phong và cách lập luận giống chính nó; *verbosity/hedging bias* — câu dài, có dẫn nguồn và nói thận trọng trông "đầy đủ" hơn (như `graph|q14`: từ chối lịch sự kèm hai citation vẫn được 0.5). Thang 0/0.5/1 thô cũng khiến mọi lỗi "thiếu một ý" đều bị gom về 0.5.

**Giới hạn của kết quả:** n=25 (có loại chỉ 1–2 câu: `conflict` n=1, `aggregation` n=2) nên mỗi câu là 4% accuracy; ngoài `flat − wiki` (+16%, CI `[+4%, +30%]`), mọi chênh lệch đều có bootstrap CI chứa 0. Chỉ chạy một lần với cache, nên không đo được độ dao động do sampling của LLM. Judge dùng cùng model với generator và đã chấm lệch ít nhất 1/5 câu kiểm tay. Giá token là giá thật (`0.4/1.6` và `0.15/0.6` USD/1M, ghi theo từng dòng), nhưng tỉ lệ chi phí giữa các hệ thống sẽ đổi nếu dùng model khác. Corpus là bộ tài liệu SDK hư cấu 110 trang, nhỏ hơn nhiều so với tài liệu thật.

## Bonus — Global summaries (community reports kiểu GraphRAG)

**Cài đặt** (`kb/global_rag.py`; `python -m kb.global_rag --build`, rồi `python -m kb.benchmark --systems global,global_hybrid`):
- *Cộng đồng:* Louvain (`networkx`, `seed=42`) trên đồ thị vô hướng gồm node khái niệm và node trang: cạnh llm-layer nặng 1, `RELATED` 0.5, `MENTIONED_IN` 0.3; cộng đồng > 60 node được tách thêm một tầng, bỏ cộng đồng < 3 node. Chỉ dùng cạnh fact thì đồ thị quá thưa (941 cạnh cho 1,079 node, 148 cụm chỉ 2 node, và các node centrality không thuộc cộng đồng nào); thêm trang làm "text unit" đồng xuất hiện như paper thì được **77 cộng đồng phủ 1,077/1,133 node** (lớn nhất 49, median 10).
- *Community report:* mỗi cộng đồng 1 lời gọi strong (≤ 60 fact có evidence + note của ≤ 4 trang nguồn) → tiêu đề, tóm tắt, 5–12 finding có `[slug]`. Phí index: **77 calls, 82,025 / 30,758 token, $0.082** (`out/index_costs.json` → `global`).
- *Global search (map-reduce):* BM25 chọn 6 report gần nhất → map song song bằng fast tier (mỗi report → các điểm có điểm số 0–100) → reduce 20 điểm tốt nhất qua đúng `generate()` dùng chung. Khác paper: paper map qua *mọi* report; ở đây BM25 lọc trước để không phải tốn ~77 lời gọi mỗi câu. `global_hybrid` = các điểm của cộng đồng + top-6 chunk của flat.

| system | accuracy | recall | aggregation | conflict | single_hop | calls | latency (s) | cost / q |
|---|---|---|---|---|---|---|---|---|
| flat | 96% | 93% | 75% | 50% | 100% | 1.0 | 2.68 | $0.0005 |
| global | 66% | 61% | **25%** | **100%** | 62% | 6.8 | 14.28 | $0.0007 |
| global_hybrid | 98% | 93% | 75% | **100%** | 100% | 7.0 | 15.14 | $0.0011 |

**Kết quả trên câu `aggregation` — không cải thiện:**
- `q07`: `global` = `global_hybrid` = 0.5, giống flat. Report cộng đồng centrality gom đúng 43 node (Degree, Closeness, Betweenness, PageRank, EigenCentrality…) và đầu vào *có* fact `Betweenness centrality -[CONFIGURED_BY]-> directed:true`, nhưng finding được viết ra chỉ còn "PageRank… (directed:true)" và "EigenCentrality ignores link direction" — **bước tóm tắt đã làm rơi đúng chi tiết câu hỏi cần**.
- `q21`: `global` = 0.0 ("The documentation does not cover this."): report WebGL chỉ còn "Punjabi and Tamil" vì note trang (`page_notes.json`) đã rút danh sách 17 ngôn ngữ còn 2 từ trước; tóm tắt chồng lên tóm tắt thì mất liệt kê. `global_hybrid` = 1.0 nhưng hoàn toàn nhờ chunk của flat (liệt kê đủ 17 ngôn ngữ).
- Lý do chung: hai câu `aggregation` ở đây là *liệt kê chi tiết trong một trang*, trong khi global search của paper hợp với câu hỏi "chủ đề chính của cả kho" (query-focused summarization). Community report nén thông tin, nên mất đúng phần liệt kê.

**Phát hiện ngoài dự kiến — `conflict`:** cả `global` lẫn `global_hybrid` đạt 1.0 ở `q11`, hệ duy nhất ngoài wiki. Bước map gom điểm từ *nhiều* cộng đồng khác nhau (một report nói cần PDFKit, report khác trích `graph-nexus-installing-using-graph-nexus-with-plain-javascript` nói không cần dependency), nên hai phía cùng có mặt trong context và generator viết thẳng *"These statements contradict each other."* — cùng cơ chế với wiki: gộp tri thức từ nhiều nguồn trước khi trả lời.

**Cái giá:** `global` từ chối sai 5 câu có đáp án (`q01`, `q04`, `q16`, `q21`, `q22`) vì 6 report được chọn không chứa chi tiết cần, nên `single_hop` rơi xuống 62%. Cả hai biến thể chậm ~5.5× flat (14–15s, 7 lời gọi/câu). `global_hybrid` bằng hybrid về accuracy (98%, chênh flat +2% = 1 câu, nằm trong nhiễu như mục 7) nhưng đắt hơn flat 2.2× mỗi câu cộng $0.082 phí index → theo công thức hoà vốn ở mục 7.3 cũng không bao giờ hoà vốn.

**Bonus "graph thắng có lý do" — không đạt, và không thể đạt trên bộ câu này:** trên nhóm `multi_hop + cross_component + conflict` (8 câu) flat đã 93.8% (7.5/8), nên trần tối đa của bất kỳ hệ nào là +6.25 điểm, không thể chạm ngưỡng +15. Thực tế graph 87.5%, hybrid 93.8%, `global_hybrid` 100% (+6.25, chỉ nhờ `q11`).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (heading chunks + BM25) làm mặc định, kèm agentic loop làm fallback khi bước judge báo chưa đủ ngữ cảnh**, vì trên corpus này flat đã đạt 96% với chi phí rẻ nhất ($0.0005/câu, 1 call, 2.68s), không cần index."*

Các tầng đắt hơn chưa chứng minh được giá trị: hybrid và agentic chỉ hơn +2% (một câu, `q07`; CI `[+0%, +6%]` chứa 0) mà đắt gấp ~2.6× (hybrid) hoặc chậm hơn 76% (agentic); graph và wiki còn kém flat và tốn thêm $0.16 / $0.10 phí index cho mỗi lần build lại. Dùng agentic như fallback (chỉ chạy thêm vòng khi `sufficient=False`) giữ được lợi ích ở câu `aggregation` mà phần lớn câu `single_hop` vẫn dừng ngay sau 1 bước như `q01`. Tôi vẫn giữ bước *lint* của wiki như một công cụ chạy offline: nó là hệ duy nhất bắt được mâu thuẫn PDF (`q11`), nên dùng nó để sửa tài liệu gốc hoặc thêm chỉ dẫn "nêu mâu thuẫn nếu các nguồn khác nhau" vào prompt trả lời, thay vì phục vụ truy vấn bằng wiki (wiki rơi xuống 69% ở `single_hop`). Graph chỉ đáng đầu tư lại khi bộ câu hỏi thật có nhiều câu quan hệ/tổng hợp hơn hẳn 5/25 câu ở đây, và cần đo lại với n lớn hơn cùng một judge khác model.
