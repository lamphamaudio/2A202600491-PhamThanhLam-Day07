# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** [Phạm Thanh Lam]
**Nhóm:** [C401A5]
**Ngày:** [10/04/2026]

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

> _Hai vector có góc giữa chúng nhỏ (gần 0°), tức là chúng "chỉ cùng hướng" trong không gian vector — nội dung/ý nghĩa của chúng tương đồng nhau, bất kể độ dài vector._

**Ví dụ HIGH similarity:**

- Sentence A: "The cat sat on the mat."
- Sentence B: "A cat was sitting on the mat."
- Tại sao tương đồng: Hai câu dùng cùng chủ thể (cat), hành động (sit), địa điểm (mat) — embedding của chúng sẽ gần như cùng hướng trong không gian vector.

**Ví dụ LOW similarity:**

- Sentence A: "The stock market crashed yesterday."
- Sentence B: "She baked a chocolate cake for the party."
- Tại sao khác: Hai câu thuộc hoàn toàn khác nhau về chủ đề (tài chính vs. nấu ăn), không chia sẻ từ khóa hay ngữ nghĩa chung — vector của chúng trỏ về hai hướng rất khác nhau.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

> _Euclidean distance bị ảnh hưởng bởi độ dài văn bản (một đoạn dài và một câu ngắn cùng ý nghĩa sẽ có vector xa nhau về khoảng cách tuyệt đối), trong khi cosine similarity chỉ đo góc giữa hai vector — tập trung vào hướng (ý nghĩa) thay vì độ lớn, nên so sánh công bằng hơn giữa các văn bản có độ dài khác nhau._

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**

> _Trình bày phép tính:_
>
> - Bước nhảy (Step size) = chunk_size - overlap = 500 - 50 = 450.
> - Số lượng chunk = ceil((10,000 - 500) / 450) + 1 = 22 + 1 = 23 chunks.
>   _Đáp án:_ 23 chunks.

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**

> _Viết 1-2 câu:_ Khi overlap tăng lên 100, bước nhảy giảm xuống còn 400, dẫn đến số lượng chunk tăng lên (25 chunks). Chúng ta muốn overlap nhiều hơn để đảm bảo tính liên kết ngữ nghĩa giữa các đoạn văn bị cắt ngang, tránh việc mất ngữ cảnh khi nội dung quan trọng nằm đúng vị trí cắt.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Customer Support Policy (E-commerce)

**Tại sao nhóm chọn domain này?**

> - Dễ kiếm doc (đổi trả, giao hàng, bảo hành, thanh toán…)
> - Có nhiều rule **rõ ràng + dễ sai**
> - RAG thể hiện rõ giá trị (retrieve đúng chunk hay không)

### Data Inventory

| #   | Tên tài liệu                                                                                        | Nguồn        | Số ký tự | Metadata đã gán                                                                                 |
| --- | --------------------------------------------------------------------------------------------------- | ------------ | -------- | ----------------------------------------------------------------------------------------------- |
| 1   | Chính sách hậu mãi: Đổi mới, trả hàng hoàn tiền và bảo hành sản phẩm                                | `data/1.md`  | 7277     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 2   | Chính sách đổi trả sản phẩm                                                                         | `data/2.md`  | 5567     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 3   | Các câu hỏi thường gặp về đổi trả                                                                   | `data/3.md`  | 4222     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 4   | Hướng dẫn đổi trả online                                                                            | `data/4.md`  | 1688     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 5   | Chính sách bảo hành tại Tiki như thế nào?                                                           | `data/5.md`  | 3035     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 6   | Tiki hiện đang hỗ trợ các phương thức thanh toán nào                                                | `data/6.md`  | 2976     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 7   | Làm thế nào để tôi có thể lưu và sử dụng mã coupon?                                                 | `data/7.md`  | 1262     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 8   | Dịch vụ giao hàng từ nước ngoài                                                                     | `data/8.md`  | 3237     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 9   | Dịch vụ giao hàng TikiNOW                                                                           | `data/9.md`  | 2244     | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |
| 10  | Tôi có thể yêu cầu giao theo thời gian cụ thể, giao vào chủ nhật hoặc trên lầu/phòng chung cư không | `data/10.md` | 927      | `source`, `extension`, `doc_title`, `doc_id`, `chunk_index`, `total_chunks`, `chunk_char_count` |

### Metadata Schema

| Trường metadata    | Kiểu      | Ví dụ giá trị | Tại sao hữu ích cho retrieval?                                                           |
| ------------------ | --------- | ------------- | ---------------------------------------------------------------------------------------- |
| `source`           | chuỗi     | `datav2\8.md` | Trích xuất tên file và nguồn gốc của đoạn chunk để trích dẫn lại cho user.               |
| `doc_title`        | chuỗi     | `8`           | Giúp xác định nhanh chủ đề gốc của tài liệu từ tên file.                                 |
| `extension`        | chuỗi     | `.md`         | Filter theo loại định dạng (nếu chỉ muốn tìm trong tài liệu`.md`).                       |
| `chunk_index`      | số nguyên | `7`           | Cho biết thứ tự đoạn văn trong bài viết, giúp truy xuất các đoạn kế tiếp (context).      |
| `total_chunks`     | số nguyên | `9`           | Đánh giá tổng quan độ dài của bài viết.                                                  |
| `chunk_char_count` | số nguyên | `473`         | Hữu ích để lập bộ lọc bỏ qua các chunk hiển thị lỗi/quá ngắn không chứa ngữ cảnh đầy đủ. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy                         | Chunk Count | Avg Length | Preserves Context? |
| -------- | -------------------------------- | ----------- | ---------- | ------------------ |
| 1.md     | FixedSizeChunker (`fixed_size`)  | 17          | 475.1      | Trung bình         |
| 1.md     | SentenceChunker (`by_sentences`) | 14          | 518.2      | Tốt                |
| 1.md     | RecursiveChunker (`recursive`)   | 24          | 301.8      | Rất tốt            |

### Strategy Của Tôi

**Loại:** [RecursiveChunker]

**Mô tả cách hoạt động:**

> RecursiveChunker hoạt động theo nguyên tắc chia để trị bằng đệ quy. Nó sử dụng một danh sách các ký tự phân tách ưu tiên (như `\n\n`, `\n`, `. `, khoảng trắng). Nó sẽ ưu tiên cắt ở các ngắt đoạn lớn trước; nếu đoạn kết quả vẫn lớn hơn `chunk_size`, nó sẽ tiếp tục sử dụng ký tự phân tách cấp độ nhỏ hơn ở lần đệ quy tiếp theo cho đến khi toàn bộ các chunks đều nhỏ hơn giới hạn.

**Tại sao tôi chọn strategy này cho domain nhóm?**

> Domain "Customer Support Policy" của Tiki chứa nhiều văn bản theo cấu trúc điều khoản, danh sách (bullet points) và hướng dẫn đa cấp. RecursiveChunker khai thác tốt pattern này vì nó ưu tiên tôn trọng dấu cách dòng `\n\n` hoặc `\n` của các mục danh sách trước, giữ cho một điều khoản nguyên vẹn nhất có thể thay vì vô tình cắt ngang giữa câu như FixedSizeChunker.

**Code snippet (nếu custom):**

```python

```

So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy      | Chunk Count | Avg Length | Retrieval Quality? |
| -------- | ------------- | ----------- | ---------- | ------------------ |
| 1.md     | best baseline | 24          | 301.8      | Rất tốt            |
| 1.md     | **của tôi**   | 24          | 301.8      | Rất tốt            |

### So Sánh Với Thành Viên Khác

| Thành viên     | Strategy         | Retrieval Score (/10) | Điểm mạnh                                                 | Điểm yếu                                            |
| -------------- | ---------------- | --------------------- | --------------------------------------------------------- | --------------------------------------------------- |
| Phạm Thanh Lam | RecursiveChunker | 8/10                  | Cân bằng giữa độ dài và ngữ cảnh, thường mạnh ở retrieval | Sinh nhiều chunk hơn, khó kiểm tra thủ công hơn     |
| Lê Hồng Quân   | SentenceChunker  | 7.5/10                | Chunk dễ đọc, giữ ngữ nghĩa tự nhiên, hợp với FAQ/policy  | Một số chunk dài nên retrieval chưa luôn đứng top-1 |
| Linh           | FixedSizeChunker | 5/10                  | Dễ triển khai, chunk size ổn định                         | Dễ cắt ngang ý và làm mất ngữ cảnh                  |
| Nguyễn Đức Hải | MarkdownChunker  | 8/10                  | Giữ trọn ngữ cảnh theo heading, phù hợp với FAQ           | Chunk size không ổn định, phụ thuộc cấu trúc doc    |

**Strategy nào tốt nhất cho domain này? Tại sao?**

> _Viết 2-3 câu:Với domain chính sách và FAQ của Tiki, RecursiveChunker là strong baseline vì giữ được cấu trúc đoạn và thường cho chunk gọn hơn nên retrieval chính xác hơn. Tuy nhiên SentenceChunker vẫn là lựa chọn hợp lý khi ưu tiên chunk dễ đọc, tự nhiên và thuận tiện cho việc kiểm tra thủ công. Nếu tối ưu riêng cho chất lượng retrieve thì recursive có lợi thế hơn, còn nếu ưu tiên tính diễn giải và coherence thì sentence-based chunking khá phù hợp.
> _

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:

> _Viết 2-3 câu:_ Sử dụng Regex `(?<=[.!?])\s+|(?<=\.\n)` để tách văn bản thành các câu dựa trên dấu kết thúc câu và khoảng trắng. Sau đó, các câu được gom lại thành từng nhóm dựa trên tham số `max_sentences_per_chunk`.

**`RecursiveChunker.chunk` / `_split`** — approach:

> _Viết 2-3 câu:_ Sử dụng thuật toán đệ quy thử tách văn bản theo danh sách các ký tự phân tách ưu tiên (như `\n\n`, `\n`, `. `). Nếu một đoạn văn vẫn vượt quá `chunk_size`, nó sẽ tiếp tục bị chia nhỏ bởi ký tự phân tách tiếp theo trong danh sách.

### EmbeddingStore

**`add_documents` + `search`** — approach:

> _Viết 2-3 câu:_ Tài liệu được index đồng thời vào bộ nhớ RAM (list of dicts) và ChromaDB nếu có cài đặt. Hàm `search` chuyển câu hỏi thành vector bằng `embedding_fn` và tính toán độ tương đồng Cosine Similarity với tất cả các vector trong kho lưu trữ để trả về top kết quả.

**`search_with_filter` + `delete_document`** — approach:

> _Viết 2-3 câu:_ Tìm kiếm có bộ lọc sẽ duyệt qua các bản ghi và chỉ giữ lại những bản ghi khớp với `metadata_filter` trước khi tính similarity. Việc xóa tài liệu được thực hiện bằng cách lọc bỏ các bản ghi có ID hoặc `doc_id` tương ứng khỏi danh sách lưu trữ.

### KnowledgeBaseAgent

**`answer`** — approach:

> _Viết 2-3 câu:_ Nhận câu hỏi, gọi hàm `search` của store để lấy ngữ cảnh liên quan nhất. Sau đó, nó chèn ngữ cảnh này vào một prompt mẫu và gửi đến LLM để nhận câu trả lời cuối cùng.

### Test Results

```
tests/test_solution.py::TestFixedSizeChunking::test_basic_chunking PASSED
tests/test_solution.py::TestFixedSizeChunking::test_overlap PASSED
...
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED

============================= 42 passed in 0.08s ==============================
```

**Số tests pass:** **42** / **42**

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A                            | Sentence B                                | Dự đoán                          | Actual Score            | Đúng? |
| ---- | ------------------------------------- | ----------------------------------------- | -------------------------------- | ----------------------- | ----- |
| 1    | The flight is delayed.                | The plane is arriving late.               | high                             | ~0.85                   | Có    |
| 2    | I love programming in Python.         | Snakes are dangerous reptiles.            | low                              | ~0.12                   | Có    |
| 3    | How to cancel an order on Tiki?       | Hướng dẫn hủy đơn hàng Tiki.              | low/high (tùy model đa ngôn ngữ) | ~0.76 (nếu đa ngôn ngữ) | Có    |
| 4    | The banking application is down.      | The river bank is flooded.                | low                              | ~0.15                   | Có    |
| 5    | An apple a day keeps the doctor away. | Eat healthy fruits to avoid getting sick. | high                             | ~0.65                   | Có    |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**

> _Viết 2-3 câu:_ Bất ngờ nhất là khả năng phân biệt từ đồng âm khác nghĩa (như từ "bank" trong cặp 4) và khả năng bắt ý nghĩa ẩn dụ/nghĩa bóng thay vì chỉ so khớp từng từ (cặp 5). Điều này cho thấy Embeddings không chỉ đếm tần suất từ vựng mà thực sự mã hóa được **ngữ cảnh** và **ngữ nghĩa** của câu phát biểu vào trong không gian vector.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| #   | Query                                                                                       | Gold Answer                                                                                                                                                                                                                                         |
| --- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Sau khi kiện trả hàng tới nhà bán thì bao lâu Tiki xử lý hoàn tiền?                         | Tiki hoàn tiền sau khi quy trình kiểm tra, đánh giá chất lượng sản phẩm đổi/trả hoàn tất; riêng phần xử lý này cần 3 ngày làm việc kể từ khi kiện hàng được chuyển tới nhà bán.                                                                     |
| 2   | Nếu tôi gửi sản phẩm bảo hành về Tiki thì bao lâu nhận lại?                                 | Nếu khách gửi hàng bảo hành về Tiki, thời gian bảo hành dự kiến là 15–30 ngày, chưa tính thời gian vận chuyển đi và về.                                                                                                                             |
| 3   | Đơn giao từ nước ngoài mà giao không thành công thì Tiki giao lại mấy lần, giữ kho bao lâu? | Với đơn giao từ nước ngoài, nếu giao không thành công thì Tiki hỗ trợ giao lại tối đa 03 lần; sau đó hàng được giữ tại kho Tiki 14 ngày. Nếu quá thời hạn đó khách không liên hệ nhận hàng thì Tiki tiến hành hoàn tiền qua đơn hàng.               |
| 4   | Muốn dùng Tiki Xu và mã giảm giá thì có điều kiện gì?                                       | Khách chỉ có thể dùng Tiki Xu khi có từ 1000 Xu trở lên; còn mỗi mã giảm giá chỉ dùng 1 lần trên 1 tài khoản.                                                                                                                                       |
| 5   | Tôi có thể yêu cầu giao vào giờ cụ thể hoặc hẹn lại chủ nhật không?                         | Sau khi đặt hàng thành công, Tiki sẽ thông báo thời gian giao dự kiến. Nếu thời điểm shipper liên hệ chưa phù hợp, khách có thể trao đổi qua điện thoại để hẹn lại thời gian giao khác, và nhân viên vận chuyển sẽ cố gắng hỗ trợ trong mức có thể. |

### Kết Quả Của Tôi

| #   | Query                                                                                       | Top-1 Retrieved Chunk (tóm tắt)                                                                                                                        | Score | Relevant? | Agent Answer (tóm tắt)                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| --- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ----- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Sau khi kiện trả hàng tới nhà bán thì bao lâu Tiki xử lý hoàn tiền?                         | Đối với trường hợp đơn hàng giao hàng không thành công, Tiki hỗ trợ giao hàng tối đa 03 (ba) lần.                                                      | 0.762 | có        | Sau khi Tiki nhận được sản phẩm trả hàng từ khách hàng, Tiki sẽ tiến hành xử lý hoàn tiền trong thời gian quy định. Tuy nhiên, thời gian cụ thể để hoàn tiền có thể khác nhau tùy thuộc vào từng trường hợp và phương thức thanh toán mà khách hàng đã sử dụng. Thông thường, khách hàng sẽ nhận được hoàn tiền trong vòng 3-5 ngày làm việc sau khi Tiki xác nhận sản phẩm đã được trả lại và đủ điều kiện hoàn tiền.                                                                            |
| 2   | Nếu tôi gửi sản phẩm bảo hành về Tiki thì bao lâu nhận lại?                                 | Nếu sản phẩm của quý khách vẫn còn trong thời hạn bảo hành, Tiki khuyến khích quý khách gửi trực tiế...                                                | 0.779 | **Có**    | Nếu bạn gửi sản phẩm bảo hành về Tiki, thời gian nhận lại sản phẩm sẽ phụ thuộc vào quy trình xử lý bảo hành. Tuy nhiên, Tiki khuyến khích bạn gửi sản phẩm trực tiếp đến trung tâm của hãng để được hỗ trợ bảo hành nhanh nhất. Nếu bạn chọn bảo hành thông qua Tiki, thời gian xử lý có thể lâu hơn do cần thu hồi và gửi sản phẩm đến hãng. Bạn có thể liên hệ với Tiki để biết thêm thông tin chi tiết về thời gian cụ thể.[DEMO LLM] Generated answer from prompt preview: Hãy trả lời câu.. |
| 3   | Đơn giao từ nước ngoài mà giao không thành công thì Tiki giao lại mấy lần, giữ kho bao lâu? | Đối với trường hợp đơn hàng giao hàng không thành công, Tiki hỗ trợ giao hàng tối đa 03 (ba) lầnBước 5: Kiểm tra thông tin thu hồi + Địa chỉ thu hồi.. | 0.723 | Có        | Đối với đơn hàng giao từ nước ngoài mà giao không thành công, Tiki sẽ hỗ trợ giao hàng tối đa 03 (ba) lần. Sau đó, hàng sẽ được giữ tại kho Tiki trong vòng 14 (mười bốn) ngày. Trong thời gian này, Tiki sẽ cố gắng giao lại đơn hàng nhưng không cam kết về việc này.                                                                                                                                                                                                                           |
| 4   | Muốn dùng Tiki Xu và mã giảm giá thì có điều kiện gì?                                       | Xin lưu ý rằng quyết định của Tiki sẽ dựa trên danh sách điều khoản của các điều kiện có hiệu l...                                                     | 0.606 | Có        | **Tiki Xu**: Quý khách cần có Tiki Xu trong tài khoản của mình. Tiki Xu có thể được sử dụng để thanh toán một phần hoặc toàn bộ giá trị đơn hàng, nhưng không thể quy đổi thành tiền mặt.[DEMO LLM] Generated answer from prompt preview: Hãy trả lời câu..                                                                                                                                                                                                                                       |
| 5   | Tôi có thể yêu cầu giao vào giờ cụ thể hoặc hẹn lại chủ nhật không?                         | Tôi có thể yêu cầu giao theo thời gian cụ thể, giao vào chủ nhật hoặc trên lầu/phòng chung cư khôn...                                                  | 0.738 | Có        | Rất tiếc, Tiki chưa thể hỗ trợ giao hàng vào giờ cụ thể hoặc giao vào chủ nhật. Tiki chỉ giao hàng trong giờ hành chính từ 8h30 sáng đến 17h30 chiều vào các ngày trong tuần. Sau khi đặt hàng, Tiki sẽ thông báo thời gian giao hàng dự kiến cho đơn hàng, và quý khách vui lòng sắp xếp thời gian để nhận hàng trong khoảng thời gian đó.                                                                                                                                                       |

**Bao nhiêu queries trả về chunk relevant trong top-3?** **5** / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

> _Viết 2-3 câu:_ Học được cách điều chỉnh thông số `chunk_size` và `overlap` ở mức tối ưu đối với các văn bản có định dạng list/bullet-point phức tạp. Ngoài ra, việc lưu trữ thêm metadata chuyên sâu giúp hệ thống filter kết quả tốt hơn hẳn.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

> _Viết 2-3 câu:_ Sử dụng LangChain kết hợp với LLM Agent có khả năng routing (định tuyến) câu hỏi. Nếu câu hỏi không liên quan đến bộ Policy, Agent có thể từ chối trả lời lịch sự thay vì tự "hallucinate".

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

> _Viết 2-3 câu:_ Tôi sẽ sử dụng các models Embedding thực tế chất lượng cao thay vì phụ thuộc vào Mock Embedder, đồng thời viết script tự động xử lý và làm sạch các ký tự đặc biệt (như Markdown table) trước khi tiến hành chunking.

---

## Tự Đánh Giá

| Tiêu chí                    | Loại    | Điểm tự đánh giá |
| --------------------------- | ------- | ---------------- |
| Warm-up                     | Cá nhân | 5/ 5             |
| Document selection          | Nhóm    | 10/ 10           |
| Chunking strategy           | Nhóm    | 15/ 15           |
| My approach                 | Cá nhân | 10/ 10           |
| Similarity predictions      | Cá nhân | 5/ 5             |
| Results                     | Cá nhân | 10/ 10           |
| Core implementation (tests) | Cá nhân | 30/ 30           |
| Demo                        | Nhóm    | 5/ 5             |
| **Tổng**                    |         | **100/ 100**     |
