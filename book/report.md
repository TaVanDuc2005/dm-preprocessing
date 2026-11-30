---
title: Báo cáo so sánh và thảo luận
---

# Báo cáo so sánh và thảo luận

Chương này tổng hợp kết quả của bốn chương phân tích, so sánh các kỹ thuật tiền xử lý **trong từng loại dữ liệu** và **giữa hai loại dữ liệu**, rồi thảo luận về các hạn chế của đồ án. Mọi con số dưới đây được trích từ output của các notebook. Chi tiết cài đặt, lý thuyết và các biểu đồ nằm ở chương tương ứng.

| Chương | Nội dung |
|---|---|
| [Dữ liệu](00_data.ipynb) | Tải dữ liệu, kiểm tra điều kiện đề bài |
| [EDA dữ liệu bảng](01_EDA_tabular.ipynb) | Kiểm định phân phối, tương quan, Little's MCAR |
| [Tiền xử lý dữ liệu bảng](02_preprocessing_tabular.ipynb) | 6 nhóm kỹ thuật trên Adult Census Income |
| [EDA dữ liệu văn bản](03_EDA_text.ipynb) | Độ dài, từ vựng, TTR, Zipf |
| [Tiền xử lý dữ liệu văn bản](04_preprocessing_text.ipynb) | 6 nhóm kỹ thuật trên IMDB |

## 1. Phương pháp đánh giá chung

Cả hai phần dùng cùng một khung đánh giá, để các so sánh có kiểm soát:

1. **Chia train/test trước mọi phép biến đổi học tham số.**
   - Adult: chia 80/20 có phân tầng.
   - IMDB: giữ cách chia gốc 25K/25K, nhưng loại 123 review của train trùng với test.
   - Mọi tham số (trung bình, IQR, bảng mã hóa, mô hình điền giá trị thiếu, từ vựng TF-IDF) chỉ học trên train.
2. **Mỗi kỹ thuật được đánh giá bằng hai loại thước đo:**
   - Thước đo **nội tại** do đề bài yêu cầu: RMSE, Jaccard, KS, Levene, VIF, OOV, collision rate, silhouette...
   - Thước đo **ngoại tại**: hiệu năng của cùng một mô hình đơn giản trước và sau khi áp dụng kỹ thuật (F1-macro qua 5-fold CV, hoặc trên tập test).
3. **Quy tắc chọn được đặt trước khi xem kết quả và được cài thành code.**
   - Chọn phương án tốt nhất theo CV.
   - Khi hai phương án chênh nhau không quá 0,005 F1, chọn phương án đơn giản hơn.
   - Loại các phương án suy biến (ví dụ phép scale còn để lại giá trị trên 50).
4. **Báo cáo độ lớn hiệu ứng bên cạnh p-value.** Với $n$ hàng chục nghìn, gần như mọi kiểm định đều "có ý nghĩa", nên p-value một mình không đủ để kết luận.

```{mermaid}
flowchart LR
  subgraph A["(a) Adult Census Income"]
    A0[Loại trùng lặp<br/>bỏ education] --> A1[Chia 80/20<br/>phân tầng]
    A1 --> A2[Điền thiếu:<br/>Mode / kNN k=10<br/>+ chỉ báo thiếu]
    A2 --> A3[Giữ ngoại lai]
    A3 --> A4[Quantile<br/>Transform]
    A4 --> A5[One-Hot +<br/>Binary encoding]
    A5 --> A6[Chi-square<br/>40/50 đặc trưng]
  end
  subgraph B["(b) IMDB Reviews"]
    B0[Loại trùng lặp<br/>và rò rỉ] --> B1[Chuẩn hóa 6 bước<br/>giữ điểm x/10]
    B1 --> B2[Bỏ stop words<br/>giữ phủ định]
    B2 --> B3[Không stemming]
    B3 --> B4[TF-IDF<br/>1,2-gram]
  end
```

## 2. Phần (a): dữ liệu bảng

### 2.1. Từ EDA đến quyết định tiền xử lý

| Phát hiện từ EDA | Kiểm chứng ở chương tiền xử lý | Quyết định |
|---|---|---|
| Cả 6 biến số đều không chuẩn (D'Agostino $p \approx 0$); `capital.*` có IQR = 0 | Robust Scaling để `capital.gain` nguyên giá trị tới 99.999; PCA khi đó cho 1 thành phần giải thích 99% phương sai | Quantile Transform |
| `education` trùng thông tin hoàn toàn với `education.num` (Spearman = 1) | One-Hot đầy đủ có 8 trị riêng bằng 0 | Loại `education` |
| Dữ liệu thiếu không phải MCAR ($d^2 = 1284$, 33 bậc tự do, $p \approx 10^{-249}$); `occupation` thiếu nhiều ở người trẻ và người lớn tuổi | kNN dự đoán đúng `occupation` 28,9%, gấp 2,2 lần Mode | kNN và biến chỉ báo `work.missing` |
| 159 dòng `capital.gain = 99999`, 100% có thu nhập >50K | Loại ngoại lai bằng IQR làm F1 của HGB giảm từ 0,804 xuống 0,749 | Giữ ngoại lai |
| `fnlwgt` là trọng số mẫu, phân phối gần như giống nhau ở hai lớp | ANOVA $F = 1.07$, $p = 0.30$ | Bị loại ở bước chọn đặc trưng |

### 2.2. So sánh các kỹ thuật

**Điền giá trị thiếu.** MICE cho NRMSE thấp nhất (0,941), nhưng chỉ tốt hơn Mean 6%. Lý do là các biến số gần như độc lập (|r| ≤ 0,17), nên phương pháp đa biến ít thông tin để khai thác. kNN với $k = 3$ còn kém hơn Mean (1,102), một ví dụ rõ về đánh đổi giữa thiên lệch và phương sai.

Mean, Median và Mode đều cho **tỷ lệ phương sai bằng 0**: phân phối bị co về một điểm. RMSE không phản ánh được tác hại này.

**Ngoại lai.** Bốn nhóm phương pháp **bất đồng sâu sắc**: Jaccard cao nhất chỉ 0,51, và LOF trùng với các phương pháp khác không quá 0,11.

- Nhóm phương pháp toàn cục (Z-score, Isolation Forest, DBSCAN) chủ yếu đánh dấu người có thu nhập từ vốn. Khoảng 50% ngoại lai của chúng có thu nhập >50K, gấp đôi tỷ lệ chung.
- LOF tìm các tổ hợp hiếm trong vùng dữ liệu dày.

Không phương pháp nào giúp mô hình tốt hơn một cách đáng tin cậy. Những phương pháp loại đúng nhóm người có thu nhập từ vốn thì làm mô hình kém đi rõ rệt.

**Chuẩn hóa.** Đây là nơi **thước đo nội tại và ngoại tại mâu thuẫn rõ nhất**:

| Phương pháp | Levene $W$ | kNN F1 | LogReg F1 | Ghi chú |
|---|---|---|---|---|
| Robust | 544 | **0,806** | 0,783 | Suy biến ở `capital.*` (IQR = 0) |
| Quantile | 607 | 0,784 | 0,774 | **Được chọn** |
| Z-score | 3.235 | 0,780 | **0,784** | |
| Min-Max | 9.459 | 0,762 | 0,781 | Một giá trị 99.999 nén mọi giá trị khác về gần 0 |

Robust thắng ở kNN chỉ vì `capital.gain` không được scale, nên lấn át hoàn toàn khoảng cách. Đây là một phép đánh trọng số vô tình chứ không phải một cách scale tốt. Ngoài ra, **mỗi mô hình ưa một cách scale khác nhau**: Quantile tốt nhất cho kNN nhưng kém Z-score với Logistic Regression, vì Quantile xóa mất độ lớn của khoản lãi vốn.

**Mã hóa biến phân loại.**

| Phương án | Số cột | VIF max | LogReg F1 | HGB F1 |
|---|---|---|---|---|
| One-Hot (drop first) | 83 | ∞ | 0,773 | 0,816 |
| **One-Hot + Binary** | **50** | ∞ | 0,773 | 0,816 |
| Target (CV) | 14 | 17,95 | 0,765 | 0,816 |
| Frequency | 14 | 2,25 | 0,737 | 0,817 |
| Ordinal | 14 | 1,69 | 0,707 | 0,816 |

- **VIF thấp không có nghĩa là biểu diễn tốt.** Ordinal có VIF thấp nhất nhưng làm Logistic Regression kém nhất, vì áp đặt thứ tự giả lên các mức không có thứ tự.
- **Mô hình cây không quan tâm cách mã hóa**: F1 chỉ dao động trong khoảng 0,816–0,818.
- VIF vô hạn ở hai phương án One-Hot đến từ một cặp cột trùng lặp hoàn toàn (`workclass_Never-worked` và `occupation_None`). Cặp cột này là **sản phẩm của chính một bước tiền xử lý trước đó**: gán `occupation = None` cho người `Never-worked`.

**Chọn đặc trưng.** Ba phương pháp filter đồng thuận cao với nhau (Spearman giữa các bảng xếp hạng 0,78–0,91), nhưng khác hẳn Gradient Boosting (0,42–0,59). Filter đánh giá từng đặc trưng riêng lẻ, còn mô hình cây đánh giá trong ngữ cảnh: `Never-married` đứng hạng 2–5 ở filter nhưng hạng 42 ở GB, vì đã có `Married-civ-spouse`.

Đường cong F1 theo số đặc trưng rất phẳng từ khoảng 25 đặc trưng trở lên. Chọn 40/50 đặc trưng chỉ mất 0,0024 F1.

**Mất cân bằng lớp.** Resampling **đổi Precision lấy Recall** mà không cải thiện khả năng phân biệt hai lớp:

| HGB | Precision | Recall | F1-macro | AUC |
|---|---|---|---|---|
| Không xử lý | 0,771 | 0,643 | **0,808** | 0,921 |
| `class_weight=balanced` | 0,607 | 0,843 | 0,794 | **0,922** |
| SMOTE | 0,655 | 0,756 | 0,799 | 0,911 |
| Random Under-sampling | 0,598 | 0,854 | 0,790 | 0,919 |

AUC không tăng, nghĩa là resampling chỉ dịch ngưỡng quyết định. `class_weight` đạt cùng hiệu quả mà không cần sinh dữ liệu giả.

## 3. Phần (b): dữ liệu văn bản

### 3.1. Từ EDA đến quyết định tiền xử lý

| Phát hiện từ EDA | Kiểm chứng ở chương tiền xử lý | Quyết định |
|---|---|---|
| 5,96% review có điểm `x/10` | Token `ratinglow` / `ratinghigh` đứng hạng 3 và 5 về MI; 94,1% review chứa `ratinghigh` là positive | Chuyển điểm số thành token |
| 58,4% review chứa HTML | Bỏ HTML làm từ vựng giảm 6,5% | Bỏ HTML |
| `good` xuất hiện như nhau ở hai lớp, vì bị phủ định | `no` đứng hạng 14 về MI; giữ phủ định cho F1 bigram tốt nhất | Giữ 39 từ phủ định |
| 38,8% số type là hapax; Zipf $s = 1.22$ | 47,2% số type của test là OOV với word-level; BPE giảm OOV token xuống 0,0004% | `min_df = 5` cho TF-IDF |
| Độ dài không khác biệt giữa hai lớp ($p = 0.054$) | 40,4% review vượt giới hạn 256 token của Sentence Transformer; accuracy giảm từ 0,830 xuống 0,759 trên các review bị cắt | Không dùng Sentence Transformer cho phân loại |

### 3.2. So sánh các kỹ thuật

**Chuẩn hóa** làm từ vựng giảm 75,1%. Phần lớn đến từ việc tách dấu câu dính liền với từ (bước 5: −70%). F1 CV tăng từ 0,888 lên 0,899. Điều kiện giữ điểm số đóng góp 0,003, nhỏ vì chỉ khoảng 6% review có điểm số.

**Tokenization:**

| Chiến lược | Từ vựng | OOV token | Độ dài chuỗi |
|---|---|---|---|
| Word-level | 100.432 | 1,15% | 262 |
| Sentence-level | 297.080 | 97,2% | 12 |
| Character-level | 142 | ≈ 0% | 1.272 |
| **BPE 30K** | 30.000 | **≈ 0%** | 277 |

BPE đạt điểm cân bằng tốt nhất trong đánh đổi giữa kích thước từ vựng, OOV và độ dài chuỗi.

**Stop words.** Kết quả **ngược chiều giữa hai thước đo**:

- **MI** cho rằng stop words có giá trị. MI trung bình của stop words là 0,883, gấp 7 lần các từ còn lại (×10⁻³ nat), và MI trung bình của từ vựng *giảm* khi bỏ chúng.
- **Naive Bayes** lại tốt hơn khi bỏ chúng (unigram: 0,843 → 0,861).

Cả hai đều đúng. MI đo giá trị của *từng từ riêng lẻ*, còn Naive Bayes *cộng dồn* bằng chứng từ mọi token theo giả định độc lập, nên hàng chục lần xuất hiện của `the` hay `of` gây nhiễu tích lũy. **Bỏ stop words không phải lúc nào cũng tốt**: với bigram, lợi ích chỉ còn 0,004–0,006, và danh sách mặc định xóa nhầm từ phủ định.

**Stemming và lemmatization.** Mọi phương pháp đều làm F1 giảm nhẹ: 0,8955 (không đưa về gốc), 0,8948 (WordNet), 0,8928 (Snowball), 0,8927 (Porter). Mức giảm tăng theo collision rate (23%, 59%, 50%). Với 25.000 review, dữ liệu đủ để ước lượng riêng từng biến thể của từ, nên gộp từ chỉ có hại: `organization` và `organ`, `universe` và `university` bị gộp làm một.

**Vector hóa:**

| Biểu diễn | Số chiều | Độ thưa | Silhouette | LogReg F1 |
|---|---|---|---|---|
| BoW | 27.636 | 99,65% | 0,006 | 0,868 |
| TF-IDF 1-gram | 27.636 | 99,65% | 0,003 | 0,892 |
| **TF-IDF 1,2-gram** | 93.357 | 99,86% | 0,002 | **0,899** |
| TF-IDF 1,2,3-gram | 100.770 | 99,86% | 0,002 | 0,899 |
| Word2Vec | 100 | 0% | **0,054** | 0,841 |
| Sentence Transformer (mẫu 5K) | 384 | 0% | 0,016 | 0,801 (SVM) |

Silhouette và hiệu năng phân loại **tỷ lệ nghịch** với nhau trong bảng này. Hai lớp không tạo thành cụm trong không gian (silhouette gần 0), nhưng vẫn **tách được tuyến tính** theo một số ít hướng mang thông tin cảm xúc.

Cả Word2Vec và Sentence Transformer đều mã hóa **ngữ cảnh và chủ đề** chứ không mã hóa **cực tính cảm xúc**:

- Với Word2Vec, `bad` là láng giềng gần thứ 3 của `good`.
- Với Sentence Transformer, *"This movie was good"* và *"This movie was not good"* có cosine 0,81.
- K-Means trên Sentence Transformer cho cụm gọn (silhouette 0,059) nhưng không liên quan đến nhãn (ARI 0,020).

## 4. So sánh xuyên suốt hai loại dữ liệu

Dù khác nhau về bản chất, hai bộ dữ liệu cho những bài học giống nhau đến bất ngờ.

### 4.1. "Nhiễu" thường mang thông tin

| Loại dữ liệu | Thứ trông như nhiễu | Thực chất |
|---|---|---|
| Bảng | Ngoại lai `capital.gain = 99999` | 100% có thu nhập >50K |
| Bảng | Ô thiếu `occupation` | Tỷ lệ >50K 10,4%, so với 24,9% khi có dữ liệu |
| Văn bản | Chữ số `7/10` | 94% review chứa `ratinghigh` là positive |
| Văn bản | Stop word `no`, `don't` | Hạng 14 và 41 về MI trên gần 28.000 từ |

Quy trình "làm sạch" chuẩn (xóa ngoại lai, điền mode, xóa chữ số, xóa stop words) sẽ **xóa đúng những tín hiệu mạnh nhất**. Trong cả bốn trường hợp, việc phân tích kỹ ở bước EDA đã cảnh báo trước điều này.

### 4.2. Rò rỉ dữ liệu tạo ra kết quả đẹp nhưng sai

| Thí nghiệm | Làm sai | Làm đúng | Mức tăng ảo |
|---|---|---|---|
| Target encoding `fnlwgt` (Adult) | F1 train 0,889 | F1 test 0,597 | Chênh 0,29 giữa train và test |
| SMOTE trước khi chia (Adult, HGB) | F1 0,882, AUC 0,958 | F1 0,799, AUC 0,911 | +0,083 F1 |
| Review trùng giữa train và test (IMDB) | 123 review | Đã loại | Không đo, nhưng là rò rỉ có sẵn trong bộ dữ liệu gốc |

Cả ba đều có chung cơ chế: **thông tin của dữ liệu đánh giá lọt vào quá trình huấn luyện**. Chúng cũng có chung cách phòng tránh: mọi phép biến đổi học tham số phải nằm **bên trong** pipeline và chỉ học trên dữ liệu huấn luyện.

### 4.3. Thước đo trung gian không thay được thước đo cuối cùng

| Thước đo nội tại nói | Thước đo ngoại tại cho thấy |
|---|---|
| Robust Scaling đồng nhất phương sai tốt nhất (Levene) | Do suy biến; PCA khi đó cho 1 thành phần giải thích 99% phương sai |
| Ordinal Encoding có VIF thấp nhất | Logistic Regression kém nhất (0,707) |
| MI trung bình giảm khi bỏ stop words | Naive Bayes tốt hơn khi bỏ |
| Word2Vec có silhouette cao nhất | F1 thấp nhất trong các biểu diễn từ vựng |
| Sentence Transformer phân cụm gọn nhất | Cụm không liên quan đến nhãn (ARI 0,02) |

Thước đo nội tại vẫn hữu ích để **chẩn đoán**: nó phát hiện Robust suy biến, phát hiện cặp cột trùng lặp, và cho biết vì sao Word2Vec kém. Nhưng **quyết định cuối cùng phải dựa trên hiệu năng của bài toán đích**.

### 4.4. Không có phương pháp tốt nhất cho mọi mô hình

- **Dữ liệu bảng:** Quantile tốt cho kNN nhưng Z-score tốt hơn cho Logistic Regression. Ordinal Encoding tệ với Logistic Regression nhưng ngang các phương án khác với HGB.
- **Dữ liệu văn bản:** bỏ stop words giúp Naive Bayes unigram (+0,018), nhưng lợi ích gần như biến mất với bigram.
- **Mô hình cây (HGB) bền vững nhất** trước các lựa chọn tiền xử lý: F1 gần như không đổi qua mọi phương án mã hóa và hầu hết các phương án xử lý ngoại lai. Mô hình khoảng cách (kNN) và mô hình tuyến tính nhạy hơn nhiều.

Vì vậy, **tiền xử lý nên được chọn cùng với mô hình**, không tách rời khỏi mô hình.

### 4.5. Biến nhiều mức và đuôi dài Zipf

Biến `native.country` (41 mức, 91% là `United-States`) và từ vựng IMDB (38,8% hapax) có cùng một cấu trúc: **phân phối tần suất có đuôi dài**. Lời giải cũng tương tự nhau:

- **Biểu diễn gọn:** Binary Encoding gom 41 cột thành 6. BPE gom khoảng 100K từ thành 30K mảnh từ.
- **Lọc mức hiếm:** bước chọn đặc trưng loại các mức `Armed-Forces`, `Never-worked`... `min_df = 5` loại các từ hiếm.

Trong cả hai trường hợp, phần đuôi chiếm rất nhiều cột hoặc type nhưng rất ít dữ liệu, nên cắt bỏ hầu như không làm giảm hiệu năng.

### 4.6. Kiểm định thống kê khi $n$ lớn

- Với $n = 32.561$, D'Agostino bác bỏ tính chuẩn của mọi biến, kể cả `age`, vốn có skewness chỉ 0,56.
- Little's test cho $p \approx 10^{-249}$.
- Ngược lại, độ dài review IMDB **không** khác biệt có ý nghĩa ($p = 0.054$) dù có tới $n = 50.000$, kết hợp với $r_{rb} = 0.01$. Đây là bằng chứng mạnh rằng thực sự không có khác biệt.

Bài học: với dữ liệu lớn, cần đọc **độ lớn hiệu ứng** (skewness, rank-biserial, Cramér's V, thống kê $D$ của KS) và **hình ảnh** (Q-Q plot, KDE) bên cạnh p-value.

## 5. Hạn chế và hướng phát triển

```{admonition} Các hạn chế đã biết
:class: warning

1. **Little's MCAR test** giả định phân phối chuẩn nhiều chiều. Mô phỏng cho thấy test hơi dễ bác bỏ trên dữ liệu này (bác bỏ sai 7% thay vì 5%, KS $p = 0.026$). Kết luận không đổi vì $d^2$ lớn gấp khoảng 39 lần bậc tự do, nhưng p-value không nên được hiểu theo nghĩa đen.
2. **Thí nghiệm điền giá trị thiếu dùng cơ chế MCAR nhân tạo**, trong khi dữ liệu thiếu thật là MAR. Accuracy đo được của kNN cho `occupation` có thể khác trên dữ liệu thiếu thật.
3. **Một số quyết định dựa trên tập test thay vì CV:** xử lý ngoại lai (mục 2 chương 2), so sánh các cách vector hóa (mục 5 chương 4). Đây là một dạng "chọn theo tập test" ở mức nhẹ. Rủi ro thấp: quyết định không loại ngoại lai dựa trên việc **không** phương pháp nào cải thiện vượt quá độ lệch chuẩn CV (khoảng 0,007), còn phương pháp tệ nhất làm F1 giảm 0,054. Bigram và trigram chênh nhau không đáng kể nên chọn phương án nào cũng không đổi kết luận. Dù vậy, cách làm chặt chẽ hơn là dùng CV cho mọi lựa chọn.
4. **Chỉ một lần chia train/test** cho Adult. Các chênh lệch nhỏ hơn khoảng 0,007 F1 (độ lệch chuẩn CV) không nên được coi là có ý nghĩa.
5. **Lấy mẫu con** cho t-SNE, UMAP, silhouette (3.000–5.000 điểm) và Sentence Transformer (5.000 + 5.000 review) vì giới hạn tính toán trên CPU.
6. **WordNet Lemmatizer được dùng không kèm gắn nhãn từ loại**, nên chưa phản ánh đúng năng lực của lemmatization.
7. **Sentence Transformer được dùng nguyên bản, không tinh chỉnh**, và bị cắt ở 256 token. Kết luận "kém TF-IDF" chỉ đúng với cách dùng này.
```

**Hướng phát triển:**

- Lặp lại các thí nghiệm của phần bảng với nhiều seed hoặc nested CV để có khoảng tin cậy.
- Dùng SMOTENC cho dữ liệu hỗn hợp số và phân loại.
- Dùng lemmatization có gắn nhãn từ loại (spaCy).
- Tinh chỉnh một Transformer nhỏ trên IMDB, hoặc chia review dài thành đoạn rồi gộp embedding.

## 6. Kết luận

Tiền xử lý không phải một chuỗi thao tác cố định áp dụng cho mọi bộ dữ liệu. Qua hai bộ dữ liệu rất khác nhau, đồ án cho thấy:

1. **EDA định hướng tiền xử lý.** Hầu hết các quyết định đúng (giữ ngoại lai, giữ điểm số, giữ phủ định, loại `education`) đều bắt nguồn từ một phát hiện cụ thể ở bước EDA.
2. **Mọi lựa chọn cần được kiểm chứng bằng thí nghiệm có kiểm soát.** Ít nhất ba lựa chọn nghe hợp lý đã bị bác bỏ: kế hoạch scale theo từng cột, stemming, Sentence Transformer.
3. **Chống rò rỉ dữ liệu là yêu cầu bắt buộc.** Các thí nghiệm cố ý làm sai cho thấy kết quả có thể bị thổi phồng tới 0,08–0,29 F1.

## Tài liệu tham khảo

- Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *SIGMOD*.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16.
- Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot: The moving-average type–token ratio (MATTR). *Journal of Quantitative Linguistics*, 17(2).
- D'Agostino, R., & Pearson, E. S. (1973). Tests for departure from normality. *Biometrika*, 60(3).
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD*.
- Ferrer-i-Cancho, R., & Solé, R. V. (2001). Two regimes in the frequency of words and the origins of complex lexicons: Zipf's law revisited. *Journal of Quantitative Linguistics*, 8(3).
- He, H., Bai, Y., Garcia, E. A., & Li, S. (2008). ADASYN: Adaptive synthetic sampling approach for imbalanced learning. *IJCNN*.
- Little, R. J. A. (1988). A test of missing completely at random for multivariate data with missing values. *JASA*, 83(404).
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *ICDM*.
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning word vectors for sentiment analysis. *ACL*.
- McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. *arXiv:1802.03426*.
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *SIGKDD Explorations*, 3(1).
- Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. *arXiv:1301.3781*.
- Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3).
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3).
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *ACL*.
- van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software*, 45(3).
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *JMLR*, 9.
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley.
