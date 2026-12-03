---
title: Báo cáo so sánh và thảo luận
---

# Báo cáo so sánh và thảo luận

Chương này tổng hợp kết quả của bốn chương phân tích, so sánh các kỹ thuật tiền xử lý **trong từng loại dữ liệu** và **giữa hai loại dữ liệu**, rồi thảo luận về các hạn chế của đồ án. Mọi con số dưới đây được trích từ output của các notebook. Chi tiết cài đặt, lý thuyết và các biểu đồ nằm ở chương tương ứng.

| Chương | Nội dung |
|---|---|
| [Dữ liệu](00_data.ipynb) | Tải dữ liệu, kiểm tra điều kiện đề bài |
| [EDA dữ liệu bảng](01_EDA_tabular.ipynb) | Kiểm định phân phối, tương quan, Little's MCAR, cơ chế thiếu |
| [Tiền xử lý dữ liệu bảng](02_preprocessing_tabular.ipynb) | 6 nhóm kỹ thuật trên Adult Census Income |
| [EDA dữ liệu văn bản](03_EDA_text.ipynb) | Độ dài, từ vựng, TTR, Zipf |
| [Tiền xử lý dữ liệu văn bản](04_preprocessing_text.ipynb) | 6 nhóm kỹ thuật trên IMDB |

## 1. Phương pháp đánh giá chung

Cả hai phần dùng cùng một khung đánh giá, để các so sánh có kiểm soát:

1. **Chia train/test trước mọi phép biến đổi học tham số.**
   - Adult: chia 80/20 có phân tầng.
   - IMDB: giữ cách chia gốc 25K/25K, nhưng loại 123 review của train trùng với test.
2. **Mọi lựa chọn được quyết định bằng 5-fold CV trên tập train.** Tập test chỉ dùng để báo cáo, sau khi đã chọn xong. Các bước có học tham số được đặt trong pipeline để chúng được fit lại ở từng fold:
   - Phát hiện ngoại lai được chạy lại trong từng fold.
   - Resampling nằm trong imblearn Pipeline.
   - Vectorizer và encoder được fit lại ở từng fold.
3. **Mỗi kỹ thuật được đánh giá bằng hai loại thước đo:**
   - Thước đo **nội tại** do đề bài yêu cầu: RMSE, Jaccard, KS, Levene, VIF, OOV, collision rate, silhouette...
   - Thước đo **ngoại tại**: hiệu năng của cùng một mô hình đơn giản trước và sau khi áp dụng kỹ thuật.
4. **Quy tắc chọn được đặt trước khi xem kết quả và được cài thành code.**
   - Chọn phương án tốt nhất theo CV.
   - Nếu chênh lệch nhỏ hơn một độ lệch chuẩn giữa các fold (với chọn đặc trưng: nhỏ hơn 0,005), hai phương án được coi là **tương đương**, và chọn phương án đơn giản hơn.
   - Loại các phương án suy biến.
5. **Báo cáo độ lớn hiệu ứng và độ lệch chuẩn bên cạnh p-value và giá trị trung bình.** Với $n$ hàng chục nghìn, gần như mọi kiểm định đều "có ý nghĩa", nên p-value một mình không đủ để kết luận.

```{mermaid}
flowchart LR
  subgraph A["(a) Adult Census Income"]
    A0[Loại trùng lặp<br/>bỏ education] --> A1[Chia 80/20<br/>phân tầng]
    A1 --> A2[Điền thiếu:<br/>Mode / kNN k=10<br/>+ chỉ báo thiếu]
    A2 --> A3[Giữ ngoại lai]
    A3 --> A4[Z-score]
    A4 --> A5[One-Hot +<br/>Binary encoding]
    A5 --> A6[ANOVA F<br/>30/50 đặc trưng]
  end
  subgraph B["(b) IMDB Reviews"]
    B0[Loại trùng lặp<br/>và rò rỉ] --> B1[Chuẩn hóa 6 bước<br/>giữ điểm x/10]
    B1 --> B2[Bỏ stop words<br/>giữ phủ định]
    B2 --> B3[Không stemming]
    B3 --> B4[TF-IDF<br/>unigram]
  end
```

### Về các con số baseline của HGB

Cùng một mô hình HGB "không xử lý gì thêm" xuất hiện với nhiều con số trong các chương, vì chúng được đo trên **những tập đánh giá và những ma trận đặc trưng khác nhau**:

| Con số | Tập đánh giá | Đặc trưng | Ở đâu |
|---|---|---|---|
| 0,818 | 5-fold CV trên train | Tiền xử lý cơ sở (log + Z-score, One-Hot đầy đủ), 90 cột | Mục ngoại lai |
| 0,816 | 5-fold CV trên train | Z-score + One-Hot + Binary, 50 cột | Mục mã hóa |
| 0,812 | 5-fold CV trên train | 30 đặc trưng đã chọn | Mục mất cân bằng |
| 0,806 | Tập test (một lần chia) | 30 đặc trưng đã chọn | Mục mất cân bằng |

- Hai ước lượng CV với 50 và 90 cột gần như bằng nhau (0,816–0,818). Mô hình cây không bị ảnh hưởng bởi phép biến đổi đơn điệu, nên đổi cách scale không làm F1 của HGB thay đổi.
- Với 30 đặc trưng, F1 CV của HGB thấp hơn khoảng 0,004–0,006, xấp xỉ một độ lệch chuẩn (0,004–0,005). Tập đặc trưng được chọn theo Logistic Regression, nên HGB có thể mất một chút thông tin từ các mức bị gộp.
- Con số trên tập test thấp hơn CV khoảng 0,006. Đây là dao động bình thường giữa trung bình 5 fold và một tập test cụ thể. Trong báo cáo, **mọi so sánh đều được thực hiện trong cùng một bảng**, tức là cùng tập đánh giá và cùng ma trận đặc trưng.

## 2. Phần (a): dữ liệu bảng

### 2.1. Từ EDA đến quyết định tiền xử lý

| Phát hiện từ EDA | Kiểm chứng ở chương tiền xử lý | Quyết định |
|---|---|---|
| Cả 6 biến số đều không chuẩn (D'Agostino $p \approx 0$); `capital.*` có IQR = 0 | Robust Scaling để `capital.gain` chiếm 99,7% tổng phương sai; PCA khi đó cho 1 thành phần giải thích 99% phương sai | Z-score (loại Robust vì suy biến) |
| `education` trùng thông tin hoàn toàn với `education.num` (Spearman = 1) | One-Hot đầy đủ có 8 trị riêng bằng 0 | Loại `education` |
| Dữ liệu thiếu không phải MCAR (Little: $d^2 = 1284$, 33 bậc tự do); việc thiếu dự đoán được từ biến khác (AUC logistic 0,746) | kNN dự đoán đúng `occupation` 28,9%, gấp 2,2 lần Mode | kNN và biến chỉ báo `work.missing` |
| 159 dòng `capital.gain = 99999`, 100% có thu nhập >50K | Loại ngoại lai bằng IQR làm F1 CV của HGB giảm từ 0,818 xuống 0,759 | Giữ ngoại lai |
| `fnlwgt` là trọng số lấy mẫu của cuộc điều tra, không mô tả cá nhân | ANOVA $F = 1.19$, $p = 0.28$: không liên quan đến nhãn, đúng với bản chất của nó | Bị loại ở bước chọn đặc trưng |

### 2.2. So sánh các kỹ thuật

**Điền giá trị thiếu.** MICE cho NRMSE thấp nhất (0,941), nhưng chỉ tốt hơn Mean 6%. Lý do là các biến số gần như độc lập (|r| ≤ 0,17), nên phương pháp đa biến ít thông tin để khai thác. kNN với $k = 3$ còn kém hơn Mean (1,102), một ví dụ rõ về đánh đổi giữa thiên lệch và phương sai.

Mean, Median và Mode đều cho **tỷ lệ phương sai bằng 0**: phân phối bị co về một điểm. RMSE không phản ánh được tác hại này.

**Cơ chế thiếu.** Sau hiệu chỉnh Holm cho 36 kiểm định, `workclass` và `occupation` vẫn có 9/12 kiểm định có ý nghĩa. Hồi quy logistic dự đoán chỉ báo thiếu với AUC 0,746: đây là **MAR**, có thể có thêm thành phần MNAR. `native.country` cũng là **MAR** (AUC 0,674, phụ thuộc chủ yếu vào `race`), dù hiệu ứng của từng biến riêng lẻ đều nhỏ.

**Ngoại lai.** Bốn nhóm phương pháp **bất đồng sâu sắc**: Jaccard cao nhất chỉ 0,51, và LOF trùng với các phương pháp khác không quá 0,11.

- Nhóm phương pháp toàn cục (Z-score, Isolation Forest, DBSCAN) chủ yếu đánh dấu người có thu nhập từ vốn. Khoảng 50% ngoại lai của chúng có thu nhập >50K, gấp đôi tỷ lệ chung.
- LOF tìm các tổ hợp hiếm trong vùng dữ liệu dày.

Đánh giá bằng CV (phát hiện lại ngoại lai trong từng fold):

- IQR, Z-score và Isolation Forest c=0,1 làm F1 của HGB giảm lần lượt 0,059, 0,017 và 0,011, gấp 2 tới 12 lần độ lệch chuẩn (0,0047).
- Không phương pháp nào làm F1 tăng vượt quá một độ lệch chuẩn.

**Chuẩn hóa.** Đây là nơi **thước đo nội tại và ngoại tại mâu thuẫn rõ nhất**:

| Phương pháp | Levene $W$ | Tỷ trọng phương sai lớn nhất | kNN F1 | LogReg F1 |
|---|---|---|---|---|
| Robust | 544 | 0,997 (suy biến) | **0,806** | 0,783 |
| Quantile | 607 | 0,372 | 0,784 ± 0,007 | 0,774 |
| **Z-score** | 3.235 | 0,167 | 0,780 ± 0,008 | **0,784** |
| Min-Max | 9.459 | 0,350 | 0,762 | 0,781 |

- **Robust thắng ở kNN chỉ vì suy biến.** `capital.gain` không được scale nên chiếm 99,7% tổng phương sai và lấn át khoảng cách.
- **Quy tắc loại phương án suy biến:** không cột nào được chiếm quá 50% tổng phương sai. Lý do: bình phương khoảng cách Euclid là tổng đóng góp của từng cột, nên một cột chiếm quá nửa phương sai sẽ quyết định gần như toàn bộ khoảng cách.
- **Z-score được chọn theo quy tắc tương đương.** Trong các phương án qua quy tắc, Quantile cao nhất với kNN, nhưng Z-score chỉ kém 0,004, nhỏ hơn độ lệch chuẩn. Hai phương án vì vậy tương đương, và ta chọn Z-score vì đơn giản hơn (tuyến tính, hai tham số mỗi cột). Thứ tự độ đơn giản được cài thành code. Z-score còn tốt hơn rõ với Logistic Regression (chênh 0,010), vì Quantile xóa mất độ lớn của khoản lãi vốn.
- Levene ở đây chỉ dùng như **thước đo mô tả**: các "nhóm" là các cột đo trên cùng các dòng, nên không độc lập như kiểm định giả định.

**Mã hóa biến phân loại.**

| Phương án | Số cột | VIF max | LogReg F1 | HGB F1 |
|---|---|---|---|---|
| One-Hot (drop first) | 83 | ∞ (1 cặp cột trùng) | 0,783 | 0,816 |
| **One-Hot + Binary** | **50** | ∞ (1 cặp cột trùng) | 0,782 | 0,816 |
| Target (CV) | 14 | 17,90 | 0,776 | 0,816 |
| Frequency | 14 | 2,26 | 0,752 | 0,817 |
| Ordinal | 14 | 1,69 | 0,726 | 0,816 |

- **VIF thấp không có nghĩa là biểu diễn tốt.** Ordinal có VIF thấp nhất nhưng làm Logistic Regression kém nhất, vì áp đặt thứ tự giả lên các mức không có thứ tự.
- **Mô hình cây gần như không quan tâm cách mã hóa**: F1 chỉ dao động trong khoảng 0,816–0,818.
- Ở One-Hot đầy đủ $K$ cột, **mọi cột One-Hot** đều có VIF vô hạn (bẫy biến giả); chỉ 6 cột số và cột chỉ báo thiếu có VIF hữu hạn. Ở hai phương án drop first, VIF vô hạn chỉ còn ở một cặp cột trùng lặp hoàn toàn (`workclass_Never-worked` và `occupation_None`). Cặp cột này là **sản phẩm của chính một bước tiền xử lý trước đó**: gán `occupation = None` cho người `Never-worked`.

**Chọn đặc trưng.** Ba phương pháp filter đồng thuận cao với nhau (Spearman giữa các bảng xếp hạng 0,81–0,91), nhưng khác hẳn Gradient Boosting (0,46–0,58). Filter đánh giá từng đặc trưng riêng lẻ, còn mô hình cây đánh giá trong ngữ cảnh: `Never-married` đứng hạng 2–5 ở filter nhưng hạng 42 ở GB, vì đã có `Married-civ-spouse`.

Đường cong F1 theo số đặc trưng rất phẳng từ khoảng 25 đặc trưng trở lên. Tập được chọn là **30 đặc trưng theo ANOVA F**: tập ít đặc trưng nhất có F1 CV không kém tập tốt nhất quá 0,005 (kém 0,0044). F1 CV của các tập ứng viên là ước lượng **lạc quan** vì không có CV lồng. Trên tập test (chỉ báo cáo), Logistic Regression với 30 đặc trưng đạt F1 0,7803, so với 0,7822 khi dùng đủ 50 đặc trưng. Chênh lệch 0,002 nhỏ hơn độ lệch chuẩn CV.

**Mất cân bằng lớp.** Resampling **đổi Precision lấy Recall** mà không cải thiện khả năng phân biệt hai lớp. Kết quả HGB qua 5-fold CV, với bước resample nằm trong từng fold:

| HGB | Precision | Recall | F1-macro | AUC |
|---|---|---|---|---|
| Không xử lý | 0,769 | 0,656 | **0,812** | **0,9273** |
| `class_weight=balanced` | 0,608 | 0,864 | 0,798 | **0,9273** |
| SMOTE | 0,643 | 0,797 | 0,803 | 0,9201 |
| ADASYN | 0,619 | 0,824 | 0,796 | 0,9188 |
| Random Under-sampling | 0,595 | 0,878 | 0,793 | 0,9255 |

- AUC không tăng ở bất kỳ kỹ thuật nào. SMOTE và ADASYN còn làm AUC giảm 0,007–0,009. Resampling chỉ dịch ngưỡng quyết định.
- F1-macro cao nhất thuộc về mô hình không xử lý. ADASYN sinh nhiều mẫu ở vùng biên nên đổi Precision lấy Recall mạnh hơn SMOTE, và với Logistic Regression cho F1 thấp nhất (0,754).
- `class_weight` đạt Recall ngang resampling và giữ nguyên AUC, nhưng **F1-macro thấp hơn không xử lý** (0,798 so với 0,812). Nếu cần Recall cao, đây là lựa chọn tốt hơn SMOTE, vì không sinh dữ liệu giả và không làm giảm AUC.

## 3. Phần (b): dữ liệu văn bản

### 3.1. Từ EDA đến quyết định tiền xử lý

| Phát hiện từ EDA | Kiểm chứng ở chương tiền xử lý | Quyết định |
|---|---|---|
| 5,96% review có điểm `x/10` | Token `ratinglow` / `ratinghigh` đứng hạng 3 và 5 về MI; 94,1% review chứa `ratinghigh` là positive | Chuyển điểm số thành token |
| 58,4% review chứa HTML | Bỏ HTML làm từ vựng giảm 6,5% | Bỏ HTML |
| `good` xuất hiện như nhau ở hai lớp, vì bị phủ định | `no` đứng hạng 14 về MI; giữ phủ định cho F1 CV bigram cao nhất | Giữ 39 từ phủ định |
| 38,8% số type là hapax; Zipf $s = 1.22$ | 47,2% số type của test là OOV với word-level; BPE giảm OOV token xuống 0,0004% | `min_df = 5` cho TF-IDF |
| Chưa phát hiện khác biệt độ dài giữa hai lớp ($p = 0.054$, $r_{rb} = 0.01$) | 40,4% review vượt giới hạn 256 token của Sentence Transformer; accuracy giảm từ 0,830 xuống 0,759 trên các review bị cắt | Không dùng Sentence Transformer cho phân loại |

### 3.2. So sánh các kỹ thuật

**Chuẩn hóa** làm từ vựng giảm 75,1%. Phần lớn đến từ việc tách dấu câu dính liền với từ (bước 5: −70%). F1 CV tăng từ 0,888 lên 0,899. Điều kiện giữ điểm số đóng góp 0,003, nhỏ vì chỉ khoảng 6% review có điểm số.

**Tokenization:**

| Chiến lược | Từ vựng | OOV token | Độ dài chuỗi |
|---|---|---|---|
| Word-level | 100.432 | 1,15% | 262 |
| Sentence-level | 297.080 | 97,2% | 12 |
| Character-level | 142 | ≈ 0% | 1.272 |
| **BPE 30K** | 30.000 | **≈ 0%** | 277 |

BPE đạt điểm cân bằng tốt nhất trong đánh đổi giữa kích thước từ vựng, OOV và độ dài chuỗi. Đồ án không dùng BPE làm đầu vào cho TF-IDF, vì OOV chỉ là vấn đề lớn với mô hình có từ vựng cố định cần biểu diễn mọi token (như mô hình nơ-ron). Với TF-IDF, từ chưa gặp đơn giản bị bỏ qua, và `min_df = 5` đã loại phần đuôi hapax.

**Stop words.** Kết quả **ngược chiều giữa hai thước đo**:

- **MI** cho rằng stop words có giá trị. MI trung bình của stop words là 0,883, gấp 7 lần các từ còn lại (×10⁻³ nat), và MI trung bình của từ vựng *giảm* khi bỏ chúng.
- **Naive Bayes** lại tốt hơn khi bỏ chúng (unigram, F1 CV: 0,843 → 0,861).

Cả hai đều đúng. MI đo giá trị của *từng từ riêng lẻ*, còn Naive Bayes *cộng dồn* bằng chứng từ mọi token theo giả định độc lập, nên hàng chục lần xuất hiện của `the` hay `of` gây nhiễu tích lũy. **Bỏ stop words không phải lúc nào cũng tốt**: với bigram, lợi ích chỉ còn 0,004–0,006, và danh sách mặc định xóa nhầm từ phủ định. Giữ phủ định cho F1 CV cao nhất với bigram (0,8787), nhưng chỉ hơn phương án bỏ toàn bộ 0,0017, tức thực chất là tương đương. Với unigram, như biểu diễn cuối cùng, hai phương án cũng tương đương (0,8604 so với 0,8611). Phủ định vẫn được giữ vì không mất gì, mà vẫn giữ được thông tin cho các mô hình dùng n-gram hoặc ngữ cảnh.

**Stemming và lemmatization.** Không phương pháp nào tốt hơn giữ nguyên:

| Phương pháp | Collision rate | F1 CV ± std |
|---|---|---|
| Không đưa về gốc | | **0,8955** ± 0,0037 |
| WordNet (POS mặc định) | 23,2% | 0,8948 ± 0,0030 |
| Snowball | 58,8% | 0,8928 ± 0,0045 |
| Porter | 50,5% | 0,8927 ± 0,0041 |
| WordNet + POS | 39,3% | 0,8920 ± 0,0041 |

Mỗi chênh lệch riêng lẻ chỉ xấp xỉ một độ lệch chuẩn, nhưng chiều hướng nhất quán ở cả 4 phương pháp. Thêm từ loại sửa được lỗi động từ (`running` thành `run`), nhưng lại gộp những từ mà sắc thái quan trọng (`better` thành `good`), nên không cải thiện được. Với 25.000 review, dữ liệu đủ để ước lượng riêng từng biến thể của từ.

**Vector hóa** (chọn bằng 5-fold CV, tập test chỉ để báo cáo):

| Biểu diễn | Số chiều | Silhouette | F1 CV ± std | F1 test |
|---|---|---|---|---|
| BoW | 27.636 | 0,006 | 0,882 ± 0,006 | 0,868 |
| **TF-IDF 1-gram** | 27.636 | 0,003 | 0,8955 ± 0,0037 | 0,892 |
| TF-IDF 1,2-gram | 93.357 | 0,002 | 0,8982 ± 0,0036 | 0,899 |
| TF-IDF 1,2,3-gram | 100.770 | 0,002 | 0,8983 ± 0,0035 | 0,899 |
| Word2Vec | 100 | **0,054** | 0,840 ± 0,003 | 0,841 |
| Sentence Transformer (mẫu 5K) | 384 | 0,016 | | 0,801 (SVM) |

- **Ba cấu hình TF-IDF tương đương theo CV.** Bigram chỉ hơn unigram 0,0027, nhỏ hơn một độ lệch chuẩn. Theo quy tắc chọn phương án ít chiều nhất trong phạm vi một độ lệch chuẩn, **unigram được chọn**, với số chiều ít hơn bigram 3,4 lần.
- **Silhouette và hiệu năng phân loại tỷ lệ nghịch** trong bảng này. Hai lớp không tạo thành cụm trong không gian (silhouette gần 0), nhưng vẫn **tách được tuyến tính** theo một số ít hướng mang thông tin cảm xúc.

**Biểu diễn ngữ nghĩa.** Cả Word2Vec và Sentence Transformer đều mã hóa **ngữ cảnh và chủ đề** chứ không mã hóa **cực tính cảm xúc**:

- Với Word2Vec, `bad` là láng giềng gần thứ 3 của `good`.
- Với Sentence Transformer, *"This movie was good"* và *"This movie was not good"* có cosine 0,81. TF-IDF unigram cũng thất bại ở cặp câu này (0,85). Chỉ bigram mới tách được hai câu.
- Ưu điểm thật sự của Sentence Transformer là nhận ra **đồng nghĩa khác từ**: *"terrible"* và *"awful … waste of time"* có cosine 0,61, trong khi TF-IDF cho 0.
- K-Means trên Sentence Transformer cho cụm gọn (silhouette 0,059) nhưng không liên quan đến nhãn (ARI 0,020). Với phân loại, SVM trên Sentence Transformer đạt 0,801, so với 0,865 của TF-IDF unigram trên cùng 5.000 review huấn luyện.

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

### 4.2. Sai lầm trong cách đánh giá tạo ra kết quả đẹp nhưng sai

Đồ án có ba thí nghiệm cố ý làm sai. Mỗi thí nghiệm đo **một đại lượng khác nhau**, nên không thể gộp thành một con số chung:

| Thí nghiệm | Đại lượng đo | Làm sai | Làm đúng |
|---|---|---|---|
| Target Encoding không cross-fitting (`fnlwgt` coi như biến phân loại) | Chênh lệch F1 giữa **train** và **test** | F1 train 0,889, F1 test 0,597: chênh 0,29 | F1 train 0,589, F1 test 0,602: không chênh |
| SMOTE trước khi chia (HGB) | F1 trên tập test **mà mỗi cách tự tạo ra** | 0,874 (test 50/50, có mẫu tổng hợp) | 0,791 (test thật, 24/76) |
| Review trùng giữa train và test (IMDB) | Số review rò rỉ | 123 review | Đã loại |

**Target Encoding** là rò rỉ nhãn thực sự: mỗi dòng "nhìn thấy" nhãn của chính nó qua đặc trưng, nên mô hình học thuộc lòng.

**SMOTE trước khi chia** được phân tích kỹ hơn bằng cách chấm cách làm sai **chỉ trên các mẫu thật** trong tập test của nó (tỷ lệ lớp 23,8%, gần với thực tế):

- F1 giảm từ 0,874 xuống **0,788**, ngang cách làm đúng (0,791). AUC chỉ cao hơn 0,006.
- Như vậy, phần rò rỉ thông tin lên các mẫu thật ở đây là **nhỏ**. Phần lớn chênh lệch đến từ **tập đánh giá không đại diện**: tập này chứa mẫu tổng hợp (rất dễ đoán, vì được nội suy từ các điểm trong train) và có tỷ lệ lớp sai (50/50).
- Cả hai cơ chế đều làm con số báo cáo lệch xa hiệu năng thật. Cách phòng tránh chung cho cả ba trường hợp là: mọi phép biến đổi học từ dữ liệu phải nằm **bên trong** pipeline và chỉ học trên dữ liệu huấn luyện; tập đánh giá phải giữ nguyên phân phối thật.

### 4.3. Thước đo trung gian không thay được thước đo cuối cùng

| Thước đo nội tại nói | Thước đo ngoại tại cho thấy |
|---|---|
| Robust Scaling đồng nhất phương sai tốt nhất (Levene) | Do suy biến: một cột chiếm 99,7% tổng phương sai |
| Ordinal Encoding có VIF thấp nhất | Logistic Regression kém nhất (0,726) |
| MI trung bình giảm khi bỏ stop words | Naive Bayes tốt hơn khi bỏ |
| Word2Vec có silhouette cao nhất | F1 thấp nhất trong các biểu diễn từ vựng |
| Sentence Transformer phân cụm gọn nhất | Cụm không liên quan đến nhãn (ARI 0,02) |

Thước đo nội tại vẫn hữu ích để **chẩn đoán**: nó phát hiện Robust suy biến, phát hiện cặp cột trùng lặp, và cho biết vì sao Word2Vec kém. Nhưng **quyết định cuối cùng phải dựa trên hiệu năng của bài toán đích**.

### 4.4. Không có phương pháp tốt nhất cho mọi mô hình

- **Dữ liệu bảng:** Quantile ngang Z-score với kNN nhưng kém Z-score với Logistic Regression. Ordinal Encoding tệ với Logistic Regression nhưng ngang các phương án khác với HGB.
- **Dữ liệu văn bản:** bỏ stop words giúp Naive Bayes unigram (+0,018), nhưng lợi ích gần như biến mất với bigram.
- **Mô hình cây (HGB) bền vững nhất** trước các lựa chọn tiền xử lý: F1 gần như không đổi qua mọi phương án mã hóa và hầu hết các phương án xử lý ngoại lai. Mô hình khoảng cách (kNN) và mô hình tuyến tính nhạy hơn nhiều.

Vì vậy, **tiền xử lý nên được chọn cùng với mô hình**, không tách rời khỏi mô hình.

### 4.5. Biến nhiều mức và đuôi dài Zipf

Biến `native.country` (41 mức, 91% là `United-States`) và từ vựng IMDB (38,8% hapax) có cùng một cấu trúc: **phân phối tần suất có đuôi dài**. Lời giải cũng tương tự nhau:

- **Biểu diễn gọn:** Binary Encoding gom 41 cột thành 6. BPE gom khoảng 100K từ thành 30K mảnh từ.
- **Lọc mức hiếm:** bước chọn đặc trưng loại các mức `Armed-Forces`, `Never-worked`... `min_df = 5` loại các từ hiếm.

Trong cả hai trường hợp, phần đuôi chiếm rất nhiều cột hoặc type nhưng rất ít dữ liệu. Đồ án chưa so sánh trực tiếp các ngưỡng `min_df` khác nhau, nên chưa thể khẳng định việc cắt bỏ không làm giảm hiệu năng; đây là một thí nghiệm nên bổ sung.

### 4.6. Kiểm định thống kê khi $n$ lớn

- Với $n = 32.561$, D'Agostino bác bỏ tính chuẩn của mọi biến, kể cả `age`, vốn có skewness chỉ 0,56.
- Little's test cho $p \approx 10^{-249}$.
- Ngược lại, độ dài review IMDB **chưa** cho thấy khác biệt có ý nghĩa ($p = 0.054$ với số từ, $p = 0.280$ với số ký tự) dù có tới $n = 50.000$. Không bác bỏ $H_0$ không chứng minh hai phân phối giống nhau. Nhưng kết hợp với $r_{rb} \approx 0.01$ và lực kiểm định rất cao, ta có thể nói: nếu có khác biệt thì quá nhỏ để có ích cho phân loại.
- Khi thực hiện nhiều kiểm định cùng lúc (36 kiểm định cho cơ chế thiếu), cần **hiệu chỉnh đa so sánh** (Holm). Ở đây kết luận không đổi sau khi hiệu chỉnh.

Bài học: với dữ liệu lớn, cần đọc **độ lớn hiệu ứng** (skewness, rank-biserial, Cramér's V, thống kê $D$ của KS) và **hình ảnh** (Q-Q plot, KDE) bên cạnh p-value.

## 5. Hạn chế và hướng phát triển

```{admonition} Các hạn chế đã biết
:class: warning

1. **Little's MCAR test** giả định phân phối chuẩn nhiều chiều. Mô phỏng cho thấy test hơi dễ bác bỏ trên dữ liệu này (bác bỏ sai 7% thay vì 5%, KS $p = 0.026$). Kết luận không đổi, vì $d^2$ lớn gấp khoảng 39 lần bậc tự do và hồi quy logistic (không cần giả định chuẩn) cho cùng kết luận, nhưng p-value không nên được hiểu theo nghĩa đen.
2. **Thí nghiệm điền giá trị thiếu dùng cơ chế MCAR nhân tạo**, trong khi dữ liệu thiếu thật là MAR. Accuracy đo được của kNN cho `occupation` có thể khác trên dữ liệu thiếu thật.
3. **Một vài bước không được fit lại trong từng fold:**
   - Bộ điền thiếu cho biến phân loại (kNN) và Word2Vec được fit một lần trên toàn bộ train, trước CV. Cả hai không dùng nhãn nên mức rò rỉ nhỏ, nhưng F1 CV liên quan hơi lạc quan.
   - RFECV và việc chọn tập đặc trưng không có CV lồng. Tập test (chỉ báo cáo) cho thấy kết quả vẫn đứng vững: 30 đặc trưng đạt 0,7803, so với 0,7822 khi dùng đủ 50 đặc trưng.
4. **Chỉ một lần chia train/test** cho Adult. Các chênh lệch nhỏ hơn độ lệch chuẩn giữa các fold (khoảng 0,005–0,01) không nên được coi là có ý nghĩa.
5. **Lấy mẫu con** cho t-SNE, UMAP, silhouette (3.000–5.000 điểm) và Sentence Transformer (5.000 + 5.000 review) vì giới hạn tính toán trên CPU.
6. **Bộ gán nhãn từ loại** của NLTK chạy trên văn bản đã chữ thường hóa và bỏ dấu câu, nên kém chính xác hơn trên văn bản gốc. Một bộ gán nhãn tốt hơn (spaCy, trên văn bản gốc) có thể cho kết quả lemmatization khác.
7. **Sentence Transformer được dùng nguyên bản, không tinh chỉnh**, và bị cắt ở 256 token. Kết luận "kém TF-IDF" chỉ đúng với cách dùng này.
```

**Hướng phát triển:**

- Lặp lại các thí nghiệm của phần bảng với nhiều seed hoặc nested CV để có khoảng tin cậy.
- Đưa bộ điền thiếu kNN vào pipeline để nó cũng được fit lại trong từng fold.
- Dùng SMOTENC cho dữ liệu hỗn hợp số và phân loại.
- Tinh chỉnh một Transformer nhỏ trên IMDB, hoặc chia review dài thành đoạn rồi gộp embedding.

## 6. Kết luận

Tiền xử lý không phải một chuỗi thao tác cố định áp dụng cho mọi bộ dữ liệu. Qua hai bộ dữ liệu rất khác nhau, đồ án cho thấy:

1. **EDA định hướng tiền xử lý.** Hầu hết các quyết định đúng (giữ ngoại lai, giữ điểm số, giữ phủ định, loại `education`) đều bắt nguồn từ một phát hiện cụ thể ở bước EDA.
2. **Mọi lựa chọn cần được kiểm chứng bằng thí nghiệm có kiểm soát.** Nhiều lựa chọn nghe hợp lý đã không cải thiện được kết quả: kế hoạch scale theo từng cột, stemming và lemmatization (kể cả khi có từ loại; mỗi chênh lệch chỉ khoảng một độ lệch chuẩn), Sentence Transformer. Nhiều cải thiện "hiển nhiên" (bigram, giữ phủ định) lại không tạo khác biệt vượt quá dao động giữa các fold.
3. **Cách đánh giá quan trọng ngang cách xử lý.** Target Encoding không cross-fitting tạo khoảng chênh 0,29 F1 giữa train và test. SMOTE trước khi chia làm con số báo cáo tăng từ 0,791 lên 0,874, chủ yếu vì tập đánh giá không còn đại diện cho dữ liệu thật.

## Tài liệu tham khảo

- Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *SIGMOD*.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16.
- Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot: The moving-average type–token ratio (MATTR). *Journal of Quantitative Linguistics*, 17(2).
- D'Agostino, R., & Pearson, E. S. (1973). Tests for departure from normality. *Biometrika*, 60(3).
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD*.
- Ferrer-i-Cancho, R., & Solé, R. V. (2001). Two regimes in the frequency of words and the origins of complex lexicons: Zipf's law revisited. *Journal of Quantitative Linguistics*, 8(3).
- He, H., Bai, Y., Garcia, E. A., & Li, S. (2008). ADASYN: Adaptive synthetic sampling approach for imbalanced learning. *IJCNN*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2).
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
