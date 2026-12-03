# Tiền xử lý dữ liệu: Adult Census Income và IMDB 50K

Đồ án cá nhân môn Khai phá dữ liệu và ứng dụng, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

**Sinh viên:** Tạ Văn Đức, MSSV: 23127528

## Mục tiêu

Áp dụng và so sánh **có kiểm soát** các kỹ thuật tiền xử lý trên hai loại dữ liệu:

- **Phần (a), dữ liệu bảng:** [Adult Census Income](https://huggingface.co/datasets/scikit-learn/adult-census-income). Gồm 32.561 người, 14 thuộc tính số và phân loại; dự đoán thu nhập có vượt 50.000 USD/năm hay không.
- **Phần (b), dữ liệu văn bản:** [IMDB Movie Reviews](https://huggingface.co/datasets/stanfordnlp/imdb). Gồm 50.000 review phim tiếng Anh, phân loại cảm xúc tích cực / tiêu cực.

Với mỗi loại dữ liệu, đồ án thực hiện phân tích thống kê (EDA) trước, rồi cài đặt các kỹ thuật tiền xử lý. Mỗi kỹ thuật được đo bằng hai loại thước đo: thước đo nội tại do đề bài yêu cầu, và hiệu năng của một mô hình đơn giản trước và sau khi áp dụng kỹ thuật.

## Cấu trúc cuốn book

| # | Chương | Nội dung chính |
|---|---|---|
| 0 | [Dữ liệu và kiểm tra điều kiện đề bài](00_data.ipynb) | Tải dữ liệu, kiểm tra quy mô, tỷ lệ thiếu, số nhãn |
| 1 | [EDA dữ liệu bảng](01_EDA_tabular.ipynb) | Kiểm định D'Agostino-Pearson, tương quan Pearson / Spearman / Cramér's V, Little's MCAR test (tự cài đặt), cơ chế thiếu |
| 2 | [Tiền xử lý dữ liệu bảng](02_preprocessing_tabular.ipynb) | Điền thiếu (5 chiến lược), ngoại lai (4 nhóm phương pháp), chuẩn hóa, mã hóa nâng cao, chọn đặc trưng, mất cân bằng lớp |
| 3 | [EDA dữ liệu văn bản](03_EDA_text.ipynb) | Độ dài và Mann-Whitney U, word cloud, top-50 từ, TTR / MATTR, định luật Zipf |
| 4 | [Tiền xử lý dữ liệu văn bản](04_preprocessing_text.ipynb) | Chuẩn hóa 6 bước, 4 chiến lược tokenization, stop words, stemming, vector hóa, Sentence Transformer |
| 5 | [Báo cáo so sánh và thảo luận](report.md) | Tổng hợp, so sánh xuyên suốt hai loại dữ liệu, hạn chế |

```{tip}
Nếu chỉ có ít thời gian, hãy đọc [chương báo cáo](report.md) trước. Mỗi kết luận ở đó đều dẫn về chương có số liệu và biểu đồ chi tiết.
```

## Một số kết quả chính

- **"Nhiễu" thường mang thông tin.** Ngoại lai `capital.gain = 99999` có 100% thu nhập >50K. Điểm số dạng `x/10` trong review, sau khi chuyển thành token `ratinglow` / `ratinghigh`, đứng hạng 3 và 5 về lượng thông tin trên toàn bộ từ vựng. Xóa chúng theo quy trình "làm sạch" chuẩn làm mô hình kém đi.
- **Sai lầm trong cách đánh giá tạo ra kết quả đẹp nhưng sai**, đo bằng các thí nghiệm cố ý làm sai. Target Encoding không cross-fitting tạo khoảng chênh 0,29 F1 giữa train và test. SMOTE trước khi chia làm con số báo cáo tăng từ 0,799 lên 0,882, chủ yếu vì tập đánh giá chứa mẫu tổng hợp và sai tỷ lệ lớp.
- **Thước đo nội tại có thể mâu thuẫn với hiệu năng thực tế.** Ví dụ: VIF thấp nhất cho F1 thấp nhất, silhouette cao nhất cho F1 thấp nhất.

## Tái lập kết quả

Mã nguồn, hướng dẫn cài đặt và cách build book nằm trong [README của repository](https://github.com/TaVanDuc2005/dm-preprocessing). Mọi notebook dùng chung seed `RANDOM_STATE = 42` và tự tải dữ liệu từ Hugging Face ở lần chạy đầu tiên.
