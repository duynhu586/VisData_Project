# BC2.04 – Dự án trực quan hóa dữ liệu

**Báo cáo cần xem: [report/report_v4.pdf](report/report_v4.pdf)** (18 trang)

**Câu hỏi chính:** các nước có đi cùng một con đường từ dân số trẻ sang dân số già không, và nhanh hay chậm?

Trang này giúp Nam so sánh hai báo cáo. "Trang" là số trang trong file PDF của mỗi người.

## Khác nhau chính

- **Nam** chủ yếu so sánh các nước trong **một năm (2021)**, và xem tuổi của người mẹ khi sinh con.
- **Báo cáo này** xem các nước **thay đổi theo thời gian**, với năm chuẩn là 2019 (trước COVID-19).

## So sánh từng hình

| Hình | Nam | Báo cáo này | Trang (Nam / đây) |
|---|---|---|---|
| 1 | Tỷ lệ người từ 65 tuổi theo châu lục | Tỷ lệ sinh theo khu vực | 1 / 2 |
| 2 | Tuổi của mẹ và số con, 6 nước | Tháp dân số Việt Nam: 1950, 1967, 2021 | 3 / 4 |
| 3 | PCA: 160 nước, 12 biến, năm 2021 | PCA: đường đi của 6 nước từ 1950, 11 nhóm tuổi | 5 / 6 |
| 4 | K-means: 5 nhóm, 12 biến | K-means: 3 nhóm, 4 biến, thay đổi 1990–2019 | 7 / 8 |
| 5 | Mạng lưới biên giới thế giới, tuổi trung vị | Mạng lưới biên giới châu Phi, tỷ lệ sinh, 1950–2021 | 9 / 10 |
| 6 | Phân cụm phân cấp các đường tuổi của mẹ | Louvain trên mạng lưới châu Phi: 1960, 1990, 2019 | 11 / 12 |
| 7 | GALACTIC: 92 nước, tách theo châu lục | GALACTIC: 10 nước Đông Nam Á trong 4 năm, tách theo năm | 13 / 14 |
| 8 | GALACTIC: tuổi của mẹ, tách theo châu lục | GALACTIC: hai quy tắc giải thích các nhóm K-means | 15 / 16 |

## Kết quả giống nhau

- Châu Phi thay đổi chậm nhất trong các khu vực.
- Một trục "trẻ – già" giữ phần lớn thông tin: PC1 là 72% (Nam) và 76% (đây).
- Bắc Phi khác với phần còn lại của châu Phi.
- Qatar là ngoại lệ trong cả hai PCA.

## Các điểm muốn Nam xem và góp ý

1. **Số nhóm K-means: 5 hay 3?** Nam chọn 5 vì các nhóm dễ giải thích. Ở đây chọn 3 vì kết quả giống nhau trong cả 50 lần chạy.
2. **Trung Quốc và Việt Nam:** cùng nhóm ở báo cáo của Nam, khác nhóm ở đây. Do biến số, số nhóm hay năm?
3. **Láng giềng giống nhau đến mức nào?** Hệ số assortativity là 0,84 (Nam: thế giới, tuổi trung vị) và 0,24 (đây: châu Phi, tỷ lệ sinh). Hai số này không so sánh trực tiếp được, vì khác khu vực và khác biến số.
4. **Năm 2021 hay 2019?** COVID-19 có làm thay đổi kết quả của Nam không?
5. **Hướng của PCA:** nước già nằm bên phải ở hình của Nam, bên trái ở đây. Hướng của trục là tùy ý, nên cả hai đều đúng.
6. **Hình 6:** cả hai đều phân cụm bằng Python rồi vẽ bằng Tableau. Nên cùng hỏi thầy cô cách này có được tính là "clustering with Tableau" không.

## Các file

- `report/`: báo cáo (PDF, LaTeX) và hai file Tableau.
- `figures/`: các hình trong báo cáo.
- `code/`, `data/`: mã Python, dữ liệu đã xử lý và các con số trong báo cáo.

Dữ liệu gốc và slide của môn học không có trong repo. Muốn chạy lại mã, hãy đặt dữ liệu của môn học vào `ressources/ResourcesProject/` và danh sách biên giới GeoNames vào `ressources/borders/`.
