# Kịch bản trình bày EDA: dự đoán khách quay lại mua trong 7 ngày (15 phút, 14 slide)

Mỗi slide theo cùng một nhịp: **nói gì (mô tả) → vì sao → kết luận → câu nối sang slide sau**.
Tổng thời lượng nói: 14 phút, chừa 1 phút dự phòng. Bản này cũng được dán vào phần ghi chú người trình bày (speaker notes) của từng trang trên Canva.

Thứ tự slide: Bìa → Dữ liệu → Độ phủ → Ngày 140 → 78% → Nhãn → Giỏ hàng/ngành → Giảm giá & chiến dịch → Khảo sát → Nhịp mua (S8) → Yếu tố khác (S9) → Giãn nhịp (S10) → Outlier → Kết luận.

---

## 1. Bìa (0:20)
Xin chào mọi người. Mình trình bày kết quả phân tích khám phá dữ liệu cho bài toán dự đoán khả năng khách hàng quay lại mua trong 7 ngày, trên bộ dữ liệu Dunnhumby The Complete Journey.
Mạch trình bày: dữ liệu, nhãn, yếu tố nào liên quan đến việc quay lại, dữ liệu bất thường, rồi kết luận.

## 2. Tổng quan dữ liệu (0:40)
Bộ dữ liệu có hơn 2,59 triệu giao dịch của 2.500 hộ trong 711 ngày. Bảng giao dịch ở giữa, các bảng sản phẩm, nhân khẩu học, chiến dịch và coupon nối vào qua mã hộ hoặc mã sản phẩm.
Bài toán: một hộ có mua bất kỳ thứ gì trong 7 ngày tới hay không, không phân biệt mua gì.
**Nối:** mọi bảng có phủ đủ 2.500 hộ không?

## 3. Độ phủ các bảng (0:50)
Chỉ bảng giao dịch phủ 100% hộ. Chiến dịch phủ 63,4% (1.584 hộ), nhân khẩu học chỉ 32,0% (801 hộ), coupon đã đổi 17,4% (434 hộ).
**Kết luận:** phân tích dựa chủ yếu vào hành vi mua. Các bảng còn lại chỉ để tham khảo, không suy rộng cho toàn bộ khách.
**Nối:** hành vi mua ổn định từ lúc nào để chọn mốc đánh giá?

## 4. Từ ngày 140 dữ liệu ổn định (0:50)
Số hộ có mua mỗi tuần tăng dần ở giai đoạn đầu vì các hộ lần lượt xuất hiện trong dữ liệu, rồi ổn định quanh 1.320 hộ mỗi tuần từ ngày 140.
**Kết luận:** chọn mốc đánh giá từ ngày 140 đến 700, cách nhau 7 ngày, tổng 81 mốc. Tại mỗi mốc, đặc trưng chỉ dùng giao dịch trước mốc, nhãn chỉ dùng 7 ngày sau mốc.
**Nối:** vì sao chọn khung 7 ngày?

## 5. 78% lần mua lại trong 7 ngày (1:10)
Câu hỏi tiếp theo là dự đoán khách có mua lại trong bao nhiêu ngày. Mình nhìn vào khoảng cách giữa hai lần mua liên tiếp của cùng một hộ. Đường cong cho biết bao nhiêu phần trăm các khoảng cách không quá số ngày ở trục ngang.
Đọc ba điểm: trong 3 ngày là 52,0%, trong 7 ngày là 77,9%, trong 14 ngày là 90,7%. Đến 7 ngày đã gần 78% lần mua lại diễn ra, sau đó đường cong thoải dần: thêm 7 ngày nữa chỉ thêm khoảng 13 điểm.
**Kết luận:** chọn 7 ngày làm khung dự đoán: sau mỗi mốc đánh giá, hộ có mua bất kỳ thứ gì trong 7 ngày tiếp theo hay không. Với khung này nhãn có 53% là "có mua", rất cân bằng (slide sau).
Lưu ý để khỏi nhầm: 78% là tỷ lệ trên các khoảng cách giữa hai lần mua đã xảy ra; 53% là tỷ lệ trên mọi hộ tại mọi mốc, kể cả hộ không mua lần nào trong 7 ngày. Hai con số đo hai thứ khác nhau. Không nói "78% khách quay lại trong 7 ngày".
7 ngày là khung làm việc cho phần EDA, sẽ chốt chính thức ở bước mô hình.
**Nối:** nhãn này có cân bằng và ổn định không?

## 6. Nhãn cân bằng và ổn định (1:00)
Khoảng 53,1% lượt đánh giá có mua trong 7 ngày, 46,9% không. Mỗi lượt là một hộ tại một mốc nên có hơn 202 nghìn lượt.
Qua 81 mốc, tỷ lệ chỉ dao động từ 51,5% đến 54,9%.
**Kết luận:** nhãn cân bằng nên không cần xử lý mất cân bằng, và ổn định theo thời gian.
**Nối:** bây giờ xem khách mua gì và khuyến mãi tác động ra sao, rồi yếu tố nào thật sự quyết định.

## 7. Giỏ hàng và ngành hàng (0:50)
Một nửa số lần mua chỉ có 1 đến 5 món nhưng chỉ khoảng 15% doanh thu. Các giỏ từ 21 món trở lên chiếm 47,4% doanh thu. Bên phải: bốn ngành Grocery, Drug GM, Produce, Meat chiếm khoảng 85% doanh thu hàng hóa, riêng Grocery 55,5%.
**Kết luận:** đây là siêu thị mua sắm hằng ngày, đồ dùng hết thì phải mua lại. Khách khác nhau ở tần suất ghé hơn là ở thứ họ mua. Mình sẽ kiểm tra điều này ở slide yếu tố khác.
**Nối:** khuyến mãi có tạo khác biệt không?

## 8. Giảm giá và chiến dịch (1:10)
Hình trái: khoảng 47% doanh thu mỗi tuần đến từ các dòng sản phẩm đang được cửa hàng giảm giá niêm yết (không phải mã coupon), và tỷ lệ gần như phẳng qua 102 tuần. Giảm giá là cách bán thường trực nên không giải thích được vì sao tuần này khách quay lại nhiều hơn tuần khác.
Hình phải: tỷ lệ lượt đánh giá mà hộ đang nằm trong một chiến dịch, theo mức mua thường xuyên: 0,2% ở nhóm mua thưa nhất so với 38,9% ở nhóm mua thường xuyên nhất.
**Kết luận:** chiến dịch dồn vào khách vốn đã mua nhiều, nên khách có chiến dịch quay lại nhiều hơn chủ yếu vì họ vốn là khách tốt. Đây là quan hệ quan sát, không phải tác động của chiến dịch.
**Nối:** dữ liệu khảo sát nhân khẩu học có cùng vấn đề chọn mẫu không?

## 9. Thông tin khảo sát (0:50)
Chỉ 32% hộ có thông tin khảo sát. Trong nhóm có khảo sát, 38,1% thuộc nhóm mua nhiều nhất, so với 11,4% ở nhóm không có khảo sát. Ở nhóm mua thưa nhất thì ngược lại: 3,0% so với 28,0%.
**Kết luận:** hộ có khảo sát chủ yếu là khách mua thường xuyên, nên không suy rộng kết luận nhân khẩu học cho toàn bộ khách. Riêng việc có thông tin khảo sát còn cao hơn dự đoán khoảng 4,6 điểm, nhưng đây là hiệu ứng chọn mẫu, mình giữ nó như một cờ phân biệt hai nhóm.
**Nối:** vậy điều gì thật sự quyết định việc quay lại?

## 10. Mua gần đây × mua thường xuyên (1:30)
Mỗi ô là tỷ lệ hộ quay lại trong 7 ngày, theo hai điều biết trước mốc: lần cuối mua cách đây bao lâu (hàng) và bình thường mua đều đến mức nào (cột, số ngày có mua mỗi tuần).
Chỉ với hai điều này, tỷ lệ chênh từ 10,4% đến 91,7%, trong khi mức chung là 53,1%.
Ô đáng chú ý: khách từng mua rất đều nhưng đã vắng hơn 30 ngày chỉ còn 12,5% quay lại, ngang khách vốn mua rất thưa (10,4%).
**Kết luận:** khách quay lại vì thói quen mua sắm còn duy trì. "Khách trung thành" là trạng thái hiện tại, không phải danh hiệu tích lũy.
Lưu ý: đây là liên quan để dự đoán, không phải nhân quả. Bảng này là mốc so sánh cho mọi yếu tố khác.
**Nối:** ngoài nhịp mua, yếu tố nào khác còn thêm thông tin?

## 11. Hầu hết khác biệt biến mất sau khi tính nhịp mua (1:30)
Mình thử 16 yếu tố. Ví dụ đổ xăng: khách từng đổ xăng quay lại 64,4% so với 44,6%, chênh khoảng 20 điểm.
Nhưng với từng khách đổ xăng, mình tra bảng nhịp mua ở slide trước để biết người cùng nhịp mua thường quay lại bao nhiêu, rồi lấy trung bình: 63,9%, gần trùng với thực tế 64,4%. Nghĩa là biết thêm "có đổ xăng" không giúp đoán tốt hơn.
Mua nhiều loại hàng và dùng coupon cũng vậy: chênh trực tiếp khoảng 19 và 24 điểm, sau khi tính nhịp mua chỉ còn khoảng 2 điểm.
**Kết luận:** những hành vi này là hệ quả của việc ghé thường xuyên. Chỉ còn hai tín hiệu mới: khách đang mua thưa đi hoặc dày hơn, và việc đổi coupon của chiến dịch (+3,7 điểm, vẫn có thể chịu ảnh hưởng của cách chọn khách nhận chiến dịch).
Lưu ý: "dự đoán từ nhịp mua" là mức chuẩn tính trên cả 81 mốc để so sánh trong EDA, không phải điểm số mô hình.
**Nối:** tín hiệu thưa đi là gì?

## 12. Khách đang mua thưa đi (1:20)
Nhịp mua ở slide 10 là mức độ. Tín hiệu này đo hướng thay đổi: lấy trung bình 3 khoảng cách mua gần nhất chia cho trung vị các khoảng cách trước đó, chỉ tính cho khách có ít nhất 9 ngày mua.
"Mua thưa hẳn" nghĩa là 3 lần mua gần nhất cách nhau hơn gấp đôi thường lệ. Nhóm này quay lại 43,9%, thấp hơn dự đoán 7,3 điểm, đúng ở cả 81 mốc. Nhóm mua thường xuyên hơn trước cao hơn dự đoán 7,0 điểm.
**Kết luận:** khách không rời đi đột ngột mà giãn nhịp dần, và mức mua trung bình của cả lịch sử che mất điều này.
Lưu ý: các ngưỡng 0,75, 1,25, 2 là chọn thử, chưa tối ưu.
**Nối:** còn dữ liệu bất thường thì sao?

## 13. Outlier (0:50)
Mình không loại outlier tự động mà kiểm tra chúng ảnh hưởng thế nào đến nhãn: so tỷ lệ quay lại thực tế của từng nhóm bất thường với mức dự đoán từ nhịp mua.
Kết luận trên slide: giữ nguyên 100% dữ liệu; nhóm giãn nhịp không bị loại mà trở thành feature phát hiện sớm khách có nguy cơ rời đi. Hộ có dưới 9 ngày mua không tính được biến xu hướng nên để trống và gắn cờ; hộ lịch sử ngắn quay lại thấp hơn dự đoán 3,9 điểm.
[CHƯA CÓ SỐ: điền kết quả bảng ol_impact và ol_sens sau khi chạy Phần 7 trong notebook.]
**Nối:** tổng hợp lại.

## 14. Kết luận (1:10)
Một: khách quay lại vì thói quen mua sắm còn duy trì. Mua gần đây × mua thường xuyên giải thích tỷ lệ quay lại từ 10% đến 92%.
Hai: khách rời đi dần. Hai tín hiệu mới là giãn nhịp mua (thấp hơn dự đoán 7,3 điểm) và đổi coupon chiến dịch (cao hơn 3,7 điểm).
Ba: ngành hàng, giỏ hàng, giảm giá, nhân khẩu học không thêm thông tin vì chúng là hệ quả của việc ghé thường xuyên.
Feature giữ lại: số ngày từ lần mua cuối, số ngày có mua mỗi tuần, đang mua thường xuyên hơn hay thưa đi, đã đổi coupon chiến dịch.
Giả thuyết feature cần kiểm chứng ở bước mô hình: số ngày vắng so với nhịp quen của chính khách; thay đổi gần đây của số loại hàng và giỏ hàng (không chỉ mức độ); hàng thiết yếu đến hạn mua lại.
Bước tiếp theo: chia nhóm khách theo nhịp mua và dựng mô hình dự đoán quay lại 7 ngày. Cảm ơn mọi người.

---

## Câu hỏi dự kiến và cách trả lời

- **Vì sao chọn 7 ngày, sao không 14 ngày?** Đến 7 ngày đã có 77,9% khoảng cách giữa hai lần mua; 14 ngày chỉ thêm khoảng 13 điểm (90,7%) nhưng khung dài gấp đôi. Mình chưa thử đổi khung ở bước EDA, sẽ so lại khi làm mô hình. [Chưa kiểm tra: tỷ lệ nhãn ở các khung khác.]
- **78% khác 53% chỗ nào?** 78% tính trên các khoảng cách giữa hai lần mua đã xảy ra; 53% tính trên mọi hộ tại mọi mốc, kể cả hộ không mua lần nào trong 7 ngày.
- **Vì sao bắt đầu từ ngày 140?** Trước đó nhiều hộ chưa xuất hiện, số hộ mua mỗi tuần còn đang tăng.
- **"Dự đoán từ nhịp mua" tính thế nào?** Chia khách thành 20 ô theo số ngày vắng (4 khoảng) và mức mua thường ngày (5 nhóm). Mỗi ô có một tỷ lệ quay lại, tính trên cả 81 mốc. Mỗi dòng nhận tỷ lệ của ô nó rơi vào; dự đoán của một nhóm là trung bình các tỷ lệ đó. Đây là mức chuẩn trong EDA, không phải dự đoán thật theo thời gian.
- **Ô 12,5% có bao nhiêu hộ, khách đã rời hay chỉ ngừng được ghi nhận?** [Chưa có số: chạy `rf_cell_check` cho ô vắng > 30 ngày × > 1,52 ngày/tuần.] Dữ liệu theo dõi một nhóm hộ nên không phân biệt được "bỏ cửa hàng" với "ngừng được ghi nhận"; nói là "có thể đã rời".
- **Coupon chung với coupon chiến dịch khác gì?** "Dùng coupon" là mọi dòng có giảm giá coupon hãng (`COUPON_DISC < 0`), kể cả coupon của chiến dịch, và đã được nhịp mua giải thích. "Đổi coupon chiến dịch" lấy từ bảng `coupon_redempt`, là tập con và còn +3,7 điểm sau khi tính nhịp mua.
- **Đây có phải nhân quả không?** Không. Mọi kết quả là liên quan quan sát được; chiến dịch cần thử nghiệm có nhóm đối chứng mới đo được tác động.
- **Tần suất mua và số ngày vắng có chồng lấn không?** Có một phần: tần suất tính đến ngày trước mốc nên vắng lâu cũng kéo tần suất xuống.
- **Số lượng KIOSK-GAS rất lớn có làm sai không?** Nhãn chỉ xét "có mua", và giỏ hàng đo bằng số món, không dùng QUANTITY.

## Những chỗ cần sửa trên slide (phát hiện khi rà, chưa sửa)

1. Slide 8: tiêu đề ghi "đơn hàng có mã giảm giá", nhưng số 47% là dòng sản phẩm đang giảm giá niêm yết của cửa hàng. Banner ghi "Coupon không tạo ra giá trị đáng kể" mâu thuẫn với tín hiệu đổi coupon chiến dịch +3,7 điểm.
2. Slide 7: tiêu đề hình phải "TỈ LỆ GIỎ HÀNG MỖI SẢN PHẨM" nên đổi thành "Tỷ trọng doanh thu theo ngành hàng".
3. Slide 9: còn một hình cũ (thanh xếp chồng) nằm chồng ở bên trái, cần xóa hoặc thay.
4. Slide 11 (S9): ảnh vẫn là hình quả tạ cũ, chưa thay bằng 3 ví dụ đổ xăng, loại hàng, coupon.
5. Slide 12 (S10): banner ghi "7,3%", nên là "7,3 điểm".
6. Slide 13 (outlier): chưa có số liệu.
7. Chưa có trang cảm ơn.
