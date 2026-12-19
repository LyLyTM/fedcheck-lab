# fedcheck-lab — Kiểm tra thống kê trước khi cộng (mô phỏng đồ chơi)

Mô phỏng thu nhỏ cơ chế của **"Checking the Statistics Before the Sum"**
(arXiv:2612.28445, nộp 17/12/2026): federated ridge một vòng, mỗi client gửi
thống kê đủ `A = ZᵀZ`, `B = ZᵀY` của đặc trưng bị chặn trong [0,1]
(MiniRocket PPV), server cộng lại và giải một bài ridge. Không có vòng sau
để pha loãng client lỗi, nên bài báo đặt một lớp kiểm tra *trước* phép cộng:
ma trận có thể tồn tại không (khả thi + PSD), hai ma trận có khớp nhau dưới
số đếm lớp đã đăng ký không (lớp joint Schur), và chúng có giống các client
khác không (điểm thống kê so median bền vững). Đây là mô phỏng tổng hợp
bằng numpy thuần — không dùng dữ liệu UCR/UEA, không có MiniRocket thật;
mục đích là kiểm chứng cơ chế và tìm điểm gãy của chúng.

## Mô hình thế giới

- K = 48 đặc trưng trong [0,1] (sigmoid của latent có cấu trúc nhân tố
  chung), C = 4 lớp, N = 10 client, ~24 mẫu/client, λ = 1, cột W chuẩn hoá
  trước khi dự đoán như bài báo. Hiệu chuẩn: accuracy trung thực ≈ 0,80.
- Phân phối IID hoặc non-IID Dirichlet β theo lớp (β = 0,5 / 0,1 như bài
  báo); 20% client lỗi mặc định. Số đếm mẫu/lớp được xác thực, trừ các
  kịch bản thổi phồng số đếm cố ý nằm ngoài giả định.
- Phòng thủ cài đúng Algorithm 1 của bài báo: khả thi Mệnh đề 1 (đối xứng,
  khoảng đường chéo/B, Cauchy–Schwarz, chặn tổng hàng `d_j ≤ s_j`,
  `s_j² ≤ n·d_j`, dung sai và luật 0,1% nguyên văn), PSD
  (`λ_min < −10⁻⁶·tr(A)`), lớp joint tuỳ chọn (thống kê range ρ > 10, độ
  chùng Schur σ < −0,02, chặn đếm lớp `B_jc ≤ n_ic`, giả nghịch đảo cắt
  ngưỡng 10⁻⁵·S nguyên văn), điểm B (khoảng cách trung bình lớp tới median
  theo toạ độ, chỉ lớp có ≥5 client báo `n_ic ≥ 3`, chia √K), điểm A (RMS
  profile tương quan ngoài đường chéo so median leave-one-out), chuẩn hoá
  MAD: loại khi z > 5, trọng số 3/z khi 3 < z ≤ 5. Không cần biết số
  client lỗi.
- Đối chứng: cộng thẳng (exact), oracle bỏ client lỗi, Multi-Krum và DnC
  trên vector tóm tắt `diag(A)/n + B/n` (được cho biết đúng số client lỗi),
  clipping, normalisation, median theo toạ độ, geometric median.
- Tấn công: scale ×20, Gaussian, lật nhãn, partial 50, stealth 25, nhãn
  biên α, rank-one, indefinite (ngoài đường chéo ở chặn Cauchy âm),
  diagonal, sign congruence, sao chép tương quan của client trung thực +
  nhãn biên, hàng tổng hợp thật nhưng sai lớp (giữ đúng số đếm), thổi
  phồng số đếm ×5 kèm/không kèm lật nhãn.

## Phát hiện chính (benchmark 15 bảng, 24 seed bảng chính, ~132 giây)

1. **Tái lập thứ hạng của bài báo**: năm tấn công chính (IID + β=0,5),
   base = 0,779, base+joint = 0,782, oracle = 0,783, Krum = 0,743,
   DnC = 0,739, cộng thẳng = 0,637. Median theo toạ độ sụp đổ đúng như
   bài báo (0,304; bài báo 25,64% so exact 69,17% khi không tấn công) —
   tính bền theo từng toạ độ phá cấu trúc thống kê. Geometric median vẫn
   chết dưới Gaussian (0,342).
2. **Chi phí trung thực gần bằng 0, loại bỏ theo hạn ngạch thì đắt**:
   không client lỗi, joint mất ≤0,001 accuracy (loại nhầm 0,4–1,7%,
   giảm trọng số 1,7–2,9%); Krum/DnC mất 0,016–0,054 vì luôn loại 20%
   client bất kể đúng sai, tệ nhất ở β=0,1.
3. **Lớp joint bắt gần như mọi thứ — chủ yếu nhờ chặn đếm lớp**: phát
   hiện joint = 100% ở scale/Gaussian/lật nhãn/partial/rank-one/
   indefinite/diagonal/sign-congruence/copy-corr, 99% ở stealth. Phân rã
   lý do: lật nhãn bị chặn đếm lớp bắt 100% (B_jc vượt n_ic khi lớp tiền
   nhiệm đông hơn), diagonal bị độ chùng Schur bắt 100%, rank-one và
   sign-congruence bị thống kê range bắt 100%/87,5%. Trên 2.000 client
   trung thực, ρ tối đa 0,015 (ngưỡng 10) và σ tối thiểu ≈ 0 (ngưỡng
   −0,02) — dung sai joint rộng mênh mông so với nhiễu trung thực ở cỡ
   này, khớp 0/2.250 cờ nhầm của bài báo.
4. **Nhưng lật nhãn giữ đúng số đếm thì joint mù hoàn toàn**: khi các lớp
   bằng nhau, hoán vị cột B giữ nguyên phổ độ chùng Schur (kiểm chứng
   bằng test, σ và ρ không đổi tới 1e-8). Kẻ tấn công khó nhất là hàng
   tổng hợp thật từ lớp khác với số đếm đăng ký chính xác: qua mọi kiểm
   tra cứng, điểm B chỉ bắt 1% (+10% giảm trọng số), accuracy phòng thủ
   0,702 ≈ cộng thẳng, oracle 0,785. Đây đúng ca joint-aware attacker
   giữ bài báo ở 67,71% so oracle 74,46%: kiểm tra tính *khả thi* không
   thay được kiểm tra tính *đúng*.
5. **Mỗi kiểm tra che điểm mù của kiểm tra kia, nhưng joint che gần hết**:
   bỏ điểm A không mất gì ở năm tấn công chính (0,779) vì B + khả thi đã
   đủ; chỉ-A mù nhãn (flip 0,705 ≈ exact). Điểm A chỉ thật sự cần khi
   không có joint: diagonal/rank-one qua khả thi+PSD, A-check bắt 100%/
   81%+19%. Có joint thì A-check thừa trong thế giới này.
6. **Kiểm tra cứng không cần đa số, median thì cần**: lật nhãn 60% client
   lỗi, joint vẫn phát hiện 100% và đạt đúng oracle (0,689) vì chặn đếm
   lớp xét từng client; base sụp ở 50% (0,468 so oracle 0,738) khi
   median tham chiếu bị chiếm. Bài báo chỉ thử tới 40% cho base.
7. **Scale bị chặn tổng hàng bắt sớm hơn chặn đường chéo**: ×1,25 đã bị
   khả thi bắt 100%, ×1,1 bắt 56%, ×1,05 lọt nhưng vô hại (exact còn
   0,793). Vì `s² ≤ n·d` scale bậc hai ở vế trái, ngưỡng scale khả thi
   là `n·d_j/s_j²`, chặt hơn nhiều so với chặn đường chéo `n/d_j`.
8. **Loại cứng có thể đắt hơn giảm trọng số mềm**: nhãn biên α=0,1 (90%
   nhãn đúng) bị joint loại 100% vì bất kỳ α>0 nào cũng đẩy B_jc qua
   chặn đếm lớp, accuracy 0,783 thua base 0,798 vốn giữ client gần như
   nguyên trọng số. Cổng cứng tối ưu cho tấn công mạnh, dưới tối ưu cho
   client "hơi sai".
9. **Sao chép tương quan qua được A-check nhưng không qua joint**: copy
   profile tương quan của pool trung thực làm điểm A vô dụng (phát hiện
   base 3% ở α=0, đúng như adaptive attacker của bài báo), nhưng B của
   kẻ tấn công không nằm trong range của A sao chép nên joint bắt 100%
   ở mọi α. Muốn qua joint phải tổng hợp cả cặp (A,B) nhất quán — và
   khi đó quay về ca 4.
10. **Thổi phồng số đếm thuần là không nhận diện được, đúng lý thuyết**:
    nhân cả ma trận lẫn số đếm ×20, phát hiện 0%, accuracy 0,705 so
    oracle 0,784; normalisation (mù số đếm) đạt 0,774. Ngược lại thổi
    phồng kèm lật nhãn bị joint bắt 100% ở mọi hệ số — cái bị bắt là
    nhãn, không phải số đếm.
11. **Client nhỏ và ít client là góc yếu của điểm thống kê**: ~6
    mẫu/client, base phát hiện lật nhãn 3% (joint vẫn 100%); N=5, base
    0,642 ≈ exact 0,637 trong khi joint = oracle 0,729. β càng nhỏ base
    càng yếu (β=0,05: 0,668 so joint 0,751) vì trung bình lớp trung
    thực tự nó đã tản mát. Krum tệ rõ ở non-IID (0,685 so oracle 0,791
    tại N=10) vì vector tóm tắt khác nhau theo hỗn hợp lớp, không phải
    theo lỗi.
12. **Thiểu số trung thực bị dịch cảm biến bị loại như kẻ tấn công**:
    20% client dịch mạnh (shift 3,0) bị loại 100%, shift 1,6 loại 56%;
    nhưng khi *tất cả* cùng dịch, chỉ 1,9% bị loại và chi phí 0,002 vì
    median tham chiếu dịch theo. Phòng thủ phân biệt "khác đám đông"
    chứ không phân biệt "sai".
13. **Ngưỡng z=3/5 của bài báo nằm trên cao nguyên phẳng**: z 2/3, 3/5,
    4/6 cho accuracy lật nhãn 0,784/0,785/0,781; đánh đổi thật nằm ở
    loại nhầm trung thực 3,7%/1,3%/0,6%. Chi phí kiểm tra bậc ba theo K:
    joint 0,43 ms/client ở K=48, ~1.050 ms ở K=924 (bài báo 328 ms trên
    máy của họ) — rẻ ở K của MiniRocket, không rẻ ở K lớn hơn nhiều.

## Chạy

```bash
python3 -m unittest discover -s tests   # 26 test
python3 benchmarks/bench_fedcheck.py    # 15 bảng, ~132 giây
```

## Giới hạn

Đặc trưng sigmoid Gaussian chứ không phải PPV MiniRocket thật; K=48 thay
vì 924 nên thống kê mỗi client giàu thông tin hơn tương đối và điểm B/A
mạnh hơn thực tế; không có tấn công tối ưu hoá trực tiếp theo hàm mục
tiêu proxy như adaptive attacker đầy đủ của bài báo (chỉ có các họ ứng
viên chính); số đếm xác thực được giả định trừ kịch bản thổi phồng. Số
liệu chỉ nói về cơ chế trong thế giới đồ chơi này.

## English summary

Toy numpy simulation of the statistics-aware fault check for one-shot
federated ridge classification (arXiv:2612.28445): bounded features,
clients sending Gram/label statistics A=ZᵀZ and B=ZᵀY, defended by
Proposition-1 feasibility, a PSD check, an optional joint Schur/count-bound
layer, and MAD-normalised class-mean (B) and Gram-correlation (A) scores
against robust medians, versus exact sum, oracle, Krum, DnC, clipping,
normalisation, coordinate/geometric medians. The paper's ranking
reproduces (base 0.779, base+joint 0.782, oracle 0.783, Krum 0.743, exact
0.637 over the five primary attacks; coordinate median collapses to 0.304).
The joint layer detects ~100% of attacks, mostly via the class-count
bound, and needs no honest majority (oracle-equal at 60% faulty), but a
count-exact synthetic-row label attack passes every hard check and is
caught only 1% by the B score (defence 0.702 vs oracle 0.785) — feasibility
is not correctness. Copied correlation profiles fool the A check yet fail
the joint range test; pure count inflation is unidentifiable (0%
detection); hard rejection of mildly poisoned boundary-label clients
costs more than soft downweighting.
