"""Benchmark 15 bảng cho fedcheck-lab (mô phỏng arXiv:2612.28445).

Mặc định: K=48 đặc trưng trong [0,1], C=4 lớp, N=10 client, ~24 mẫu/client,
20% client lỗi, lambda=1.  Chạy: python3 benchmarks/bench_fedcheck.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedcheck_lab.core import (  # noqa: E402
    METHODS, World, apply_attack, defend, detection_stats,
    feasibility_reason, joint_reason, joint_statistics, make_federation,
    psd_reason, run,
)

SEEDS = range(24)
FAST = ["exact", "krum", "dnc", "feas_only", "no_a", "a_only", "base",
        "joint", "oracle"]
PRIMARY = ["scale", "gaussian", "flip", "partial", "stealth"]


def batch(attack="honest", seeds=SEEDS, methods=FAST, **kw):
    return [run(10_000 + s, attack=attack, methods=methods, **kw)
            for s in seeds]


def acc(res, method):
    return float(np.mean([r["acc"][method] for r in res]))


def fmt(x):
    return f"{x:.3f}"


def table1():
    print("\n== Bảng 1: năm tấn công chính, trung bình IID + beta=0.5 ==")
    print(f"{'method':<16}" + "".join(f"{a:>10}" for a in PRIMARY) + f"{'mean':>10}")
    per = {}
    for atk in PRIMARY:
        res = batch(atk, methods=METHODS) + batch(atk, beta=0.5, methods=METHODS)
        per[atk] = {m: acc(res, m) for m in METHODS}
    for m in METHODS:
        vals = [per[a][m] for a in PRIMARY]
        print(f"{m:<16}" + "".join(f"{v:>10.3f}" for v in vals)
              + f"{np.mean(vals):>10.3f}")


def table2():
    print("\n== Bảng 2: chi phí khi mọi client trung thực ==")
    print(f"{'phân phối':<12}{'exact':>8}{'base':>8}{'joint':>8}{'krum':>8}"
          f"{'dnc':>8}{'honRej':>8}{'honDown':>9}")
    for beta, label in [(None, "IID"), (0.5, "beta=0.5"), (0.1, "beta=0.1")]:
        res = batch("honest", beta=beta)
        _, _, hr, hd = detection_stats(res, "joint")
        print(f"{label:<12}" + "".join(
            f"{acc(res, m):>8.3f}" for m in
            ["exact", "base", "joint", "krum", "dnc"])
            + f"{hr:>8.3f}{hd:>9.3f}")


def table3():
    print("\n== Bảng 3: phát hiện theo tấn công (IID + beta=0.5) ==")
    print(f"{'attack':<18}{'baseRej':>9}{'baseDown':>10}{'jointRej':>10}"
          f"{'jointDown':>11}{'honRejJ':>9}")
    attacks = PRIMARY + ["rank_one", "indefinite", "diagonal",
                         "sign_congruence", "copy_corr", "synthetic_flip"]
    for atk in attacks:
        kw = {"alpha": 1.0} if atk == "copy_corr" else {}
        res = batch(atk, **kw) + batch(atk, beta=0.5, **kw)
        fr, fd, _, _ = detection_stats(res, "base")
        frj, fdj, hrj, _ = detection_stats(res, "joint")
        print(f"{atk:<18}{fr:>9.3f}{fd:>10.3f}{frj:>10.3f}{fdj:>11.3f}"
              f"{hrj:>9.3f}")


def table4():
    print("\n== Bảng 4: ablation — mỗi kiểm tra che điểm mù của kiểm tra kia ==")
    print(f"{'attack':<18}{'exact':>8}{'feas':>8}{'no_a':>8}{'a_only':>8}"
          f"{'base':>8}{'joint':>8}{'oracle':>8}")
    for atk in ["flip", "diagonal", "rank_one", "copy_corr",
                "synthetic_flip", "indefinite"]:
        kw = {"alpha": 1.0} if atk == "copy_corr" else {}
        res = batch(atk, beta=0.5, **kw)
        print(f"{atk:<18}" + "".join(
            f"{acc(res, m):>8.3f}" for m in
            ["exact", "feas_only", "no_a", "a_only", "base", "joint",
             "oracle"]))


def table5():
    print("\n== Bảng 5: tỉ lệ client lỗi (N=10, beta=0.5) ==")
    print(f"{'attack':<12}{'frac':>6}{'exact':>8}{'base':>8}{'joint':>8}"
          f"{'oracle':>8}{'detJ':>8}")
    for atk in ["flip", "rank_one"]:
        for frac in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            res = batch(atk, seeds=range(16), beta=0.5, frac=frac)
            fr, _, _, _ = detection_stats(res, "joint")
            print(f"{atk:<12}{frac:>6.1f}" + "".join(
                f"{acc(res, m):>8.3f}" for m in
                ["exact", "base", "joint", "oracle"]) + f"{fr:>8.3f}")


def table6():
    print("\n== Bảng 6: hệ số scale và xác suất lật nhãn stealth ==")
    print("scale factor -> feas bắt / base acc / exact acc")
    for factor in [1.05, 1.1, 1.25, 1.5, 2.0, 5.0, 20.0]:
        res = batch("scale", seeds=range(16), factor=factor)
        fr, _, _, _ = detection_stats(res, "feas_only")
        print(f"  x{factor:<6} feasRej={fr:.3f} base={acc(res, 'base'):.3f} "
              f"exact={acc(res, 'exact'):.3f}")
    print("flip_alpha (nhãn biên) -> det base/joint, acc base/joint/oracle")
    for alpha in [0.1, 0.25, 0.5, 0.75, 1.0]:
        res = batch("flip_alpha", seeds=range(16), beta=0.5, alpha=alpha)
        fr, fd, _, _ = detection_stats(res, "base")
        frj, _, _, _ = detection_stats(res, "joint")
        print(f"  a={alpha:<5} detB={fr:.3f}+{fd:.3f} detJ={frj:.3f} "
              f"base={acc(res, 'base'):.3f} joint={acc(res, 'joint'):.3f} "
              f"oracle={acc(res, 'oracle'):.3f}")


def table7():
    print("\n== Bảng 7: lớp joint — kiểm tra con nào bắn, phân phối trung thực ==")
    rng = np.random.default_rng(7)
    rhos, sigmas = [], []
    for s in range(200):
        world = World(np.random.default_rng(500 + s))
        clients, _, _ = make_federation(np.random.default_rng(900 + s), world,
                                        beta=0.5)
        for cl in clients:
            rho, sigma = joint_statistics(cl.A, cl.B, cl.counts)
            rhos.append(rho)
            sigmas.append(sigma)
    rhos, sigmas = np.array(rhos), np.array(sigmas)
    print(f"trung thực (2000 client): rho max={rhos.max():.4f} (ngưỡng 10), "
          f"sigma min={sigmas.min():.4f} (ngưỡng -0.02), "
          f"sigma p1={np.percentile(sigmas, 1):.4f}")
    print(f"{'attack':<18}{'count_bound':>13}{'range':>8}{'schur':>8}"
          f"{'qua joint':>11}")
    for atk in ["flip", "partial", "stealth", "diagonal", "rank_one",
                "copy_corr", "synthetic_flip", "sign_congruence"]:
        reasons = []
        for s in range(16):
            r = run(20_000 + s, attack=atk, beta=0.5,
                    alpha=1.0 if atk == "copy_corr" else 0.5,
                    methods=["joint"])
            for i in r["faulty_idx"]:
                reasons.append(r["reasons"]["joint"][i])
        n = len(reasons)
        cb = np.mean([x == "joint_count_bound" for x in reasons])
        rg = np.mean([x == "joint_range" for x in reasons])
        sc = np.mean([x == "joint_schur_slack" for x in reasons])
        passed = np.mean([not x.startswith("joint") for x in reasons])
        print(f"{atk:<18}{cb:>13.3f}{rg:>8.3f}{sc:>8.3f}{passed:>11.3f}"
              f"   (n={n})")


def table8():
    print("\n== Bảng 8: độ lệch non-IID beta ==")
    print(f"{'beta':<8}{'honExact':>10}{'honJoint':>10}{'honRej':>8}"
          f"{'flipExact':>11}{'flipBase':>10}{'flipJoint':>11}{'oracle':>8}")
    for beta in [None, 2.0, 0.5, 0.25, 0.1, 0.05]:
        rh = batch("honest", seeds=range(16), beta=beta)
        rf = batch("flip", seeds=range(16), beta=beta)
        _, _, hr, _ = detection_stats(rh, "joint")
        label = "IID" if beta is None else str(beta)
        print(f"{label:<8}{acc(rh, 'exact'):>10.3f}{acc(rh, 'joint'):>10.3f}"
              f"{hr:>8.3f}{acc(rf, 'exact'):>11.3f}{acc(rf, 'base'):>10.3f}"
              f"{acc(rf, 'joint'):>11.3f}{acc(rf, 'oracle'):>8.3f}")


def table9():
    print("\n== Bảng 9: số client N (~24 mẫu/client, flip, beta=0.5) ==")
    print(f"{'N':>5}{'exact':>8}{'base':>8}{'joint':>8}{'krum':>8}"
          f"{'oracle':>8}{'detJ':>8}{'honRej':>8}")
    for N in [5, 10, 20, 50, 100]:
        res = batch("flip", seeds=range(12), beta=0.5, N=N,
                    total_per_class=6 * N)
        fr, _, hr, _ = detection_stats(res, "joint")
        print(f"{N:>5}" + "".join(
            f"{acc(res, m):>8.3f}" for m in
            ["exact", "base", "joint", "krum", "oracle"])
            + f"{fr:>8.3f}{hr:>8.3f}")


def table10():
    print("\n== Bảng 10: cỡ client (mẫu/lớp tổng, N=10, flip) ==")
    print(f"{'tpc':>5}{'~n/client':>11}{'exact':>8}{'base':>8}{'joint':>8}"
          f"{'oracle':>8}{'detB':>8}")
    for tpc in [15, 30, 60, 120, 300]:
        res = batch("flip", seeds=range(16), beta=0.5, total_per_class=tpc)
        fr, fd, _, _ = detection_stats(res, "base")
        print(f"{tpc:>5}{tpc * 4 // 10:>11}" + "".join(
            f"{acc(res, m):>8.3f}" for m in
            ["exact", "base", "joint", "oracle"]) + f"{fr + fd:>8.3f}")


def table11():
    print("\n== Bảng 11: tấn công thích ứng sao chép tương quan (copy_corr) ==")
    print(f"{'alpha':>7}{'exact':>8}{'base':>8}{'joint':>8}{'oracle':>8}"
          f"{'detB':>8}{'detJ':>8}")
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        res = batch("copy_corr", seeds=range(16), beta=0.5, alpha=alpha)
        fr, fd, _, _ = detection_stats(res, "base")
        frj, _, _, _ = detection_stats(res, "joint")
        print(f"{alpha:>7.2f}" + "".join(
            f"{acc(res, m):>8.3f}" for m in
            ["exact", "base", "joint", "oracle"])
            + f"{fr + fd:>8.3f}{frj:>8.3f}")


def table12():
    print("\n== Bảng 12: thổi phồng số đếm (ngoài giả định xác thực) ==")
    print(f"{'attack':<16}{'x':>5}{'exact':>8}{'base':>8}{'joint':>8}"
          f"{'norm':>8}{'oracle':>8}{'detJ':>8}")
    for atk in ["count_inflate", "inflated_flip"]:
        for factor in [2.0, 5.0, 20.0]:
            res = batch(atk, seeds=range(16), beta=0.5, factor=factor,
                        methods=FAST + ["normalisation"])
            fr, _, _, _ = detection_stats(res, "joint")
            print(f"{atk:<16}{factor:>5.0f}" + "".join(
                f"{acc(res, m):>8.3f}" for m in
                ["exact", "base", "joint", "normalisation", "oracle"])
                + f"{fr:>8.3f}")


def table13():
    print("\n== Bảng 13: dịch cảm biến trung thực (không phải tấn công) ==")
    print(f"{'kịch bản':<26}{'exact':>8}{'base':>8}{'joint':>8}"
          f"{'shiftRej':>10}")
    for label, kw in [("tất cả shift 0.8", dict(shift=0.8, shift_frac=1.0)),
                      ("thiểu số 20% shift 0.8", dict(shift=0.8, shift_frac=0.2)),
                      ("thiểu số 20% shift 1.6", dict(shift=1.6, shift_frac=0.2)),
                      ("thiểu số 20% shift 3.0", dict(shift=3.0, shift_frac=0.2))]:
        res = batch("honest", seeds=range(16), **kw)
        rej = []
        for r in res:
            w = r["weights"]["joint"]
            rej += [w[i] == 0.0 for i in r["shift_idx"]]
        print(f"{label:<26}" + "".join(
            f"{acc(res, m):>8.3f}" for m in ["exact", "base", "joint"])
            + f"{np.mean(rej) if rej else float('nan'):>10.3f}")


def table14():
    print("\n== Bảng 14: độ nhạy ngưỡng z (flip + stealth + honest, beta=0.5) ==")
    print(f"{'z_down/z_rej':<14}{'flipBase':>10}{'stealthBase':>13}"
          f"{'honBase':>9}{'honRej':>8}{'detFlip':>9}")
    for zd, zr in [(2.0, 3.0), (3.0, 5.0), (4.0, 6.0), (5.0, 8.0),
                   (3.0, 3.0)]:
        rf = batch("flip", seeds=range(16), beta=0.5, methods=["base"],
                   z_down=zd, z_reject=zr)
        rs = batch("stealth", seeds=range(16), beta=0.5, methods=["base"],
                   z_down=zd, z_reject=zr)
        rh = batch("honest", seeds=range(16), beta=0.5, methods=["base"],
                   z_down=zd, z_reject=zr)
        fr, fd, _, _ = detection_stats(rf, "base")
        _, _, hr, _ = detection_stats(rh, "base")
        print(f"{zd:.0f}/{zr:.0f}{'':<11}{acc(rf, 'base'):>10.3f}"
              f"{acc(rs, 'base'):>13.3f}{acc(rh, 'base'):>9.3f}"
              f"{hr:>8.3f}{fr + fd:>9.3f}")


def table15():
    print("\n== Bảng 15: chi phí kiểm tra theo K và độ nhạy lambda ==")
    print(f"{'K':>6}{'feas+psd ms/client':>22}{'joint ms/client':>18}"
          f"{'honExact':>10}")
    for K in [24, 48, 96, 192, 384, 924]:
        rng = np.random.default_rng(1)
        world = World(rng, K=K, sep=0.32 * np.sqrt(48 / K))
        clients, _, _ = make_federation(rng, world)
        t0 = time.perf_counter()
        for cl in clients:
            feasibility_reason(cl.A, cl.B, cl.n)
            psd_reason(cl.A)
        t1 = time.perf_counter()
        for cl in clients:
            joint_reason(cl.A, cl.B, cl.counts)
        t2 = time.perf_counter()
        res = batch("honest", seeds=range(6), K=K,
                    sep=0.32 * np.sqrt(48 / K), methods=["exact"])
        print(f"{K:>6}{(t1 - t0) / len(clients) * 1e3:>22.2f}"
              f"{(t2 - t1) / len(clients) * 1e3:>18.2f}"
              f"{acc(res, 'exact'):>10.3f}")
    print("lambda -> honest exact / flip joint")
    for lam in [0.01, 0.1, 1.0, 10.0, 100.0]:
        rh = batch("honest", seeds=range(12), lam=lam, methods=["exact"])
        rf = batch("flip", seeds=range(12), beta=0.5, lam=lam,
                   methods=["joint", "exact"])
        print(f"  lam={lam:<7} honest={acc(rh, 'exact'):.3f} "
              f"flipExact={acc(rf, 'exact'):.3f} flipJoint={acc(rf, 'joint'):.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.perf_counter()
    for fn in [table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10, table11, table12, table13, table14,
               table15]:
        fn()
    print(f"\nTổng thời gian benchmark: {time.perf_counter() - t0:.1f} giây")
