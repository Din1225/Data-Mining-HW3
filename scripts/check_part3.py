"""用途：以可手算及精確列舉的小例子檢查第 3 部分的統計計算。
流程：檢查指標、配對檢定、Holm 與 bootstrap，再核對交付 CSV 的配對帳。
"""
import itertools
import math
import statistics
import unittest

import analyze_part3 as a


class StatisticalChecks(unittest.TestCase):
    # 單一正確答案的 NDCG 必須在第 10 名仍有分，第 11 名歸零。
    def test_metrics(self):
        self.assertEqual(a.metric(1, "NDCG@10"), 1)
        self.assertAlmostEqual(a.metric(10, "NDCG@10"), 1 / math.log2(11))
        self.assertEqual(a.metric(11, "NDCG@10"), 0)
        self.assertEqual(a.metric(10, "HR@10"), 1)

    # 三贏一輸的精確雙尾 p = 2*(1+4)/16 = 0.625，零差值不改變檢定。
    def test_mcnemar(self):
        self.assertEqual(a.paired_test([1, 1, 1, -1, 0], "HR@10", 1000)[0], 0.625)
        self.assertEqual(a.paired_test([0, 0], "HR@10", 1000)[0], 1)

    # 以獨立的 product 列舉檢查符號翻轉；交換方法後 p 不變。
    def test_exact_sign_flip(self):
        values = [0.2, 0.4, -0.1, 0, 0.7]
        observed = abs(sum(values))
        sums = [sum(x * s for x, s in zip(values, signs)) for signs in itertools.product((-1, 1), repeat=len(values))]
        expected = sum(abs(x) >= observed - 1e-12 for x in sums) / len(sums)
        self.assertEqual(a.paired_test(values, "NDCG@10", 1000)[0], expected)
        self.assertEqual(a.paired_test([-v for v in values], "NDCG@10", 1000)[0], expected)

    # Monte Carlo 分支與具有已知答案的精確 binomial 尾端比較。
    def test_monte_carlo(self):
        values = [0.5] * 24 + [-0.5] * 16
        expected = 2 * sum(math.comb(40, i) for i in range(17)) / 2**40
        actual, _, se, _ = a.paired_test(values, "NDCG@10", 30000)
        self.assertLess(abs(actual - expected), 4 * se + 0.001)

    def test_meet_in_middle(self):
        expected = 2 * sum(math.comb(20, i) for i in range(6)) / 2**20
        self.assertEqual(a.paired_test([0.5]*15+[-0.5]*5, "NDCG@10", 1000)[0], expected)

    def test_holm(self):
        rows = [{"p_raw":p} for p in (0.04, 0.001, 0.03, 0.9)]
        a.holm(rows)
        self.assertEqual([r["p_holm"] for r in rows], [0.09, 0.004, 0.09, 0.9])

    # 直接列舉四次抽樣的真實 bootstrap 分布，檢查壓縮抽樣區間。
    def test_bootstrap(self):
        values = [-1, 0, 0, 1]
        rows = [{"target_id":i} for i in range(4)]
        exact = sorted(statistics.mean(x) for x in itertools.product(values, repeat=4))
        expected = (exact[6], exact[249])
        self.assertEqual(a.bootstrap(rows, values, "user", 20000), expected)
        self.assertEqual(a.bootstrap(rows, values, "target", 20000), expected)
        # 所有使用者共用一個目標：重抽群集不產生不實的群集間變異。
        self.assertEqual(a.bootstrap([{"target_id":1}] * 4, values, "target", 1000), (0, 0))

    # 交付檔配對的贏、輸、平手總數與效應方向，獨立重算。
    def test_delivered_contrasts(self):
        predictions = {s:a.read_csv(a.ROOT / f"main_experiments/predictions/{s}_ranks.csv") for s in a.SPLITS}
        for result in a.read_csv(a.OUT / "paired_contrasts.csv"):
            diffs = [a.metric(int(r["rank_" + result["left"]]), result["metric"])
                     - a.metric(int(r["rank_" + result["right"]]), result["metric"])
                     for r in predictions[result["split"]]]
            self.assertAlmostEqual(float(result["delta"]), statistics.mean(diffs), places=14)
            self.assertEqual(int(result["improved"]), sum(v > 0 for v in diffs))
            self.assertEqual(sum(int(result[k]) for k in ("improved", "hurt", "tied")), len(diffs))


if __name__ == "__main__":
    unittest.main()
