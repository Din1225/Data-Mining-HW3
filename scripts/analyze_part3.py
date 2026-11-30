"""用途：核對隊友的固定預測，執行配對統計與案例取證；不訓練或重排模型。

流程：驗證原始資料雜湊 → 重建各日期的題目與候選 → 核對排名和 Top-10 →
重算指標、bootstrap、檢定及 Holm 校正 → 匯出分組與案例證據。
只使用 Python 3.12+ 標準函式庫，不需另裝套件。
"""

import argparse
import ast
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "statistical_analysis"
PRIMARY = "adaptive_graph_creator"
SPLITS = {"test": "2016-01-01", "prospective": "2018-01-01"}
SEED = 20261129


# 讀寫簡單 CSV，所有產物皆保留在專案內。
def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# 先核對原始表；只保留日期、食譜卡與互動，不讀評論文字作為模型輸入。
def load_raw(data):
    for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        assert digest(data / name) == expected, (name, "hash mismatch")
    cards = {}
    for row in read_csv(data / "RAW_recipes.csv"):
        rid = int(row["id"])
        assert rid not in cards
        cards[rid] = {k: row[k] for k in ("name", "submitted", "contributor_id", "ingredients", "tags")}
    events, seen_pairs, rejected = [], set(), 0
    with (data / "RAW_interactions.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            user, item, rating = int(row["user_id"]), int(row["recipe_id"]), int(row["rating"])
            assert (user, item) not in seen_pairs and item in cards and 0 <= rating <= 5
            seen_pairs.add((user, item))
            if row["date"] < cards[item]["submitted"]:
                rejected += 1
            else:
                events.append((user, item, row["date"], rating))
    return cards, events, rejected


# 由原始評分獨立重建題目；候選排除所有舊評分（包括 0 星）。
def reconstruct(cards, events, cut):
    catalog = {i for i, c in cards.items() if c["submitted"] < cut}
    past, liked, future, support = defaultdict(set), defaultdict(list), {}, Counter()
    for user, item, date, rating in events:
        if item not in catalog:
            continue
        if date < cut:
            past[user].add(item)
            if rating >= 4:
                liked[user].append((date, item))
                support[item] += 1
        elif rating >= 4 and date < "2019-01-01":
            if user not in future or (date, item) < future[user]:
                future[user] = (date, item)
    expected = {}
    for user, (date, target) in future.items():
        if len(liked[user]) < 5:
            continue
        liked[user].sort()
        assert target not in past[user]
        author_likes = sum(cards[i]["contributor_id"] == cards[target]["contributor_id"] for _, i in liked[user])
        expected[user] = dict(target_id=target, target_date=date, history_length=len(liked[user]),
                              target_prior_likes=support[target], user_likes_of_target_author=author_likes,
                              familiar_author=author_likes > 0, candidate_count=len(catalog) - len(past[user]))
    return expected, catalog, past, liked, support


# 逐筆確認方法用的是同一題，Top-10 合格且目標的名次一致。
def audit(split, raw):
    expected, catalog, past, liked, support = raw
    base = ROOT / "main_experiments/predictions"
    rows = read_csv(base / f"{split}_ranks.csv")
    assert len(rows) == len(expected) and len({r["user_id"] for r in rows}) == len(rows)
    methods = [k[5:] for k in rows[0] if k.startswith("rank_")]
    for row in rows:
        user = int(row["user_id"])
        assert user in expected
        row["user_id"] = user
        for key, val in expected[user].items():
            if key == "candidate_count":
                row[key] = val
            elif isinstance(val, bool):
                assert row[key] in ("True", "False") and (row[key] == "True") == val
                row[key] = val
            elif isinstance(val, int):
                assert int(row[key]) == val, (split, user, key)
                row[key] = val
            else:
                assert row[key] == val
        assert row["target_name"] == CARDS[row["target_id"]]["name"]
        for method in methods:
            key = "rank_" + method
            row[key] = int(row[key])
            assert 1 <= row[key] <= row["candidate_count"]
    rows.sort(key=lambda r: r["user_id"])
    by_user = {r["user_id"]: r for r in rows}
    lists = {}
    for row in read_csv(base / f"{split}_top10.csv"):
        user, method = int(row["user_id"]), row["method"]
        assert user in by_user and method in methods and (user, method) not in lists
        slate = [int(row[f"item_{j}"]) for j in range(1, 11)]
        assert len(set(slate)) == 10 and set(slate) <= catalog and not (set(slate) & past[user])
        q = by_user[user]
        rank, target = q["rank_" + method], q["target_id"]
        assert (rank <= 10) == (target in slate)
        assert rank > 10 or slate[rank - 1] == target
        lists[user, method] = slate
    assert len(lists) == len(rows) * len(methods)
    # 此 ensemble 在驗證時選到純 ALS；確認所有人不只整體平均相同。
    assert all(r["rank_fusion"] == r["rank_als_blend"] for r in rows)
    assert all(lists[r["user_id"], "fusion"] == lists[r["user_id"], "als_blend"] for r in rows)
    return rows, methods, lists


def metric(rank, name):
    return float(rank <= 10) if name == "HR@10" else (1 / math.log2(rank + 1) if rank <= 10 else 0.0)


# 同一 replicate 內保留配對；以 multinomial 分組抽樣等價於逐人有放回抽樣。
# 同一目標食譜可有多位使用者；target bootstrap 抽食譜群集，再算 ratio-of-totals。
def bootstrap(rows, differences, unit, replicates):
    if not any(differences):
        return 0.0, 0.0
    if unit == "user":
        groups = [(d, 1) for d in differences]
    else:
        grouped = defaultdict(list)
        for row, d in zip(rows, differences):
            grouped[row["target_id"]].append(d)
        groups = [(math.fsum(v), len(v)) for v in grouped.values()]
    categories = list(Counter(groups).items())
    # 大量零差值合併成少數種類，避免對每個人重複迴圈。
    categories.sort(key=lambda x: (x[0][0] != 0, x[0][1], x[0][0]))
    total = len(groups)
    rng = random.Random(SEED)
    samples = []
    for _ in range(replicates):
        left_draws, left_population, numerator, denominator = total, total, 0.0, 0
        for (group_sum, size), count in categories[:-1]:
            draws = rng.binomialvariate(left_draws, count / left_population) if left_draws else 0
            numerator += draws * group_sum
            denominator += draws * size
            left_draws -= draws
            left_population -= count
        (group_sum, size), _ = categories[-1]
        numerator += left_draws * group_sum
        denominator += left_draws * size
        samples.append(numerator / denominator)
    samples.sort()
    # 線性插值的 percentile CI，與常見 quantile 預設相同。
    def quantile(p):
        index = (len(samples) - 1) * p
        low = int(index)
        return samples[low] + (index - low) * (samples[min(low + 1, len(samples) - 1)] - samples[low])
    return quantile(0.025), quantile(0.975)


# HR 用 exact McNemar/binomial；NDCG 用配對符號翻轉，少量非零配對精確列舉。
def paired_test(differences, name, permutations):
    values = [d for d in differences if d != 0]
    if not values or abs(math.fsum(values)) < 1e-12:
        return 1.0, "exact", 0.0, 0
    if name == "HR@10":
        n, wins = len(values), sum(d > 0 for d in values)
        p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, n - wins) + 1)) / 2**n)
        return p, "exact_McNemar", 0.0, 2**n
    threshold = abs(math.fsum(values)) - 1e-12
    weights = [abs(v) for v in values]
    if len(weights) <= 36:
        # 分成兩半列舉，避免邊界附近的顯著性判斷受 Monte Carlo 誤差影響。
        def sums(part):
            values = [0.0]
            for v in part:
                values = [x + sign * v for x in values for sign in (-1, 1)]
            return values
        mid = len(weights) // 2
        left, right = sums(weights[:mid]), sorted(sums(weights[mid:]))
        extreme = sum(bisect_right(right, -threshold - x) + len(right) - bisect_left(right, threshold - x) for x in left)
        draws = len(left) * len(right)
        return extreme / draws, "exact_sign_flip", 0.0, draws
    rng = random.Random(SEED)
    groups = list(Counter(weights).items())
    total = math.fsum(weights)
    extreme = 0
    for _ in range(permutations):
        signed = 2 * math.fsum(v * rng.binomialvariate(count, 0.5) for v, count in groups) - total
        extreme += abs(signed) >= threshold
    p = (extreme + 1) / (permutations + 1)
    return p, "Monte_Carlo_sign_flip", math.sqrt(p * (1 - p) / permutations), permutations


# 每個 split、每個比較 family 同時校正兩個指標，避免只挑顯著的一項。
def holm(rows):
    ordered = sorted(rows, key=lambda r: r["p_raw"])
    previous = 0.0
    for j, row in enumerate(ordered):
        previous = min(1.0, max(previous, row["p_raw"] * (len(rows) - j)))
        row["p_holm"] = previous
        row["family_tests"] = len(rows)
        row["reject_holm_0_05"] = previous < 0.05


def contrast(rows, left, right, name, family, split, args):
    a = [metric(r["rank_" + left], name) for r in rows]
    b = [metric(r["rank_" + right], name) for r in rows]
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap(rows, d, "user", args.bootstrap)
    clo, chi = bootstrap(rows, d, "target", args.bootstrap)
    p, test, se, draws = paired_test(d, name, args.permutations)
    return dict(split=split, family=family, left=left, right=right, metric=name, n=len(rows),
                left_mean=statistics.mean(a), right_mean=statistics.mean(b), delta=statistics.mean(d),
                user_ci_low=lo, user_ci_high=hi, target_cluster_ci_low=clo, target_cluster_ci_high=chi,
                improved=sum(v > 0 for v in d), hurt=sum(v < 0 for v in d), tied=sum(v == 0 for v in d),
                p_raw=p, p_test=test, p_mc_se=se, permutation_draws=draws)


# 子群只提供描述統計，不以事後挑選的子群提出顯著性主張。
def slices(split, rows, methods):
    masks = {
        "all": lambda r: True,
        "target_support_0": lambda r: r["target_prior_likes"] == 0,
        "target_support_1_19": lambda r: 1 <= r["target_prior_likes"] <= 19,
        "target_support_20_plus": lambda r: r["target_prior_likes"] >= 20,
        "author_seen": lambda r: r["familiar_author"],
        "author_unseen": lambda r: not r["familiar_author"],
        "history_5_9": lambda r: r["history_length"] < 10,
        "history_10_plus": lambda r: r["history_length"] >= 10,
    }
    out = []
    for label, mask in masks.items():
        selected = [r for r in rows if mask(r)]
        if not selected:
            continue
        for m in methods:
            ranks = [r["rank_" + m] for r in selected]
            out.append(dict(split=split, slice=label, method=m, n=len(ranks),
                            hits=sum(v <= 10 for v in ranks), hr=statistics.mean(v <= 10 for v in ranks),
                            ndcg=statistics.mean(metric(v, "NDCG@10") for v in ranks),
                            median_rank=statistics.median(ranks)))
    return out


# 案例候選先全部列出；選出三個失敗、一個成功，保留可檢查的原始卡片和完整歷史。
def case_evidence(rows, lists, history, cards, support):
    pool = []
    for r in rows:
        a = r["rank_" + PRIMARY]
        for baseline in ("two_year", "als_blend", "adaptive", "adaptive_card"):
            b = r["rank_" + baseline]
            label = "failure" if a > 10 >= b else "success" if b > 10 >= a else None
            if label:
                pool.append(dict(user_id=r["user_id"], target_id=r["target_id"], target_name=r["target_name"],
                                 type=label, baseline=baseline, primary_rank=a, baseline_rank=b,
                                 rank_ratio=a / b, familiar_author=r["familiar_author"],
                                 target_prior_likes=r["target_prior_likes"]))
    write_csv("case_candidates.csv", pool)
    def choose(predicate, used):
        candidates = [r for r in pool if predicate(r) and r["target_id"] not in used]
        return sorted(candidates, key=lambda r: (-abs(math.log2(r["rank_ratio"])), r["user_id"], r["target_id"]))[0]
    used, chosen = set(), []
    rules = [
        ("F1_author_displacement", lambda r: r["type"] == "failure" and r["baseline"] == "adaptive" and not r["familiar_author"]),
        ("F2_collaborative_rescue", lambda r: r["type"] == "failure" and r["baseline"] == "als_blend"),
        ("F3_content_rescue", lambda r: r["type"] == "failure" and r["baseline"] == "adaptive_card"),
        ("S1_success", lambda r: r["type"] == "success" and r["baseline"] == "two_year"),
    ]
    lookup = {r["user_id"]: r for r in rows}
    for label, rule in rules:
        selected = choose(rule, used)
        used.add(selected["target_id"])
        uid, target = selected["user_id"], selected["target_id"]
        row = lookup[uid]
        hist = history[uid]
        author_counts = Counter(cards[i]["contributor_id"] for _, i in hist)
        def card(item):
            c = cards[item]
            return dict(id=item, name=c["name"], submitted=c["submitted"], author_id=c["contributor_id"],
                        ingredients=ast.literal_eval(c["ingredients"]), tags=ast.literal_eval(c["tags"]),
                        historical_likes=support[item], user_prior_likes_of_author=author_counts[c["contributor_id"]])
        chosen.append(dict(case_id=label, selection_rule="largest absolute log2 rank ratio in stated stratum; distinct targets",
                           comparison=selected, target=card(target), query={k:v for k,v in row.items() if not k.startswith("rank_")},
                           ranks={k[5:]:v for k,v in row.items() if k.startswith("rank_")},
                           full_positive_history=[dict(date=date, **card(i)) for date,i in hist],
                           top10={m: [dict(rank=j, **card(i)) for j,i in enumerate(lists[uid,m],1)]
                                  for m in (PRIMARY,"adaptive","two_year","als_blend","adaptive_card")}))
    (OUT / "case_evidence.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=2) + "\n")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=50000)
    args = parser.parse_args()
    assert args.bootstrap >= 1000 and args.permutations >= 1000
    OUT.mkdir(exist_ok=True)
    data = Path(os.environ.get("FOODCOM_DATA_DIR", str(ROOT / "data")))
    global CARDS
    CARDS, events, rejected = load_raw(data)
    print("Raw hashes verified; cleaned interactions:", len(events), flush=True)
    method_info = {r["key"]:r for r in read_csv(ROOT / "main_experiments/methods.csv")}
    ablations = [r for r in read_csv(ROOT / "main_experiments/ablation_table.csv") if r["compared_with"]]
    name_to_key = {v["method"]:k for k,v in method_info.items()}
    contrasts, metrics, subgroup, audit_rows, query_metadata, author_effects = [], [], [], [], [], []
    snapshots = {}
    for split, cut in SPLITS.items():
        raw = reconstruct(CARDS, events, cut)
        rows, methods, lists = audit(split, raw)
        snapshots[split] = rows, methods, lists, raw
        n = len(rows)
        assert n == (1480 if split == "test" else 532)
        for m in methods:
            ranks = [r["rank_"+m] for r in rows]
            actual = dict(split=split, method=m, n=n, hits=sum(r<=10 for r in ranks),
                          hr=statistics.mean(r<=10 for r in ranks), ndcg=statistics.mean(metric(r,"NDCG@10") for r in ranks),
                          median_rank=statistics.median(ranks), distinct_recipes=len({i for r in rows for i in lists[r["user_id"],m]}))
            metrics.append(actual)
            reference = next((r for r in read_csv(ROOT / "main_experiments/main_table.csv") if r["key"] == m), None)
            if reference:
                assert actual["hits"] == int(float(reference[split+"_hits"]))
                for field, ref in (("ndcg","ndcg_at_10"),("hr","hr_at_10"),("median_rank","median_rank"),("distinct_recipes","distinct_recipes")):
                    assert math.isclose(actual[field], float(reference[split+"_"+ref]), abs_tol=1e-12), (split,m,field)
        subgroup.extend(slices(split,rows,methods))
        query_metadata.extend(dict(split=split, **{k:v for k,v in r.items() if not k.startswith("rank_")}) for r in rows)
        comparisons = []
        for m in methods:
            if method_info[m]["in_main_table"] == "True" and m not in (PRIMARY,"fusion","unit_author_als"):
                comparisons.append((PRIMARY,m,"main_unique_baselines"))
        comparisons.append((PRIMARY,"unit_author_als","diagnostic_author_strength_1"))
        for a in ablations:
            comparisons.append((a["key"],name_to_key[a["compared_with"]],"ablation"))
        current = []
        for left,right,family in comparisons:
            for name in ("HR@10","NDCG@10"):
                current.append(contrast(rows,left,right,name,family,split,args))
        for family in {r["family"] for r in current}:
            holm([r for r in current if r["family"] == family])
        # 再提供把同一 split 全部比較合併校正的敏感度，揭露 family 選擇的影響。
        broad = [dict(p_raw=r["p_raw"], index=j) for j,r in enumerate(current)]
        holm(broad)
        for result in broad:
            current[result["index"]]["p_holm_all_split"] = result["p_holm"]
            current[result["index"]]["all_split_tests"] = result["family_tests"]
        contrasts.extend(current)
        for known in (True, False):
            selected = [r for r in rows if r["familiar_author"] == known]
            a = [r["rank_"+PRIMARY] for r in selected]
            b = [r["rank_adaptive"] for r in selected]
            author_effects.append(dict(split=split, target_author_seen=known, n=len(selected),
                                       before_hits=sum(r<=10 for r in b), after_hits=sum(r<=10 for r in a),
                                       gains=sum(x<=10<y for x,y in zip(a,b)), losses=sum(y<=10<x for x,y in zip(a,b)),
                                       improved_ranks=sum(x<y for x,y in zip(a,b)),
                                       worsened_ranks=sum(x>y for x,y in zip(a,b)), tied_ranks=sum(x==y for x,y in zip(a,b))))
        audit_rows.append(dict(split=split, users=n, catalogue=len(raw[1]), unique_targets=len({r["target_id"] for r in rows}),
                               methods=len(methods), checked_slates=len(lists), min_candidates=min(r["candidate_count"] for r in rows),
                               max_candidates=max(r["candidate_count"] for r in rows), ledger_and_raw_match=True,
                               slates_eligible_and_rank_consistent=True, fusion_equals_als_blend=True))
        print("Audited and analysed", split, n, "users", flush=True)
    test_pairs = {(r["user_id"],r["target_id"]) for r in snapshots["test"][0]}
    later = snapshots["prospective"][0]
    fresh = [r for r in later if (r["user_id"],r["target_id"]) not in test_pairs]
    overlap = dict(test_users=len(test_pairs), later_users=len(later), same_user_target=len(later)-len(fresh),
                   later_other_pairs=len(fresh), shared_users=len({u for u,_ in test_pairs}&{r["user_id"] for r in later}),
                   note="Different pair does not imply independent user or disjoint observation window.")
    subgroup.extend(slices("prospective_other_pairs",fresh,snapshots["prospective"][1]))
    chosen = case_evidence(snapshots["test"][0],snapshots["test"][2],snapshots["test"][3][3],CARDS,snapshots["test"][3][4])
    write_csv("metrics.csv",metrics)
    write_csv("paired_contrasts.csv",contrasts)
    write_csv("slices.csv",subgroup)
    write_csv("audit.csv",audit_rows)
    write_csv("query_metadata.csv",query_metadata)
    write_csv("author_effects.csv",author_effects)
    write_csv("case_summary.csv",[dict(case_id=c["case_id"],**c["comparison"]) for c in chosen])
    inputs = list((ROOT/"main_experiments/predictions").glob("*.csv")) + [ROOT/"main_experiments"/x for x in ("main_table.csv","methods.csv","ablation_table.csv")]
    manifest = dict(source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                    script_sha256=digest(Path(__file__)),python=__import__("sys").version,seed=SEED,
                    bootstrap=args.bootstrap,permutations=args.permutations,excluded_prepublication_reviews=rejected,
                    raw_checksums=(ROOT/"data/SHA256SUMS").read_text(),overlap=overlap,
                    inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},
                    limitations=["Frozen CPU predictions; not independently retrained or rescored.",
                                 "Audit verifies exported slates and rank consistency, not every full-catalogue score.",
                                 "Post-hoc analysis; user bootstrap conditional on fitted models; target cluster CI is sensitivity only.",
                                 "Pointwise 95% CIs are not simultaneous; Holm covers both endpoints within each split and family.",
                                 "2018 is overlapping retrospective replay, not an independent prospective holdout."])
    (OUT/"audit_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(overlap),flush=True)
    print("Outputs:",OUT)


if __name__ == "__main__":
    main()
