# BM25 Top-K Lens · 确定性 Top-K 与并列边界审计

> 个人项目：针对 BM25 稀疏检索里「top-k 到底返回哪几篇」这一被忽视的语义空洞，做的一套**零依赖、可复现、可对拍**的确定性选择层与审计工具。基于对开源项目 `bm25s`（MIT）的逆向拆解，用 Python 标准库重新实现了保存索引读取、float32 打分与 top-k 选择。

BM25 的分数只由「词频 × 文档长度」决定，同一批文档里大量文档共享完全相同的分数。当第 k 名的分数被多于剩余名额的文档共享时，`top-k` 不再是一个唯一的集合——**除非先规定并列时取谁**。上游默认的 `np.argpartition`（numpy 后端）与二叉小顶堆（numba 后端）都没有规定这件事，于是同一索引、同一查询、同一份分数，两个后端返回的文档集合经常不一样。

## 实测：同一查询，三种答案

固定合成语料（3,000 篇 × 24 词，Zipf 词表 2,000，`method="lucene"`，k=10，200 条 3 词查询），用上游真实 `bm25s` 跑出来的结果（`results/oracle_upstream.json`）：

| 指标 | 结果 |
|---|---|
| topklens 标准库打分 vs 上游 `get_scores` 全向量位级一致 | **200 / 200** 查询 |
| 上游 numpy 后端 top-k 集合 == 规范答案（score 降序、doc id 升序） | 26 / 200 |
| 上游 numba 后端 top-k 集合 == 规范答案 | 77 / 200 |
| 上游 numpy 后端 == 上游 numba 后端 | **28 / 200** |
| topklens 规范 top-k == 规范答案 | **200 / 200** |
| 上游 numpy 后端返回的**分数序列** == 规范答案的分数序列 | **200 / 200** |
| 第 k 名分数被多篇文档共享的查询 | 197 / 200 |
| 第 k 名并列组被「切开」的查询（组内只有部分名额入选） | 175 / 200（87.5%） |
| 被切开时并列组平均大小 / 最大 | 13.76 / **82** 篇 |
| 被切开时平均有多少个名额来自并列组 | **5.10 / 10** 个 |

结论很直接：**分数没错，错的是"谁入选"没有定义**。numpy 与 numba 后端在同一批查询上只有 14% 的集合重合率，而 87.5% 的查询都在一个 13.76 篇（最大 82 篇）的并列组里随机切了 5 个名额。

查询 0 的三种答案（真实输出）：

```
query          : ["w1760", "w1288", "w1633"]   k=10
numpy  backend : [2956, 2586, 1480, 1416, 140, 1, 2536, 1957, 1486, 1482]
numba  backend : [1, 1480, 140, 2586, 2956, 1416, 1107, 1486, 1482, 1115]
canonical / 本工具: [1, 140, 1416, 1480, 2586, 2956, 453, 480, 1107, 1115]
audit          : threshold=2.346654, strict_above=6, tie_group=8, taken_from_group=4, cut=True
```

## ✨ 改进点 (My Contributions)

- **显式、唯一的并列规则**：`score 降序 → doc id 升序`。返回值只依赖分数向量本身，与分区实现、后端、线程调度无关；同分时固定取语料顺序靠前的文档。
- **直方图分组选 k，而不是排序 n 篇文档**：第一遍 `Counter` 统计每个不同分数有多少篇文档（BM25 分数重复度高，D 个不同分数通常远小于 n），按分数从高到低走桶直到覆盖 k 个名额，得到阈值分、阈值组大小与实际名额；第二遍按文档号升序扫描：严格高于阈值的全收，阈值组截取编号最小的若干个。复杂度 `O(n + D log D + k log k)`，额外内存 `O(D + k)`。纯标准库基准（`results/bench_local.json`）：n=200,000、512 个不同分数、k=10 时 **33.6 ms vs 全排序 182.0 ms（5.42×）**；提交的 3,000 文档样本索引上 **386.9 µs/查询 vs 全排序 690.7 µs/查询（1.79×）**。
- **并列边界审计 `TieAudit`**：每次选择都报告 `threshold`（第 k 名分数）、`strict_above`（严格高于阈值的文档数）、`tie_group_size`（并列组大小）、`slots_from_tie_group`（从并列组里实际拿了几个名额）、`kth_score_tied`（第 k 名是否被共享）、`boundary_tie`（并列组是否被切开）、`zero_slots`（入选但分数为 0 的名额，即"零分填充"）。`summarize_audits` 汇总成一张可写进评测报告的统计表。
- **零第三方依赖读取 `bm25s` 保存的索引**：自己实现了 1-D `.npy` 读取器（float32/float64/int32/int64，拒绝 object dtype、n 维、Fortran 序、截断文件）和 `SavedIndex`，按上游 `_compute_relevance_from_scores` / `get_scores_from_ids` 的次序用 `struct` 模拟 float32 累加，做到**位级一致**（200/200 查询全向量相等），包括 `bm25l/bm25+` 的共享 non-occurrence 常量。
- **索引结构自检**：加载时校验 `indptr[0]==0`、`indptr[-1]==len(data)==len(indices)`、列指针单调、每列内文档号严格递增且在 `[0, num_docs)` 内、`nonoccurrence` 长度、`bm25l/bm25+` 缺 non-occurrence 文件、缺文件等，违规直接抛 `IndexFormatError` 而不是给出静默错误的分数。
- **可复跑的上游对拍与基准**：`scripts/oracle_upstream.py` 在真实 `bm25s` 环境里生成保存索引与三套 top-k（numpy / numba / 规范答案），逐项写进 `results/oracle_upstream.json`；`scripts/bench_local.py` 只依赖标准库，产出 `results/bench_local.json`。
- **38 个 `unittest`（纯标准库，0.7 s）**：覆盖并列切割、整组入选不算切割、负分、零填充、k=0 / k=n / k>n / 非整数 k、NaN 拒绝、300 组随机离散分数与全排序参考逐项一致，以及 npy 解析、索引校验、CLI 表格与 JSON 输出。
- **诚实的适用边界**：本工具定位是「解释、审计、对拍与可复现性」，不是替换热路径。同样 200 条查询端到端（打分+选 k）：上游 numpy 后端 30.5 ms、numba 后端 16.9 ms，本工具纯 Python 231 ms（1.16 ms/查询）；纯 Python 选择本身 0.39 ms/查询。需要极致吞吐时请继续用上游后端，只在其结果需要用规范答案核对或需要并列解释时调用本工具。

## 快速开始

只依赖 Python 标准库（3.10+，在 3.13 上验证）：

```bash
# 1) 审计一个已保存的 bm25s 索引（表格）
python -m topklens audit --index examples/sample_index --queries examples/queries.json --show 5

# 2) 机器可读输出（含每条查询的 top_ids / top_scores / audit）
python -m topklens audit --index examples/sample_index --queries examples/queries.json --json --out audit.json

# 3) 单元测试
python -B -m unittest discover -s tests -t .
# Ran 38 tests in 0.719s — OK

# 4) 纯标准库基准
python -B scripts/bench_local.py --trials 20
```

CLI 实际输出（节选）：

```
query terms    threshold tie_group taken  cut zero top1_doc  top1_score
-----------------------------------------------------------------------
    0     3     2.346654         8     4 True    0        1    2.453959
    1     3     2.302164         9     6 True    0      981    2.601049
    2     3     2.133021        14     1 True    0        1    2.302164
    3     3     2.302164         9     3 True    0      246    2.396719
    4     3     2.396719         7     7 False    0     1575    2.701575

index        : examples/sample_index (docs=3000, vocab=1998, nnz=64314, method=lucene)
queries      : 200  k=10
k-th score tie: 197/200 queries have >1 doc on the k-th score
boundary cut : 175/200 (87.5%)  mean tie group (cut only) = 13.76  max = 82
tie slots    : mean 5.10 of k come from the cut group; queries with zero-score fill = 0
rule         : score desc, doc id asc  (deterministic, backend-independent)
```

在代码里直接用：

```python
from topklens import SavedIndex, canonical_topk, reference_topk, summarize_audits

index = SavedIndex.load("examples/sample_index")          # 只读，零依赖
scores = index.score(index.token_ids(["w1760", "w1288", "w1633"]))
result = canonical_topk(scores, k=10)
print(result.doc_ids, result.scores)
print(result.audit)        # TieAudit(k=10, threshold=2.3466..., strict_above=6, tie_group_size=8, ...)
```

上游环境里复跑对拍（需要 `bm25s` + `numpy` + `numba`）：

```bash
# 本机上游 venv 路径示例
D:/实习/Daily_Hunt/bm25s/.venv/Scripts/python.exe scripts/oracle_upstream.py
```

## 项目结构

```
topklens/
  npyio.py     1-D .npy 读取/写入（仅标准库 array + ast）
  index.py     SavedIndex：加载、结构校验、float32 打分（位级对齐上游）
  select.py    canonical_topk / TieAudit / reference_topk / summarize_audits
  cli.py       python -m topklens audit
tests/         38 个 unittest（test_npyio / test_select / test_index / test_cli）
scripts/
  oracle_upstream.py   真实 bm25s 对拍，生成 examples/ 与 results/oracle_upstream.json
  bench_local.py       纯标准库选择基准
examples/
  sample_index/        bm25s save() 真实落盘索引（3000 文档，约 0.55 MB）
  queries.json         200 条查询与 k
results/
  oracle_upstream.json 对拍结果
  bench_local.json     本地基准结果
```

## 输入约定与已知边界

- 打分只覆盖上游默认导出名下的保存索引与 `get_scores_from_ids` 语义；**不支持 `weight_mask`**（上游 `retrieve` 的文档权重掩码）。
- `bm25l` / `bm25+` 的共享常量按查询词顺序做 float32 求和，再逐文档加回；查询词数 ≤ 8 时与 numpy 顺序求和一致，更长的查询由于 numpy 的成对求和可能与上游有 1 ulp 差异（未对拍）。
- 规范答案定义固定为 `score 降序，doc id 升序`；如果你的业务希望"同分时偏好新文档"或"同分时随机"，只需替换这一条排序键，直方图与审计框架不变。
- 上游 `create_empty_token=True` 追加的 `""` 哨兵 id 等于 `n_vocab`，没有对应的倒排列；本工具在 `token_id()` 中将其视为不可查询，避免越界读。
- 端到端纯 Python 吞吐低于上游 C 级后端（见上方数字），本工具不声称性能优势。

## 上游归属与许可

本项目是独立实现，未复制上游代码；为可复现地对拍，`examples/sample_index` 由上游 `bm25s` 的 `save()` 生成，查询打分公式与保存格式的语义参考了上游：

- 上游项目：`bm25s` — https://github.com/xhluca/bm25s ，MIT License，Copyright (c) 2024 Xing Han Lu

本项目同样以 MIT License 发布，版权声明与许可全文见 `LICENSE`。
