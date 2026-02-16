# HyperData Local MVP — 工程师技术导读

> 本文档面向将参与正式开发的工程师。阅读本文后你应能理解 demo 的设计决策、跑通全部代码，并清楚正式开发时需要关注什么。

---

## 一、这个 Demo 解决什么问题

我们的业务场景是**电子显微镜（EM）图像数据管理与消费**：

1. 仪器产生大量 3D 图像 stack（典型尺寸：`(frames, height, width)`，如 `(100, 1024, 1024)` float32 ≈ 400 MB/样本）
2. 数据分散在不同实验批次中，缺乏统一检索手段
3. 算法工程师需要用条件筛选子集，直接喂给 PyTorch 训练

Demo 验证了一条完整管线：

```
Zarr 分块存储 → LanceDB 元数据索引 → Daft 并行读取 → PyTorch DataLoader
```

核心假设是**存算分离**：数据以 Zarr 格式落盘（模拟对象存储），元数据在 LanceDB 中独立管理，计算层通过 Daft DataSource 并行读取。

---

## 二、技术栈一览

| 组件 | 选型 | 版本 | 角色 |
|------|------|------|------|
| 存储格式 | [Zarr](https://zarr.dev/) v3 | 3.1.5 | 分块数组存储，支持并行 chunk 读取 |
| 元数据引擎 | [LanceDB](https://lancedb.github.io/lancedb/) | 0.29.x | 嵌入式向量数据库，充当元数据索引 |
| 计算引擎 | [Daft](https://www.getdaft.io/) | 0.6.14 | 分布式 DataFrame，提供 Custom DataSource 协议 |
| 数据处理 | NumPy / PyArrow | 2.4 / 23.0 | 内存数据表示与序列化 |
| AI 框架 | PyTorch | 2.10 | 模型训练消费端 |
| 项目管理 | [uv](https://docs.astral.sh/uv/) | — | Python 包管理与虚拟环境 |

> **为什么选 Daft 而不是 Spark / Polars？** Daft 原生支持 Tensor 列类型和 Custom DataSource 协议，可以把 Zarr chunk 直接映射为 DataFrame 行而无需中间序列化。Polars 不支持 tensor 类型；Spark 对 Python 数据科学生态的集成较重。

> **为什么选 LanceDB 而不是 SQLite？** LanceDB 预留了向量检索能力（将来可存图像 embedding），同时支持 SQL 风格过滤。

---

## 三、5 分钟跑通

```bash
# 1. 进入项目目录
cd lab6_zarr_daft

# 2. 安装依赖（首次）
uv sync && uv sync --group dev

# 3. 环境验证 —— 确认所有第三方 API 符合预期
uv run python scripts/api_check.py

# 4. 跑全部 67 个测试
uv run pytest -v

# 5. 跑 quickstart 示例（生成数据 → 索引 → 查询 → 训练）
uv run python examples/quickstart.py
```

如果 Step 3 失败，说明某个库 API 发生了 breaking change，先修复再往后走。

---

## 四、架构与数据流

### 4.1 模块划分

```
hyperdata/
├── mock_storage.py    # Module 1: 数据生成（模拟仪器产出）
├── index_layer.py     # Module 2: LanceDB 元数据引擎
├── zarr_source.py     # Module 3: Daft Custom DataSource（核心）
├── client.py          # Module 4: 用户 SDK
└── __init__.py        # 公开 API 导出
```

### 4.2 端到端数据流

```
用户调用                          内部过程
─────────                        ─────────
ds = HyperDataset.connect(path)  → 打开/创建 LanceDB 实例

ds.ingest(data_dir)              → 遍历目录，读取 metadata.json
                                 → 注册 {uuid, virtual_path, physical_uri, voltage, ...} 到 LanceDB

ds.filter("voltage > 200")       → 存储过滤表达式（延迟执行）

df = ds.to_daft()                → LanceDB 查询，拿到匹配的 Zarr 路径列表
                                 → 初始化 HyperZarrSource(zarr_paths)
                                   → 读取第一个 store 的 .zarray 元数据推断 schema
                                   → 校验所有 store schema 一致性
                                 → 返回 Lazy Daft DataFrame（此时不读数据）

df.collect()                     → Daft 调用 get_tasks(pushdowns)
                                   → 按 chunk 边界切分 slice
                                   → 智能分批：相邻 slice 合并至 ~256MB / task
                                   → 应用 limit 和 column pushdown
                                 → Daft worker 并行执行 ZarrReadTask
                                   → 打开 Zarr store，读取 arr[start:stop]
                                   → 通过 MicroPartition.from_pydict() 输出 Arrow

ds.to_torch_dataloader(bs=32)    → 调用 to_daft() 拿到 lazy DataFrame
                                 → df.to_torch_iter_dataset() → PyTorch IterableDataset
                                 → DataLoader 包装，流式消费（O(单 partition) 内存）
```

### 4.3 Schema

**LanceDB 索引表** (`zarr_metadata`):

| 字段 | 类型 | 示例 |
|------|------|------|
| uuid | String | `"a1b2c3d4-..."` |
| virtual_path | String | `"/exp_2026_02/sample_0"` |
| physical_uri | String | `"/abs/path/to/sample.zarr"` |
| voltage | Int | `250` |
| operator | String | `"Alice"` |
| sample_id | String | `"exp_2026_02_s0"` |
| acquisition_time | String | `"2026-02-16T..."` |

**Daft DataFrame** (HyperZarrSource 输出):

| 列名 | 类型 | 说明 |
|------|------|------|
| id | String | `"exp_2026_02/sample_0:0-10"` (store/chunk 标识) |
| tensor | Tensor[Float32] | numpy array，shape = `(chunk_rows, H, W)` |

---

## 五、关键代码走读

### 5.1 HyperZarrSource — Daft Custom DataSource 协议

这是本项目的核心，文件 `zarr_source.py`。Daft 的 DataSource 协议要求实现：

```python
from daft.io.source import DataSource, DataSourceTask

class HyperZarrSource(DataSource):
    @property
    def name(self) -> str: ...           # 数据源名称

    @property
    def schema(self) -> Schema: ...      # 输出列定义

    def get_tasks(self, pushdowns: Pushdowns) -> Iterator[DataSourceTask]: ...
        # pushdowns.limit    → 行数限制
        # pushdowns.columns  → 列裁剪 (["id"], ["tensor"], None=全部)
        # pushdowns.filters  → 过滤表达式（当前未使用，见下文）
```

每个 `DataSourceTask` 是一个独立的读取单元，Daft 会将它们分发到不同 worker 并行执行：

```python
class ZarrReadTask(DataSourceTask):
    @property
    def schema(self) -> Schema: ...

    def get_micro_partitions(self) -> Iterator[MicroPartition]:
        # 打开 Zarr → 读取 arr[start:stop] → MicroPartition.from_pydict()
```

**注意**: `DataSource` 和 `DataSourceTask` 在 `daft.io.source` 中，不在顶层 `daft` 命名空间。这是一个 early API，文档不全。

### 5.2 Smart Batching

`_batch_slices()` 将所有 chunk slice 按字节预算（默认 256 MB）分组：

```
Store A: [chunk0, chunk1, chunk2]   每个 chunk 约 40 KB (10×32×32×4)
Store B: [chunk0, chunk1, chunk2]
Store C: [chunk0, chunk1]

→ 全部合并为 1 个 batch（远小于 256 MB 阈值）
→ 大数据场景下会切分为多个 batch，每个 ≈ 256 MB
```

这避免了"一个 chunk 一个 task"带来的过多调度开销。

### 5.3 LanceDB `list_tables()` 陷阱

```python
# ❌ 0.29.x 中会静默失败！
"zarr_metadata" in db.list_tables()   # 永远 False

# ✅ 正确写法
"zarr_metadata" in db.list_tables().tables
```

`list_tables()` 返回的是 `ListTablesResponse` 对象而非 `list[str]`，`in` 操作符会走对象的 `__contains__` 而非列表查找。这个 bug 导致 ingest 每次覆盖表，query 返回空结果，**不报错不抛异常**。

### 5.4 流式 PyTorch DataLoader

```python
def to_torch_dataloader(self, batch_size=32):
    df = self.to_daft()
    iter_ds = df.to_torch_iter_dataset()  # Daft 内置，流式
    return DataLoader(iter_ds, batch_size=batch_size)
```

DataLoader 的每个 batch 是 `dict`：
```python
for batch in loader:
    batch["id"]      # list[str]
    batch["tensor"]  # torch.Tensor, shape=(batch_size, chunk_rows, H, W)
```

---

## 六、测试结构

```
tests/
├── test_mock_storage.py     12 tests   数据生成正确性
├── test_index_layer.py      11 tests   LanceDB 索引 CRUD、过滤查询
├── test_zarr_source.py      22 tests   DataSource 协议、schema 推断、pushdown、smart batching
├── test_client.py           12 tests   端到端管线、错误路径
├── test_benchmark.py         5 tests   Python baseline vs HyperData 性能对比
└── test_ai_integration.py    5 tests   PyTorch 前向/反向传播、训练循环
                             ── ─────
                             67 tests
```

运行方式：
```bash
uv run pytest -v                          # 全部
uv run pytest tests/test_zarr_source.py   # 单个模块
uv run pytest -k "benchmark" --benchmark-only  # 仅基准测试
```

---

## 七、Demo 的局限性（正式开发必须解决）

### 7.1 性能：小数据集上 Daft 更慢

```
Baseline (Python for-loop):  ~5ms
HyperData (Daft pipeline):   ~11ms    ← 2.1x 更慢
```

Daft 引擎的初始化和调度有固定开销（~6ms）。Demo 测试数据仅 ~2 MB，完全无法体现并行优势。**正式开发需要构建 1 GB+ 的测试数据集**进行性能验证。

### 7.2 谓词下推：只实现了 limit 和 column

当前的 pushdown 实现：
- `limit` — 截断 chunk 数量
- `columns` — 列投影（只读 id 或只读 tensor）

**未实现**：
- Zarr 内部维度过滤（如 `time > 5` 跳过前 5 个 chunk）— 需要解析 Daft `Expression` AST，复杂度高
- 分区过滤（`partition_filters`）

### 7.3 元数据 Schema 是硬编码的

当前 LanceDB 表结构写死了 `voltage`, `operator`, `sample_id` 等字段，来自 `metadata.json`。正式开发需要支持动态 schema 或至少可配置的字段映射。

### 7.4 无去重机制

`ingest()` 没有幂等保证 — 对同一目录 ingest 两次会产生重复记录。正式版需基于 `physical_uri` 去重或支持 upsert。

### 7.5 错误处理偏简单

- Zarr store 损坏 / 文件缺失时会直接抛异常
- 无重试、无降级策略
- 无并发写入保护

### 7.6 仅支持同构 Schema

所有 Zarr store 必须有相同的 dtype 和 trailing shape（如都是 `float32` + `(32, 32)`）。构造函数会校验，不一致时抛 `ValueError`。如果需要支持异构数据（不同分辨率），应在数据预处理阶段对齐，而非存储层处理。

### 7.7 存储模拟是本地文件系统

Demo 用本地路径模拟 S3 兼容对象存储。正式开发需要：
- 替换 `zarr.open(local_path)` 为 `zarr.open(store=S3Store(...))`
- 或使用 `fsspec` 抽象层

---

## 八、正式开发建议

### 8.1 推荐的开发顺序

```
Phase 0: 环境验证           → uv sync + scripts/api_check.py
Phase 1: 存储层对接         → 替换 mock_storage 为真实 S3 兼容存储的 Zarr 读取
Phase 2: 元数据 Schema 扩展 → 动态字段、去重、upsert
Phase 3: 性能调优           → 大数据集 benchmark、chunk 级谓词下推
Phase 4: 生产化             → 错误处理、日志、监控、CI/CD
```

### 8.2 依赖版本风险

三个核心依赖都在快速迭代，API 变更风险高：

```toml
# 建议锁定 minor 版本
"zarr>=3.0,<4.0"
"lancedb>=0.29,<0.30"    # list_tables() API 在 0.29 变更
"getdaft>=0.6,<0.7"      # DataSource 是 early API
```

**升级前务必重跑 `scripts/api_check.py`**。

### 8.3 值得复用的部分

| 模块 | 可复用性 | 说明 |
|------|---------|------|
| `zarr_source.py` | **高** | Daft Custom DataSource 协议实现，smart batching 逻辑，正式版可直接扩展 |
| `client.py` | **高** | API 设计模式（connect → ingest → filter → to_daft → to_torch）可直接沿用 |
| `index_layer.py` | **中** | LanceDB 交互模式可参考，但 schema 需要重新设计 |
| `mock_storage.py` | **低** | 仅用于测试数据生成，正式版替换为真实数据源 |
| `scripts/api_check.py` | **高** | 环境验证脚本，每次升级依赖后必跑 |

### 8.4 Daft DataSource API 注意事项

由于文档不足，这里列出已验证的关键信息：

```python
# Import 路径
from daft.io.source import DataSource, DataSourceTask   # ✅
from daft.io.pushdowns import Pushdowns                  # ✅
from daft.recordbatch import MicroPartition              # ✅

# ❌ 以下均不存在
from daft import DataSource
daft.read_source(...)

# Tensor 类型
daft.DataType.tensor(daft.DataType.float32())            # 动态 shape
daft.DataType.tensor(daft.DataType.float32(), (H, W))    # 固定 shape

# MicroPartition 接受 numpy 数组列表，自动转 tensor 列
MicroPartition.from_pydict({"tensor": [np_arr1, np_arr2]})

# DataFrame → PyTorch
df.to_torch_iter_dataset()   # 流式 IterableDataset ← 推荐
df.to_torch_map_dataset()    # 全量 MapDataset

# 读取入口
source = HyperZarrSource(paths)
df = source.read()           # DataSource.read() 是内置方法，返回 lazy DataFrame
```

---

## 九、文件清单

```
lab6_zarr_daft/
├── pyproject.toml               项目配置 + 依赖声明
├── design.md                    原始设计文档
├── README.md                    项目概览 + 快速开始
├── RETROSPECTIVE.md             开发复盘 + 踩坑记录（必读）
├── ENGINEERING_GUIDE.md         本文档
├── hyperdata/
│   ├── __init__.py              公开 API
│   ├── mock_storage.py          119 行 — 数据生成器
│   ├── index_layer.py           103 行 — LanceDB 元数据引擎
│   ├── zarr_source.py           304 行 — Daft Custom DataSource（核心）
│   └── client.py                117 行 — 用户 SDK
├── tests/
│   ├── test_mock_storage.py     12 tests
│   ├── test_index_layer.py      11 tests
│   ├── test_zarr_source.py      22 tests
│   ├── test_client.py           12 tests
│   ├── test_benchmark.py         5 tests
│   └── test_ai_integration.py    5 tests
├── scripts/
│   └── api_check.py             环境验证脚本
└── examples/
    └── quickstart.py            端到端示例
```

---

## 十、延伸阅读

- `RETROSPECTIVE.md` — 开发过程中踩过的所有坑和修复方案，**强烈建议在写代码前完整阅读**
- `design.md` — 原始设计意图，包含未实现的 chunk 级谓词下推设计
- `scripts/api_check.py` — 所有第三方 API 的可执行验证，比文档更可靠
