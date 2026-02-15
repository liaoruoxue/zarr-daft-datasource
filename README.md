# HyperData Local MVP

**Zarr + LanceDB + Daft** 架构验证原型，在本地环境中实现存算分离模拟、元数据管理、高性能读取和 AI-Ready 数据流。

## 架构概览

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│ Mock Storage │────▶│ Index Layer  │────▶│  Compute Layer   │────▶│  Client API  │
│  (Zarr v3)   │     │  (LanceDB)   │     │ (Daft DataSource)│     │ (HyperDataset)│
└──────────────┘     └──────────────┘     └──────────────────┘     └──────────────┘
     数据生成            元数据管理          HyperZarrSource           用户 SDK
                                           谓词下推/智能分批        → Daft DataFrame
                                                                   → PyTorch DataLoader
```

## 快速开始

### 安装

```bash
# 使用 uv（推荐）
uv sync

# 安装开发依赖
uv sync --group dev
```

### 基本用法

```python
from hyperdata import HyperDataset, generate_zarr_dataset

# 1. 生成模拟数据
generate_zarr_dataset(
    "./data/raw",
    num_experiments=3,
    samples_per_exp=2,
    shape=(50, 256, 256),
    chunks=(10, 256, 256),
)

# 2. 连接索引 & 导入数据
ds = HyperDataset.connect("./data/index")
ds.ingest("./data/raw")

# 3. 过滤查询 → Daft DataFrame（Lazy）
df = ds.filter("voltage > 200").to_daft()
df.show()

# 4. 直接输出 PyTorch DataLoader
loader = ds.to_torch_dataloader(batch_size=32)
for batch in loader:
    print(batch.shape)  # torch.Size([32, 256, 256])
    break
```

## 模块说明

### Module 1: Mock Storage (`hyperdata.mock_storage`)

模拟科学实验产生的原始数据：

- `generate_single_zarr(path, shape, chunks, metadata)` — 生成单个 Zarr 存储 + 元数据 JSON
- `generate_zarr_dataset(base_dir, ...)` — 批量生成多组实验数据

目录结构：
```
data/raw/
├── exp_2026_02/
│   ├── sample_0/
│   │   ├── sample.zarr
│   │   └── metadata.json
│   └── sample_1/
│       ├── sample.zarr
│       └── metadata.json
└── exp_2026_01/
    └── ...
```

### Module 2: Index Layer (`hyperdata.index_layer`)

基于 LanceDB 的元数据引擎，实现虚拟路径与物理路径的解耦：

```python
from hyperdata import MetadataIndex

idx = MetadataIndex("./data/index")
idx.ingest("./data/raw")                    # 扫描 & 导入
paths = idx.query("voltage > 200")           # SQL 过滤查询
all_records = idx.list_all()                 # 列出全部记录
```

Schema: `uuid`, `virtual_path`, `physical_uri`, `voltage`, `operator`, `acquisition_time`, `sample_id`

### Module 3: Compute Layer (`hyperdata.zarr_source`)

Daft Custom DataSource，核心性能模块：

- **Schema 推断**：自动从 Zarr 元数据推断 shape/dtype
- **智能分批**：相邻 chunk 合并为 ~256MB 的 scan task
- **谓词下推**：支持 limit 和 column 裁剪
- **输出**：`id` (String) + `tensor` (Tensor[Float32]) 列

```python
from hyperdata import HyperZarrSource

source = HyperZarrSource(zarr_paths)
df = source.read()  # Lazy Daft DataFrame
df.show()
```

### Module 4: Client API (`hyperdata.client`)

封装所有底层复杂性的用户 SDK，参见"快速开始"部分。

## 测试

```bash
# 运行全部测试
uv run pytest -v

# 运行特定模块测试
uv run pytest tests/test_mock_storage.py -v
uv run pytest tests/test_zarr_source.py -v

# 运行性能基准测试
uv run pytest tests/test_benchmark.py -v --benchmark-only

# 运行 AI 集成测试
uv run pytest tests/test_ai_integration.py -v
```

### 测试覆盖

| 测试文件 | 测试数 | 覆盖内容 |
|---------|--------|---------|
| `test_mock_storage.py` | 12 | Zarr 生成、元数据验证、多维形状 |
| `test_index_layer.py` | 10 | LanceDB 导入、过滤查询、空索引 |
| `test_zarr_source.py` | 10 | Schema 推断、tensor 读取、谓词下推 |
| `test_client.py` | 10 | 端到端管线、方法链、DataLoader |
| `test_benchmark.py` | 5 | 基线对比、pytest-benchmark |
| `test_ai_integration.py` | 5 | PyTorch 前向/反向传播、训练循环 |

## 数据流

```
用户: ds.filter("voltage > 200")
  → LanceDB 检索，返回匹配的 Zarr 文件路径

用户: ds.to_daft()
  → 初始化 HyperZarrSource
  → Daft 引擎按 CPU 核数切分 Partition
  → 每个 Partition 包含多个 ZarrReadTask

用户: df.collect()
  → Daft Worker 并行启动
  → 批量读取 Zarr Chunk → Arrow → 内存

用户: ds.to_torch_dataloader(batch_size=32)
  → 收集全部 tensor → 拼接 → PyTorch DataLoader
  → for batch in loader: model(batch)
```

## 依赖

- **zarr** >= 2.0 (v3 格式) — 分块数组存储
- **lancedb** — 向量数据库 / 元数据引擎
- **getdaft** — 分布式 DataFrame 引擎
- **numpy** / **pyarrow** — 数据处理
- **torch** — PyTorch 深度学习框架
