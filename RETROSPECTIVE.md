# HyperData Local MVP — 开发复盘与再次开发指南

## 一、我们完成了什么

### 1.1 交付物清单

| 组件 | 文件 | 行数 | 状态 |
|------|------|------|------|
| Mock Storage | `hyperdata/mock_storage.py` | 119 | ✅ |
| Index Layer | `hyperdata/index_layer.py` | 103 | ✅ |
| Compute Layer | `hyperdata/zarr_source.py` | 294 | ✅ |
| Client API | `hyperdata/client.py` | 149 | ✅ |
| 测试套件 | `tests/` (6 个文件) | 821 | ✅ 52 tests passed |
| 示例 | `examples/quickstart.py` | 72 | ✅ |
| 文档 | `README.md` | 130+ | ✅ |

### 1.2 验证的核心能力

**存算分离模拟**：用本地文件系统模拟 TOS 对象存储。`mock_storage.py` 可生成任意规模的 Zarr 数据集，目录结构完全对应生产环境。

**元数据管理**：`MetadataIndex` 基于 LanceDB，实现了虚拟路径 ↔ 物理路径的解耦。支持 SQL 语法的过滤查询（`voltage > 200`、`operator = 'Alice'`）。

**高性能读取（HyperZarrSource）**：
- **Schema 自动推断**：从 Zarr 的 `.zarray` 元数据自动获取 shape/dtype，生成 `Tensor[Float32]` 类型的 Daft 列。
- **智能分批（Smart Batching）**：将 chunk 按 ~256MB 字节预算合并为 scan task，减少调度开销。
- **谓词下推（Pushdown）**：支持 limit 裁剪和 column 投影。
- **Daft 原生集成**：通过 `DataSource` / `DataSourceTask` / `MicroPartition` 协议，实现了 Zarr → Arrow → Daft DataFrame 的管线。

**AI Ready**：`to_torch_dataloader()` 可直接输出 `torch.Tensor` 批次，经测试可驱动 PyTorch 训练循环（前向 + 反向 + 优化器）。

### 1.3 性能数据（小数据集 ~2MB × 5）

```
Baseline (Python for-loop):  ~5ms
HyperData (Daft pipeline):   ~11ms
Ratio: 2.1x (HyperData 更慢)
```

**重要结论**：在小数据集上 Daft 引擎的初始化和调度开销占主导。HyperData 的优势在大数据集（>1GB）上才能体现，因为多核并行和流式处理可以克服固定开销。当前的 benchmark 测试数据过小，无法验证设计文档中预期的性能优势。

---

## 二、实际开发中遇到的问题

### 2.1 LanceDB API 变更（严重，导致整个查询管线静默失败）

**现象**：`ingest()` 返回正确的记录数，但 `query()` 和 `list_all()` 始终返回空列表。quickstart 示例 RuntimeError。

**根因**：LanceDB 0.29.x 中 `db.table_names()` 被标记为 deprecated，建议使用 `db.list_tables()`。但 `list_tables()` 的返回值类型从 `list[str]` 变成了 `ListTablesResponse` 对象：

```python
# 旧 API（返回 list[str]）—— 可以直接用 `in` 检查
"zarr_metadata" in db.table_names()  # ✅ True

# 新 API（返回 ListTablesResponse 对象）—— `in` 检查永远失败！
"zarr_metadata" in db.list_tables()  # ❌ 永远 False
"zarr_metadata" in db.list_tables().tables  # ✅ True
```

这导致 `ingest()` 每次都走 `create_table` 分支（因为 `_table_exists` 误判为 False），而 `query()` / `list_all()` 直接返回空列表。

**修复**：

```python
def _table_exists(self) -> bool:
    return self.TABLE_NAME in self._db.list_tables().tables
```

**教训**：
- LanceDB 文档不完整，API 迁移提示容易误导。`list_tables()` 的签名变更是 breaking change 但只标记为 deprecation warning。
- **必须在 ingest 后立即验证 `list_all()` 能返回数据**，不能只看 ingest 返回的计数。

### 2.2 Daft DataSource API 位置不直观

**现象**：`daft.DataSource` 不存在，`hasattr(daft, 'DataSource')` 为 `False`。

**根因**：在 Daft 0.6.14 中，`DataSource` 位于 `daft.io.source` 子模块，不在顶层 namespace：

```python
# ❌ 不存在
from daft import DataSource

# ✅ 正确
from daft.io.source import DataSource, DataSourceTask
from daft.io.pushdowns import Pushdowns
from daft.recordbatch import MicroPartition
```

同样，`daft.read_source()` 也不存在。使用 `DataSource.read()` 实例方法代替。

**教训**：
- Daft 的 Custom DataSource 是 "early API"，文档较少。必须通过 `help()` 和 `dir()` 探索实际 API。
- **必须先运行一个最小验证脚本确认 import 路径**，再开始编码。

### 2.3 Daft Tensor 类型支持

**成功经验**：Daft 0.6.14 原生支持 tensor 类型：

```python
daft.DataType.tensor(daft.DataType.float32())           # 动态 shape
daft.DataType.tensor(daft.DataType.float32(), (10, 64, 64))  # 固定 shape
daft.Series.from_numpy(np_array, name="tensor")         # 直接从 numpy 创建
```

`MicroPartition.from_pydict({"tensor": [np_array1, np_array2]})` 可以直接接受 numpy 数组列表，Daft 自动转换为 Tensor 类型。

### 2.4 Zarr v3 API 兼容

**背景**：安装的是 zarr 3.1.5，但代码使用 zarr v2 风格 API。

**结论**：zarr 3.x 保持了向后兼容：
- `zarr.open(path, mode="w", shape=..., chunks=..., dtype=...)` 正常工作
- `arr.shape`、`arr.dtype`、`arr.chunks` 属性在 v3 中依然可用
- 数据切片 `arr[start:stop]` 返回 numpy ndarray（通过 `np.asarray()` 确保）

**潜在风险**：v3 的 `.chunks` 属性在某些存储后端可能行为不同，建议固定使用 `zarr>=3.0,<4.0`。

### 2.5 PyTorch tensor 可写性警告

**现象**：
```
UserWarning: The given NumPy array is not writable, and PyTorch does not support
non-writable tensors.
```

**根因**：Zarr 返回的 numpy 数组可能是只读的。`torch.from_numpy()` 要求可写数组。

**修复**：在 `client.py` 中使用 `np.asarray(t)` 已经创建了可写副本。但 `test_ai_integration.py` 直接用了 `torch.from_numpy(arr)` 而没经过 copy，触发了警告。

**推荐做法**：
```python
arr = np.array(t, copy=True)  # 显式 copy 确保可写
# 或
tensor = torch.from_numpy(np.ascontiguousarray(arr))
```

### 2.6 随机数据导致测试不确定性

**现象**：quickstart 示例中 `filter("voltage > 200")` 返回空结果，因为所有随机生成的 voltage 值恰好 ≤ 200。

**根因**：`mock_storage.py` 用 `random.randint(100, 300)` 生成 voltage。在只有 4-6 个样本时，全部 ≤ 200 的概率约 25%。

**修复**：示例改用 `voltage > 100`（保证有结果）。

**教训**：
- 测试中使用 **确定性数据** 或 **宽松的过滤条件**
- 或者固定 `random.seed()` 保证可重现
- 生产代码中建议：`generate_zarr_dataset` 接受 `seed` 参数

---

## 三、架构层面的反思

### 3.1 当前 `to_torch_dataloader()` 的局限

当前实现是 **全量 collect 后转 PyTorch**：

```python
rows = df.select("tensor").collect().to_pydict()["tensor"]  # 全部加载到内存
stacked = np.concatenate(arrays, axis=0)  # 拼接为一个大数组
full_tensor = torch.from_numpy(stacked)   # 转为 torch tensor
```

**问题**：
- 大数据集时会 OOM（所有数据加载到内存）
- 丧失了 Daft 流式处理的优势
- `np.concatenate` + `torch.from_numpy` 有额外的内存拷贝

**改进方向**：
- 实现基于 Daft `iter_partitions()` 的流式 DataLoader
- 每次只物化一个 partition 的数据
- 或使用 Daft 的 `to_torch_map_dataset()` / `to_torch_iter_dataset()`（如果后续版本支持）

### 3.2 谓词下推的实现深度

设计文档提到的"Zarr 内部时间维度过滤 + chunk 跳过"**未完全实现**。当前的 pushdown 只处理了：
- `limit`：截断 slice 数量
- `columns`：列投影（只读 id 或只读 tensor）

**未实现**的部分：
- 基于 Zarr 内部维度的 chunk 剪枝（需要解析 Daft filter expression 并映射到 Zarr chunk 坐标）
- 分区过滤（`partition_filters`）

这需要在 `get_tasks()` 中解析 `pushdowns.filters` Expression 树，提取比较条件，与 Zarr chunk boundary 做匹配。实现复杂度较高，建议作为 v2 特性。

### 3.3 Schema 假设

当前代码 **假设所有 Zarr store 的 shape/dtype/chunks 相同**（从第一个 store 推断）。如果 store 之间 shape 不一致，会导致 tensor 列类型不匹配。

生产环境中应：
- 在 `ingest()` 时记录每个 store 的 shape/dtype/chunks 到 LanceDB
- `HyperZarrSource` 初始化时验证一致性或支持异构 shape

---

## 四、再次开发的 Checklist

如果基于本文档重新开发，按以下顺序和要求执行：

### Phase 0：环境验证（先做这一步，避免所有 API 坑）

```bash
uv init && uv add zarr lancedb getdaft numpy pyarrow torch
uv add --group dev pytest pytest-benchmark
uv sync
```

然后运行这个验证脚本：

```python
"""api_check.py — 在写任何业务代码之前运行此脚本"""

# 1. Zarr v3
import zarr, numpy as np, tempfile, os
tmp = tempfile.mkdtemp()
zp = os.path.join(tmp, "test.zarr")
arr = zarr.open(zp, mode="w", shape=(10,32,32), chunks=(5,32,32), dtype="float32")
arr[:] = np.random.rand(10,32,32).astype(np.float32)
arr2 = zarr.open(zp, mode="r")
assert arr2.shape == (10,32,32)
assert hasattr(arr2, 'chunks'), "zarr.chunks not available"
print(f"✅ Zarr {zarr.__version__}: shape={arr2.shape}, chunks={arr2.chunks}, dtype={arr2.dtype}")

# 2. LanceDB — 重点检查 list_tables() 返回类型
import lancedb
db = lancedb.connect(os.path.join(tmp, "testdb"))
db.create_table("t", [{"a": 1, "b": "x"}])
resp = db.list_tables()
assert hasattr(resp, 'tables'), f"list_tables() 返回 {type(resp)}，没有 .tables 属性"
assert "t" in resp.tables, "table 检查失败"
rows = db.open_table("t").search().where("a > 0").to_list()
assert len(rows) == 1
print(f"✅ LanceDB {lancedb.__version__}: list_tables().tables 类型正确")

# 3. Daft DataSource API
from daft.io.source import DataSource, DataSourceTask
from daft.io.pushdowns import Pushdowns
from daft.recordbatch import MicroPartition
from daft import DataType, Schema, Series
t = DataType.tensor(DataType.float32())
s = Series.from_numpy(np.random.rand(2,5,5).astype(np.float32), name="tensor")
print(f"✅ Daft: DataSource at daft.io.source, tensor type={t}, Series dtype={s.datatype()}")

# 4. MicroPartition.from_pydict with tensor
mp = MicroPartition.from_pydict({"id": ["a","b"], "tensor": [np.zeros((5,5), dtype=np.float32), np.ones((5,5), dtype=np.float32)]})
print(f"✅ MicroPartition.from_pydict with tensor: OK")

# 5. DataSource.read() 方法存在
assert hasattr(DataSource, 'read'), "DataSource.read() 不存在"
print(f"✅ DataSource.read() 存在")

# 6. PyTorch
import torch
t = torch.from_numpy(np.array(np.random.rand(3,3), dtype=np.float32, copy=True))
print(f"✅ PyTorch {torch.__version__}: tensor from numpy OK")

print("\n🎉 所有 API 验证通过，可以开始开发")
```

### Phase 1：Mock Storage + Index Layer

**关键点**：
- `generate_zarr_dataset()` 接受 `seed` 参数用于可重现的测试
- LanceDB `_table_exists()` 使用 `self._db.list_tables().tables` 而非 `self._db.table_names()`
- Ingest 后 **立即验证** `list_all()` 返回非空

### Phase 2：HyperZarrSource

**关键点**：
- Import path: `from daft.io.source import DataSource, DataSourceTask`
- 必须实现的抽象属性/方法: `name` (property), `schema` (property), `get_tasks(pushdowns) -> Iterator[DataSourceTask]`
- DataSourceTask 必须实现: `schema` (property), `get_micro_partitions() -> Iterator[MicroPartition]`
- 用 `MicroPartition.from_pydict()` 输出数据，numpy 数组会自动转为 tensor 列
- `DataSource.read()` 是内置方法，直接返回 lazy DataFrame，不需要 `daft.read_source()`

### Phase 3：Client API

**关键点**：
- `to_torch_dataloader()` 中使用 `np.array(t, copy=True)` 避免 read-only warning
- 考虑流式 DataLoader 替代全量 collect

### Phase 4：测试

**关键点**：
- 使用 **小数据集**：`shape=(10, 32, 32)`, `chunks=(5, 32, 32)`
- 过滤测试使用 **确定性条件**（如 `voltage >= 100`，因为生成范围是 100-300）
- benchmark 用 ~2MB 数据在 CI 中跑通即可，大规模 benchmark 单独做

---

## 五、依赖版本锁定建议

```toml
[project]
dependencies = [
    "zarr>=3.0,<4.0",
    "lancedb>=0.29,<0.30",  # list_tables() API 在 0.29 变更
    "getdaft>=0.6,<0.7",    # DataSource API 标记为 early/unstable
    "numpy>=2.0",
    "pyarrow>=17.0",
    "torch>=2.0",
]
```

三个库（LanceDB、Daft、Zarr）都处于快速迭代期，API 变更风险高。建议锁定 minor 版本范围。
