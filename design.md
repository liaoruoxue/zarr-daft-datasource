# HyperData 本机原型设计文档 (Local MVP)

## 1. 项目目标
在本地环境中构建一个最小可行性产品，验证以下核心假设：
1.  **存算分离模拟**：使用本地文件系统模拟 S3 兼容对象存储。
2.  **元数据管理**：使用 LanceDB 管理虚拟路径与物理路径映射。
3.  **高性能读取**：通过 Daft Custom DataSource 实现 Zarr 数据的**批量读取**、**谓词下推**和**Tensor 转换**。
4.  **AI Ready**：最终输出能直接被 PyTorch DataLoader 消费的数据流。

---

## 2. 系统模块设计

系统分为四个模块：**数据生成器 (Mock Storage)**、**元数据引擎 (Index Layer)**、**计算引擎 (Compute Layer)**、**用户接口 (Client API)**。

### 模块一：数据生成器 (Mock Storage)
*职责：模拟科学实验产生的原始数据，构建“物理层”。*

*   **功能设计**：
    *   生成 3D/4D 的随机 Numpy 数组（模拟电镜图像 stack）。
    *   将数组保存为 **Zarr** 格式（分块存储，例如 `(100, 1024, 1024)`）。
    *   生成对应的元数据文件（JSON），包含电压、样本ID、采集时间等。
    *   **目录结构模拟**：
        ```text
        ./data/raw/exp_2023_01/sample_a.zarr  <-- 物理数据
        ./data/raw/exp_2023_01/metadata.json  <-- 实验参数
        ```

### 模块二：元数据引擎 (Index Layer)
*职责：基于 LanceDB，实现“虚拟路径”与“物理路径”的解耦。*

*   **Schema 设计 (LanceDB)**：
    *   `uuid` (String): 唯一标识。
    *   `virtual_path` (String): 逻辑路径，如 `/experiment/mitochondria/set1`。
    *   `physical_uri` (String): 本地绝对路径，如 `/Users/name/data/raw/...`。
    *   `metadata` (Struct): 存储电压、操作员等信息。
    *   `vector` (Vector, Optional): 预留给图像 Embedding。
*   **功能设计**：
    *   **Ingest**: 扫描 `./data/raw`，提取元数据，写入 LanceDB。
    *   **Query**: 给定 SQL 过滤条件（如 `voltage > 200`），返回对应的 `physical_uri` 列表。

### 模块三：计算引擎 (Compute Layer - 核心)
*职责：基于 Daft 扩展 `DataSource`，实现高性能 Zarr 读取。*

这是本次开发的重中之重，类名为 `HyperZarrSource`。

#### 1. 初始化与 Schema 推断
*   **输入**：接收一组 Zarr 路径（来自 LanceDB 的查询结果）。
*   **逻辑**：读取 Zarr 的 `.zarray` 元数据，获取 `shape` 和 `dtype`。
*   **输出 Schema**：
    *   `id`: 样本 ID。
    *   `tensor`: 类型为 `daft.DataType.tensor`，形状对应 Zarr 的切片大小。

#### 2. 任务规划 (Plan Construction) & 谓词下推
*   **输入**：Daft 传递下来的 `Pushdowns` (包含 Filters, Columns, Limit)。
*   **逻辑**：
    *   **Pruning (剪枝)**：如果 Zarr 是按时间分块的（如 `0.0`, `1.0`），且用户过滤条件是 `time > 5`，则直接在生成任务阶段丢弃前 5 个 Chunk。
    *   **Smart Batching (智能分批)**：不要一个 Chunk 生成一个 Task。计算 Chunk 大小，将相邻的 N 个 Chunk 合并为一个 `ZarrReadTask`，目标是让每个 Task 读取约 100MB-500MB 数据，减少调度开销。

#### 3. 任务执行 (Task Execution)
*   **逻辑**：
    *   在 Worker 线程中打开 Zarr Store。
    *   并行读取分配给该 Task 的所有 Chunk。
    *   **Zero-Copy 转换**：将读取到的 Numpy Array 转换为 PyArrow 的 `FixedSizeListArray` 或 `TensorArray`（取决于 Daft 版本支持），避免 Python List 的序列化开销。

### 模块四：用户接口 (Client API)
*职责：封装底层复杂性，提供给科学家/算法工程师的 SDK。*

*   **类设计**：`HyperDataset`
*   **API**：
    *   `connect(db_path)`: 连接 LanceDB。
    *   `filter(expr)`: 查询 LanceDB，获取文件列表。
    *   `to_daft()`: 返回一个 Daft DataFrame（Lazy 模式）。
    *   `to_torch_dataloader(batch_size)`: 消费 Daft DataFrame，输出 Torch Tensor。

---

## 3. 数据流 (Data Flow)

1.  **查询阶段**：
    *   用户：`ds.filter("voltage > 200")`
    *   系统：LanceDB 检索，返回 100 个 Zarr 文件的物理路径。
2.  **规划阶段**：
    *   用户：`ds.to_daft()`
    *   系统：初始化 `HyperZarrSource`。Daft 引擎根据机器核数（如 M1 Max 10核），将 100 个文件切分为 10 个 Partition，每个 Partition 包含多个读取任务。
3.  **执行阶段**：
    *   用户：`df.collect()` 或 `df.show()`
    *   系统：Daft Worker 并行启动，调用 `ZarrReadTask`。
    *   优化：Worker 批量读取 Zarr Chunk -> 转 Arrow -> 存入内存。
4.  **消费阶段**：
    *   用户：`for batch in dataloader: ...`
    *   系统：Daft 将内存中的 Arrow 数据零拷贝转换为 Torch Tensor 喂给 GPU。

---

## 4. 测试验证计划

在开发完成后，你需要运行以下测试来验证是否达成目标：

### 测试 A：功能完备性
1.  **过滤测试**：在 Daft 层面对非索引列（如 Zarr 内部的时间维）进行过滤，验证 `HyperZarrSource` 是否正确跳过了无需读取的 Chunk（通过打印日志验证）。
2.  **类型测试**：验证输出的 DataFrame 列类型是否为 Tensor，且维度正确。

### 测试 B：性能基准 (Benchmark)
1.  **基线 (Baseline)**：使用原生 Python `for` 循环 + `zarr.load` 读取 10GB 数据，记录时间。
2.  **对比组 (HyperData)**：使用 `HyperZarrSource` 读取同样的 10GB 数据。
3.  **预期结果**：
    *   HyperData 应显著快于基线（得益于多核并行）。
    *   内存占用应保持稳定（得益于 Daft 的流式处理），而基线可能会 OOM。

### 测试 C：AI 集成
1.  编写一个简单的 PyTorch 训练循环（Mock Model）。
2.  验证数据加载速度（Data Loading Speed）是否能跑满 GPU（或者在本地跑满 CPU）。

---

## 5. 下一步行动

建议按照以下顺序实现：
1.  **Step 1**: 写脚本生成 Mock Zarr 数据和 LanceDB 索引。
2.  **Step 2**: 实现 `HyperZarrSource` 的基础读取逻辑（无优化）。
3.  **Step 3**: 重点攻克 **PyArrow Tensor 转换** 和 **Batching 逻辑**。
4.  **Step 4**: 封装 `HyperDataset` API 并进行 Benchmark。

---

## 6. 谓词下推：当前实现与未来增强

### 6.1 当前实现（单维度剪枝）

`HyperZarrSource` 通过 `dim_columns` 参数支持 **单维度** 的 chunk 级谓词下推。

*   **默认行为**：`dim_columns={0: "time"}` — 将 Zarr 的第 0 维视为时间轴，暴露为 `int64` 类型的 `time` 列。
*   **剪枝策略**：对每个 chunk `[start, stop)`，在 `start` 和 `stop-1` 两个边界值上评估过滤表达式。只要任一边界满足条件，就保留该 chunk（保守策略，确保不会误丢数据）。
*   **支持的操作符**：`>`, `<`, `>=`, `<=`, `==`, `between`（组合 `>=` 和 `<=`）。
*   **`==` 的已知局限**：仅在边界值上评估，如果目标值落在 chunk 内部（非边界），该 chunk 会被错误剪枝。对于点查询场景，应在上层额外处理。

**配置示例**：
```python
# 默认：dim 0 = time
source = HyperZarrSource(zarr_paths)

# 自定义：dim 0 = frame
source = HyperZarrSource(zarr_paths, dim_columns={0: "frame"})

# 自定义：dim 2 = z_depth（对于 4D 数据 (time, x, y, z)）
source = HyperZarrSource(zarr_paths, dim_columns={2: "z_depth"})
```

### 6.2 未来增强：多维度剪枝

当前 MVP 限制 `dim_columns` 只能包含一个条目。未来可扩展为多维度剪枝：

*   **目标**：支持 `dim_columns={0: "time", 3: "z_depth"}` 同时对多个维度做 chunk 剪枝。
*   **关键改动点**：
    1.  **Schema 扩展**：`dim_columns` 中的每个维度都生成一个 `int64` 列。
    2.  **`_plan_chunk_slices` 扩展**：从单维度切片改为多维度笛卡尔积（每个可剪枝维度的 chunk 组合）。`_ChunkSlice` 需要从 `(start, stop)` 扩展为 `dict[int, (start, stop)]`。
    3.  **`_prune_slices_by_filter` 扩展**：根据 `pushdowns.filter_required_column_names()` 判断涉及哪些维度列，对每个维度独立评估边界条件。
    4.  **`ZarrReadTask` 扩展**：构建多维 slicing（每个可剪枝维度使用 `slice(start, stop)`，其余维度 `slice(None)`）。
*   **复杂度考量**：多维度笛卡尔积可能导致 slice 数量爆炸（例如 100×100×100 chunks = 10^6 个 slice），需要引入更高效的索引结构或分层剪枝策略。
