# Mini-SGLang CUDA Graph 实现详细解读

## 概述

CUDA Graph 用于捕获和重放 decode 阶段的计算图，减少 GPU kernel 启动开销，提高 decode 吞吐量。主要涉及 `engine/graph.py`、`attention/fa.py`、`attention/fi.py`、`attention/base.py` 等文件。

## 核心类与接口

### 1. BaseCaptureData (attention/utils.py)

定义 CUDA Graph 捕获所需的内存结构：

```python
@dataclass
class BaseCaptureData:
    input_ids: torch.Tensor     # [batch_size] - 输入 token IDs
    seq_lens: torch.Tensor      # [batch_size] - cache 序列长度
    positions: torch.Tensor     # [batch_size] - RoPE 位置编码
    cu_seqlens_k: torch.Tensor  # [batch_size+1] - K 的前缀和
    cu_seqlens_q: torch.Tensor  # [batch_size+1] - Q 的前缀和
    page_table: torch.Tensor    # [batch_size, max_seq_len] - 页索引
    out_loc: torch.Tensor       # [batch_size] - KV 输出位置

    @classmethod
    def create(cls, max_bs: int, max_seq_len: int, device: torch.device):
        # 创建预分配的 tensor
        return cls(
            input_ids=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            seq_lens=torch.ones((max_bs,), dtype=torch.int32, device=device),
            positions=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            cu_seqlens_k=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            page_table=torch.zeros((max_bs, max_seq_len), dtype=torch.int32, device=device),
            out_loc=torch.zeros((max_bs,), dtype=torch.int32, device=device),
        )
```

### 2. BaseAttnBackend (attention/base.py)

定义 attention backend 的接口，包括 graph 相关方法：

```python
class BaseAttnBackend(ABC):
    @abstractmethod
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None: ...

    @abstractmethod
    def prepare_for_capture(self, batch: Batch) -> None: ...

    @abstractmethod
    def prepare_for_replay(self, batch: Batch) -> None: ...
```

### 3. GraphRunner (engine/graph.py)

CUDA Graph 的核心管理类。

#### 初始化
```python
def __init__(self, stream, device, model, attn_backend,
             cuda_graph_bs, cuda_graph_max_bs, free_memory,
             max_seq_len, vocab_size, dummy_req):
    # 计算支持的 batch size 列表
    cuda_graph_bs = _determine_cuda_graph_bs(cuda_graph_bs, cuda_graph_max_bs, free_memory)
    self.graph_bs_list = sorted(cuda_graph_bs)
    self.max_graph_bs = max(cuda_graph_bs)

    # 捕获所有 batch size 的 graph
    self.graph_map = self._capture_graphs(max_seq_len, vocab_size, model)
```

#### 批次大小计算 (_determine_cuda_graph_bs)

```python
def _determine_cuda_graph_bs(cuda_graph_bs, cuda_graph_max_bs, free_memory):
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        cuda_graph_max_bs = 256 if free_memory_gb > 80 else 160  # H200 vs 其他

    if cuda_graph_max_bs < 1:
        return []

    # 返回 [1, 2, 4, 8, 16, 24, ..., cuda_graph_max_bs]
    return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
```

#### Graph 捕获 (_capture_graphs)

```python
def _capture_graphs(self, max_seq_len, vocab_size, model):
    graph_map = {}
    if self.max_graph_bs == 0:
        return graph_map

    # 预分配 logits 缓冲
    self.logits = torch.empty((self.max_graph_bs, vocab_size), dtype=torch.float32, device=self.device)

    # 初始化 attention backend 的 graph 捕获
    self.attn_backend.init_capture_graph(max_seq_len, self.graph_bs_list)

    # 为每个 batch size 捕获 graph
    for bs in sorted(self.graph_bs_list, reverse=True):  # 从大到小捕获
        graph = torch.cuda.CUDAGraph()

        # 创建 dummy batch
        batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")

        # 设置捕获模式
        self.attn_backend.prepare_for_capture(batch)

        with get_global_ctx().forward_batch(batch):
            # 先运行一次确保内存分配
            self.logits[:bs] = model.forward()

            # 捕获 graph
            with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                self.logits[:bs] = model.forward()

        graph_map[bs] = graph
        if pool is None:
            pool = graph.pool()  # 重用内存池

    return graph_map
```

#### Graph 重放 (replay)

```python
def replay(self, batch: Batch) -> torch.Tensor:
    assert self.can_use_cuda_graph(batch)
    g = self.graph_map[batch.padded_size]
    self.attn_backend.prepare_for_replay(batch)  # 拷贝实际数据到预分配缓冲
    g.replay()  # 重放 graph
    return self.logits[:batch.size]
```

#### 判断是否可使用 Graph (can_use_cuda_graph)

```python
def can_use_cuda_graph(self, batch: Batch) -> bool:
    return batch.is_decode and batch.size <= self.max_graph_bs
```

#### Batch Padding (pad_batch)

```python
def pad_batch(self, batch: Batch) -> int:
    if self.can_use_cuda_graph(batch):
        # 选择第一个 >= 当前 batch size 的支持大小
        padded_size = next(bs for bs in self.graph_bs_list if bs >= batch.size)
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)
        return padded_size - batch.size
    else:
        return 0  # 不需要 padding
```

## Attention Backend 的 Graph 支持

### 1. FlashAttention Backend (fa.py)

#### init_capture_graph
```python
def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
    assert self.capture is None
    max_bs = max(bs_list)
    # 创建预分配的捕获数据
    capture = FACaptureData.create(max_bs, max_seq_len, self.kvcache.device)
    self.max_graph_bs = max_bs
    self.capture = capture
    self.capture_bs = sorted(bs_list)
```

#### prepare_for_capture
```python
def prepare_for_capture(self, batch: Batch) -> None:
    assert (bs := batch.size) in self.capture_bs and self.capture
    capture = self.capture

    # 使用预分配的缓冲创建 metadata
    metadata = FAMetadata(
        cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
        cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],  # decode 时固定为 [0,1,2,...,bs]
        positions=capture.positions[:bs],
        cache_seqlens=capture.seq_lens[:bs],
        max_seqlen_k=capture.page_table.size(1),
        max_seqlen_q=1,  # decode only
        page_table=capture.page_table[:bs, :],
    )
    batch.attn_metadata = metadata
    batch.input_ids = capture.input_ids[:bs]
    batch.out_loc = capture.out_loc[:bs]
```

#### prepare_for_replay
```python
def prepare_for_replay(self, batch: Batch) -> None:
    metadata, bs = batch.attn_metadata, batch.padded_size
    assert isinstance(metadata, FAMetadata)
    assert self.capture is not None and bs in self.capture_bs

    # 将实际数据拷贝到预分配缓冲
    self.capture.input_ids[:bs].copy_(batch.input_ids)
    self.capture.out_loc[:bs].copy_(batch.out_loc)
    self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
    self.capture.positions[:bs].copy_(metadata.positions)
    self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
    self.capture.page_table[:bs, : metadata.max_seqlen_k].copy_(metadata.page_table)
```

### 2. FlashInfer Backend (fi.py)

类似 FlashAttention，但使用 FlashInfer 特定的 graph wrapper：

```python
def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
    from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper

    for bs in bs_list:
        self.graph_wrappers[bs] = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            ...,  # FlashInfer 特定的参数
        )
```

## Engine 中的集成

### Engine 初始化 (engine/engine.py)

```python
self.graph_runner = GraphRunner(
    stream=self.stream,
    device=self.device,
    model=self.model,
    attn_backend=self.attn_backend,
    cuda_graph_bs=config.cuda_graph_bs,
    cuda_graph_max_bs=config.cuda_graph_max_bs,
    free_memory=init_free_memory,
    max_seq_len=self.max_seq_len,
    vocab_size=self.model_config.vocab_size,
    dummy_req=self.dummy_req,
)
```

### Forward 调用 (engine/engine.py)

```python
def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
    with self.ctx.forward_batch(batch):
        if self.graph_runner.can_use_cuda_graph(batch):
            logits = self.graph_runner.replay(batch)  # 使用 graph
        else:
            logits = self.model.forward()  # 普通前向

    # 其余采样逻辑...
```

## 配置参数

### ServerArgs (server/args.py)

```python
parser.add_argument(
    "--cuda-graph-max-bs",
    "--graph",
    type=int,
    default=ServerArgs.cuda_graph_max_bs,
    help="The maximum batch size for CUDA graph capture. None means auto-tuning based on the GPU memory.",
)

# Shell 模式强制 batch size = 1
if run_shell:
    kwargs["cuda_graph_max_bs"] = 1
    kwargs["max_running_req"] = 1
```

### EngineConfig (engine/config.py)

```python
@dataclass(frozen=True)
class EngineConfig:
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
```

## 关键优势

1. **减少启动开销**：预捕获的 graph 避免重复 kernel launch
2. **提高吞吐**：decode 阶段 latency 大幅降低
3. **内存效率**：重用预分配的内存缓冲
4. **灵活性**：支持多个 batch size，可根据显存情况自动调整

## 实现细节

### Graph 捕获时机
- 在 Engine 初始化后，Scheduler 首次运行前捕获
- 从大到小捕获 batch size，避免内存碎片

### 数据拷贝开销
- `prepare_for_replay` 需要拷贝实际数据到预分配缓冲
- 对于小 batch size，这个开销可能超过收益
- 因此主要用于较大的 batch size

### 内存管理
- 使用 `torch.cuda.graph(graph, pool=pool)` 共享内存池
- 预分配最大 batch size 的 logits 缓冲
- 每个 batch size 有独立的 graph 和内存布局

### 兼容性
- 如果显存不足，会禁用 graph (`cuda_graph_max_bs < 1`)
- 如果 batch size 不支持，会 fallback 到普通前向
- Shell 模式强制小 batch size

## 性能考虑

1. **何时使用 Graph**：
   - 仅限 decode 阶段（batch size 和序列长度相对稳定）
   - Prefill 阶段因长度变化大而不适用

2. **Batch Size 选择**：
   - 自动根据显存大小选择最大 batch size
   - 支持 [1,2,4,8,16,...] 等常见 batch size

3. **内存开销**：
   - 预分配最大 batch size 的缓冲
   - 多个 graph 实例占用显存
   - 需要权衡与吞吐收益

## 相关文件清单

### 核心实现：
- `python/minisgl/engine/graph.py`：GraphRunner 主逻辑
- `python/minisgl/attention/base.py`：BaseAttnBackend 接口
- `python/minisgl/attention/fa.py`：FlashAttention Graph 支持
- `python/minisgl/attention/fi.py`：FlashInfer Graph 支持
- `python/minisgl/attention/utils.py`：BaseCaptureData 和辅助函数

### 集成点：
- `python/minisgl/engine/engine.py`：Engine 初始化与 forward 调用
- `python/minisgl/server/args.py`：参数解析与 shell 模式限制
- `python/minisgl/engine/config.py`：配置定义

CUDA Graph 实现体现了 Mini-SGLang 对 decode 性能优化的深入思考，通过预捕获和重放技术显著降低了延迟，是现代 LLM 推理引擎的重要特性。