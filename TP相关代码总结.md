# Mini-SGLang 中 Tensor Parallelism (TP) 相关代码总结

## 一、核心 TP 基础设施

### 1. `python/minisgl/distributed/` - TP 信息管理和通信

#### `info.py` - TP 信息管理
```python
class DistributedInfo:
    rank: int      # 当前进程的 TP rank (0 到 size-1)
    size: int      # TP 总进程数
    
    def is_primary(self) -> bool:  # 判断是否为 rank 0
```

**关键函数**：
- `set_tp_info(rank, size)`: 设置全局 TP 信息（在 Engine 初始化时调用）
- `get_tp_info()`: 获取 TP 信息（如果未设置会抛出异常）
- `try_get_tp_info()`: 尝试获取 TP 信息（未设置时返回 None）

#### `impl.py` - TP 通信实现
```python
class DistributedCommunicator:
    """统一的 TP 通信接口"""
    def all_reduce(x: torch.Tensor) -> torch.Tensor
    def all_gather(x: torch.Tensor) -> torch.Tensor
```

**两种实现**：
1. **TorchDistributedImpl**: 使用 `torch.distributed` 的 NCCL/Gloo 后端
2. **PyNCCLDistributedImpl**: 使用自定义的 PyNCCL 通信（更高效）

**关键函数**：
- `enable_pynccl_distributed(tp_info, tp_cpu_group, max_bytes)`: 启用 PyNCCL 通信
- `destroy_distributed()`: 清理通信资源

---

## 二、模型层的 TP 支持

### 2. `python/minisgl/layers/linear.py` - 并行线性层

#### Column Parallel（列并行）
- **LinearColParallelMerged**: 多个输出合并的列并行
  - 输入：`[batch, hidden_size]`
  - 输出：每个 rank 只计算部分输出维度
  - 用于：QKV projection, gate/up projection 等

- **LinearQKVMerged**: QKV 合并的列并行
  - 支持 GQA（Grouped Query Attention）
  - 根据 TP size 分割 KV heads

#### Row Parallel（行并行）
- **LinearRowParallel**: 行并行
  - 输入：每个 rank 只处理部分输入维度
  - 输出：通过 `all_reduce` 聚合所有 rank 的结果
  - 用于：output projection, down projection 等

- **LinearOProj**: Output projection 的行并行
  - 类似 LinearRowParallel，但专门用于 attention output

**关键点**：
- 所有并行层都通过 `get_tp_info()` 获取 TP 信息
- 使用 `divide_even()` 确保维度能被 TP size 整除
- Row parallel 层在 forward 时调用 `all_reduce` 聚合结果

### 3. `python/minisgl/layers/embedding.py` - 并行嵌入层

#### VocabParallelEmbedding
```python
class VocabParallelEmbedding:
    def __init__(self, num_embeddings, embedding_dim):
        # 将词汇表按 TP size 分割
        tp_info = get_tp_info()
        self.num_embeddings_tp = divide_up(num_embeddings, tp_info.size)
        start_idx = self.num_embeddings_tp * tp_info.rank
        # 每个 rank 只存储部分词汇表
        
    def forward(self, x):
        # 使用 kernel.indexing 处理跨 rank 的 token
        # 最后通过 all_reduce 聚合结果
        return self._comm.all_reduce(y) if self.tp_size > 1 else y
```

**关键点**：
- 词汇表按 rank 分割（每个 rank 存储 `vocab_size / tp_size` 个 token）
- 使用 `minisgl.kernel.indexing` 处理可能跨 rank 的 token
- 输出通过 `all_reduce` 聚合

#### ParallelLMHead
```python
class ParallelLMHead(VocabParallelEmbedding):
    def forward(self, x):
        # 计算 logits（每个 rank 只计算部分词汇）
        logits = F.linear(x, module.weight, self.bias)
        # 通过 all_gather 收集所有 rank 的 logits
        if self.tp_size > 1:
            output_tensor = self._comm.all_gather(logits)
        return output_tensor[:, :self.num_embeddings]
```

**关键点**：
- 继承自 VocabParallelEmbedding，词汇表分割逻辑相同
- 输出时使用 `all_gather`（不是 `all_reduce`）收集所有 rank 的 logits
- 支持 weight tying（与 embedding 共享权重）

### 4. `python/minisgl/layers/attention.py` - Attention 层的 TP 支持

```python
class AttentionLayer:
    def __init__(self, num_qo_heads, num_kv_heads, head_dim, ...):
        tp_size = get_tp_info().size
        # 将 heads 按 TP size 分割
        self.num_qo_heads = divide_even(num_qo_heads, tp_size)
        self.num_kv_heads = divide_even(num_kv_heads, tp_size)
```

**关键点**：
- Q/K/V heads 按 TP size 分割
- 每个 rank 只计算部分 heads
- Attention 计算本身不需要通信（FlashAttention 内部处理）

---

## 三、KV Cache 的 TP 支持

### 5. `python/minisgl/kvcache/mha_pool.py` - KV Cache 初始化

```python
class MHAKVCache:
    def __init__(self, num_kv_heads, ...):
        tp_info = get_tp_info()
        # KV heads 按 TP size 分割
        local_kv_heads = divide_even(num_kv_heads, tp_info.size)
        # 每个 rank 只存储部分 KV heads 的 cache
        kv_buffer = torch.empty(..., local_kv_heads, ...)
```

**关键点**：
- KV cache 的 heads 维度按 TP size 分割
- 每个 rank 只存储 `num_kv_heads / tp_size` 个 heads 的 cache
- 减少每个 rank 的内存占用

---

## 四、Engine 和 Scheduler 的 TP 支持

### 6. `python/minisgl/engine/engine.py` - Engine 初始化

```python
class Engine:
    def __init__(self, config: EngineConfig):
        # 设置 TP 信息
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        
        # 根据 TP rank 设置 CUDA 设备
        self.device = torch.device(f"cuda:{config.tp_info.rank}")
        
        # 初始化分布式通信
        self.tp_cpu_group = self._init_communication(config)
        
        # 计算 KV cache 页数时考虑 TP
        local_kv_heads = divide_even(
            self.model_config.num_kv_heads, 
            config.tp_info.size
        )
```

**关键函数**：
- `_init_communication()`: 初始化 `torch.distributed` 进程组
  - 如果 `use_pynccl=True`，使用 Gloo 后端 + PyNCCL
  - 否则使用 NCCL 后端
- `_sync_get_memory()`: 同步所有 TP ranks 的显存信息

### 7. `python/minisgl/scheduler/scheduler.py` - Scheduler 的 TP 支持

```python
class Scheduler:
    def __init__(self, config: SchedulerConfig):
        self.engine = Engine(config)
        self.tp_info = config.tp_info
        # 初始化 I/O mixin（处理 rank 0 的消息接收/发送）
        super().__init__(config, self.engine.tp_cpu_group)
```

**关键点**：
- Scheduler 保存 `tp_info` 用于判断是否为 primary rank
- 使用 `logger.info_rank0()` 等函数只在 rank 0 打印日志

### 8. `python/minisgl/scheduler/io.py` - 多 Rank 消息处理

```python
class SchedulerIOMixin:
    def __init__(self, config, tp_cpu_group):
        tp_info = config.tp_info
        
        # 只有 rank 0 接收来自 tokenizer 的消息
        if tp_info.is_primary():
            self._recv_from_tokenizer = ZmqPullQueue(...)
            self._send_into_tokenizer = ZmqPushQueue(...)
        
        # 多 rank 时，rank 0 广播消息给其他 ranks
        if tp_info.size > 1:
            if tp_info.is_primary():
                self._send_into_ranks = ZmqPubQueue(...)
            else:
                self._recv_from_ranks = ZmqSubQueue(...)
```

**关键点**：
- **Rank 0**：接收 tokenizer 消息，广播给其他 ranks
- **其他 Ranks**：从 rank 0 接收广播消息
- 使用 ZMQ pub/sub 模式进行 rank 间通信

---

## 五、权重加载的 TP 支持

### 9. `python/minisgl/models/weight.py` - 权重分片

```python
def _shard_state_dict(state_dict):
    """将 HuggingFace 权重按 TP 分片"""
    tp_info = get_tp_info()
    r = tp_info.rank
    n = tp_info.size
    
    # Column parallel 层：按 dim=0 分片
    SPLIT_DIM_0_LIST = [".q_proj", ".k_proj", ".v_proj", 
                        ".gate_proj", ".up_proj"]
    # Row parallel 层：按 dim=1 分片
    SPLIT_DIM_1_LIST = [".o_proj", ".down_proj"]
    
    # Embedding/LMHead：按词汇表分片
    if "lm_head" or "embed_tokens":
        vocab_start_idx = r * num_embeddings_per_partition
        vocab_end_idx = min((r + 1) * num_embeddings_per_partition, ...)
        shard_state_dict[key] = value[vocab_start_idx:vocab_end_idx, :]
```

**关键点**：
- Column parallel 层：按输出维度（dim=0）分片
- Row parallel 层：按输入维度（dim=1）分片
- Embedding/LMHead：按词汇表索引分片
- 每个 rank 只加载自己需要的权重分片

---

## 六、服务器启动的 TP 支持

### 10. `python/minisgl/server/launch.py` - 多进程启动

```python
def launch_server():
    world_size = server_args.tp_info.size
    
    # 为每个 TP rank 启动一个 Scheduler 进程
    for i in range(world_size):
        new_args = replace(
            server_args,
            tp_info=DistributedInfo(i, world_size),
        )
        mp.Process(
            target=_run_scheduler,
            args=(new_args, ack_queue),
            name=f"minisgl-TP{i}-scheduler",
        ).start()
```

**关键点**：
- 每个 GPU 对应一个独立的 Scheduler 进程
- 每个进程有独立的 `DistributedInfo(rank=i, size=world_size)`
- 进程间通过 NCCL/PyNCCL 进行通信

### 11. `python/minisgl/server/args.py` - TP 参数解析

```python
parser.add_argument(
    "--tensor-parallel-size",
    "--tp-size",
    type=int,
    default=1,
    help="The tensor parallelism size.",
)

# 转换为 DistributedInfo
kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])
```

---

## 七、Attention Backend 的 TP 支持

### 12. `python/minisgl/attention/fi.py` - FlashInfer 的 TP 支持

```python
class FlashInferBackend:
    def forward(self, q, k, v, layer_id, batch):
        tp_size = get_tp_info().size
        # FlashInfer 内部处理 TP（如果支持）
```

### 13. `python/minisgl/attention/fa.py` - FlashAttention 的 TP 支持

- FlashAttention 的 TP 支持主要在 kernel 层面
- 每个 rank 计算部分 heads，不需要额外的通信

---

## 八、工具函数

### 14. `python/minisgl/utils/logger.py` - TP-aware 日志

```python
def init_logger(..., use_tp_rank=True):
    # 在日志中添加 rank 信息
    if tp_info is not None:
        real_suffix = f"{suffix}|core|rank={tp_info.rank}"
    
    # 只在 rank 0 打印的函数
    def info_rank0(msg, ...):
        if tp_info.is_primary():
            logger.info(msg, ...)
```

### 15. `python/minisgl/utils/` - 其他工具

- `divide_even(n, tp_size)`: 确保 n 能被 tp_size 整除并返回商
- `divide_up(n, tp_size)`: 向上取整除法（用于词汇表分片）

---

## 九、TP 通信流程总结

### 前向传播中的通信点：

1. **Embedding 层**：
   - 输入：token ids（可能跨 rank）
   - 输出：通过 `all_reduce` 聚合 embedding

2. **Attention QKV Projection**：
   - Column parallel：每个 rank 计算部分 heads
   - 无需通信

3. **Attention 计算**：
   - FlashAttention 内部处理 TP
   - 无需额外通信

4. **Attention Output Projection**：
   - Row parallel：通过 `all_reduce` 聚合结果

5. **MLP Gate/Up Projection**：
   - Column parallel：每个 rank 计算部分输出
   - 无需通信

6. **MLP Down Projection**：
   - Row parallel：通过 `all_reduce` 聚合结果

7. **LM Head**：
   - 每个 rank 计算部分词汇的 logits
   - 通过 `all_gather` 收集所有 logits

### 消息传递流程（多 Rank）：

1. **Rank 0** 接收来自 tokenizer 的 `UserMsg`
2. **Rank 0** 通过 ZMQ pub/sub 广播给其他 ranks
3. **所有 Ranks** 并行处理请求
4. **Rank 0** 收集结果并发送给 detokenizer

---

## 十、关键设计要点

1. **统一接口**：通过 `DistributedCommunicator` 统一 `all_reduce` 和 `all_gather`
2. **灵活后端**：支持 PyTorch NCCL 和自定义 PyNCCL
3. **自动分片**：权重加载时自动按 TP size 分片
4. **内存优化**：KV cache、权重、embedding 都按 TP 分片，减少单 rank 内存
5. **通信优化**：只在必要时通信（row parallel 的 all_reduce，LM head 的 all_gather）

---

## 十一、相关文件清单

### 核心 TP 基础设施：
- `python/minisgl/distributed/info.py` - TP 信息管理
- `python/minisgl/distributed/impl.py` - TP 通信实现
- `python/minisgl/distributed/__init__.py` - 导出接口

### 模型层 TP 支持：
- `python/minisgl/layers/linear.py` - 并行线性层
- `python/minisgl/layers/embedding.py` - 并行嵌入层
- `python/minisgl/layers/attention.py` - Attention 层 TP 支持

### 系统层 TP 支持：
- `python/minisgl/engine/engine.py` - Engine 初始化
- `python/minisgl/scheduler/scheduler.py` - Scheduler TP 支持
- `python/minisgl/scheduler/io.py` - 多 Rank 消息处理
- `python/minisgl/server/launch.py` - 多进程启动
- `python/minisgl/server/args.py` - TP 参数解析

### KV Cache 和权重：
- `python/minisgl/kvcache/mha_pool.py` - KV Cache TP 支持
- `python/minisgl/models/weight.py` - 权重分片

### 工具函数：
- `python/minisgl/utils/logger.py` - TP-aware 日志
- `python/minisgl/utils/` - 其他工具函数（divide_even, divide_up 等）
