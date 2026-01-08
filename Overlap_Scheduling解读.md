# Mini-SGLang Overlap Scheduling 实现详细解读

## 一、概述

**Overlap Scheduling（重叠调度）** 是 Mini-SGLang 的核心性能优化技术之一，灵感来自 [NanoFlow](https://arxiv.org/abs/2408.12757) 论文。它通过在 GPU 计算当前 batch 的同时，在 CPU 上处理上一个 batch 的结果，从而**隐藏 CPU 调度开销，提高 GPU 利用率**。

## 二、核心思想

### 2.1 问题背景

在传统的顺序调度中：
```
时间线：
CPU: [准备batch1] [等待GPU] [处理结果1] [准备batch2] [等待GPU] [处理结果2] ...
GPU:              [计算batch1]              [计算batch2]              ...
```

可以看到 CPU 在等待 GPU 时处于空闲状态，GPU 在等待 CPU 准备下一个 batch 时也可能空闲。

### 2.2 Overlap Scheduling 解决方案

```
时间线（重叠）：
CPU: [准备batch1] [处理结果1] [准备batch2] [处理结果2] [准备batch3] ...
GPU:              [计算batch1]              [计算batch2]              ...
```

通过重叠：
- GPU 计算 batch1 时，CPU 同时处理 batch0 的结果
- GPU 计算 batch2 时，CPU 同时处理 batch1 的结果
- 最大化 CPU 和 GPU 的并行度

## 三、实现架构

### 3.1 双 CUDA Stream 设计

```52:56:python/minisgl/scheduler/scheduler.py
# use another stream to overlap metadata processing with computation
self.device = self.engine.device
self.stream = torch.cuda.Stream(device=self.device)
self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
torch.cuda.set_stream(self.stream)
```

**关键点**：
- **`self.stream`**：Scheduler 的元数据处理 stream（用于 CPU 侧的 GPU 操作）
- **`self.engine.stream`**：Engine 的计算 stream（用于模型前向传播）
- **`self.engine_stream_ctx`**：上下文管理器，用于切换到 engine stream

**为什么需要两个 stream**：
- Scheduler stream：处理元数据（如 token_pool 的读写、page_table 更新）
- Engine stream：执行模型前向传播
- 两个 stream 可以并行执行，提高 GPU 利用率

### 3.2 ForwardData 数据结构

```33:41:python/minisgl/scheduler/scheduler.py
# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    load_indices: torch.Tensor
    write_indices: torch.Tensor

ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"
```

**作用**：
- `ForwardInput`：保存一次前向传播的输入（batch、采样参数、索引等）
- `ForwardOutput`：保存一次前向传播的输出（生成的 token、CPU 拷贝事件等）
- `ForwardData`：将输入和输出打包，便于在循环中传递

**为什么需要缓存这些数据**：
- 避免在 `_process_last_data` 时重新计算索引（避免 IMA - Invalid Memory Access）
- 确保处理上一批结果时，数据仍然有效

## 四、核心实现：overlap_loop

### 4.1 完整代码

```232:255:python/minisgl/scheduler/scheduler.py
def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
    """
    The main loop of overlapping scheduling and execution.

    It will overlap the execution of current batch and processing of last batch's results,
    which can effectively hide CPU latency and improve GPU utilization.
    """
    blocking = not (
        last_data  # don't block if we have a batch to be processed
        or self.prefill_manager.runnable
        or self.decode_manager.runnable
    )
    for msg in self.receive_msg(blocking=blocking):
        self._process_one_msg(msg)

    forward_input = self._schedule_next_batch()
    ongoing_data = None
    if forward_input is not None:
        with self.engine_stream_ctx:  # run the batch in the engine's stream
            self.engine.stream.wait_stream(self.stream)
            ongoing_data = (forward_input, self._forward(forward_input))

    self._process_last_data(last_data, ongoing_data)
    return ongoing_data
```

### 4.2 逐步解析

#### 步骤 1：非阻塞消息接收

```python
blocking = not (
    last_data  # don't block if we have a batch to be processed
    or self.prefill_manager.runnable
    or self.decode_manager.runnable
)
for msg in self.receive_msg(blocking=blocking):
    self._process_one_msg(msg)
```

**逻辑**：
- 如果有 `last_data`（上一批结果待处理）或可运行的请求，**不阻塞**等待消息
- 否则**阻塞**等待新消息
- 处理所有收到的消息（添加新请求到 PrefillManager）

**目的**：避免在 GPU 忙碌时阻塞 CPU

#### 步骤 2：调度下一个 batch

```python
forward_input = self._schedule_next_batch()
```

**作用**：
- 从 PrefillManager 或 DecodeManager 获取下一个 batch
- 准备 batch（分配 KV cache、准备索引、metadata 等）
- 返回 `ForwardInput` 或 `None`

#### 步骤 3：执行当前 batch（在 Engine stream）

```python
ongoing_data = None
if forward_input is not None:
    with self.engine_stream_ctx:  # run the batch in the engine's stream
        self.engine.stream.wait_stream(self.stream)
        ongoing_data = (forward_input, self._forward(forward_input))
```

**关键点**：

1. **`with self.engine_stream_ctx`**：
   - 切换到 Engine 的计算 stream
   - 确保所有操作在正确的 stream 上执行

2. **`self.engine.stream.wait_stream(self.stream)`**：
   - Engine stream **等待** Scheduler stream 完成
   - 确保元数据处理（如 token_pool 写入）完成后再开始计算
   - 避免数据竞争

3. **`self._forward(forward_input)`**：
   - 执行一次完整的前向传播
   - 返回 `ForwardOutput`（包含生成的 token 和 CPU 拷贝事件）

4. **`ongoing_data`**：
   - 保存当前 batch 的输入和输出
   - 将在下一轮循环中作为 `last_data` 处理

#### 步骤 4：处理上一批结果（CPU 操作）

```python
self._process_last_data(last_data, ongoing_data)
return ongoing_data
```

**作用**：
- 处理 `last_data`（上一批的结果）
- 同时考虑 `ongoing_data`（当前 batch，避免重复释放资源）
- 返回 `ongoing_data` 供下一轮使用

### 4.3 主循环

```270:281:python/minisgl/scheduler/scheduler.py
@torch.inference_mode()
def run_forever(self) -> NoReturn:
    if ENV.DISABLE_OVERLAP_SCHEDULING:
        with self.engine_stream_ctx:
            self.engine.stream.wait_stream(self.stream)
            while True:
                self.normal_loop()
    else:
        assert torch.cuda.current_stream() == self.stream
        data = None
        while True:
            data = self.overlap_loop(data)
```

**关键点**：
- 默认启用 Overlap Scheduling
- 可以通过环境变量 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 禁用
- `data` 在循环中传递，实现批次间的重叠

## 五、_process_last_data 详解

### 5.1 完整代码

```75:115:python/minisgl/scheduler/scheduler.py
def _process_last_data(
    self, last_data: ForwardData | None, ongoing_data: ForwardData | None
) -> None:
    if last_data is None:
        return
    batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
    # wait for the copy to complete
    copy_done.synchronize()
    reply: List[DetokenizeMsg] = []

    for i, req in enumerate(batch.reqs):
        if req in self.finished_reqs or isinstance(req, ChunkedReq):
            continue

        next_token_id = next_tokens_cpu[i]
        req.append_host(next_token_id.unsqueeze(0))
        next_token = int(next_token_id.item())
        finished = not req.can_decode()
        if not req.sampling_params.ignore_eos:
            finished |= next_token == self.eos_token_id
        reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

        # free resources if the req is finished and not ongoing
        if finished:
            self.finished_reqs.add(req)
            self.decode_manager.remove_req(req)
            logger.debug_rank0("Request %s is finished", req)

    # free resources for finished but not ongoing reqs
    ongoing_reqs = ongoing_data[0].batch.reqs if ongoing_data else []
    for req in self.finished_reqs.difference(ongoing_reqs):
        self.table_manager.free(req.table_idx)
        self.cache_manager.free_and_cache_finished_req(
            req.cache_handle,
            req.input_ids[: req.cached_len],
            self.page_table[req.table_idx, : req.cached_len],
        )

    # keep only ongoing reqs in the finished set
    self.finished_reqs.intersection_update(ongoing_reqs)
    self.send_result(reply)
```

### 5.2 逐步解析

#### 步骤 1：等待 GPU→CPU 拷贝完成

```python
if last_data is None:
    return
batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
copy_done.synchronize()
```

**关键点**：
- `copy_done` 是 `torch.cuda.Event`，记录在 `Engine.forward_batch` 中
- `synchronize()` 确保 GPU→CPU 的异步拷贝完成
- 这是**唯一需要同步的点**，其他操作都是异步的

#### 步骤 2：处理每个请求的结果

```python
for i, req in enumerate(batch.reqs):
    if req in self.finished_reqs or isinstance(req, ChunkedReq):
        continue

    next_token_id = next_tokens_cpu[i]
    req.append_host(next_token_id.unsqueeze(0))  # 追加到 CPU 端的 input_ids
    next_token = int(next_token_id.item())
    finished = not req.can_decode()
    if not req.sampling_params.ignore_eos:
        finished |= next_token == self.eos_token_id
    reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

    if finished:
        self.finished_reqs.add(req)
        self.decode_manager.remove_req(req)
```

**作用**：
- 从 CPU tensor 中提取生成的 token
- 更新请求状态（追加 token、判断是否完成）
- 生成 `DetokenizeMsg` 发送给 detokenizer
- 标记已完成的请求

#### 步骤 3：释放资源（避免与 ongoing batch 冲突）

```python
ongoing_reqs = ongoing_data[0].batch.reqs if ongoing_data else []
for req in self.finished_reqs.difference(ongoing_reqs):
    self.table_manager.free(req.table_idx)
    self.cache_manager.free_and_cache_finished_req(
        req.cache_handle,
        req.input_ids[: req.cached_len],
        self.page_table[req.table_idx, : req.cached_len],
    )
```

**关键点**：
- **只释放不在 `ongoing_data` 中的请求**
- 避免释放当前正在计算的请求的资源
- 释放 table slot 和 KV cache 页面
- 将完成的请求前缀写入 Radix Cache（供后续请求复用）

#### 步骤 4：清理和维护状态

```python
self.finished_reqs.intersection_update(ongoing_reqs)
self.send_result(reply)
```

**作用**：
- 只保留仍在 ongoing batch 中的 finished 请求
- 发送结果给 detokenizer

## 六、_forward 详解

### 6.1 完整代码

```219:225:python/minisgl/scheduler/scheduler.py
def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
    self._load_token_ids(forward_input)
    batch, sample_args = forward_input.batch, forward_input.sample_args
    forward_output = self.engine.forward_batch(batch, sample_args)
    self._write_token_ids(forward_input, forward_output)
    self.decode_manager.filter_reqs(forward_input.batch.reqs)
    return forward_output
```

### 6.2 Engine.forward_batch 中的异步拷贝

```188:203:python/minisgl/engine/engine.py
def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
    assert torch.cuda.current_stream() == self.stream
    with self.ctx.forward_batch(batch):
        if self.graph_runner.can_use_cuda_graph(batch):
            logits = self.graph_runner.replay(batch)
        else:
            logits = self.model.forward()

    for req in batch.reqs:
        req.complete_one()

    next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
    next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
    copy_done_event = torch.cuda.Event()
    copy_done_event.record()
    return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)
```

**关键点**：
- `to("cpu", non_blocking=True)`：**异步拷贝** GPU→CPU
- `copy_done_event.record()`：记录拷贝完成的事件
- 返回 `ForwardOutput` 包含事件，供后续同步使用

## 七、时间线示例

### 7.1 第一轮循环（初始化）

```
时间线：
CPU: [接收消息] [调度batch0] [准备batch0] [等待GPU] ...
GPU:                          [计算batch0] [拷贝到CPU] ...
```

- `last_data = None`（没有上一批）
- `ongoing_data = (batch0_input, batch0_output)`
- CPU 等待 GPU 完成（但此时可以处理消息）

### 7.2 第二轮循环（开始重叠）

```
时间线：
CPU: [处理batch0结果] [调度batch1] [准备batch1] [等待GPU] ...
GPU:                  [计算batch1] [拷贝到CPU] ...
```

- `last_data = batch0_data`（上一批）
- CPU **同时**处理 batch0 结果和准备 batch1
- GPU 计算 batch1
- **开始重叠！**

### 7.3 第三轮循环（完全重叠）

```
时间线：
CPU: [处理batch1结果] [调度batch2] [准备batch2] ...
GPU:                  [计算batch2] ...
```

- `last_data = batch1_data`
- CPU 处理 batch1 结果（CPU 操作）
- GPU 计算 batch2（GPU 操作）
- **完全并行！**

## 八、关键优化点

### 8.1 Stream 同步策略

```python
self.engine.stream.wait_stream(self.stream)
```

**作用**：
- 确保元数据处理完成后再开始计算
- 避免数据竞争
- 最小化同步开销（只在必要时同步）

### 8.2 异步 CPU 拷贝

```python
next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
copy_done_event = torch.cuda.Event()
copy_done_event.record()
```

**优势**：
- GPU 计算和 CPU 拷贝可以并行
- 只在 `_process_last_data` 时同步一次
- 最大化 GPU 利用率

### 8.3 资源释放的时机

```python
ongoing_reqs = ongoing_data[0].batch.reqs if ongoing_data else []
for req in self.finished_reqs.difference(ongoing_reqs):
    # 只释放不在 ongoing batch 中的请求
```

**目的**：
- 避免释放正在使用的资源
- 确保数据一致性
- 安全地并发处理

## 九、与 Normal Loop 的对比

### 9.1 Normal Loop（顺序执行）

```257:268:python/minisgl/scheduler/scheduler.py
def normal_loop(self) -> None:
    blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
    for msg in self.receive_msg(blocking=blocking):
        self._process_one_msg(msg)

    forward_input = self._schedule_next_batch()
    ongoing_data = None
    if forward_input is not None:
        ongoing_data = (forward_input, self._forward(forward_input))

    self._process_last_data(ongoing_data, None)
```

**特点**：
- 顺序执行：准备 → 计算 → 处理结果
- 没有重叠
- CPU 和 GPU 串行工作

### 9.2 Overlap Loop（重叠执行）

**特点**：
- 重叠执行：处理上一批结果 + 准备下一批 + GPU 计算当前批
- CPU 和 GPU 并行工作
- 隐藏 CPU 调度开销

## 十、性能收益

### 10.1 理论收益

- **隐藏 CPU 调度开销**：CPU 处理结果的时间被 GPU 计算时间覆盖
- **提高 GPU 利用率**：GPU 等待 CPU 的时间减少
- **提高吞吐量**：整体系统吞吐量提升

### 10.2 实际效果

根据 [NanoFlow 论文](https://arxiv.org/abs/2408.12757) 和 SGLang 的实现，Overlap Scheduling 可以带来：
- **10-30% 的吞吐量提升**（取决于工作负载）
- **更低的延迟**（减少 GPU 空闲时间）
- **更好的资源利用率**

## 十一、启用/禁用

### 11.1 环境变量控制

```69:69:python/minisgl/env.py
DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
```

**使用**：
```bash
# 禁用 Overlap Scheduling
export MINISGL_DISABLE_OVERLAP_SCHEDULING=1
python -m minisgl --model "Qwen/Qwen3-0.6B"

# 启用（默认）
python -m minisgl --model "Qwen/Qwen3-0.6B"
```

### 11.2 代码中的判断

```272:281:python/minisgl/scheduler/scheduler.py
if ENV.DISABLE_OVERLAP_SCHEDULING:
    with self.engine_stream_ctx:
        self.engine.stream.wait_stream(self.stream)
        while True:
            self.normal_loop()
else:
    assert torch.cuda.current_stream() == self.stream
    data = None
    while True:
        data = self.overlap_loop(data)
```

## 十二、总结

Overlap Scheduling 是 Mini-SGLang 的核心优化技术，通过以下机制实现：

1. **双 Stream 架构**：Scheduler stream 和 Engine stream 并行工作
2. **数据缓存**：`ForwardData` 保存批次数据，避免重复计算
3. **异步操作**：GPU→CPU 拷贝异步进行，最小化同步点
4. **智能资源管理**：避免释放正在使用的资源
5. **循环传递**：`last_data` 和 `ongoing_data` 在循环中传递，实现批次重叠

这个实现展示了 Mini-SGLang 在追求极致性能时的工程深度，通过精细的 CPU-GPU 协同，最大化系统吞吐量。
