# sparse_flash_mla 算子迁移设计文档

> 版本：2026-12 · 基于 PR #965（合入提交 `33d7ad6`）的交付内容整理
> 关联 PR：#940（第三方算子 profile 构建与打包机制）

---

## 1. 需求介绍

### 1.1 背景

`sgl-kernel-npu` 是 SGLang 在 Ascend NPU 上的算子库。CANN `ops-transformer` 仓库中提供了面向 A3 的 `sparse_flash_mla` 算子：在共享 KV（K=V）与 MLA 结构上，组合「滑动窗口 + 压缩 KV」完成稀疏注意力，覆盖 SWA / CSA / HCA 三种场景。

此前本仓库已有自研的 `csrc/sparse_attn_sharedkv`（arch32 kernel + host metadata 重实现），本次需求是在**不替换、不影响该实现**的前提下，把 ops-transformer 的官方实现作为一条新路径接入，供上层按需选用。

### 1.2 目标

| # | 目标 |
|---|---|
| 1 | 将 `sparse_flash_mla`、`sparse_flash_mla_metadata` 接入本仓库的算子注册表，提供统一公开接口 |
| 2 | 算子本体留在上游 `ops-transformer`，本仓库只做适配、版本门禁与参数契约 |
| 3 | 复用 PR #940 的第三方构建/打包链路，将上游产物随 `sgl-kernel-npu` wheel 分发 |
| 4 | 提供独立的 Python 参考实现（`torch_native`），用于与 CANN kernel 做精度对拍 |
| 5 | 提供中英文文档与测试用例，并覆盖 A3 场景 |

### 1.3 范围与不在范围内

**范围内**

- 目标平台：A3 / `ascend910_93` / `arch22`
- 两个公开算子：`sparse_flash_mla`、`sparse_flash_mla_metadata`
- 第三方依赖的 profile 登记（`ops_transformer.json` 的 `arch22` 列表与 commit pin）
- `torch_native` 独立参考实现
- 中英文 API 文档、API 索引、pytest 用例

**不在范围内**

- 不重写 kernel，不改动上游 `op_host` / `op_kernel` 源码
- 不支持 arch35（A5）上的 `sparse_flash_mla`（该平台仍只有 `flash_mla`）
- 不改动既有 `csrc/sparse_attn_sharedkv` 实现
- 不复刻上游 golden 的全部参数组合；不覆盖 A3 不支持的 `ori_sparse_indices`
- 性能优化不属于本次交付

### 1.4 约束

| 约束 | 说明 |
|---|---|
| 上游版本 | `ops-transformer` commit pin `7df757adc542c75733f9702af97ee7a14fca9f51`（会议指定） |
| CANN 版本 | 仅 CANN 9.2.0（`auto` 门禁强校验） |
| 上游语义 | 参数名、默认值、语义全部保持上游；A3 约束写进文档/docstring，不改默认值 |
| 构建链路 | 基于 `upstream/main`（已包含 #940 的 profile 驱动第三方构建） |
| 分支 | 开发分支 `feat/sparse-flash-mla`，最终以 PR #965 合入 `main` |
| 导入顺序 | 必须在 `torch_npu` 初始化之前完成 vendor 注册（见 4.5 与 5.5） |

### 1.5 验收标准

1. 构建出的 wheel 内含 `ops-transformer` 的 vendor 与 `_third_party` Python 绑定；
2. 在 A3 / CANN 9.2.0 环境中，`auto` 能正确路由到 `cann_ops_transformers_cann920`，且与 `torch_native` 结果在 bf16 容差内一致；
3. SWA / CSA(2,4) / HCA(128) 与两种布局（TND+PA_BBND、BSND）均覆盖；
4. 文档、API 索引完整，测试可直接运行。

---

## 2. 功能和接口描述

### 2.1 功能场景

本算子计算共享 KV（V=K）上的稀疏 MLA 注意力，支持三种场景（由输入形态决定，不由 `cmp_ratio` 单独决定）：

| 场景 | 输入特征 | 压缩侧 key 集合 | A3 上 `cmp_ratio` |
|---|---|---|---|
| **SWA** | 无 `cmp_kv` | 空（仅滑窗） | 1 |
| **CSA** | 有 `cmp_kv` + `cmp_sparse_indices` | 外部 indexer 给出的 TopK 索引 | 1 / 2 / 4 |
| **HCA** | 有 `cmp_kv`，无 `cmp_sparse_indices` | 连续前缀 $[0,\kappa_i)$ | 128 |

每个 query 位置 $i$ 的 key 集合：

$$
S_i=\underbrace{[\max(j_i-127,0),\ j_i+1)}_{\text{ori 滑动窗口}}\ \cup\ \underbrace{\mathcal{C}_i}_{\text{压缩侧}},
\qquad j_i = i + (L_{kv}-L_q)
$$

### 2.2 公开接口

公开函数从 `sgl_kernel_npu.operators.attention` 导出：

```python
from sgl_kernel_npu.operators.attention import (
    sparse_flash_mla,
    sparse_flash_mla_metadata,
)
```

**主算子**

```python
def sparse_flash_mla(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    softmax_scale=1.0,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
    impl="auto",
): ...
```

**metadata 算子**

```python
def sparse_flash_mla_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None,
    seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
    cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None,
    batch_size=None, max_seqlen_q=None, max_seqlen_ori_kv=None,
    max_seqlen_cmp_kv=None, ori_topk=None, cmp_topk=None, cmp_ratio=None,
    ori_mask_mode=None, cmp_mask_mode=None, ori_win_left=None,
    ori_win_right=None, layout_q=None, layout_kv=None,
    has_ori_kv=None, has_cmp_kv=None, impl="auto",
): ...
```

> 注：metadata 的 mask / 窗口 / 压缩率默认值为 `None`，主算子默认值为 `0/0/-1/-1/1`。两段调用必须显式传入相同参数，不能依赖各自默认值。

### 2.3 实现选择（`impl`）

| `impl` | 目标 | 说明 |
|---|---|---|
| `"auto"`（默认） | arch22 + CANN 9.2.0 | 先做 CANN 版本检查，再转发到 `cann_ops_transformers_cann920` |
| `"cann_ops_transformers_cann920"` | arch22 | 调 wheel 内置的 ops-transformer 绑定（`_third_party.sgl_ops_transformer.ops`） |
| `"torch_native"` | 所有代次 | 仓库内独立 FP32 参考实现，不做版本门禁，不依赖 NPU kernel |

- 非 arch22 机器上查找 `auto` / `cann_ops_transformers_cann920` 会抛 `UnsupportedGenerationError`（pytest 据此 skip）
- 非 9.2.0 的 CANN 上 `auto` 抛 `RuntimeError`（`torch_native` 不受限）
- 名称写错抛 `ImplementationNotFoundError`，无兜底回退
- wheel 中必须包含 `_third_party.sgl_ops_transformer`；若缺失，调用时抛 `RuntimeError` 提示用第三方 profile 构建（不再回退到外部安装的 `cann_ops_transformer`）

### 2.4 输入输出与布局

| 项 | 说明 |
|---|---|
| `q` | Tensor；`[T, N1, D]`（TND）或 `[B, S, N1, D]`（BSND）；BF16/FP16；A3 要求 `D=512` |
| `ori_kv` | 未压缩共享 K/V；按 `layout_kv` 为 TND/BSND/`PA_BBND` |
| `cmp_kv` | 压缩共享 K/V；SWA 不传 |
| `layout_q` | `BSND` / `TND` |
| `layout_kv` | `BSND` / `TND` / `PA_BBND`（PA 需 block table 与 seqused） |
| 返回 | `(attention_out, softmax_lse)`；`attention_out` 形状/dtype 与 `q` 相同；LSE 为 FP32，TND 下 `[N2, T, N1/N2]`，BSND 下 `[B, N2, S, N1/N2]`，未启用为空 `[0]` |

### 2.5 A3（arch22）参数约束

| 参数 | 约束 |
|---|---|
| `num_heads_q` | 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 |
| `num_heads_kv` | 仅 1 |
| `head_dim` | 仅 512（nope 448 + rope 64） |
| `ori_win_left` / `ori_win_right` | **127 / 0** |
| `cmp_ratio` | SWA=1；CSA∈{1,2,4}；HCA=128 |
| `ori_sparse_indices` | 不支持（`ori_topk` 只能为 0） |
| `topk_value_mode` | 仅 1 |
| `sinks` | **必传**：一维、长度 `N1`、非空、float32 |
| `cmp_residual_kv` | `cmp_mask_mode=3` 且 `cmp_ratio!=1` 时**必传**；`cmp_mask_mode=0` 或 `cmp_ratio=1` 时不允许传 |
| `cmp_topk_length` | A2/A3 **保留字段**，不得传非空张量 |
| `metadata` | 必填；`int32[2048]`，必须由 `sparse_flash_mla_metadata` 以相同调度参数生成 |
| PA block size | 16 的倍数，最大 1024 |

---

## 3. 特性设计

### 3.1 特性清单

| 特性 | 设计要点 |
|---|---|
| 统一算子注册 | `register_operator` + 三个 `register_impl`（`auto` / `cann_ops_transformers_cann920` / `torch_native`） |
| CANN 版本门禁 | `auto` 读 `$ASCEND_HOME_PATH` 的版本，非 9.2.0 直接报错 |
| 硬件代次裁剪 | 注册时按 `Generation.ARCH22` 裁剪；不支持的实现进入 `_UNSUPPORTED_IMPLS` |
| 第三方依赖登记 | `third_party/profiles/cann-9.2.0/ops_transformer.json` 的 `ops.arch22` 增加两个算子；commit pin `7df757ad` |
| 依赖打包 | 复用 #940：`build.sh --pkg` 出 `.run`→vendor；`build.sh --torch_extension` 出 wheel→`_third_party` |
| 运行时路径注入 | 由 `sgl_kernel_npu/__init__.py` 把 vendor 目录写入 `ASCEND_CUSTOM_OPP_PATH`（#940 既有逻辑） |
| 精度验证 | 独立 `torch_native` FP32 参考实现，与 CANN kernel 逐元素对拍 |
| 文档 | 中英文各两篇（主算子 + metadata），更新 `API_list.md` |
| 测试 | 6 个用例：SWA、CSA(2,4)、HCA(128)、生产级 decode-CSA、BSND-SWA |

### 3.2 注册与分发

```
sparse_flash_mla(q, ..., impl="auto")
  → get_impl_by_name("attention.sparse_flash_mla", impl)
  → 若 "auto"：_auto_impl → 版本门禁 → get_impl_by_name(..., "cann_ops_transformers_cann920")
  → _cann_impl → _load_cann_fns()[0] → 上游 Python 函数
```

- `_load_cann_fns()` 惰性加载并缓存到模块级 `_CANN_FNS`；只接受 wheel 内置包
- 参考实现同理缓存到 `_NATIVE_FN`
- 元数据算子走完全相同的结构（`_auto_metadata` / `_cann_metadata`）

### 3.3 第三方依赖集成

profile 关键字段：

```json
{
  "name": "sgl_ops_transformer",
  "ops": {
    "arch22": ["sparse_flash_mla", "sparse_flash_mla_metadata"],
    "arch35": ["flash_mla", "flash_mla_metadata"]
  },
  "repository": "https://gitcode.com/cann/ops-transformer.git",
  "commit": "7df757adc542c75733f9702af97ee7a14fca9f51",
  "commands": [
    ["bash", "build.sh", "--pkg", "--soc={soc}", "--vendor_name={vendor_name}", "--ops={ops}", "-j{jobs}"],
    ["bash", "build.sh", "--torch_extension", "--ops={ops}", "--vendor_name={vendor_name}"]
  ],
  "has_aicpu": true,
  "license": "LICENSE"
}
```

- `ops` 按架构分组；空列表表示该架构跳过此库（arch22 非空后 A3 才会编这两个算子）
- `has_aicpu: true`：`sparse_flash_mla_metadata` 是 AICPU kernel
- 上游 vendor 目录名为 `vendor_sgl_ops_transformer_transformer`（上游自动拼 `_transformer` 后缀）
- **commit 是仓库级**：改 pin 会同时影响 arch35 的 `flash_mla`

### 3.4 运行时加载与顺序要求

`sgl_kernel_npu/__init__.py` 在 import 时：

1. 根据 `_build_manifest.json` 收集 `_cann/vendors/sgl_kernel_npu` 与第三方 vendor；
2. 写入 `ASCEND_CUSTOM_OPP_PATH`（排在最前、去重）；
3. 再 `import torch` / `import torch_npu`，并 `torch.ops.load_library(lib/libsgl_kernel_npu.so)`。

**CANN 9.2.0 自带同名内置算子 `SparseFlashMla`**（metadata 旧布局为 1024，而我们 pin 的版本为 2048）。若 `torch_npu` 先初始化，CANN 的 op store 已定型，随后再设置 `ASCEND_CUSTOM_OPP_PATH` 不生效，运行时就会命中内置实现并报 `metadata dim 0 must be 1024`。

因此：

- 测试文件在模块级（collection 阶段）先 `import sgl_kernel_npu`，再 import torch/torch_npu；
- 文档中写明调用方需在 `torch_npu` 之前 import 本包（或提前设置环境变量）。

### 3.5 精度验证设计

- `torch_native` 是**独立实现**（不是上游 golden 的直接搬运），用于发现"包装参数翻译错误 / 语义理解偏差"
- 语义参考自上游文档、上游 `tests/pytest/sparse_flash_mla_golden.py` 与 tiling 源码
- 覆盖 SWA / CSA / HCA、TND+PA_BBND、BSND；支持 sink、LSE、cmp_residual_kv
- 局限：全程 FP32（不模拟 kernel 的 bf16 中间舍入）；不支持 `ori_sparse_indices`；不支持 `topk_value_mode != 1`

对拍方法：`check_accuracy` 以 `auto` 为 DUT、`torch_native` 为 `impl_ref`，按 dtype 容差（bf16 `atol=rtol=5e-2`）逐元素比较 `(attention_out, softmax_lse)`。

---

## 4. 方案设计

### 4.1 总体架构

```
应用 / SGLang
   │ import
   ▼
sgl_kernel_npu（wheel 安装到 site-packages）
   ├── operators/attention/sparse_flash_mla.py   ← 注册、门禁、转发（Python）
   ├── implementation/torch_native/...           ← FP32 参考实现
   ├── lib/libsgl_kernel_npu.so                  ← 本仓库算子 torch 扩展
   ├── _cann/vendors/sgl_kernel_npu/             ← 本仓库算子 vendor
   └── _cann/vendors/vendor_sgl_ops_transformer_transformer/   ← 上游算子 vendor
   └── _third_party/sgl_ops_transformer/         ← 上游 Python 绑定 + csrc
          └─ ops/attention/sparse_flash_mla/*.py  ──▶ JIT .so ──▶ aclnn ──▶ AICore kernel
```

分层职责：

| 层 | 内容 | 语言 |
|---|---|---|
| Python 门面 | 公开 API、默认值、注册路由、版本门禁 | Python |
| 上游 Python 绑定 | torch schema、参数转发、JIT 加载 | Python |
| C++ shim | 调 aclnn（pybind/JIT） | C++ |
| aclnn / tiling | 参数校验、tiling key、workspace | C++（上游） |
| 设备 kernel | SWA/CSA/HCA 模板实例 | AscendC（上游） |

### 4.2 构建流程

由 PR #940 建立的 `setup.py` / `build_tools` 驱动：

1. `resolve_plan`：按 CANN 版本（9.2.0）+ arch（2201→arch22）+ SoC 读 profile，得到要构建的依赖清单；
2. `build_dependencies`：全量 `git clone` ops-transformer 并 checkout pin → 依次执行 `build.sh --pkg`、`build.sh --torch_extension` → 装 `.run` 到临时目录并校验 → 缓存到 `build/third_party/cache/`；
3. `build_cann`：编本仓库 `csrc` 的 AscendC 算子；
4. `build_torch`：编 `libsgl_kernel_npu.so`，并 `stage_runtime()` + `stage_dependencies()` 把所有产物放入暂存包：
   - `_cann/vendors/...`（vendor）
   - `_third_party/sgl_ops_transformer/`（抽出的上游 Python 包，import 被重写）
   - `_build_manifest.json`（记录依赖、commit、vendor 目录、哈希）
5. `build_wheel` 打出 `sgl-kernel-npu` wheel；
6. `pip install --no-index --no-deps` 解压到 site-packages。

wheel 文件名包含识别信息，如：

```
sgl_kernel_npu-2026.9.0-1refactor2201custom<b8bd28f876>tp<cb56408362>-cp312-cp312-linux_aarch64.whl
```

其中 `tp<指纹>` 表示第三方依赖已打包。

### 4.3 数学与数据流

对每个 (head, query 位置 $i$)：

$$
S_i = [\max(j_i-127,0),\ j_i+1)\ \cup\ \mathcal{C}_i,\qquad j_i=i+(L_{kv}-L_q)
$$

$$
m_i=\max\Big(\max_{j\in S_i}\alpha q_i\cdot k_j,\ \sigma_n\Big),\quad
O_i=\frac{\sum_{j\in S_i}e^{\alpha q_i\cdot k_j-m_i}k_j}{\sum_{j\in S_i}e^{\alpha q_i\cdot k_j-m_i}+e^{\sigma_n-m_i}}
$$

- $V=K$（共享 KV），$\alpha$ = `softmax_scale`（显式传入）
- $\sigma_n$ = `sinks`（每 head 一个，只进分母）
- 压缩侧上界 $\kappa_i=\min(\max(\lfloor (L_{restored}-L_q+i+1)/r\rfloor,0),L_{cmp})$，$L_{restored}=L_{cmp}\cdot r+\rho$
- 返回 LSE $=m_i+\log Z_i$

**两段式调度**：`sparse_flash_mla_metadata` 生成 `int32[2048]` 调度表（FA: 80×9，FD: 80×8；含每个核负责的 `BN2/M/S2` 区间），主算子必须使用同一组调度参数生成的 metadata；一致性由调用方保证。

**执行形态**（上游 kernel）：FlashAttention 式分块 + online softmax，cube 核（`Mmad` 计算）与 vector 核（softmax/合并）通过 GM workspace 协同；tile 为约 $128\times128$，按 `tiling key` 选择模板实例（SWA/HCA/CSA 等）。

### 4.4 关键设计决策与权衡

| 决策 | 理由 / 影响 |
|---|---|
| 保持上游参数与默认值，不擅自把 A3 约束改成默认值 | 与上游语义一致、便于对照；代价是调用方需按文档显式传 `sinks`、`cmp_residual_kv` 等 |
| `auto` 作为带版本门禁的转发器，后端名带 `cann920` | 调用方入口稳定；未来支持新 CANN 时可扩展分发；具体实现仍可被显式点名 |
| 仅从 wheel 内置 `_third_party` 加载，不保留外部 `cann_ops_transformer` 兜底 | 保证行为一致、避免外部包版本漂移；早期版本曾有兜底，review 后移除 |
| `torch_native` 独立实现而非直接复用上游 golden | 满足"至少两种独立实现"的仓库规范；参考实现可被用户直接作为 `impl` 调用 |
| profile 加 `arch22` 两个算子并 pin `7df757ad` | 会议指定版本；副作用是同时把 arch35 的 `flash_mla` 源码版本从 `37c98ef` 变为 `7df757ad`（PR 中已说明，后续主线又调整了 pin） |
| 在测试模块顶部提前 import 包 | 规避 CANN 内置同名算子遮蔽；不改 #940 的包结构 |
| 双语文档独立成页（主算子 + metadata） | 与仓库现有 `API_list` / PR #940 的 `flash_mla` 文档风格一致 |

### 4.5 代码结构

| 文件 | 行数 | 作用 |
|---|---|---|
| `python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/sparse_flash_mla.py` | 270 | 包装层：注册、门禁、转发、公开接口 |
| `python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/attention/sparse_flash_mla.py` | 310 | 独立 FP32 参考实现 |
| `python/sgl_kernel_npu/sgl_kernel_npu/operators/attention/__init__.py` | +3 | 导出 |
| `tests/python/operators/attention/test_sparse_flash_mla.py` | 221 | 6 个用例 |
| `third_party/profiles/cann-9.2.0/ops_transformer.json` | 改 4 行 | arch22 登记 + commit pin |
| `docs/api/{zh,en}/operators/attention/sparse_flash_mla{,_metadata}.md` | 4 篇 | 双语文档 |
| `docs/api/{zh,en}/API_list.md` | +2 行 | 索引 |

### 4.6 错误处理与兼容性

| 情况 | 行为 |
|---|---|
| 非 arch22 机器调用 `auto` / `cann920` | `UnsupportedGenerationError`（测试 skip） |
| CANN 版本非 9.2.0 调用 `auto` | `RuntimeError`，提示检测到的版本 |
| wheel 缺 `_third_party` 包 | `RuntimeError`，提示用第三方 profile 构建 |
| `impl` 名称拼错 | `ImplementationNotFoundError` 并列出已声明实现 |
| 参数不满足 A3 约束 | 由上游 tiling/checker 报错（如缺少 `sinks`、`cmp_residual_kv`，传了保留字段 `cmp_topk_length`） |
| 与既有 `csrc/sparse_attn_sharedkv` | 完全独立共存，不修改既有实现 |

---

## 5. 验证结果

### 5.1 环境

| 项 | 值 |
|---|---|
| 机器 | A3（`ascend910_93`，`arch22`） |
| CANN | 9.2.0 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0 |
| Python | 3.12.15 |
| 上游 pin | `7df757ad542c75733f9702af97ee7a14fca9f51` |
| wheel 构建参数 | `--arch-version 2201 --ops apply_token_bitmask`（同时构建第三方依赖） |

### 5.2 构建验证

- `setup.py --arch-version 2201 --plan` 正确解析 profile：`ops=[sparse_flash_mla, sparse_flash_mla_metadata]`、`soc=ascend910_93`、`vendor_name=vendor_sgl_ops_transformer`
- 构建成功后 wheel 内含第三方依赖（文件名带 `tp` 指纹）；manifest 中记录：
  - `name: sgl_ops_transformer`
  - `ops: [sparse_flash_mla, sparse_flash_mla_metadata]`
  - `commit: 7df757ad...`
  - `vendor_directory: vendor_sgl_ops_transformer_transformer`
- `ASCEND_CUSTOM_OPP_PATH` 包含 `sgl_kernel_npu` 与第三方 vendor 两个目录

### 5.3 测试用例与结果

运行命令（NPU 机）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m pytest tests/python/operators/attention/test_sparse_flash_mla.py \
  --skip-acc-check=false --enable-perf=false -v -s -rs
```

结果：**6 passed**（`auto` vs `torch_native` 精度对拍，bf16 `atol=rtol=5e-2`）

| 用例 | 场景 | 布局 | 关键参数 |
|---|---|---|---|
| `swa` | SWA | TND + PA_BBND | 2 batch（16/8 token），ori 128 |
| `csa-ratio-2` | CSA | TND + PA_BBND | `cmp_ratio=2`, `cmp_length=64`, `cmp_topk=8` |
| `csa-ratio-4` | CSA | TND + PA_BBND | `cmp_ratio=4`, `cmp_length=32`, `cmp_topk=8` |
| `hca-ratio-128` | HCA | TND + PA_BBND | `cmp_ratio=128`, `cmp_length=2` |
| `decode-csa` | CSA（生产级 decode） | TND + PA_BBND | 16 请求 × 8 token，ori 16008，`cmp_ratio=4`, `cmp_length=4002`, `cmp_topk=8` |
| `bsnd_swa` | SWA | BSND + BSND | 1 batch，16 token，ori 128 |

断言内容：metadata 为 `int32` 一维且与 q 同设备；`attention_out` 形状/dtype/device 与 q 一致；LSE 形状与 dtype；`check_accuracy` 通过；可挂 `check_performance`。

### 5.4 对拍方法与判读

- DUT：`impl="auto"` → CANN kernel；参照：`impl="torch_native"` → 仓库内独立 FP32 实现
- 两者使用同一份输入与参数（含 `sinks`、`cmp_residual_kv`、metadata）
- 通过条件：在 bf16 容差内逐元素一致；不要求 bit 级相同（kernel 有分块累加与 bf16 中间精度）

### 5.5 验证中发现的问题与修复

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | `Parameter sinks ... invalid. sinks must be provided` | `def.cpp` 标 OPTIONAL，但 tiling 无条件要求 | 测试所有用例传 `sinks`（float32 `[N1]`，非空） |
| 2 | `Cmp_residual_kv is required when cmp_mask_mode=3 and cmp_ratio != 1` | CSA/HCA 必须传残差 | 测试在 CSA/HCA 传 `cmp_residual_kv`（int32 `[B]`），metadata 同步传入 |
| 3 | `cmp_topk_length is reserved and does not support non-empty tensor on A2/A3` | A2/A3 上为保留字段 | 测试不传；文档标注 |
| 4 | `metadata dim 0 must be 1024`（实际传 2048） | `torch_npu` 初始化早于 vendor 注册 → 命中 CANN 内置旧版算子 | 测试模块顶部先 `import sgl_kernel_npu`；文档写明导入顺序要求 |

### 5.6 未覆盖项与遗留

- **性能数据未采集**：测试设备被占用，尚未在空闲环境跑 `--enable-perf=true` 并做多次稳定性校验
- **仅测 bf16**：fp16 路径未在本次测试中覆盖
- **仅 A3**：arch35 未注册本算子；`flash_mla` 的 arch35 路径未做本次回归（profile commit 变更会涉及其源码版本）
- **`torch_native` 覆盖子集**：不支持 `ori_sparse_indices`、`topk_value_mode!=1`、非整段 query
- **未加"vendor 注册"防护断言**：当前靠测试文件顶部 import 保证顺序（可选后续增强）

---

## 附录：结论

1. **交付结论**：本次迁移以"适配 + 打包 + 文档 + 测试"的方式完成，算子计算仍由 ops-transformer 提供；PR #965 已合入 `main`（提交 `33d7ad6`）。
2. **核心价值在"接入链路"而非算法**：真正的工作量在于第三方依赖的构建/打包/运行时路径注入、版本与代次门禁、参数契约，以及独立参考实现对拍发现的问题。
3. **关键经验**：
   - 上游文档与 kernel 实际校验可能不一致（如 `sinks` 标 OPTIONAL 却必传、`cmp_topk_length` 为保留字段）——**必须以实跑和源码为准**；
   - 同名内置算子会带来静默遮蔽风险，vendor 注册必须在 CANN 初始化之前完成；
   - 精度验证需要独立实现（而非直接复用上游 golden），才能暴露参数翻译/语义偏差。
4. **后续建议**：
   - 设备空闲后补性能数据（多次采样看波动）；
   - 在 review/后续 PR 中明确 `ops-transformer` commit pin 的维护策略，以及对 arch35 的影响；
   - 评估"CANN 内置算子"与"wheel 内置 vendor"的长期共存机制（当前依赖导入顺序）；
   - 视需要为 `fp16`、更多边界 shape 补测试。
