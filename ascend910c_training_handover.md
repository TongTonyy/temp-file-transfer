# 910C 服务器模型训练 — 完整交接文档

> 用途：同事在 910C（Atlas 800I A3）上进行模型训练时，保证环境、路径、数据集、
> 训练参数与既有实验完全一致；同时给出 GitHub 文件中转的全部命令。
> 编写日期：2026-12-17。编写人：TongTonyy 课题组实验记录。

---

## 0. 最重要的先看：节点占用协调

**当前服务器上有一个 rest263 训练批次正在运行（预计 2026-12-22 前后结束），
独占全部 16 个 NPU die。** 开始任何训练前必须确认节点状态，两套任务不能同时跑：

```bash
# 查看是否有任务在跑（8 = 全部 8 张物理卡空闲，可以开跑；小于 8 = 有占用）
npu-smi info | grep -c "No running processes found"

# 查看后台 tmux 任务
tmux ls
```

- 若 `rest` 会话在跑：要么等它结束，要么与机时负责人确认后 `tmux kill-session -t rest`
  （该批次断点续跑，杀掉不丢已完成数据，重跑同一命令自动续）。
- 杀任何训练后**必须等至少 90 秒**再启动新任务（HCCL 端口/进程残留会害死下一个任务）。

---

## 1. 服务器与环境

| 项 | 值 |
|---|---|
| 机器 | Atlas-800I-A3-2（K8s 托管节点，SSH 经堡垒机网页终端） |
| NPU | 8 张 Ascend910 物理卡 = **16 die**，每 die HBM **61.28 GiB** |
| npu-smi | 进程表按 8 张物理卡列出；8×"No running processes found" = 全空闲 |
| Python 环境 | conda 环境 `llm_env`（Python 3.10，torch + torch_npu 2.7.1） |
| 环境激活 | `source /root/miniconda3/etc/profile.d/conda.sh && conda activate llm_env` |
| CANN 工具包 | `/usr/local/Ascend/ascend-toolkit/set_env.sh`（脚本内自动 source） |

**一切 torchrun / python 训练操作必须先激活 llm_env**。系统 python3.9 会直接报错
（`TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'`）。

### 堡垒机网页终端的使用注意

- 多行粘贴经常末行缺换行：粘贴后**补按一次回车**；卡住就 Ctrl+C 逐行粘贴。
- 中文在终端可能显示残缺（如"验证"显示为" 证"），只是显示问题，不影响执行。

---

## 2. 关键路径（训练相关，务必保持一致）

| 用途 | 路径 |
|---|---|
| MindSpeed-LLM 主目录（MSLLM_DIR） | `/root/MindSpeed-LLM` |
| 训练入口（原始） | `/root/MindSpeed-LLM/posttrain_gpt.py` |
| 训练入口（带显存/token 插桩的包装器，推荐） | `/root/MindSpeed-LLM/posttrain_gpt_lab_v4.py`（由运行脚本自动部署） |
| 分词器（HF 格式） | `/root/MindSpeed-LLM/model_from_hf/qwen3-14b-hf` |
| 数据集（Megatron packed 前缀） | `/root/MindSpeed-LLM/finetune_dataset/alpaca` |
| 数据集实际文件 | `alpaca_packed_input_ids_document.bin/.idx`、`alpaca_packed_attention_mask_document.*`、`alpaca_packed_labels_document.*` 等（**data-path 写前缀 `alpaca`，不是目录也不是完整文件名**） |
| Megatron 格式权重目录 | `/root/MindSpeed-LLM/model_weights/qwen3_mcore-*` |
| HF→Megatron 权重转换脚本 | `/root/datacollection/mindspeed_qwen3_14b_groundtruth/ckpt_convert_qwen3_hf2mcore.sh` |
| 实验工作区 | `/root/hgnn_910c_readiness/`（所有实验包解压在这里） |

---

## 3. 模型与训练配置（Qwen3-14B SFT，与既有实验逐字一致）

### 3.1 模型结构参数

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| num-layers | 40 | hidden-size | 5120 |
| num-attention-heads | 40 | num-query-groups (GQA) | 8 |
| ffn-hidden-size | 17408 | kv-channels | 128 |
| 参数量 | 14.77B（transformer 13.21B + embedding 1.56B） | vocab（padded） | 151936 |
| normalization | RMSNorm（eps 1e-6） | 位置编码 | RoPE，rotary-base 1000000 |
| max-position-embeddings | 40960 | 激活 | SwiGLU |
| qk-layernorm | 开 | bias | disable-bias-linear |
| 精度 | bf16（attention-softmax-in-fp32 开） | embedding | untie-embeddings-and-output-weights |

### 3.2 训练超参（既有实验统一值）

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| seq-length | 4096 | global-batch-size | 1024 |
| micro-batch-size | 依拓扑（见 §4.3） | train-iters | 25（筛选用；正式训练按需求） |
| lr | 1.25e-6 | min-lr | 1.25e-7 |
| lr-warmup-fraction | 0.01 | weight-decay | 0.1 |
| adam-beta1 / beta2 | 0.9 / 0.95 | clip-grad | 1.0 |
| seed | 42 | split | 100,0,0 |
| stage | sft | prompt-type | qwen3 |
| log-interval | 1 | eval-iters | 0 |
| save-interval | 10000（实验不存档） | ckpt-format | torch |

### 3.3 标准参数函数（所有实验共用的 base_qwen_args，逐字照抄）

```bash
# 用法: base_qwen_args <pp> <tp> <micro_bsz> <ckpt路径>
# 输出行式参数列表（每个参数一行；拼接命令时必须逐行拆成 token，见 §5.4 的坑）
base_qwen_args() {
  local pp=$1 tp=$2 micro_bsz=$3 ckpt=$4
  cat <<EOF
--use-mcore-models
--tensor-model-parallel-size ${tp}
--pipeline-model-parallel-size ${pp}
--spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec
--kv-channels 128
--qk-layernorm
--num-layers 40
--hidden-size 5120
--use-rotary-position-embeddings
--untie-embeddings-and-output-weights
--num-attention-heads 40
--ffn-hidden-size 17408
--max-position-embeddings 40960
--seq-length 4096
--train-iters 25
--micro-batch-size ${micro_bsz}
--global-batch-size 1024
--make-vocab-size-divisible-by 1
--use-flash-attn
--padded-vocab-size 151936
--rotary-base 1000000
--disable-bias-linear
--swiglu
--tokenizer-type PretrainedFromHF
--tokenizer-name-or-path /root/MindSpeed-LLM/model_from_hf/qwen3-14b-hf
--normalization RMSNorm
--position-embedding-type rope
--norm-epsilon 1e-6
--hidden-dropout 0
--attention-dropout 0
--no-gradient-accumulation-fusion
--attention-softmax-in-fp32
--no-masked-softmax-fusion
--group-query-attention
--num-query-groups 8
--seed 42
--bf16
--min-lr 1.25e-7
--weight-decay 1e-1
--lr-warmup-fraction 0.01
--clip-grad 1.0
--adam-beta1 0.9
--adam-beta2 0.95
--lr 1.25e-6
--ckpt-format torch
--data-path /root/MindSpeed-LLM/finetune_dataset/alpaca
--split 100,0,0
--log-interval 1
--save-interval 10000
--eval-interval 10000
--eval-iters 0
--log-throughput
--finetune
--stage sft
--is-instruction-dataset
--prompt-type qwen3
--no-pad-to-seq-lengths
--distributed-backend nccl
--transformer-impl local
--load ${ckpt}
--no-load-optim
--no-load-rng
--exit-on-missing-checkpoint
EOF
}
```

### 3.4 可选叠加参数（按策略追加）

```bash
[ "$sp" = "1" ] && args+=(--sequence-parallel)
# 重计算（R）：三选一，selective 只传 granularity，绝不加 --recompute-method
args+=(--recompute-granularity selective)                                  # R=selective
args+=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)  # R=full
# ZeRO 族（z）：累进叠加
args+=(--use-distributed-optimizer)                                        # z>=1
args+=(--overlap-grad-reduce)                                              # z>=2
args+=(--overlap-param-gather)                                             # z>=3
```

---

## 4. 权重（checkpoint）清单与转换

### 4.1 已转好并通过身份验证的权重（/root/MindSpeed-LLM/model_weights/ 下）

`qwen3_mcore-` 前缀；命名规则：TP>1 时为 `{tp}TP{dp}DP`，TP=1 且 PP>1 时为 `{pp}PP{dp}DP`，纯数据并行 `{dp}DP`；pp = 16/(tp×dp)。

| 权重 | 适用拓扑 (pp×tp×dp) |
|---|---|
| qwen3_mcore-4TP4DP | p1t4d4（V2 基线拓扑） |
| qwen3_mcore-4TP2DP | p2t4d2 |
| qwen3_mcore-4TP1DP | p4t4d1 |
| qwen3_mcore-8TP2DP | p1t8d2 |
| qwen3_mcore-8TP1DP | p2t8d1 |
| qwen3_mcore-2TP8DP | p1t2d8 |
| qwen3_mcore-2TP4DP | p2t2d4 |
| qwen3_mcore-2TP2DP | p4t2d2 |
| qwen3_mcore-2TP1DP | p8t2d1 |
| qwen3_mcore-2PP8DP | p2t1d8 |
| qwen3_mcore-4PP4DP | p4t1d4 |
| qwen3_mcore-8PP2DP | p8t1d2 |
| qwen3_mcore-16DP | p1t1d16 |

注意：`qwen3_mcore-16PP1DP` 转换失败是**预期**（40 层不能被 16 个流水级整除），
p16t1d1 拓扑在本框架下不可行。

### 4.2 新拓扑权重的转换（每个约 1-2 分钟）

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate llm_env
CONV=/root/datacollection/mindspeed_qwen3_14b_groundtruth/ckpt_convert_qwen3_hf2mcore.sh
HF=/root/MindSpeed-LLM/model_from_hf/qwen3-14b-hf
W=/root/MindSpeed-LLM/model_weights
# 参数顺序： <tp> <pp> <hf目录> <保存目录>
bash $CONV 8 1 $HF $W/qwen3_mcore-8TP2DP    # 示例：tp=8, pp=1
```

### 4.3 转换后必须做身份验证（防止假权重，有血泪教训）

```bash
python3 - <<'EOF'
import torch, glob, sys
name, expect = "qwen3_mcore-8TP2DP", 8   # 分片数 = tp x pp
fs = sorted(glob.glob(f'/root/MindSpeed-LLM/model_weights/{name}/iter_*/*/model_optim_rng.pt'))
assert fs, f'{name}: 未找到分片'
c = torch.load(fs[0], map_location='cpu', weights_only=False); a = c.get('args')
print(f'{name}: num_layers={a.num_layers} hidden={a.hidden_size} 分片数={len(fs)} (期望 {expect})')
assert a.num_layers == 40 and a.hidden_size == 5120 and len(fs) == expect
print('校验通过：正宗 Qwen3-14B')
EOF
```

---

## 5. 训练启动模板与操作纪律

### 5.1 完整启动示例（torchrun 单机 16 进程）

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate llm_env
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_EXEC_TIMEOUT=3600
cd /root/MindSpeed-LLM

torchrun --nproc_per_node 16 --nnodes 1 --node_rank 0 \
  --master_addr localhost --master_port 29501 \
  posttrain_gpt_lab_v4.py \
  $(base_qwen_args 1 4 2 /root/MindSpeed-LLM/model_weights/qwen3_mcore-4TP4DP) \
  --sequence-parallel --use-distributed-optimizer \
  > /root/hgnn_910c_readiness/my_run/stdout.log 2> /root/hgnn_910c_readiness/my_run/stderr.log
```

上例即 V2 基线配置（p1t4d4、micro-batch 2、sp=1、z1），25 步实测吞吐约 38974 tok/s。
并行度约束：`pp × tp × dp = 16`，`micro_batch = global_batch / (dp × 单卡micro)`。

### 5.2 长时间任务一律用 tmux

```bash
tmux new-session -d -s mytrain 'source /root/miniconda3/etc/profile.d/conda.sh && conda activate llm_env && cd /root/MindSpeed-LLM && bash my_run.sh 2>&1 | tee /root/hgnn_910c_readiness/my_run/train.log; echo TRAIN_DONE'
# 查看：tmux attach -t mytrain （Ctrl+B 再按 D 脱离）
# 日志：tail -f /root/hgnn_910c_readiness/my_run/train.log
```

### 5.3 每轮训练之间的强制纪律

1. `pkill -f torchrun; sleep 90`（HCCL 残留端口/进程必须冷却，否则下一轮必挂）；
2. 每轮用**唯一 master_port**（惯例：`基数 + 序号*13`，基数避开 17000-20500 的 rest 批次段）；
3. 开跑前 `npu-smi info | grep -c "No running processes found"` 必须为 8；
4. 日志文件命名带槽位/日期，stdout/stderr 分开存。

### 5.4 血泪教训清单（都踩过，别再踩）

- **参数逐行拆分**：`base_qwen_args` 输出每行一个参数，但有的行内含空格
  （如 `--spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec`）。
  拼数组时必须 `read -r -a _f <<< "$line"` 逐行拆 token；整行当单个参数会报
  `unrecognized arguments`。
- **脚本文件必须 LF 换行、纯 ASCII、文件名不含中文**（Windows 编辑后传服务器前检查）。
- 判断 OOM：`grep -i "out of memory\|Failed to allocate" stdout.log stderr.log`，
  OOM 是"实测不可行"数据点，不是故障。
- 训练日志关键行：`elapsed time per iteration (ms): xxx`（步时）、
  `[MEMREPORT rank N] max_allocated=.. max_reserved=..`（各 rank 峰值显存，进程正常退出时打印）。
- profiler（--profile 系列）会显著拖慢收尾解析（30-45 分钟/槽），日常训练别开。

---

## 6. GitHub 文件中转（服务器无法直连外网 GitHub，走镜像 + Release API）

仓库：`TongTonyy/temp-file-transfer`（中转专用）；Release 标签：`ascendtune-910c-anchors-v1`。

> ⚠️ **TOKEN 绝不写进本文档、也绝不提交到 GitHub 仓库**——GitHub Secret Scanning
> 会扫描提交内容并自动吊销泄露的 PAT（2026-12-17 已连烧三个 token，血泪教训）。
> TOKEN 通过私信/口头单独分发；本文档中所有 `<GITHUB_TOKEN>` 占位符替换后使用。
> 测试 token 有效性：`curl -s -H "Authorization: Bearer <GITHUB_TOKEN>" https://api.github.com/user`
> 返回账号信息即有效；**任何含 token 的文件上传 GitHub 前必须检查无 token 明文**。

### 6.1 本地 → GitHub（手动）

GitHub 网页：仓库 → Code 分支 main → Add file → Upload files（保持文件名不变）。
大文件（>25MB 网页限制）用 Release：Releases → 对应 tag → Edit → 上传 Assets。

### 6.2 910C 从 GitHub 下载

**方式一（主用，GitHub API，需 token；private 仓库也能下，不依赖第三方镜像）**：

```bash
cd /root/hgnn_910c_readiness
TOKEN=<GITHUB_TOKEN>
# 小文件（<=1MB，如脚本、文档、json）——注意整条命令单行执行，别在 URL 中间换行
curl -s -L -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github.raw"   "https://api.github.com/repos/TongTonyy/temp-file-transfer/contents/<文件名>" -o <文件名>
# 大文件（release assets）：先查 asset 列表拿到 id
curl -s -H "Authorization: Bearer $TOKEN"   "https://api.github.com/repos/TongTonyy/temp-file-transfer/releases/$ID/assets?per_page=100" | grep -E '"name"|"id"'
# 再按 asset id 下载
curl -s -L -H "Authorization: Bearer $TOKEN" -H "Accept: application/octet-stream"   "https://api.github.com/repos/TongTonyy/temp-file-transfer/releases/assets/<asset_id>" -o <文件名>
# 解包
tar -xzf <文件名>        # tar.gz 包
# 或 python3 -m zipfile -e <文件名>.zip ./<目录>   # zip 包
```

**方式二（备选，ghfast.top 镜像，无需 token；2026-12-17 曾 DNS 故障，恢复后可用）**：

```bash
wget "https://ghfast.top/https://raw.githubusercontent.com/TongTonyy/temp-file-transfer/main/<文件名>" -O <文件名>
```

**方式三（public 仓库匿名直下，无需 token；仅在仓库为 public 时有效）**：

```bash
wget "https://raw.githubusercontent.com/TongTonyy/temp-file-transfer/main/<文件名>" -O <文件名>
```

### 6.3 910C 上传到 GitHub（Release Assets API，完整可运行）

```bash
TOKEN=<GITHUB_TOKEN>
# 1. 取 release ID
ID=$(curl -s -H "Authorization: Bearer $TOKEN" \
  "https://api.github.com/repos/TongTonyy/temp-file-transfer/releases/tags/ascendtune-910c-anchors-v1" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
echo "release ID=$ID"

# 2. 上传函数（同名旧文件自动删除后重传）
upload() {
  local f="$1" name="$(basename "$1")"
  local aids=$(curl -s -H "Authorization: Bearer $TOKEN" \
    "https://api.github.com/repos/TongTonyy/temp-file-transfer/releases/$ID/assets?per_page=100" \
    | python3 -c "import sys,json;print(' '.join(str(a['id']) for a in json.load(sys.stdin) if a['name']=='$name'))")
  for a in $aids; do
    curl -s -X DELETE -H "Authorization: Bearer $TOKEN" \
      "https://api.github.com/repos/TongTonyy/temp-file-transfer/releases/assets/$a" >/dev/null
  done
  curl -s -L -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/gzip" \
    "https://uploads.github.com/repos/TongTonyy/temp-file-transfer/releases/$ID/assets?name=$name" \
    --data-binary @"$f" | python3 -c "import sys,json;d=json.load(sys.stdin);print('  传成功:',d.get('name'),d.get('size'),'bytes')"
}

# 3. 使用示例
upload /root/hgnn_910c_readiness/my_run/my_results.tar.gz
```

单个小文件（如 csv）也可直接 POST（参考）：

```bash
curl -s -L -X POST \
  -H "Authorization: Bearer $TOKEN" \
  -H "Accept: application/vnd.github+json" \
  -H "Content-Type: text/csv" \
  "https://uploads.github.com/repos/TongTonyy/temp-file-transfer/releases/$ID/assets?name=kernel_times.csv" \
  --data-binary @profiling_out/kernel_times.csv
```

### 6.4 打包上传前的惯例

```bash
cd /root/hgnn_910c_readiness/my_run
tar -czf my_results.tar.gz --exclude='my_results/*/trace' my_results   # 大 trace 目录通常排除
ls -lh my_results.tar.gz && sha256sum my_results.tar.gz
```

---

## 7. 既有实验产物索引（/root/hgnn_910c_readiness/ 下，供对照）

| 目录 | 内容 |
|---|---|
| `ascendtune_910c_rest/` | 正在运行的 263 候选全局筛选（rest_results/ 内每候选 stdout/stderr/run_status） |
| `ascendtune_910c_holdout/` | holdout 盲测批次（A/B/C/D 组） |
| `ascendtune_910c_diag/` | T-D0/T-C4/T-C8/T-A profiler 诊断（原始 trace 在 diag_results/diagnostic/*/trace） |
| `ascendtune_910c_mp/` | M 组显存插桩 + P-H 水位 + P-PP 链路探针 |
| `ascendtune_910c_pacd/` | P-A/P-C/P-D 算子原语探针 |
| `ascendtune_910c_memfix/` | MEMREPORT/相位显存补跑包 |

---

## 8. 快速自检（新同事开跑前过一遍）

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate llm_env
python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"
npu-smi info | grep -c "No running processes found"   # 空闲应为 8
ls /root/MindSpeed-LLM/model_from_hf/qwen3-14b-hf/config.json
ls /root/MindSpeed-LLM/finetune_dataset/ | head -5
ls /root/MindSpeed-LLM/model_weights/ | grep mcore
df -h /root | tail -1
```

全部正常即可按 §5 开跑。遇到问题先查 §5.4 教训清单，再联系 TongTonyy。
