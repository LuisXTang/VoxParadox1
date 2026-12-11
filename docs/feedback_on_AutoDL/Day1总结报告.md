# VoxParadox 复现 Day 1 总结与续跑交接

**日期：2026-12-11（北京时间）**
**状态：GPU 基础实算和 Qwen 环境导入通过；模型权重下载暂停；尚无模型推理或科研分数。用户估计本次有卡开机支出接近 ¥9，账单尚未核对。**
**用途：供新会话 Agent、项目规划 Agent 和项目负责人独立接手。**

## 1. 先读这一页的结论

今天完成了阶段 A 的本地审查、数据适配和 AF3 安装缺件修复，并把代码推送到个人 GitHub 仓库。随后租用 AutoDL 西北 B 区 G54 单卡实例，验证 RTX 6000D 的 CUDA/BF16 实算，建立 Qwen 独立环境，打通 Windows 到服务器的密钥 SSH。Qwen 权重仍在下载阶段；因网络速度波动、付费 GPU 长时间空闲，约 22:02 主动停止下载进程。**下载进程已退出；服务器是否已关机由用户操作，报告写作时未重新核实。**

最重要的边界：没有 Qwen/AF3 单条预测、20 条报告、全量 E1 分数或 E2 探针结果。下载完成的单个分片也尚未通过本项目的固定上游哈希校验。任何后续报告不得把 GPU 矩阵乘法通过写成模型推理通过。

下一步是把下载移到尽可能便宜的 CPU/无卡时段，校验完整权重，然后依次运行 Qwen **1 条、十类各 2 条**。全量 2,000 条和 E2 大规模抽取均需按项目规则先提交小样本证据并取得用户批准。

**复盘补充：**用户后来发现实例的“更多”菜单可选“无卡开机”。今天除短暂的 CUDA/BF16 冒烟运算，以及环境脚本读取 GPU 名称外，SSH 配置、代码同步、依赖安装、数据检查和权重下载都没有进行有意义的 GPU 工作。我们没有在租机准备阶段确认并优先使用无卡模式，造成约 ¥9 的用户估计支出。这是流程选择失误；下载仅运行约 15 分钟，不能把这 15 分钟误当成全部有卡计费时长。此金额来自用户观察，尚未用平台账单核实。

## 2. 科研目标与本轮范围

以 [执行指南](../Codex_复现执行指南1.docx)、[项目规则](../../AGENTS.md) 和[阶段 A 汇报](../feedback/阶段A总结与交接.md)为准：

| 工作 | 目标 | 当前进度 |
|---|---|---|
| E1 基准评测 | 对官方 2,000 条、10 类任务，用 Qwen2-Audio-7B-Instruct 与 Audio Flamingo 3 基座做推理；用官方 `eval.py` 报 GT Accuracy、ALA、逐任务分母、缺失数、解析失败数。 | 仅完成数据合同与 Qwen 环境入口检查；无预测。 |
| E2 逐层探针 | 优先 AF3，冻结骨干，提取音频位置表示并验证各层、各任务的有效样本；Qwen 探针之后按资源决定。 | 本地仅做格式适配和模拟缓存标签读取；真实 GPU 前向未做。 |
| 暂缓事项 | PCLM、DPO、SFT、基座微调、数据集重建。 | 未执行。 |

小样本用于验证链路，**不能**作为论文准确率复现结论。探针可解码性也不能单独证明模型实际使用了相应信息。

## 3. 已完成工作及证据

### 3.1 本地审查与数据适配

- 已审查论文、指南、官方仓库入口、公开数据 schema、评分器、探针流程和存储风险。完整证据见[阶段 A 审查](../feedback/PRECHECK.md)及[实验日志](../../EXPERIMENT_LOG.md)。
- 官方数据 revision 固定为 `49e3119ff4ce73ad879ab8d8924f0b7a7532222e`。公开 `voxparadox.json` 的 SHA-256 为 `6fb4da8739347d7c046bf9b23302c8d510e250bd6f3745f3a80cc388c944e77b`；2,000 个唯一 ID，10 类各 200 条。
- [prepare_voxparadox.py](../../scripts/prepare_voxparadox.py) 可从原始 JSON 确定性生成 1、20、2,000 条 E1 输入及配对的 E2 旧格式输入。20 条取每类发布顺序最先两条，不随机抽样。[verify_voxparadox.py](../../scripts/verify_voxparadox.py) 在 Windows CPU 上通过正向和异常输入验收。此次本地验收未下载音频，未测试真实前向。
- AF3 安装脚本所需的 DeepSpeed `runtime/zero/mics.py` 已从固定 NVIDIA 上游提交原样恢复。本地验证了文件、语法与安装脚本的复制动作；Linux 完整安装和 CUDA 扩展仍待验证。上游提交为 `1337fb9dfffe6e40f1d204f137da71e7208b4742`。
- 代码推送至 `https://github.com/LuisXTang/VoxParadox1`。本地 `main` 最新提交在本报告起草时为 `77df66e`；后续提交应以 `git log -1` 和远端核对为准。`runs/` 原始产物、音频、权重与凭据均不应提交。

### 3.2 服务器与基础 GPU 验证

| 项目 | G54 实测或状态 |
|---|---|
| 地区、机器 | AutoDL 西北 B 区 G54；实例容器名 `autodl-container-tm85fvq2nz-ecafc0fc`。下次开机仍须重新核对实例信息。 |
| GPU | NVIDIA RTX 6000D，`nvidia-smi` 显示 85,651 MiB；驱动 595.91.07；计算能力 `(12, 0)`。 |
| CPU、内存 | 租用页显示 25 核、92 GB 内存。未进行压力测试。 |
| 系统盘 | `/` 为 30 GB overlay，不能放大模型或主要日志。 |
| 数据盘 | XFS `/dev/md0` 挂载 `/root/autodl-tmp`，总计 150 GB；停下载后约 144 GB 可用。实例规格中含免费 50 GB、付费扩容 100 GB。 |
| 基础软件 | Python 3.12.3，PyTorch `2.8.0+cu128`，`torch.version.cuda=12.8`。 |
| 实算 | `torch.cuda.is_available()` 为真，GPU 上 128×128 BF16 矩阵自乘的 `[0,0]` 为 `128.0`。 |
| GPU 费用 | 用户选机页当时显示约 ¥6.46/小时；这是页面报价，不是实付账单或未来报价。 |
| Day 1 支出 | 用户反馈接近 ¥9，具体账单、开关机时间及数据盘费用尚未核对。绝大多数有卡时间用于 CPU/网络准备。 |

上述 CUDA 测试仅证明基础镜像可执行一个 BF16 运算。尚未证明 Qwen 权重能加载、音频可解码、AF3 的 DeepSpeed/FlashAttention 可安装或显存足以跑探针。

### 3.3 安全连接与 Qwen 环境

- Windows 已配置专用 SSH 别名 `vox-g54`，本地配置位于 `C:\Users\HP\.ssh\vox_g54_config`。使用密钥与严格主机校验，记录的服务器 ED25519 指纹为 `SHA256:liZ36vNCsNcNdXeWs4f+g5ZIhPM/ZihP834vxs8Ulqc`。重启后如果主机指纹变化，应先核对控制台和实例归属，**不可直接关闭校验**。报告不包含密码、私钥或私有连接参数。
- 服务器源码在 `/root/autodl-tmp/VoxParadox1`。远端曾通过 Git bundle 快进到 `49205d6`，后续本地提交 `8b43f6b` 与 `77df66e` 已推送到 GitHub；**远端工作树尚未核实已取得这两笔提交**。续跑前先对齐代码。
- Qwen 专用 venv 为 `/root/autodl-tmp/envs/vox-qwen`，用 `--system-site-packages` 复用基础镜像 PyTorch。已安装并核对 `transformers 4.46.3`、`accelerate 0.34.2`、`librosa 0.10.2.post1`；`soundfile 0.12.1` 和 `huggingface-hub 0.36.2` 由安装记录给出。执行 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash scripts/g54_qwen_one.sh setup` 输出 `PASS Qwen entry import`，退出码 0；远端日志 `/root/autodl-tmp/vox-logs/qwen-8PMOG5.log`。
- AutoDL 镜像默认 HTTP pip 索引没有给出可安装版本，清华 HTTPS 索引安装成功。此结论只针对今天的 G54 环境。

### 3.4 权重下载和停工点

Qwen 模型固定 Hugging Face revision 为 `0a095220c30b7b31434169c3086508ef3ea5bf0a`。直接从 Hugging Face/HF 镜像获取大文件速度不理想，改由 [download_qwen_model.py](../../scripts/download_qwen_model.py) 从 ModelScope 并行下载到 `/root/autodl-tmp/models/qwen2-audio-7b-instruct`。脚本设计为下载完后逐文件对照该固定 HF revision 的 LFS SHA-256 或 Git blob SHA-1；**该最终校验尚未运行完成**。ModelScope 与固定 HF 版本是否逐字节相同仍待实证。

约 22:02 观察下载进程已运行约 15 分钟，网络速率波动，GPU 未进行模型前向。依用户关于付费 GPU 利用率的要求，向下载 PID 发送 TERM 并确认进程退出。停工时目录保留约 **5.1 GB**，具体如下；数字来自 `ls -lh`，只表示当时占用，不表示已验收字节：

| 分片 | 停工状态 |
|---|---|
| `model-00001-of-00005.safetensors.incomplete` | 约 259 MB，未完成。 |
| `model-00002-of-00005.safetensors.incomplete` | 约 537 MB，未完成。 |
| `model-00003-of-00005.safetensors.incomplete` | 约 1.6 GB，未完成。 |
| `model-00004-of-00005.safetensors.incomplete` | 约 1.6 GB，未完成。 |
| `model-00005-of-00005.safetensors` | 约 1.2 GB，下载器视为完成；本项目的 HF 固定版本哈希尚未核对。 |

当时数据盘剩余约 144 GB。`modelscope-hub` 文档说明它支持 HTTP Range 续传并保存已完成文件；**该实例下一次续传是否正常尚未实测**，须以实际文件大小和最终哈希为准。[ModelScope 下载说明](https://pypi.org/project/modelscope-hub/0.7.3/)

## 4. 已准备的自动化入口与运行状态

| 文件 | 作用 | 验收状态 |
|---|---|---|
| [g54_qwen_one.sh](../../scripts/g54_qwen_one.sh) | `setup` 建环境；`one` 固定数据版本、获取首条音频、检查处理器输入，再运行 Qwen 官方推理入口及官方评分器。 | `setup` 已通过；`one` 未运行。 |
| [download_qwen_model.py](../../scripts/download_qwen_model.py) | ModelScope 下载 Qwen 权重，并与固定 HF revision 的文件摘要比较。 | 下载中断；完整哈希验收未通过，也未报告失败。 |
| [g54_qwen_twenty.sh](../../scripts/g54_qwen_twenty.sh) | 固定同一数据 revision，下载十类各 2 条音频，运行 Qwen 官方入口，要求 20 个 ID 全覆盖并调用官方评分器。 | 已做本地 Bash 语法检查；服务器上未运行。 |

服务器日志和预测放在 `/root/autodl-tmp/vox-logs/` 或仓库忽略的 `runs/`，应保留原始 stdout/stderr、子集 JSON、预测 JSONL 和评分报告。官方评分器对小样本必须显式指定对应子集 `--dataset`，否则可能用全量分母。推理入口与评分路径见[阶段 A 审查](../feedback/PRECHECK.md)。

## 5. 新 Agent 接手时的执行顺序

1. **确认停机与账单状态。** 请用户在 AutoDL 控制台核对实例是否已关机、数据盘扩容仍为 100 GB、账单与 SSH 连接信息是否变化。AutoDL 官方说明：按量实例开机计 GPU 时长、关机停止 GPU 计费；付费数据盘在关机后仍可能按日计费，且关机后 GPU 不预留。[AutoDL 计费说明](https://www.autodl.com/docs/price/)
2. **默认无卡开机做准备。** 用户已在实例“更多”菜单找到“无卡开机”。AutoDL 官方文档也把该模式用于下载、配置等不需要 GPU 的任务；它的 CPU/内存配额较小且会释放 GPU。下次先核对数据盘仍在、模式可用、实际价格和下载器在该内存限制下能否运行，再续传。不要假设之后还能立即取回同一 GPU。[AutoDL 无卡模式说明](https://backup.autodl.com/docs/save_money/)
3. **开机后只读核对。** `hostname`、`nvidia-smi`（有卡模式）、`df -hT /root/autodl-tmp`、`git -C /root/autodl-tmp/VoxParadox1 status --short`、`git ... log -1 --oneline`、权重目录的 `.incomplete` 文件。若数据盘未挂载或实例身份改变，先停下查原因。
4. **同步代码并续传。** 服务器取得至少本报告对应的 `77df66e`，且工作树无未审查修改。将下载输出重定向到数据盘日志，关闭交互式进度条；从同一路径重跑 `scripts/download_qwen_model.py`。每 15–30 分钟汇总一次文件大小、进程状态和错误即可；网络长期过慢时停机，不靠连续 Agent 轮询等待。
5. **完整权重校验。** 必须看到脚本对所有预期文件逐项核对及最终 `PASS verified Qwen model`。若 ModelScope 文件与 HF 固定 revision 哈希不符，记录具体文件、摘要、revision 和日志，停止推理，查明来源；不可直接跳过校验。
6. **Qwen 单条。** 在有卡模式设 `QWEN_MODEL_DIR=/root/autodl-tmp/models/qwen2-audio-7b-instruct`，运行 `bash scripts/g54_qwen_one.sh one`。检查音频解码、音频 token 占位、模型加载、原始回复、预测 ID、官方评分报告及退出码。记录加载时间、峰值显存、推理耗时、依赖、精度和产物路径。
7. **十类各 2 条。** 单条通过后再运行 `bash scripts/g54_qwen_twenty.sh`，核对 20 个唯一 ID、每任务 2 条、缺失与解析失败数、原始回复和官方报告。该脚本从未在服务器运行，若发现外围脚本问题，可修脚本并保留 diff；改变官方代码、prompt、标签、指标或模型精度须先与用户商量。
8. **提交阶段结果，等待全量授权。** 将真实执行事实写入 `EXPERIMENT_LOG.md`，把小样本的可分享摘要、命令、版本、资源测量和异常提交 GitHub；权重、原始音频和大型中间张量仍留在数据盘。全量 E1、AF3 安装及 E2 大抽取按 [AGENTS.md](../../AGENTS.md) 的阶段门槛推进。

上面是操作顺序，不代表对应命令已验证全部成功。若接手机器的 SSH 别名不存在，应重新配置密钥连接并验证主机指纹；不应使用本报告寻找或重建旧密码。

在同一台 Windows 执行机上，已验证过的连接方式为 `ssh -F "$env:USERPROFILE/.ssh/vox_g54_config" vox-g54`。进入服务器仓库后，续传入口为 `HF_HOME=/root/autodl-tmp/hf-cache /root/autodl-tmp/envs/vox-qwen/bin/python scripts/download_qwen_model.py`；它会产生大量进度输出，实际启动时应重定向到数据盘日志。**只有看到最终哈希 PASS 后**，才按顺序执行：

```bash
cd /root/autodl-tmp/VoxParadox1
export QWEN_MODEL_DIR=/root/autodl-tmp/models/qwen2-audio-7b-instruct
bash scripts/g54_qwen_one.sh one
bash scripts/g54_qwen_twenty.sh
```

第二条以第一条的预测 ID 和官方评分均通过为前提。脚本可能仍需解决实际 HF 数据/音频下载或服务器环境问题，不能把这些命令当成已通过的操作记录。

## 6. 流程优化建议

### 6.1 减少付费 GPU 等待

**优先级 1：无卡是准备阶段的默认开机方式。** 权重和数据下载、哈希校验、Git 同步、日志整理与不依赖 GPU 的环境安装都先安排在无卡模式或本地。无卡模式的 CPU/内存配额有限，当前下载器五并发是否适合 2 GB 内存要先实测，必要时调整外围脚本并发。原 `g54_qwen_one.sh setup` 的末尾会调用 `torch.cuda.get_device_name()`，所以不能直接把该命令原样搬到无卡模式；下一轮应把纯 CPU 安装与 GPU 验证拆开。AF3 的 CUDA 扩展安装需求也要单独核实，不能一概归入无卡阶段。必须核对 AutoDL 控制台的实际模式与收费。

**优先级 2：设置明确的有卡开机门槛。** 模型文件齐全且固定哈希通过、数据小样本可读、推理脚本和依赖准备就绪后，才为模型前向开 GPU。开机后先运行分钟级 CUDA/加载检查，随后立即开始单条和 20 条；若遇到网络下载、依赖等待或人工讨论，保存状态并关机/切回无卡模式。今天的短暂 BF16 运算只能证明显卡可用，无法抵消其余时间 GPU 基本空闲造成的费用。

| 工作类型 | 默认模式 | 切换条件 |
|---|---|---|
| Git/SSH、文档和脚本准备、数据与权重下载、哈希校验 | 本地或无卡 | 无卡内存不足或平台限制时，先重新评估成本，不直接长时间占有 GPU。 |
| CUDA/BF16、模型加载、音频前向、E1/E2 小样本及全量计算 | 有卡 | 输入、权重、环境和输出盘已就绪；执行后记录 GPU 利用率、耗时与产物。 |
| CUDA 扩展编译、复杂环境安装 | 逐项核实 | 先确认是否确需有卡模式，再决定开机窗口。 |

**优先级 3：用测量值决定全量预算。** 单条和 20 条记录模型加载时间、每条耗时分布、峰值显存、CPU 解码时间、磁盘增量与失败率，再估算 2,000 条。150 GB 对 E1 目前有余量，但对 E2 全量逐层张量不能预判足够；先测 20 条、按任务及最长音频外推，再决定扩盘或只保留验证过的池化特征。不要把指南中的 100–300 GB 张量范围当实测。

### 6.2 减少 Agent Token 消耗

**使用脚本驱动、里程碑审查。** Agent 一次审查命令与输入，启动后台任务；服务器独立执行并写日志、状态文件、退出码和产物清单。Agent 在完成、失败或预设的较长间隔读取摘要；不持续盯 `tqdm`。今天下载进度条产生大量 ANSI 输出，既没有提供新的科研判断，也明显增加上下文消耗。

**让日志机器可读。** 后续外围脚本可写简洁 `status.json`，记录阶段、起止时间、代码及数据 revision、当前文件、字节数、成功/失败、错误摘要、输出路径。详细 stdout/stderr 留在数据盘；会话中只回传状态和最后几十行错误。长任务用 `tmux`/`screen` 或等效后台机制，不依赖 SSH 会话持续在线。

**按门槛提交，而不是按每次轮询提交。** 环境、单条、20 条、AF3 环境、E2 20 条分别形成有证据的提交。即使换新会话，Agent 也先读本报告、最新 `EXPERIMENT_LOG.md` 和 `AGENTS.md`，再看产物状态。这样既保留可追溯性，也避免反复口头重述。今天的下载中状态与停工点已单独入日志，便于交接。

### 6.3 数据和实例安全

AutoDL 文档说明关机后实例数据会保留，但连续关机达到平台期限会释放实例；付费数据盘在关机后也可能继续收费。按量关机后原 GPU 不预留，G54 若再次被租满，应优先确认数据可访问及迁移策略，不能为维持原卡长期空跑。[AutoDL 快速入门](https://www.autodl.com/docs/quick_start/)、[计费说明](https://www.autodl.com/docs/price/)

AutoDL 也提示本地数据盘通常缺少冗余副本；可分享的小型结果应及时同步 GitHub，大型但重要的预测、评分、池化产物另行备份。不要把原始音频、权重或凭据提交代码仓库。释放实例、缩盘或删除中间张量前，先核对备份与用户授权。[AutoDL 数据盘说明](https://api.autodl.com/docs/local_disk/)

## 7. 今日遗留问题和判断边界

| 问题 | 当前证据 | 下一步判定 |
|---|---|---|
| ModelScope 续传是否能接上现有 `.incomplete` | 文档支持，磁盘文件保留；本实例未复测。 | 下次重跑时比较各分片初始/后续字节与下载日志。 |
| ModelScope 与固定 HF 权重是否一致 | 校验脚本已写；完整下载和最终哈希未完成。 | 全文件哈希通过才加载模型。 |
| Qwen GPU 单条链路 | 环境导入及 BF16 基础算子通过。 | 单条完整推理及官方评分；核对响应、资源和失败。 |
| AF3 Linux 环境 | 本地补件和模拟复制通过。 | 独立环境安装、依赖与 CUDA 扩展、入口导入、单条推理。 |
| E2 探针磁盘和有效样本 | 只有数据合同与本地模拟。 | AF3 20 条真实前向，记录层号、掩码、有限值、有效 N、磁盘与显存。 |
| 实际费用与关机状态 | 用户估计本次支出接近 ¥9；Agent 未读取账单，也未关机。 | 用户控制台核对开关机时间、GPU 与扩盘收费。 |

**今天的评估：**基础准备是有效进展，但没有先发现和使用无卡开机，是可避免的成本失误。后续以“无卡准备、有卡计算”、自动脚本运行、定时摘要检查和小样本阶段门槛为默认流程；在数据与权重准备完成之前，不以“已租到 GPU”作为持续开机的理由。
