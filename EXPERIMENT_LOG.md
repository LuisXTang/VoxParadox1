# VoxParadox 实验日志

## 2026-12-11 · 阶段 A 已完成

本地 Windows，源码基线为 main 分支 `2fed89d6e082264e6b4e569d44bff8cfad0d626a`。已只读核对执行指南、论文、仓库实现、公开数据元数据与评分脚本。审查结论、数据及模型 revision、未执行的验证命令见[阶段 A 全面审查](docs/feedback/PRECHECK.md)。

发布清单含 2,000 个唯一 ID，十类各 200 条。AF3 安装脚本引用缺失目录，探针输入格式与公开 JSON 不一致。两处均已定位，尚未修复。数据集尚未导入，未安装实验环境或运行模型，当前没有实测准确率、峰值显存或耗时。

本次组织调整新增项目规则、审查入口及 scripts/、runs/、analysis/、reports/。后续先准备固定版本的独立环境，验证 Qwen 单条推理和评分；AF3 部署前核对安装缺件与数据适配方案。

### 后续记录格式

每次运行追加日期和阶段，写明目标、执行主机、版本与参数、实际命令、输入输出路径、覆盖与异常、结论及待决定事项。仅计划执行的命令放入计划或审查文档。

## 2026-12-11 · 数据适配与本地 CPU 验收通过

Windows，源码基线同上。只获取数据 revision `49e3119ff4ce73ad879ab8d8924f0b7a7532222e` 的 voxparadox.json，SHA-256 为 `6fb4da8739347d7c046bf9b23302c8d510e250bd6f3745f3a80cc388c944e77b`。未下载音频或权重。无随机采样，单条取发布顺序第一条，20 条取每任务最先两条。服务器音频根目录暂用示例 /data/VoxParadox；部署时用真实绝对路径和新输出目录重新生成。

```text
python scripts/prepare_voxparadox.py --source runs/data-review/49e3119/voxparadox.json --output runs/data-review/accepted --audio-root /data/VoxParadox --include-full
python -B scripts/verify_voxparadox.py --source runs/data-review/49e3119/voxparadox.json --output runs/data-review/accepted
```

两个命令退出码均为 0。产物位于 runs/data-review/accepted，其中 manifest.json 记录各文件摘要，verification.log 保存验收输出。对 1、20、2000 条分别比对公开记录、探针 ID、任务名、路径、完整问题与 GT；以模拟前向输出调用官方缓存标签读取函数，全部读回预期类别。重复 ID、答案歧义、空问题、越界路径均被拒绝。验收仅覆盖数据合同。后续 E2 需显式传 `--task-field task_name`；音频可读性、GPU 前向及实际张量覆盖仍待服务器验证。AF3 安装缺件留待用户确认。

## 2026-12-11 · AF3 缺失的 DeepSpeed 替换文件已恢复

NVIDIA/audio-flamingo 的 audio_flamingo_3 分支固定提交为 `1337fb9dfffe6e40f1d204f137da71e7208b4742`。对照 Git 树，environment_setup.sh 与 pyproject.toml 分别和本项目的 blob bc71c780cff53dc24733a831bedf654e8add5fde、a4e436f999afc7ebfe2004ca81dce10d97fea880 一致。上游替换目录仅含 runtime/zero/mics.py，已原样补入 af3/audio-flamingo/llava/train/deepspeed_replace/，保留版权头。文件对应 DeepSpeed ZeRO/MiCS 实现。[固定提交原文件](https://github.com/NVIDIA/audio-flamingo/blob/1337fb9dfffe6e40f1d204f137da71e7208b4742/llava/train/deepspeed_replace/runtime/zero/mics.py)

本地 Windows 验收：Git blob 为 `95a2ddd01dcc804a69f98f449221d5ff21a810cd`，Python 语法编译通过。从 AF3 根目录使用 Git Bash 执行安装脚本原 cp 命令，在临时模拟 deepspeed 目录成功生成 runtime/zero/mics.py，目标文件 SHA-256 为 `24bc05218dd75ba56b183c75d2c84046fbb5fa80f36ac427fc8f242d72ef1d14`。未安装大型依赖或运行推理。传输时应包含新增文件；Linux 上安装结束后核对目标文件、实际依赖版本、pip check、DeepSpeed/FlashAttention 与两条 AF3 入口导入，再做单样本验证。原有 torch、DeepSpeed、Triton 版本声明分歧尚待结合具体镜像验证。

## 2026-12-11 · 复现代码已同步至 GitHub

首次推送后，通过 git ls-remote 核实远端 main 与本地提交一致。服务器可从该版本取得原始 Git 历史、阶段 A 审查文档、数据适配与验收脚本，以及已恢复的 AF3 补件。[已核验提交 e21e251](https://github.com/LuisXTang/VoxParadox1/commit/e21e2519c45a45371e999628db574b9aca39d4c1)

本地 main 跟踪个人仓库 origin/main，官方仓库保留为 upstream。runs/ 下的元数据、派生样本和验收日志按现有规则留在本地；服务器可按本日志的固定数据版本和命令重新生成。当前已完成本地数据合同及 AF3 补件验收，Linux/CUDA 环境和 GPU 单条推理仍待验证。

## 2026-12-11 · 阶段 A 收尾，等待规划审阅

已整理[阶段 A 汇报](docs/feedback/阶段A总结与交接.md)，供网页端规划 Agent 独立审阅。交接时已复核本地数据验收日志。尚未租机或启动 GPU 实验；服务器选型、Linux 环境、两模型单条推理及 AF3 探针冒烟等待新指南。

## 2026-12-11 · AutoDL 实例已开机，等待远端实测

实际主机为西北 B 区 G54。用户提供的控制台截图显示 RTX 6000D 单卡、运行中、健康正常、按量计费。用户确认其余配置沿用此前选择：150 GB 数据盘，Ubuntu 22.04、Python 3.12、PyTorch 2.8.0、CUDA 12.8 基础镜像。以上为配置记录，尚未通过远端终端验证。下一项为磁盘挂载、显卡识别和 CUDA 张量计算；尚无模型推理结果。

## 2026-12-11 · G54 基础镜像 GPU 实算通过

依据用户在 G54 的 JupyterLab 终端实测截图：nvidia-smi 识别 NVIDIA RTX 6000D，显存 85651 MiB，驱动 595.91.07。df -hT 显示系统盘 overlay 30G，数据盘 /dev/md0 为 XFS，挂载于 /root/autodl-tmp，总量及当时可用均显示 150G。基础环境为 Python 3.12.3、PyTorch 2.8.0+cu128，torch.version.cuda 为 12.8，CUDA 可用，设备计算能力为 (12, 0)。在 GPU 上创建 128×128 BF16 全一矩阵并自乘，取 [0, 0] 得 128.0，符合预期。此次仅验证基础镜像，尚未加载模型或验证 AF3 扩展。

## 2026-12-11 · G54 Qwen 环境准备

用户的 JupyterLab 截图确认基础解释器 /root/miniconda3/bin/python 已有 torch 2.8.0+cu128，torchaudio、transformers、accelerate、librosa、soundfile、huggingface-hub 均未安装。新增 scripts/g54_qwen_one.sh，setup 在数据盘创建可读取基础包的专用 venv，one 使用固定 revision 和官方入口进行单条推理与评分。两步分别触发，已在 Windows 检查 Bash 与内嵌 Python 语法；远端执行结果待回传。

## 2026-12-11 · SSH 接管与 Qwen 环境验收

Windows 执行端以专用公钥、固定 ED25519 主机密钥和严格主机校验直接登录 G54。此前的指纹差异是扫描输出解析错误。远端起始提交为 d33b470，通过 Git bundle 快进至 7322fbb。镜像默认 HTTP pip 索引未返回可安装版本，最终以 PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash scripts/g54_qwen_one.sh setup 完成。数据盘专用 venv 为 /root/autodl-tmp/envs/vox-qwen，复用 torch 2.8.0+cu128，transformers 4.46.3、accelerate 0.34.2、librosa 0.10.2.post1。输出 PASS Qwen entry import，退出码 0。实测日志 /root/autodl-tmp/vox-logs/qwen-8PMOG5.log。此项仅验收环境及入口导入。
## 2026-12-11 · G54 Qwen 权重获取中

在 AutoDL G54（RTX 6000D 84 GB，数据盘 `/root/autodl-tmp` 150 GB）上，Qwen 独立环境已通过入口导入；当前下载 `Qwen/Qwen2-Audio-7B-Instruct`。Hugging Face 固定 revision 为 `0a095220c30b7b31434169c3086508ef3ea5bf0a`。直连权重下载过慢，现用 `scripts/download_qwen_model.py` 从 ModelScope 并行获取，完成后逐文件与该 Hugging Face revision 的 SHA-256 或 Git blob SHA-1 核对。下载中不视为模型已验收，也尚无推理分数。服务器源码当前提交 `49205d6`，模型目标路径 `/root/autodl-tmp/models/qwen2-audio-7b-instruct`，输出放数据盘且不入 Git。

## 2026-12-11 · G54 夜间停工点

22:02 左右检查，ModelScope 权重下载运行约 15 分钟，速率波动大，GPU 尚未进入模型前向。依用户关于付费 GPU 利用率的指示，向下载进程发送 TERM 并确认进程退出。`/root/autodl-tmp/models/qwen2-audio-7b-instruct` 保留约 5.1 GB：第 5 分片完整（约 1.2 GB），第 1–4 分片各有 `.incomplete` 文件（约 259 MB、537 MB、1.6 GB、1.6 GB）。数据盘剩余约 144 GB。尚未执行与固定 Hugging Face revision 的逐文件哈希验收，未做单条或 20 条推理，故无 E1 分数。下次开机先检查实例与数据盘、续跑 `scripts/download_qwen_model.py`，完整哈希通过后再执行 `scripts/g54_qwen_one.sh one`；单条成功后才运行 20 条脚本。此次未触发服务器关机，由用户操作。

## 2026-12-11 · Day 1 交接报告

已把阶段 A、本地数据适配、AF3 补件、AutoDL G54 基础 GPU 验证、SSH、Qwen 环境、权重下载停工点和后续降本流程整合到 [Day 1 总结与续跑交接](docs/feedback_on_AutoDL/Day1总结报告.md)。报告将已实测事实、尚未执行的脚本和平台规则分开，并明确没有任何模型推理分数；不包含凭据。供新会话 Agent 先读，再核对本日志和服务器当前状态。

## 2026-12-11 · Day 1 成本复盘补充

用户在 AutoDL 实例“更多”菜单发现“无卡开机”，并反馈今天有卡实例支出估计接近 ¥9；尚未用账单核实金额与计费时段。除短暂 CUDA/BF16 冒烟测试及环境脚本读取 GPU 名称，今天的 SSH、Git、依赖安装和权重下载均未进行有意义的 GPU 计算。已修订 [Day 1 报告](docs/feedback_on_AutoDL/Day1总结报告.md)：后续默认无卡准备、有卡计算；开 GPU 前要求权重哈希、数据和脚本就绪。现有 `g54_qwen_one.sh setup` 含 GPU 检查，不能原样在无卡模式运行，下一轮须拆分 CPU 安装和 GPU 验证。用户承担的估计成本与下载进程运行约 15 分钟不是同一统计口径。

