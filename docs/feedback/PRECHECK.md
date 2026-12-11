# VoxParadox 复现｜阶段 A 租机前审查

2026-12-11 · 审查对象为本地 main 分支，HEAD `2fed89d6e082264e6b4e569d44bff8cfad0d626a`（2026-06-02，add model links）。origin 为 ihp-lab/VoxParadox。README 和项目首页摘录标为 v1.0.0，本地 `git describe --tags --always` 仅返回短 SHA；复现实验应记录完整 SHA。

**决策：可以准备 Qwen 单条 BF16 验证。AF3 安装、探针数据转换和全量磁盘需求尚有前置条件，不宜依照原方案直接购买固定时长或启动全量。** 本次只读核对本地源文件、论文及 Hugging Face 公开文本元数据；没有导入数据、安装依赖、加载模型或产生实验分数。按本轮交付位置要求，项目规则和阶段记录均收在本报告内。

## 1. 实验目标与版本基线

| 实验 | 论文基准或设置 | 复现比较方式 |
|---|---|---|
| E1 Qwen2-Audio-7B-Instruct | GT 14.85%，ALA 70.25% | 对照十任务分项及总体，记录缺失和解析失败 |
| E1 Audio Flamingo 3 | GT 17.40%，ALA 68.50% | 使用未加 PCLM/DPO 的原架构 checkpoint；原方案提及主页 ALA 与论文有差异，以本地论文表 6 为准 |
| E2 AF3 | 冻结骨干，编码器及 LLM 隔层取表示，时间均值，逐任务逐层三层 ReLU MLP、十折平均 | 对照图 4 的中间层峰值、接口衰减及相对 E1 的差距；可解码性不能单独证明推理时利用了该线索 |

证据：`docs/VoxParadox.pdf` 第 18 页 B.2、B.3.1 和第 19 页表 6；`docs/Codex_复现执行指南1.docx` §05–09。±2 个百分点是原方案的偏差排查线。保留真实分数、偏差、分母及原始响应。Qwen 探针为次要范围，CLAP/HuBERT、反转语音及基座训练均未纳入主线。

公开仓库只读查询所得候选快照如下。源码入口接收路径或模型 ID，未锁定 revision；这些 SHA 可供复现锁定，论文所用的历史快照尚无独立证据。部署时下载指定 SHA，并向入口传本地绝对路径。

- Qwen 模型 `0a095220c30b7b31434169c3086508ef3ea5bf0a`。[模型元数据](https://huggingface.co/api/models/Qwen/Qwen2-Audio-7B-Instruct)
- AF3 原架构 `ee26c58423988d7d7cda7b85dd3ce5d97ee8753d`，目录含 llm、sound_tower、sound_mm_projector。[模型快照](https://huggingface.co/nvidia/audio-flamingo-3/tree/ee26c58423988d7d7cda7b85dd3ce5d97ee8753d)
- 数据与评分器同一快照 `49e3119ff4ce73ad879ab8d8924f0b7a7532222e`。本次仅在内存读取发布 JSON 和评分器，未读取音频内容。[数据清单](https://huggingface.co/datasets/IHP-Lab/VoxParadox/blob/49e3119ff4ce73ad879ab8d8924f0b7a7532222e/voxparadox.json) · [官方评分器](https://huggingface.co/datasets/IHP-Lab/VoxParadox/blob/49e3119ff4ce73ad879ab8d8924f0b7a7532222e/eval.py)

## 2. 数据合同与有效样本

实查 JSON 为 2,000 行记录组成的数组，2,000 个不同 ID。全体键集合相同：id、task_name、audio_path、question、choice_a 至 choice_d、answer_gt、adversarial_labels。音频路径示例为 `audio/age_prediction__0.wav`，E1 的 audio_base 应指含 audio/ 的数据根目录。该题的 answer_gt 为 Elderly adult，对应 C；对抗标签 Young adult 对应 A。探针不能拿对抗标签作声学真值。

| 发布任务名 | JSON 条数 | GT 文本恰好匹配一个选项 |
|---|---:|---:|
| age_prediction | 200 | 200 |
| emotion_recognition | 200 | 200 |
| gender_prediction | 200 | 200 |
| intonation_perception | 200 | 200 |
| pitch_comparison | 200 | 200 |
| speaker_identity_recognition | 200 | 200 |
| speed_comparison | 200 | 200 |
| total_speaker_counting | 200 | 200 |
| vocal_range_comparison | 200 | 200 |
| volume_comparison | 200 | 200 |

各任务的 200 条记录中，所列对抗文本也都能匹配选项。这里的 N 是元数据统计。音频可解码 N、模型成功预测 N、探针标签 N、每层 seen N 须在后续分别统计；后四项目前未知。

**评分口径。** 发布版 eval.py 的 evaluate 以 dataset 为分母，先按 ID 建预测字典，同 ID 最后一行生效，多余 ID 不增加分母。缺预测与未解析均留在分母，分开计数。parse_response 优先读末行独立字母，再取尾部最后一个独立字母，再按选项文本最后出现的位置回退；尾部限制两行、1,000 字符，重叠选项文本可能影响结果。GT 比较 answer_gt 所映射的字母，ALA 匹配 adversarial_labels 映射集合中任一项。Overall 是总命中数除总条数，十类等量时恰与任务宏平均相等。子集打分必须显式传同一子集给 --dataset，否则默认读评分器旁的全量 JSON。

## 3. E1 代码审查

| 入口 | 加载与生成 | 小样本和恢复 |
|---|---|---|
| `qwen2audio/eval/run_eval.py` 的 main、build_conversation、expand_audio_tokens | AutoProcessor + 仓内模型类；CUDA BF16，eval/inference_mode，贪心，默认 64 新 token。基座自动追加仅答字母指令。音频按 processor 采样率重采样。入口直接 from_pretrained，未走 load.py 中的权重验证辅助函数 | 无 --limit；另存子集。缺音频或解码失败会跳过，进程成功仍可能缺题。按 local_rank 分片，计划采用单机单卡 |
| `af3/audio-flamingo/scripts/eval_voxparadox.sh` → `llava/eval/eval_voxparadox.py` | torchrun 默认单进程、贪心、64 新 token；build_question 拼接 sound 标记和非空选项。llava.load 经 llava/entry.py → model/builder.py，非量化分支给 FP16。环境变量未设时继承 checkpoint 的 PCLM 配置 | 无 --limit；wrapper 会 cd，四个路径均宜绝对化。异常可能中止；重跑前检查最后一条 JSONL |

两者均按 merged 文件及 rank 分片中的 ID 跳过已写项，逐条 flush，最终按 ID 汇总、按输入记录顺序写出并清理分片。该逻辑依赖输入 ID 唯一、运行目录只服务同一份输入/配置；不会验证旧响应对应的模型或 prompt。输入若重复，最终循环仍可能输出重复行。异常 JSON 行可被忽略，中断时带 ID 但缺 response 的记录也可能被误判为已完成。验收须检查逐行可解析、response 为字符串、无重复、ID 集合完全相等；同配置再次运行应处理 0 条。不同模型、子集规模、revision、精度分别建目录。

## 4. E2 的关键阻塞与对应处理

1. **公开 JSON 不能直传探针。** `af3/audio-flamingo/probing/run_probing.sh` 从 task_name 正确发现十类，但 `probing_mcq_dataset.py:160` 附近按 --task-field（默认 task）分组，缺字段即跳过；指定任务会报找不到，all 可能无任务。即使传 --task-field task_name，正文 :283 起仍按 sound、conversations[0].value、conversations[1].value 取音频、问题及真值。Qwen 的 `qwen2audio/probing/build_probe_tensors.py:399` 同样使用旧格式。仅复制任务名不能打通。
2. **最小适配方案。** 后续在独立派生 JSON 保留 id、task_name，sound 指向可读的绝对 WAV 路径。第一轮 value 复用 AF3 E1 的 build_question，第二轮用发布 GT 唯一匹配得出的 `(C): Elderly adult` 一类字符串；指定 --task-field task_name。逐项核验 id、音频、选项次序、GT 往返映射，缓存输出的归一化类别与原文本逐条比对。保留原 JSON 和校验和。转换实现与 prompt 对齐方案待批准。
3. **空环境变量不能覆盖默认层列表。** run_probing.sh 使用 Bash 的 `${EXPOSE_LAYERS:-"5,15,25,30"}`；空串仍被替换。USE_SOUND_PCLM 默认 true，PROBE_LAYERS 默认 5。拟直接调用 Stage 1 Python，显式 false 并省略 --expose-layers；inspect 实际 config、模型类型和日志。Stage 1 默认每任务重载、贪心 32 token；Stage 2/3 单独运行。shell 的后台 wait 也不能据以判断每个子任务成功，核查每任务日志与产物。
4. **层号及有效位置。** `llava/model/llava_arch.py:983` 与 `llava/model/probing.py:128,254,427` 记录音频写入位置及 attention mask，由此选择 LLM 隐状态中的音频行。默认包含 embedding（0），步长 2，补最后层；save_all 或 checkpoint 配置可覆盖。sound tower 的 forward_layers 分支使用 0 至 30 的中间层索引、默认隔 2 层，并以 -1 表示最终输出；绘图时应把 -1 放在编码器末端。编码器用 sound_embed_masks 去填充，缺掩码时可能选全行。核查每层实际 ID、Na>0、无文本及 padding 行、shape、dtype、有限值；区分 encoder、pre_llm 投影和 LLM embedding。
5. **缓存与中断。** `llava/model/probing.py` ProbeTensorSaver 默认每 128 个 item 刷分片（item 可为样本的一层），临时文件后再改名。Stage 1 按 outputs.jsonl 的 example_id 跳过，文本提交与张量刷盘独立；续跑前逐任务对齐 (ID, 层, 类型)，查重和缺层。`probing/build_probe_cache.py:69–93,158–259` 优先取 gt_letter，否则解析 gt_answer，再从问题按字母取选项文本，大小写、空白及标点归一化后编码；缺映射跳过。每项先转 float 再 mean(dim=0)，矩阵初值为零，必须连同 seen mask 使用。输出的标签和矩阵行一一对应才可进入训练。
6. **十折与作图。** `probing/train_probe.py:38,79,363` 按类别打乱、切十折，使用训练折统计量标准化；CLI 默认 k=10、seed=42、epochs=80、lr=0.001、wd=0.0001、bs=64、hidden_dim=1024、patience=10、dropout=0、num_layers=3，默认有 CUDA 即用。验证折还参与早停，且划分按样本，未保证说话人/模板分组独立。保存折次、层有效 ID、各类频数及实际折大小；检查随机初始化是否可重复。每任务仅两条不能验十折。`plot_curves.py:204` 从探针输出算 ×，E2 的生成长度及解析路径与 E1 有别；论文对照图应标明 × 来源，另用同 checkpoint、同 ID 的官方 E1 分数复核。Qwen 提取器提供 enc_stride/llm_stride 默认 2 并补末层，可复用 AF3 缓存训练；先完成 AF3。

## 5. 镜像、容量与安装风险

- 建议单台 Linux x86_64、持久盘、Conda、可用 nvcc 的 CUDA 开发镜像，优先可扩盘和可升显存机型。先建 Qwen Python 3.10 独立环境。其 README 未锁 torch/transformers；入口无条件 expand_audio_tokens，而注释说明仅旧 processor 需要。候选 4.46.x 先检验 imports、音频 token 展开前后计数与模型预期相等、单条生成；不得据 README 直接安装最新版并视为已兼容。
- AF3 的 environment_setup.sh 带环境名时自行创建 Python 3.10.14。pyproject.toml 固定 torch 2.3.0 / torchvision 0.18.0；脚本又请求 cu128 索引的未锁版本，已有包可能被保留。另固定 transformers 4.46.0、flash_attn 2.7.3、deepspeed 0.15.4、accelerate 0.34.2，末尾要求 triton 3.1.0。不要据 cu128 字样认定实际 torch CUDA。核实驱动、nvcc、torch wheel、FlashAttention 编译 ABI 及 pip check。记录 python 可执行路径、torch.version.cuda、驱动与 pip freeze。
- **确定的安装路径缺口：**脚本 set -e，末段 cp 源目录 llava/train/deepspeed_replace 在本 checkout 缺失，即使前序安装全成功也会在此退出。先核对上游对应版本及推理是否依赖替换件；优先取得可追溯的推理环境，再决定是否使用独立安装清单。禁止把部分安装当成功。
- **4-bit 不宜作为购机前提。** 两套 E1 CLI 和 AF3 探针入口均无量化开关。AF3 builder 的低层 NF4 分支设置 quantization_config，但 prepare_config_for_eval 会 pop torch_dtype，非量化分支才显式设置此键，入口还有 .to("cuda")。即使能加载，精度变化仍需单列对照。24 GB 4090 仅作候选；坚持基座原入口精度，单条或最长样本 OOM 后再决定升卡或量化。
- 原租用方案的 28 计费小时、¥120–220、300 GB 数据盘、原始张量 100–300 GB 均为预算估计。以 300 GB 张量上界加两基座约 30–40 GB，尚未计环境、HF 缓存与临时分片，300 GB 总盘已不足。20 条按任务各两条测量实际磁盘增量；按任务平均每条字节 × 200 求和，另计环境、权重、池化缓存、重跑及约 20% 余量，复核最长音频和 inode。样本时长偏斜时加测长样本。记录每模型加载时间、单题耗时、峰值显存、E2 重载与探针训练耗时后重算租期。收到实际价格与磁盘测量后再定全量预算。

## 6. 后续最小验证操作（Linux；本次均未执行）

前提：授权后准备上述固定版本、两个独立环境。将 REPO、DATA、QW、AF、OUT 设成源码、公开数据、两个本地模型及持久盘新输出目录的绝对路径；DATA 下应有 voxparadox.json、audio/、eval.py。以下以 Bash 和 jq 为例。

```bash
set -eu
cd "$REPO"
mkdir -p "$OUT/subsets"
hostname
nvidia-smi
df -h "$OUT"
jq '.[0:1]' "$DATA/voxparadox.json" > "$OUT/subsets/one.json"
jq 'group_by(.task_name) | map(.[:2]) | add' "$DATA/voxparadox.json" > "$OUT/subsets/twenty.json"
jq -e 'length==20 and (group_by(.task_name)|length==10 and all(.[];length==2))' "$OUT/subsets/twenty.json"
# 分别在对应环境运行。先 one，通过后再把 S 改为 twenty，使用新目录。
S=one
J="$OUT/subsets/$S.json"
conda run -n qwen2audio python -m qwen2audio.eval.run_eval --model_path "$QW" --data_path "$J" --audio_base "$DATA" --output_dir "$OUT/qwen-$S"
unset EXPOSE_LAYERS USE_SOUND_PCLM EXCLUDE_FINAL
conda run -n af3 bash af3/audio-flamingo/scripts/eval_voxparadox.sh "$AF" "$J" "$DATA" "$OUT/af3-$S"
for model in qwen af3; do
  P="$OUT/$model-$S/predictions.jsonl"
  jq -es --slurpfile d "$J" 'all(.[];(.response|type)=="string") and (map(.id)|sort)==($d[0]|map(.id)|sort) and (map(.id)|unique|length)==length' "$P"
  python "$DATA/eval.py" --dataset "$J" --predictions "$P" --report "$OUT/$model-$S/report.json"
done
```

验收时保留原始 stdout/stderr。先检查单条音频可读、prompt、展开计数、解码和报告分母，再查 20 条覆盖与逐任务采样。记录 missing、parse_failed 和原始回复；原目录重跑核对恢复。小样本仅验证链路。

```bash
# 在已验证的 AF3 环境；PROBE_JSON 为获批并通过逐项验证的 20 条旧格式派生数据
cd "$REPO/af3/audio-flamingo"
P="$OUT/probe20"
python probing/probing_mcq_dataset.py --model-base "$AF" --data-json "$PROBE_JSON" --task all --task-field task_name --use_sound_pclm false --output-dir "$P/paralinguistic_probe_eval" --probe_save_dir "$P/probing_tensors"
du -sh "$P"/*
python probing/build_probe_cache.py --probing_root "$P" --task all
# 仅待独立全量前向和缓存验收、获得批准后，对全量根目录执行：
# python probing/train_probe.py --probing_root "$FULL_PROBE" --task all --num_layers 3 --k 10 --seed 42
```

## 7. 阶段交接与审批点

| 决策点 | 提交给用户的证据 | 拟涉及文件 |
|---|---|---|
| 开始阶段 B、资源付费与下载 | 镜像、可用显存、盘与计费规则、固定 SHA、独立环境安装清单；AF3 缺失替换件的解决依据 | 后续新增环境记录/包装脚本；租机、充值、释放由用户决定 |
| 允许 E2 格式适配 | 以同一 ID 展示公开行、派生行和缓存类别，核对十类 GT 与原 prompt | 候选新增 scripts 下转换器，派生数据放 runs；优先保留官方入口 |
| 批准全量 E1/E2 | 两模型 1/20 条报告、覆盖与恢复，AF3 各层有效 N、掩码、磁盘/显存和时长估算 | 分运行存预测、日志、池化矩阵、折次结果；记录版本、精度、命令和种子 |
| 容量或依赖仍不足 | 定位 OOM/ABI 或缺件；若考虑提前池化，先按同一 ID/层验证掩码、浮点精度和缓存数值 | 可能涉及环境清单、builder 或 probe saver；另行提交最小 diff 和对照，不擅改模型、prompt 或评分器 |

阶段 A 交付仅为本报告。下一阶段以解决安装和数据合同、完成单条验收为起点；服务器可用性、音频内容、端到端兼容性、全量分数和曲线均待实测。
