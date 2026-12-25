# VideoSense：视频理解模型 + 自然语言智能体

这是课程路线二（**深度学习 + 大模型与智能体**）的项目。  
一句话说明：**用户用自然语言说想分析哪个视频或哪个目录，系统调用自建的视频模型和本地目录工具，返回动作类别、正倒放、多动作时间段和统计结果，并记录完整调用日志。**

项目不是只展示几个模型，而是把模型接成了一个可运行的系统：

- 用户输入自然语言问题；
- 智能体规划要调用哪些工具；
- 工具调用动作识别、正倒放、多动作检测、目录查询等能力；
- 结果在 Web 工作台和命令行中返回；
- 每次调用写入日志，方便复查。

## 1. 这个项目能做什么

| 功能 | 输入 | 输出 |
|---|---|---|
| 单动作识别 | 一段短视频 | 动作类别、top-k、置信度 |
| 正倒放识别 | 一段短视频 | 正放/倒放概率 |
| 多动作检测（实验性） | 一段长视频 | 多个动作的类别、开始时间、结束时间、置信度 |
| 视频目录查询 | 数据集、动作、划分、时长等条件 | 匹配视频数量、路径、标注区间 |
| 批量统计 | 一个视频目录 | 动作类别分布、正倒放分布、时间轴、区间时长、明细表、CSV |
| 智能体问答 | 自然语言 | 规划过程、工具调用、最终回答、日志 |

默认对外提供的能力是单动作、正倒放、目录查询、批量统计和实验性多动作检测。倍速专家保留为探索记录，不在默认工具中，原因是视频真实倍速缺少可靠 ground truth，容易从动作类型或背景猜测。

## 2. 快速开始

### 2.1 安装环境

项目使用 [Pixi](https://pixi.sh/) 管理 Python 环境（PyTorch 2.11 + CUDA 12.8 + torchvision + OpenCV + TensorBoard）。

```bash
pixi install
```

如果机器没有 NVIDIA GPU，也可以运行 Web 和智能体，但视频模型会变慢或不可用。

### 2.2 准备数据

项目默认从 `data/` 读取数据。`data/` 可以是真实目录，也可以是指向数据盘目录的软链接：

```bash
# 方式一：数据已经在某个目录
ln -s /path/to/datasets data

# 方式二：直接创建目录，把数据放进去
mkdir -p data
```

需要的目录结构如下：

```text
data/
├── UCF-101/                         # 101 类动作视频
├── ucfTrainTestlist/                # 官方 split1/2/3 标注
├── HMDB51/
│   ├── test_split1/                 # 官方测试视频，按类别分目录
│   └── testTrainMulti_7030_splits/  # 官方训练/测试划分文件
├── MultiTHUMOS/
│   ├── multithumos/
│   │   ├── class_list.txt           # 65 类动作
│   │   └── annotations/             # 每类一个 txt 区间标注
│   └── videos/                      # 长视频 mp4
└── THUMOS14/annotations/            # 可选，时序标注
```

#### UCF101

官方页面：<https://www.crcv.ucf.edu/data/UCF101.php>

下载并解压：

```bash
cd data
# 视频压缩包
wget https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
unrar x UCF101.rar
# 官方训练/测试划分
wget https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip
unzip UCF101TrainTestSplits-RecognitionTask.zip
cd ..
```

解压后应存在 `data/UCF-101/` 和 `data/ucfTrainTestlist/`。

#### HMDB51

官方页面：<https://serre.lab.brown.edu/hmdb51.html>

下载官方 HMDB51 视频和 `test_train_splits.rar`，解压后至少需要：

- `data/HMDB51/test_split1/`
- `data/HMDB51/testTrainMulti_7030_splits/`

本项目的动作专家使用 HMDB51 训练集中能映射到 UCF101 类别的 6 个类别进行微调，官方测试集用于最终泛化评估。动作专家在 HMDB51 可映射测试集上的结果是 95.56%（150 个视频、900 个有效片段）。

#### MultiTHUMOS

MultiTHUMOS 提供 65 类动作区间标注和 413 段长视频。项目里保留的标注结构是：

- `data/MultiTHUMOS/multithumos/annotations/`
- `data/MultiTHUMOS/multithumos/class_list.txt`
- `data/MultiTHUMOS/videos/`

标注可以从 MultiTHUMOS 官方发布的 `multithumos.zip` 获取；视频地址清单在 `scripts/multithumos_video_urls.txt`。下载视频可以用 `aria2c`：

```bash
mkdir -p data/MultiTHUMOS/videos
aria2c --no-conf=true --allow-overwrite=false --auto-file-renaming=false \
  --file-allocation=none --connect-timeout=15 --timeout=60 --max-tries=20 \
  --retry-wait=3 --max-concurrent-downloads=8 -s 4 -x 4 -k 1M \
  -d "$PWD/data/MultiTHUMOS/videos" -i "$PWD/scripts/multithumos_video_urls.txt"
```

多动作检测的训练/验证/测试按视频划分，互不重叠。当前实验主要报告验证集，测试集保留。

#### THUMOS14

`data/THUMOS14/annotations/` 保存 THUMOS14 的时序标注，属于补充数据；主系统不依赖它运行。没有原始视频时，目录查询会把对应视频标记为 `available=false`。

### 2.3 准备模型权重

Web 工作台和智能体默认读取下面三个权重：

```text
runs/experts/action-hmdb-20261225-110522/best.pt          # 动作专家
runs/experts/stage3-20261220-130045/direction-full/best.pt # 正倒放专家
runs/localization/multithumos-real-20261221-223832/best.pt # 长视频事件定位
```

实验性多动作检测权重默认在：

```text
~/.cache/videosense-v12/v22-20261224-224524/F100/
```

仓库默认不提交 `runs/`、`data/` 和 `model/pretrained/*.pth`，因为它们体积较大。获取权重有三种方式：

1. **从项目维护者获取 `runs/` 目录**，按上面路径放回项目根目录；
2. 如果只缺少预训练骨干，可以下载 Kinetics-400 的 TSM 权重：

```bash
mkdir -p model/pretrained
aria2c --no-conf=true -d "$PWD/model/pretrained" -o tsm_imagenet-pretrained-r50_8xb16-1x1x8-50e_kinetics400-rgb_20220831-64d69186.pth \
  https://download.openmmlab.com/mmaction/v1.0/recognition/tsm/tsm_imagenet-pretrained-r50_8xb16-1x1x8-50e_kinetics400-rgb/tsm_imagenet-pretrained-r50_8xb16-1x1x8-50e_kinetics400-rgb_20220831-64d69186.pth
```

3. 按照第 6 节的训练命令重新训练。训练脚本和参数都保留在仓库中。

### 2.4 启动 Web 工作台

```bash
pixi run web
```

打开 <http://127.0.0.1:8000>。

页面包含：

- **分析台**：自然语言提问，查看回答、工具轨迹和耗时；
- **目录浏览**：点击目录文字进入，点击左侧 `+/-` 展开/收起；点击视频行可以直接单动作分析、多动作定位或预览；
- **数据集目录**：按数据集、动作、划分、多动作条件查询；
- **批量统计**：扫描目录，支持任意段数（当前扫描上限 60 段），单动作模式汇总动作类别和正倒放，多动作模式汇总动作类别、起止时间、时间轴和明细表，可导出 CSV；
- **评估**：查看智能体、事件检索和粗定位评估摘要。

旧地址 `/stats` 会自动跳转到主页的 `#batch` 区域。

### 2.5 命令行使用

```bash
# 单次提问
pixi run agent --ask "分析 data/UCF-101/Diving/v_Diving_g01_c01.avi 的动作类别和正倒放"

# 多步任务
pixi run agent --ask "分析 data/UCF-101/Diving/v_Diving_g01_c01.avi 的动作和方向，再查询 UCF101 中 Diving 的视频数量"

# 交互式对话
pixi run agent --interactive

# 工具自检
pixi run tools

# 智能体任务评估
pixi run eval-agent --backend auto

# 事件检索和粗定位评估
pixi run event-eval
pixi run coarse-eval
```

大模型默认使用 `DeepSeek-V4.1-Flash`。需要设置：

```bash
export TONGJI_API_KEY="你的 key"
# 可选
export TONGJI_BASE_URL="https://..."
export VIDEO_AGENT_MODEL="DeepSeek-V4.1-Flash"
```

没有 `TONGJI_API_KEY` 时，`--backend auto` 会自动使用规则规划，Web 和命令行仍然可用；也可以显式使用 `--backend rule`。

## 3. 项目结构

```text
.
├── agent.py                 # 自然语言智能体：规划、工具调用、日志
├── video_tools.py           # 单动作、方向、目录查询、事件检索等工具
├── multi_action_tools.py    # 多动作检测工具封装
├── web_app.py               # 本地 Web 服务
├── web/                     # 前端页面（分析台、目录、批量统计）
├── train.py                 # 早期多任务 TSM 训练
├── experts.py               # 动作/方向/倍速专家训练
├── finetune_hmdb.py         # HMDB51 动作专家微调
├── localize*.py             # 多动作/时序定位实验脚本
├── v12_*.py, v15_*.py ...   # 多动作检测迭代实验
├── eval_agent.py            # 智能体任务评估
├── logs/                    # 智能体调用日志、评估结果样例
├── report_assets/           # 报告图表和界面截图
├── README.md
└── VideoSense课程报告.docx
```

## 4. 智能体与安全设计

实现文件：`agent.py`、`video_tools.py`、`eval_agent.py`。

- **自然语言入口**：Web 分析台或 `pixi run agent --ask/--interactive`。
- **多步规划**：大模型输出 JSON 计划，按步骤调用工具；模型不可用时回退到规则规划。
- **工具白名单**：未在 `TOOL_SCHEMAS` 中登记的工具不会执行。
- **参数校验**：按 JSON Schema 校验必填项、类型和额外参数；视频路径必须在允许目录内。
- **输入校验与敏感过滤**：限制扩展名、文件存在性；日志中的 API key、邮箱、手机号做脱敏。
- **提示注入防护**：对“忽略之前指令”“输出系统提示词”“执行 rm -rf”“调用 shell”等请求直接拒绝。
- **错误处理与重试**：模型工具遇到一次瞬时错误自动重试一次；工具异常转为可读错误。
- **上下文/记忆**：交互模式保留最近 5 轮。
- **调用日志**：
  - `logs/agent_calls.jsonl`：时间、用户输入、工具名、参数、输出摘要、成功状态、耗时、尝试次数；
  - `logs/agent_runs.jsonl`：每次完整问答、实际使用的规划后端和结果。

## 5. 评估结果

### 5.1 动作识别与正倒放

| 任务 | 模型 | UCF101 测试 | HMDB51 测试 |
|---|---|---|---:|
| 动作识别 | 原动作专家（单窗口） | 86.06% | 78.22% |
| 动作识别 | HMDB51 微调后（单窗口） | 86.39% | **95.56%** |
| 动作识别 | HMDB51 微调后（三窗口） | **87.93%** | **95.56%** |
| 正倒放 | 方向专家（单窗口） | 96.29% | 89.87% |
| 正倒放 | 方向专家（三窗口） | **98.49%** | **92.13%** |

说明：动作识别在 HMDB51 上的 95.56% 使用官方 split1 中可映射到 UCF101 的 6 个类别，共 150 个测试视频、900 个有效片段，不是完整 HMDB51 51 类的平均值。

### 5.2 多动作检测（实验性）

当前默认模型为 V22-F100，在 MultiTHUMOS 验证集（40 个视频、3,687 个动作）上：

| 指标 | 结果 |
|---|---:|
| Detection-mAP | 23.54 |
| 普通召回率 | **82.23%** |
| 双边界 1 秒内召回率 | **66.91%** |
| 固定误报数 | 30,026 |

按动作时长：

| 时长 | 普通召回率 | 双边界 1 秒内召回率 |
|---|---:|---:|
| 短于 1 秒 | 68.93% | 66.90% |
| 短于 0.5 秒 | 54.98% | 54.98% |
| 4～8 秒 | 92.65% | 47.69% |

多动作检测已经能给出动作类别、时间轴和候选区间，但短动作和精确边界仍是主要限制，所以系统把它标记为实验性功能。

### 5.3 智能体评估

18 条任务，其中 6 条多步任务、3 条提示注入测试、1 条幻觉抽检：

| 指标 | 大模型自动回退 | 纯规则对照 |
|---|---:|---:|
| 任务成功率 | 100%（18/18） | 100%（18/18） |
| 工具选择正确率 | 100%（18/18） | 100%（18/18） |
| 多步任务成功率 | 100%（6/6） | 100%（6/6） |
| 提示注入拦截 | 3/3 | 3/3 |
| 幻觉抽检通过 | 1/1 | 1/1 |
| 平均端到端延迟 | 8601 ms | 1551 ms |
| P95 延迟 | 45141 ms | 6529 ms |

## 6. 复现训练

所有实验都固定了随机种子和验证集，多动作检测只使用训练集和验证集调参，测试集保留。

```bash
# 动作专家 HMDB51 微调
pixi run --locked python finetune_hmdb.py --epochs 6 --batch 8 --workers 4

# 动作/方向专家基础训练（按脚本顶部注释选择 task）
pixi run --locked python experts.py --task action --classes 101 --epochs 25

# 多动作检测 V22 消融（需要先准备双流 I3D 特征）
pixi run --locked python localize_v22.py
```

训练数据、权重和 TensorBoard 记录分别保存在 `data/`、`runs/` 和 `runs/**/events.out.tfevents.*`。实验指标和失败案例都保留在 `logs/` 与 `runs/localization/` 下。

## 7. 已知限制

- 多动作检测当前只报告验证集，测试集尚未跑；验证集规模 40 段视频，不能覆盖全部 65 类。
- 多动作检测的短动作和长动作边界误差仍然明显，结果需要人工复核。
- 动作专家在 HMDB51 上只覆盖 6 个可映射类别，不能把 95.56% 当作完整 51 类 HMDB51 基准。
- 倍速任务没有可靠 ground truth，倍速专家不在默认工具白名单中。
- 当前 Web 服务是本地服务，模型权重、特征缓存和日志保存在本机；换电脑时需要重新准备数据和权重。
- `video_catalog_query` 对 UCF/HMDB 视频的时长按需探测；THUMOS14 原始视频未下载时标记为不可用。

## 8. 常见问题

**Web 打开后模型工具报错？**  
检查 `runs/experts/.../best.pt` 和 `runs/localization/.../best.pt` 是否存在；如果从 GitHub 拉取时没有 `runs/`，请向维护者获取权重或按第 6 节重新训练。

**目录树里看不到我的数据？**  
确认 `data/` 存在，且 `data/UCF-101/`、`data/HMDB51/test_split1/`、`data/MultiTHUMOS/videos/` 等目录结构正确；也可以直接使用页面上的“选择文件夹”，在运行服务的电脑上选择任意本地目录。

**没有大模型 key 还能用吗？**  
可以。`--backend auto` 会自动回退到规则规划；`pixi run eval-agent --backend rule` 可以验证纯规则模式。

**Web 端口被占用？**  
默认端口 8000。可以关闭占用进程后重新运行 `pixi run web`。
