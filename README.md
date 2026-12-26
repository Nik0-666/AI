# Hybrid-KGQA：融合 A*/MCTS、遗传算法与大模型语义引导的知识图谱多跳问答

人工智能选修课期末课程论文（A 路线·方法型）配套项目。系统在 MetaQA 2-hop 电影知识图谱上完成两跳问答，输出**答案、可回溯的图谱路径、候选关系链和校准置信度**；当置信度不足时主动拒答。

GitHub 仓库：<https://github.com/Nik0-666/AI>

> 当前实验设置：400 条训练题作为小型检索记忆库，400 条开发题（其中 300 条优化权重、100 条验证选模），100 条独立校准题，500 条固定随机测试题。测试集答案集精确匹配 **495/500（99.0%）**，宏平均 F1 **0.9933**；平均实例化路径数 **152.65**，对比 BFS 的 **603.12** 减少约 **74.7%**。

## 1. A 路线模块与代码对应

| 路线要求 | 实现 |
|---|---|
| A* 经典启发式搜索 | `src/kgqa/search.py::astar`，以关系动作前缀为宏状态，`g=Σ(1-prior)`，含乐观启发式 `h` 与 beam 限宽 |
| MCTS | `src/kgqa/search.py::mcts`，PUCT 选择，3 次轻量模拟补充分支；终局奖励为归一化路径分 |
| 遗传算法优化 | `src/kgqa/ga.py::optimize`，实数编码，锦标赛选择、混合交叉、高斯变异；只使用开发数据 |
| 大模型语义引导 | `src/kgqa/prompts.py` 让 `qwen3.7-flash` 给两条关系动作组成的候选链打分；`enable_thinking=false`，输出 JSON；不直接生成答案 |
| 对比检索增强 | `src/kgqa/retrieval.py::TfidfRetriever`，字符/词 bigram TF-IDF；检索训练问题并区分支持当前关系链的正例与反例 |
| 小样本特征校准 | `scripts/run_experiments.py` 中的温度缩放与拒答评估；在 100 条 dev_cal 上选择 T=0.2，阈值 0.85 |
| 幻觉抑制 | 答案必须为图谱实体，路径可回溯；低置信度拒答。测试集 500 题中拒答 4 题，其中 2 题原本错误；已作答 496 题的准确率 99.40% |

## 2. 目录

```text
ai-kgqa-project/
├── data/
│   ├── metaqa/                 # MetaQA 知识图谱与 2-hop 原始划分
│   └── samples/                # 固定随机种子的 dev_opt/dev_cal/test/train_memory
├── src/kgqa/
│   ├── data.py                 # 图加载、关系动作、答案集
│   ├── llm.py                  # Qwen API 客户端、缓存、token 硬上限
│   ├── prompts.py              # 关系链语义引导 prompt 与解析
│   ├── features.py             # 候选关系链特征
│   ├── retrieval.py            # TF-IDF 对比检索
│   ├── search.py               # BFS / A* / MCTS
│   ├── ga.py                   # 遗传算法
│   ├── pipeline.py             # 冻结的最终系统配置
│   └── webapp.py               # 标准库 HTTP 服务和 API
├── web/                        # 单页前端（HTML/CSS/JS，无外部依赖）
├── scripts/
│   ├── download_data.py        # 从 hf-mirror 下载 MetaQA 2-hop
│   ├── make_samples.py         # 固定切分与随机样本
│   ├── score_questions.py      # 批量调用 LLM（缓存 + 预算）
│   ├── run_experiments.py      # 全部基线/消融/校准指标
│   ├── build_figures.py        # 论文图表
│   └── record_demo.py          # Playwright 真实运行录屏 → MP4
├── results/                    # 指标、逐题结果、图表、界面截图
├── paper/                      # 课程论文 DOCX/PDF 及源稿
├── tests/                      # 无第三方依赖的冒烟测试
├── cache/                      # 展开的 guidance/usage 随仓库保留；原始 API 响应不入库
├── README.md
└── requirements.txt            # 运行时仅依赖 Python 标准库
```

## 3. 环境与启动

要求：Python 3.10+（开发和实验使用 3.12）。不需要第三方运行时库，也不需要 GPU。`numpy`/`Pillow` 只在重新生成论文图表时使用（本机已有）。

```powershell
python scripts/download_data.py
python scripts/make_samples.py
python -m unittest discover -s tests -v

# 启动本地演示
$env:PYTHONPATH = "src"
python -m kgqa.webapp --port 8765
# 浏览器打开 http://127.0.0.1:8765/
```

演示默认只使用仓库内已缓存的 1000 道题的 LLM 语义分数，不会在点击时继续消耗 API tokens。若要输入一个全新的问题：

```powershell
$env:QWEN_API_KEY = "你的key"     # 或放到项目 .secrets/qwen_api_key.txt
$env:KGQA_ALLOW_LIVE_LLM = "1"    # 明确允许在线调用
```

首次调用新问题会请求 Qwen 平台并写入 `cache/llm/`，同时受 `QWEN_MAX_TOKENS`（默认 400000）约束。仓库不包含任何 API key；`.secrets/`、`.env`、原始 API 响应和浏览器缓存被 `.gitignore` 排除。为让克隆后的项目能离线演示和复核，`cache/guidance/*.jsonl`（LLM 返回的关系链分数）与 `cache/usage.json` 会随仓库提交；它们不含认证信息。

DEMO 视频是**真实运行录屏**：Playwright 自动打开本地前端，选择问题、点击“开始推理”、等待后端结果并滚动查看输入输出；不是幻灯片或手工拼接的界面截图。重新录制需要本机 Edge 和可写的临时目录：

```powershell
python -m pip install --target .video-tools playwright imageio-ffmpeg
$env:PYTHONPATH = ".video-tools"
$env:PLAYWRIGHT_BROWSERS_PATH = "$PWD\.video-tools\pw-browsers"
python -m playwright install ffmpeg
python scripts/record_demo.py --port 8765
```

## 4. 复现 LLM 语义分数（可选）

论文/实验的 1000 道题（400 dev_opt、100 dev_cal、500 test）已带有缓存；仅需重跑实验时不必再调用 API：

```powershell
python scripts/run_experiments.py
```

若要从零重建缓存：

```powershell
$env:QWEN_API_KEY = "你的key"
python scripts/score_questions.py --sample dev_opt --workers 4
python scripts/score_questions.py --sample dev_cal --workers 4
python scripts/score_questions.py --sample test --workers 4
python scripts/run_experiments.py
```

- 端点：`https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1`
- 模型：`qwen3.7-flash`，`enable_thinking=false`，`temperature=0`，`max_tokens=100`
- 一道题只调用一次，A*、MCTS、GA 共用该题缓存
- 实测总调用 1011 次（含 11 次提示连通性探测），输入 360,470 + 输出 29,312 = **389,782 tokens**；按官方 qwen3.7-flash 价目估算 **¥0.0955**。详见 `cache/usage.json` 与 `results/metrics.json`。
- 响应缓存键包含 prompt 版本、完整消息和请求体；重复运行不会重复扣费。

## 5. 实验一览

完整结果见 `results/metrics.json`；逐题结果见 `results/predictions_test.jsonl`。

| 变体 | 测试集 Exact | Macro-F1 | 平均评估路径 |
|---|---:|---:|---:|
| BFS + 词面启发式（无 LLM/检索/训练） | 207/500 = 41.4% | 0.4248 | 603.1 |
| A* + LLM 语义引导（初始权重） | 463/500 = 92.6% | 0.9346 | 71.5 |
| A*+MCTS+LLM+GA（无检索特征） | 482/500 = 96.4% | 0.9671 | 152.7 |
| **完整系统** | **495/500 = 99.0%** | **0.9933** | **152.7** |
| BFS 全部候选 + 最终重排（上界参考） | 497/500 = 99.4% | 0.9956 | 603.1 |

消融（完整系统逐项去掉）：

| 设置 | 测试集 Exact | 说明 |
|---|---:|---|
| 去 MCTS（只保留 A* 候选） | 494/500 = 98.8% | 少 1 题，路径更省；MCTS 增益较小 |
| 去对比检索特征 | 480/500 = 96.0% | 下降 3.0 个百分点，是本轻量设置下最大的单模块增益 |
| 用初始人工权重替代 GA | 493/500 = 98.6% | 下降 0.4 个百分点（2 题） |
| 去掉校准/拒答 | 500 题全部作答 | 原始 ECE 0.125；校准后 ECE **0.0069**，Brier 0.0301→0.0077 |

**校准与拒答（完整系统）**：在 test 500 题上，阈值 0.85，覆盖率 99.2%（496/500 作答），已作答准确率 99.40%，4 次拒答中有 2 次原本会答错；所有答案均为知识图谱实体（unsupported entity rate = 0）。

## 6. 结果解读与局限

- 准确率上限主要来自 MetaQA 的模板化特征和 TF-IDF 对比检索：**400 条检索记忆**已经很强，这是本实验设置下检索增益大的原因，但不代表在其他开放域 KGQA 上也能达到 99%。
- 汇总的“评估路径”是各候选关系链对应具体 KG 两跳路径的条数去重求和，不是运行时间；A* 和 MCTS 的候选池会重叠，按并集去重统计。
- 完整系统比 BFS+最终重排的 497 题少 2 题（0.4 个百分点，统计上不显著），但平均评估路径从 603.1 降到 152.7，符合“用搜索成本换候选精度”的取舍。
- LLM 语义引导使用一次性的关系链先验，不是 LLM 直接生成答案；错误主要发生在需要“同一导演/编剧/合演”语义、且作者/演员等实体类型歧义的问题上。
- 目前只覆盖 2-hop、电影领域、英文问题；3-hop、开放域中文知识图谱、在线实时更新未实现。
- 校准阈值与温度来自 100 条独立 dev_cal；这是一个小样本设置，在更大/更难的测试分布上应重新校准。
- **LLM 费用与隐私**：本仓库不提交 API key。当前工作区用于实验的 key 应视为已暴露，交作业后建议在控制台撤销并重新生成。

## 7. 课程交付对应

- 论文：`paper/` 下的 DOCX 和 PDF。
- 系统：`src/kgqa/webapp.py` + `web/`，符合前端/后台要求。
- demo：`paper/Hybrid-KGQA_1min_demo.mp4` 是 36 秒、1280×720 的**真实网页交互录屏**（Playwright 操作本地运行中的前端，含两次推理、滚动查看路径与证据、以及拒答案例）；`paper/DEMO_1min.md` 给出逐段说明；`results/screenshots/` 下有界面截图及录屏抽帧核对图。
- 提交前清单：`paper/SUBMISSION_CHECKLIST.md`（列出仍需填写的封面信息、GitHub 步骤与学习通提交项）。
- GitHub：本地已组织成可提交的仓库结构；上传前只需补充作者信息与仓库地址，并确认没有 `.secrets/`、`.env`、原始 `cache/llm/` 被加入版本控制（`cache/guidance/` 与 `cache/usage.json` 为离线演示用的非敏感缓存，应保留）。

## 8. 数据来源与引用

MetaQA（MoviE Text Audio QA）由 Zhang 等人发布，采用 Creative Commons Public License Attribution 3.0 Unported。本实验使用其 **2-hop vanilla** 文本子集及配套电影知识图谱；下载脚本只取 `kb/kb.txt` 和 `2-hop/vanilla/qa_{train,dev,test}.txt`。数据镜像为 Hugging Face 上的 `camazlucas/MetaQA`（经 `hf-mirror.com` 下载）。

```bibtex
@inproceedings{zhang2018variational,
  title={Variational Reasoning for Question Answering with Knowledge Graph},
  author={Zhang, Yuyu and Dai, Hanjun and Kozareva, Zornitsa and Smola, Alexander J. and Song, Le},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2018}
}
```
