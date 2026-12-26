# 提交前检查清单

## 1. 当前已完成

- [x] MetaQA 2-hop 数据、固定 400/100/500 样本切分
- [x] A*、MCTS、遗传算法、大模型关系链语义引导、TF-IDF 对比检索、温度校准与拒答
- [x] 500 题固定测试集完整评估与逐题结果
- [x] 论文 DOCX（12 页，含封面、摘要、正文、4 图 4 表、参考文献）
- [x] 论文 PDF（由最新 DOCX 渲染，12 页）
- [x] 可运行后端 + 前端页面（标准库 HTTP 服务）
- [x] 55 秒、1280×720、H.264 的 DEMO 视频
- [x] README、实验复现脚本、冒烟测试、图表生成脚本
- [x] 本地 Git 仓库初始化与提交（不含密钥和原始 API 缓存）

## 2. 已填信息与唯一剩余项

以下信息已写入 `paper/cover.json`，并已重新生成论文封面和正文作者行：

- 姓名：温家浩
- 学号：202425220222
- 专业：软件工程

学院按模板填“数学与信息学院（软件学院）”，指导教师“王美华 副教授”，拟投期刊“无”，提交日期“2027年1月”。

**唯一尚待填写：GitHub 仓库网址。** 在 GitHub 建好仓库并上传后，把链接填入 `paper/cover.json` 的 `github` 字段，再重新生成封面与 PDF 即可：

```powershell
python paper/build_paper.py
# 然后重新用 Word/WPS 导出 PDF；或让助手帮你重导
```

提交文件名按课程说明使用：`学号_姓名_论文名.docx` 或 `.pdf`。建议 PDF 与 DOCX 都保留。

## 3. GitHub 上传

1. 在 GitHub 新建公开仓库，例如 `hybrid-kgqa-course-project`。
2. 在 `ai-kgqa-project` 目录推送本地仓库（仓库已初始化并有提交）。
3. 将 GitHub 链接填入 `paper/cover.json` 的 `github` 字段，重新生成封面与 PDF。
4. 确认仓库没有 `.secrets/`、`.env`、`cache/llm/`；`cache/guidance/`、`cache/usage.json` 是离线演示所需的非敏感缓存，应保留。
5. 交作业前不要公开在对话里出现过的 API key；建议在千问控制台撤销重建。

## 4. 学习通提交

- 截止：2027 年 1 月 10 日前（以老师通知为准）
- 平台：学习通 → 2026 秋季学期《人工智能》期末考查：课程论文
- 提交：最终 PDF（及 WORD 版） + GitHub 链接；如需可附 `Hybrid-KGQA_1min_demo.mp4`
- 说明：课程说明要求演示视频不超过 1 分钟，本包中的视频为 55 秒

## 5. 快速复核命令

```powershell
# 项目根目录 ai-kgqa-project
python -m unittest discover -s tests -v
python scripts/run_experiments.py
python -m kgqa.webapp --port 8765
# 打开 http://127.0.0.1:8765/
```

最终指标应复现为：Exact 495/500（99.0%），Macro-F1 0.9933，平均评估路径 152.65（BFS 603.12），校准后 ECE 0.0069，总 tokens 389,782（含探测调用）。
