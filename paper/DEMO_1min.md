# Hybrid-KGQA · 真实项目运行 DEMO 说明

## 成片

`paper/Hybrid-KGQA_1min_demo.mp4` 是 **36 秒、1280×720、25 fps、H.264** 的真实运行录屏，没有配音和 PPT 动画。

录制方式：`scripts/record_demo.py` 用 Playwright 在隔离的 Edge 浏览器中打开**本地运行中的** `python -m kgqa.webapp` 页面，实际操作下拉框、点击“开始推理”按钮、等待后端返回，并滚动查看答案、推理链、候选打分、检索证据、搜索统计和拒答结果。视频是浏览器页面的真实输出，不是幻灯片、手工拼图或前期截图视频。

## 成片里发生了什么

| 约略时间 | 画面 | 说明 |
|---|---|---|
| 0–4 s | 页面顶部 | 可见 Hybrid-KGQA 标题、示例下拉框、问题输入框和“开始推理”按钮 |
| 4–12 s | **test-9** 正常答题 | 在页面选择“正常·演员→编剧”样例，点击按钮；出现答案 **Adrian Mitchell、Geoffrey Skelton、Peter Weiss**、校准置信度 **99.7%**，随后看到关系链 **S- → W+** 和候选链打分 |
| 12–20 s | 向下滚动 | 显示“对比检索证据”和“搜索过程”：7 条评估路径、BFS 需 10 条、100% KG grounded |
| 20–23 s | 第二次选择 | 滚回页面顶部，在下拉框选择 **test-3014（拒答案例）**，点击“开始推理” |
| 23–30 s | 拒答结果 | 出现“证据不足·暂不作答”、置信度 **60.1%**、低于阈值 0.85；下方仍展示候选答案、路径与检索证据 |
| 30–36 s | 回到页面顶部 | 结束在问题输入区域 |

## 重新录制

需要本机 Edge、Playwright、FFmpeg 组件。依赖只放在 `.video-tools/`（不进入 Git）：

```powershell
cd ai-kgqa-project
python -m pip install --target .video-tools playwright imageio-ffmpeg
$env:PYTHONPATH = ".video-tools"
$env:PLAYWRIGHT_BROWSERS_PATH = "$PWD\.video-tools\pw-browsers"
python -m playwright install ffmpeg
python scripts/record_demo.py --port 8765
```

脚本会自己启动本地 Web 服务（若端口已有服务则复用），录完后关闭自己启动的服务。所有样例都命中本地缓存，录制过程不会调用外部 API，也不消耗 token。

## 核对方式

- 录屏元数据：36.08 秒、1280×720、25 fps、H.264 / yuv420p。
- 抽帧核对图：`results/screenshots/demo_real_contact_sheet.png`，可看到第 1 个样例、推理链、检索证据、拒答案例和回到顶部后的真实界面。
- 仍可参考 `results/screenshots/demo_test9_full.png` 与 `demo_test3014_full.png` 两张界面截图。

## 一句话总结

**A* 负责找候选，MCTS 补充分支，遗传算法调整重排权重，大模型只给关系语义先验；对比检索和置信度校准让最终答案更可靠、可追溯、可拒答。**
