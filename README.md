# 电商客服 FAQ 自动问答系统

《深度学习实践》大作业 · **进阶题 4：开发一个简易购物自动问答系统（电商客服 FAQ 自动应答）**

本目录是完整交付物：数据集与构造脚本、意图分类/检索/槽位/拒识代码、实验指标与日志、图表、Flask Web Demo、约 54 秒屏幕演示视频、Word/PDF 报告。

> 店铺“星选商城”、订单、商品和客服规则均为课程实验用虚构数据，不涉及真实用户隐私或真实交易。

## 1. 结果摘要

| 指标 | 数值 |
| --- | ---: |
| 意图类别 | 20 |
| FAQ 知识库 | 300 条 |
| 训练 / 开发 / 测试问法 | 420 / 120 / 120 |
| 部署意图模型 | 字符级 TextCNN（166,576 参数） |
| 测试意图准确率 | **98.3%** |
| 测试 Macro-F1 | **98.3%** |
| 测试覆盖率 | **100%** |
| 答案正确率 | **98.3%** |
| 明显域外拒识率 | **100%**（30/30） |
| 边界域外拒识率 | **13.3%**（2/15，主要局限） |
| 平均 / P95 延迟 | **3.04 ms / 5.10 ms**（GTX 1650） |

关键消融：

- 意图先验使检索 Recall@1 从 **0.350** 提升到 **0.925**；
- 领域词门控使明显域外拒识率从 **23.3%** 提升到 **100%**；
- 规则后处理使端到端准确率从 **96.7%** 提升到 **98.3%**。

## 2. 目录结构

```text
ecommerce_faq_out/
├─ code/
│  ├─ data_builder.py          构造 FAQ 知识库、训练/开发/测试/OOD 数据
│  ├─ preprocess.py            归一化、jieba 分词、字符编码
│  ├─ models.py                TextCNN / BiLSTM-Attn / Transformer
│  ├─ train_intent.py          传统基线 + 深度模型训练（5 个种子）
│  ├─ retrieval.py             BM25 + 字符 TF-IDF + 意图先验
│  ├─ slots.py                 槽位抽取、模拟订单/商品、规则
│  ├─ qa_engine.py             端到端问答引擎（含拒识/多轮）
│  ├─ evaluate.py              检索/阈值调参、端到端评估、消融
│  ├─ make_figures.py          报告图表
│  ├─ app.py                   Flask Web Demo
│  ├─ record_demo.py           Playwright 录屏 + 字幕 + MP4 合成
│  └─ build_report_docx.py     Markdown → Word
├─ data/
│  ├─ raw/                     知识库、各 split JSONL、店铺规则
│  └─ processed/               数据统计、全量问法 CSV
├─ results/
│  ├─ checkpoints/             传统模型与深度模型权重
│  ├─ metrics/                 意图/检索/端到端/消融/预测结果
│  ├─ figures/                 图表与 Demo 截图
│  ├─ logs/                    数据构造、训练、评估、录屏日志
│  └─ demo_video/              Playwright 原始页面录屏
├─ demo/
│  ├─ templates/               Flask 页面模板
│  ├─ static/                  CSS / JS
│  └─ PB23231832+赵鹏程+电商客服FAQ自动问答系统.mp4
├─ report/
│  ├─ PB23231832+赵鹏程+电商客服FAQ自动问答系统.md
│  ├─ PB23231832+赵鹏程+电商客服FAQ自动问答系统.docx
│  ├─ PB23231832+赵鹏程+电商客服FAQ自动问答系统.pdf
│  ├─ equations/               报告公式源图片
│  └─ figures/                 报告插图
└─ requirements.txt
```

## 3. 环境

测试环境：

- Windows 11
- Python 3.14.4
- PyTorch 2.11.0+cu128
- NVIDIA GTX 1650 4 GB
- scikit-learn 1.9.1、jieba 0.42.1、Flask 3.1.3、OpenCV 5.0

安装：

```powershell
cd ecommerce_faq_out
python -m pip install -r requirements.txt
```

说明：`requirements.txt` 给出的是最低可用版本；如果使用其他 Python/PyTorch 版本，建议先确认 `torch.cuda.is_available()` 和 `opencv-python` 可正常导入。

## 4. 复现步骤

```powershell
# 0) 可选：设置 UTF-8，避免 Windows 控制台中文乱码
$env:PYTHONUTF8 = "1"

# 1) 生成数据（知识库 300、训练 420、开发 120、测试 120、OOD 30/20/15）
python code/data_builder.py

# 2) 训练意图模型（传统基线 + TextCNN/BiLSTM/Transformer，5 个种子）
python code/train_intent.py

# 3) 检索/阈值调参 + 端到端评估 + 消融
python code/evaluate.py

# 4) 生成报告图表
python code/make_figures.py

# 5) 启动 Web Demo
python code/app.py
# 浏览器打开 http://127.0.0.1:7860

# 6) 可选：重新生成自动合成演示（需先启动 app.py；输出 demo/自动合成演示.mp4，不会覆盖提交视频）
python code/record_demo.py

# 7) 生成 Word 报告
python code/build_report_docx.py
```

PDF 由 LibreOffice Kit 导出（本机 Word COM 导出会卡住，因此使用 LibreOffice Kit）：

```powershell
$node = "C:\Users\Administrator\AppData\Local\Programs\DeepSeek Harness\resources\runtime\primary-runtime\dependencies\node\bin\node.exe"
$cli  = "C:\Users\Administrator\AppData\Local\Programs\DeepSeek Harness\resources\app.asar.unpacked\dsh\node_modules\@deepseek-ai\libreoffice-kit\lib\cli.js"
& $node $cli convert --input "report\PB23231832+赵鹏程+电商客服FAQ自动问答系统.docx" --output "report\PB23231832+赵鹏程+电商客服FAQ自动问答系统.pdf"
```

## 5. 数据构造说明

- 每个意图 10 个问法模板、4 组槽位；
- 知识库：模板 0-3 × 槽位 0-3，每意图 15 条；
- 训练集：知识库问法 + 模板 4-9 × 槽位 0，每意图 21 条；
- 开发集：模板 4-9 × 槽位 2，每意图 6 条；
- 测试集：模板 4-9 × 槽位 3，每意图 6 条；
- 训练/开发/测试问法不重复，重叠检查为 0；
- OOD：明显域外 30 条、域外开发 20 条、含领域词边界域外 15 条。

详细规则见 `data/raw/store_policy.md`，统计见 `data/processed/dataset_stats.json`。

## 6. 模型与系统

- **意图分类**：TF-IDF+LR、TF-IDF+LinearSVC、TextCNN、BiLSTM-Attention、Transformer；按验证集 Macro-F1 选择 TextCNN（差异 0.005 内优先轻量模型）。
- **检索**：BM25 + 字符 n-gram TF-IDF，加入意图先验；开发集网格搜索得到 α=0、β=3。
- **槽位**：订单号、商品、城市、金额、发票类型、快递公司等；内置 5 个模拟订单。
- **拒识**：领域关键词门控 + 意图置信度 + 检索词面分数 + 多意图规则。
- **Web Demo**：左侧对话，右侧实时显示意图/置信度/检索得分/上下文/Top-3 来源。

## 7. 演示视频

文件：`demo/PB23231832+赵鹏程+电商客服FAQ自动问答系统.mp4`

- 1664×862，30 fps，约 54 s；
- 内容：真实页面屏幕录制，覆盖打开页面、订单查询、切换订单、多轮追问和 FAQ 咨询；
- 录制方式：本人使用屏幕录制完成；
- 不含人脸，仅屏幕操作。

视频约 41 MB，低于 GitHub 单文件 100 MB 限制，可直接随仓库提交。

## 8. 代码仓库

远程仓库：`https://github.com/zpc5086-droid/deep-learning-practice`。在本地完成提交后执行：

```powershell
git init
git add code data demo report README.md requirements.txt
git commit -m "feat: ecommerce FAQ QA system"
git branch -M main
git remote add origin https://github.com/zpc5086-droid/deep-learning-practice.git
git push -u origin main
```

推送后，确认仓库为 Public，并检查报告封面和附录 E 中的链接是否与仓库地址一致。

## 9. 已知局限

- 数据集为自建模板数据，规模和真实分布有限；
- 含领域词的边界域外问题拒识率仅 13.3%，关键词门控无法理解语义边界；
- 多意图问法用规则兜底，规则不可扩展；
- 多轮只做了案例评估，没有系统多轮测试集；
- 模拟订单接口不能直接用于真实业务，真实上线还需鉴权、脱敏、敏感词过滤、人工兜底和监控。

这些局限在报告第 8 章有详细讨论。
