# 实验五：多模态情感分析

学号：10245501467　姓名：师旭辉

GitHub 仓库：[shixuhui-ops/exp5-multimodal-sentiment-10245501467](https://github.com/shixuhui-ops/exp5-multimodal-sentiment-10245501467)

给定社交媒体文本和配对图片，预测 `positive`、`neutral`、`negative` 三类情感。项目用固定分层验证集比较文本单模态、图像单模态、早期融合和晚期融合，并分析文本清洗、图像增强及少数类阈值校准的影响。

## 数据

将课程提供的 `project5.zip` 放在项目目录的上一级。原始数据不会提交到仓库。压缩包应包含 `project5/train.txt`、`project5/test_without_label.txt` 和 `project5/data/{guid}.txt`、`{guid}.jpg`。

## 环境与运行

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_experiments.py --data-zip ../project5.zip
```

验证指标、验证预测、错误样本、图表和测试预测由运行脚本生成到 `artifacts/`。基础实验与预训练实验都使用默认随机种子 2025 和 20% 分层验证集。可用 `--seed` 和 `--validation-size` 指定这两个脚本的划分设置；完整复现使用本文给出的默认配置。脚本只从压缩包读取样本，不会把课程原始数据复制进 Git 仓库。

## 目录结构

```text
run_experiments.py   # 数据读取、特征提取、受控对比、错误分析和测试集预测
requirements.txt     # Python 依赖
README.md            # 安装、运行和实验说明
report.tex           # 实验报告源文件
package_submission.py # 校验结果并打包提交文件
run_pretrained_experiments.py # CLIP 表征与 BLIP 图像描述实验
run_dynamic_gate.py # OOF 训练的逐样本动态模态门控与重复交叉验证
run_ocr_experiments.py # OCR 第三模态及三路融合消融
run_ocr_quality_gate.py # 基于 OCR 质量特征的三模态门控
run_ocr_crop_clip.py # OCR 文字区域裁剪的 CLIP 融合消融
run_probability_ensemble.py # 多模型概率集成与 OCR 分组分析
run_final_analysis.py # 最终模型的固定配置消融与三条图文误判分析
run_ensemble_oof_cv.py # 固定权重的重复 OOF 评估
run_nested_ensemble_oof.py # 内层 OOF 调权重的嵌套评估
run_bootstrap_ci.py # 按 GUID 配对的 bootstrap 与置换检验
run_report_plots.py  # 从实际指标生成报告图表
run_reproduction.py # 按完整顺序执行、记录日志并在失败时停止
verify_submission.py # 核验最终预测、OOF 指标、PDF 与提交包
test_regressions.py # 增强配对、内层 OOF 词表隔离、消融和打包契约回归检查
finalize_report_pdf.py # 打包时自动嵌入缺失的中文 Unicode 字体映射
artifacts/           # 报告、结果摘要、图表与预测；大型缓存留在本地
```

打包命令会在项目目录上一级创建 `10245501467-师旭辉-实验五.zip`，包含源代码、报告 PDF 和测试集预测，并检查预测标签是否合法。课程原始数据不会进入压缩包。

## 方法与参考

- 文本特征：词级和字符级 TF-IDF，使用 scikit-learn。
- 图像特征：灰度方向梯度直方图与 HSV 颜色直方图，参考 Dalal 与 Triggs 的 HOG 描述子思路；另加入低分辨率 RGB 空间池化。
- 传统模型分类与概率融合：类别平衡逻辑回归、线性 SVM、sigmoid 概率校准，使用 scikit-learn。
- 预训练模型：`openai/clip-vit-base-patch32` 和 `Salesforce/blip-image-captioning-base`，通过 Transformers 加载公开权重。
- 未复用第三方仓库代码。方法来源包括 Dalal 与 Triggs 的 HOG、Radford 等人的 CLIP、Li 等人的 BLIP；报告列出文献和文档。

## CLIP 与 BLIP 拓展

课件将 CLIP 和 BLIP 列为可检索的融合方向。安装 `requirements.txt` 并按目标平台安装 PyTorch 后，脚本会在与主实验相同的种子和验证划分上运行 CLIP 文本/图像嵌入、CLIP 零样本图像提示、早期与晚期融合，以及 BLIP 图像描述单模态和描述+原文融合。第一次运行会从 Hugging Face 下载公开预训练权重，并缓存本地特征/描述。

```bash
# Install PyTorch/torchvision separately with the official CPU or CUDA selector
# appropriate for the target machine. This example is for CUDA 12.8.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python run_pretrained_experiments.py --data-zip ../project5.zip --models all
```

也可以用 `--models clip` 或 `--models blip` 单独运行。结果写入 `artifacts/pretrained_results.json`，最终预训练模型预测写入 `artifacts/pretrained_test_predictions.csv`。Windows 上如需 GPU 加速，请按 PyTorch 官网选择与本机 CUDA 驱动匹配的安装命令；其余 Python 依赖统一从 `requirements.txt` 安装。

完整运行顺序（在仓库根目录执行；先按目标平台安装 PyTorch/torchvision，再执行 `python -m pip install -r requirements.txt`）：

报告编译需要包含 Fandol、TeX Gyre 字体的 XeLaTeX。MiKTeX 还需安装 `adobemapping` 包（`mpm --install=adobemapping`）。打包脚本会自动为缺失映射的 Adobe-GB1 字体补入 ToUnicode，使 PDF 的中文显示、复制与检索完整；该步骤不改变字体、字号或页面布局。

质量门控段落、最终消融表、案例和增强基线数值均由结果 JSON 生成。增强对照固定相同图像权重 0.35；依赖版本见复现记录，Pillow 版本造成的增强数值差异会随本次实测结果更新到报告。

```bash
python run_experiments.py --data-zip ../project5.zip
python run_pretrained_experiments.py --data-zip ../project5.zip --models all
python run_dynamic_gate.py --data-zip ../project5.zip --repeats 3
python run_ocr_experiments.py --data-zip ../project5.zip
python run_ocr_quality_gate.py --data-zip ../project5.zip --repeats 3
python run_ocr_crop_clip.py --data-zip ../project5.zip
python run_probability_ensemble.py --data-zip ../project5.zip
python run_final_analysis.py --data-zip ../project5.zip
python run_ensemble_oof_cv.py --data-zip ../project5.zip --repeats 3 --folds 5
python run_nested_ensemble_oof.py --data-zip ../project5.zip --repeats 3 --outer-folds 5 --inner-folds 3
python run_bootstrap_ci.py --iterations 5000
python run_report_plots.py
# requires XeLaTeX
xelatex -interaction=nonstopmode -halt-on-error -output-directory=artifacts report.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=artifacts report.tex
python -m unittest -v test_regressions
python package_submission.py --data-zip ../project5.zip
python verify_submission.py --data-zip ../project5.zip
```

也可以使用与上述顺序一致的一键复现入口，它会在任何一步失败时停止，保存逐步日志、退出码、依赖版本和耗时，并校验打包结果：

```bash
python run_reproduction.py --data-zip ../project5.zip
# 已下载 CLIP/BLIP 权重时，可强制复用本地缓存：
python run_reproduction.py --data-zip ../project5.zip --offline
# 数据不在默认位置时，可使用绝对路径；输出 ZIP 也可以指定：
python run_reproduction.py --data-zip /path/to/project5.zip --submission-zip /path/to/output.zip
```

复现记录为 `artifacts/reproduction_results.json`，逐步日志位于 `artifacts/reproduction_logs/`，最终检查记录为 `artifacts/final_checks.json`。`--offline` 仅控制 Hugging Face；已有 OCR/图像特征和 BLIP 描述缓存会复用。缓存复跑与空缓存重新下载/提取不同，记录中明确保留这一限制。不要在最终集成之后运行其他预测实验再直接打包；打包器只接受 `probability_ensemble_test_predictions.csv`，并检查它与标准预测文件一致。

提交 ZIP 解压后，先按上文安装 PyTorch/torchvision、`requirements.txt` 和 XeLaTeX，再从解压目录执行相同命令。ZIP 包含 `.gitignore`、两份一致的最终预测、回归检查和报告所需的全部生成片段，无需手工补文件。已有结果可以直接运行 `python verify_submission.py --data-zip /path/to/project5.zip` 核验；若同时检查归档逐文件一致性，增加 `--submission-zip /path/to/10245501467-师旭辉-实验五.zip`。校验数据始终来自显式指定的数据 ZIP，不依赖解压位置。

仓库保留最终 PDF、结果图、结果 JSON、测试预测及复跑检查记录，便于直接核对；图像特征、OCR 全量原始文本缓存、模型权重及课程原始数据不上传。案例只保留三条分析摘录和合成缩略图，不附原始图片/文本文件。

动态门控根据 CLIP 文本/图像分类概率、熵、置信度间隔、预测分歧和原文-图片嵌入余弦相似度估计每条样本的文本权重。相似度消融与原门控共享相同 OOF 数据和验证折。门控只用训练分区内的交叉验证预测训练，课程验证集保持独立。默认做 3 次重复、每次 5 折外层评估，每个外层训练折再用 4 折生成门控训练概率；结果写入 `artifacts/dynamic_gate_results.json`，脚本同时输出最终测试预测。

## OCR 第三模态

`run_ocr_experiments.py` 使用 RapidOCR 从图片提取文字，比较 OCR 单模态、帖子文本+OCR 联合编码、OCR 单独与 CLIP 图像的融合、联合文本与 CLIP 图像的融合，以及原文/OCR/图像分别建模的三路晚期融合。OCR 结果、检测率和验证指标写入 `artifacts/ocr_results.json`；图片文字提取结果缓存到 `artifacts/ocr_text.json`。报告与集成脚本中的 `OCR+CLIP` 简称指联合文本与 CLIP 图像的融合。

`run_ocr_quality_gate.py` 将帖子文本、OCR 文本和 CLIP 图像分类概率，以及 OCR 置信度、非空标记、长度、与帖子文本词项重合度、CLIP 图文相似度输入 OOF 门控。它会与固定三模态权重在同一验证划分和重复分层交叉验证中对比；最终输出写入 `artifacts/ocr_quality_gate_results.json`。

质量门控的两路 TF-IDF 都放在 Pipeline 中，原始文本直接传入每个外层训练折、内层 OOF 训练折，分别拟合词表和 IDF。验证集与内层待预测折均只调用 transform。交叉验证先合并每次重复的五个留出折，再统计三次重复的均值和样本标准差；保存逐样本预测，便于重新计算。该脚本只写自己的测试输出，不覆盖最终标准预测。

`run_ocr_crop_clip.py` 将 OCR 检测框合并成文字区域并提取区域 CLIP 特征，比较整图、区域图像以及两者联合。裁剪实验为对照，最终预测由后续概率集成步骤生成。该脚本依赖预训练步骤已经下载的本地 CLIP 权重。

`run_probability_ensemble.py` 在同一验证划分上融合文本+OCR、CLIP 晚期融合、OCR+CLIP 和图像单模态概率，并报告 OCR 有文字/无文字子组结果。最终权重、指标和分组分析写入 `artifacts/probability_ensemble_results.json`。

## 最终模型消融与具体错误

选定集成展开为 `0.50 * p_joint + 0.1625 * p_clip_text + 0.3375 * p_clip_image`，再将 neutral 概率乘以 1.05。`run_final_analysis.py` 固定分类器、3,200/800 划分、选定权重和校准，只对删除的分支重新归一化权重；移除 OCR 时重新拟合不含 OCR 内容的文本分支，不重新搜索超参数。

消融覆盖去除 OCR、去除 CLIP 文本、去除 CLIP 图像、只输入帖子文本、只输入图像、仅 CLIP 图像及去除校准。只输入帖子文本同时删除 OCR 和图像特征；只输入图像保留由像素产生的 OCR 与 CLIP 图像，删除帖子原文及 CLIP 原文分支。结果与逐条预测分别保存到 `artifacts/final_ablation_results.json`、`artifacts/final_ablation_predictions.csv`，完整模型预测必须与最终集成逐条相同。

GUID 2981、4657、1404 是三条人工检查的验证集误判，分别涉及商品标题中的情绪词、短文本和日语天气截图、电影海报与批判语义。`artifacts/final_error_cases.json` 包含真实标签、预测、文本/OCR 摘录、各消融预测和人工解释；合成缩略图及表格自动写入报告。它们用于说明失败机制，不代表错误频率，也不据此断言标签错误。消融仍使用参与过模型选择的验证集，应结合嵌套 OOF 理解泛化能力。

`run_ensemble_oof_cv.py` 用 3 次重复、每次 5 折的 OOF 预测评估已选定的固定权重。每个样本预测来自未用该样本拟合的分类器，保存 GUID、校准后的预测与汇总指标。固定权重此前经过验证集选择，因此该评估仍受模型选择影响；以下嵌套 OOF 是更严格的权重选择评估。

`run_nested_ensemble_oof.py` 在每个外层训练折内部再次用 3 折 OOF 选择集成权重，提供无外层验证泄漏的嵌套 OOF 对照。当前嵌套调权重结果略低于固定权重，最终仍采用固定权重集成。

`run_bootstrap_ci.py` 按 GUID 成对重采样，同时保持同一 GUID 在三次重复之间的关联，报告各次及平均提升的 95% bootstrap 区间。另用配对置换检验计算双侧 p 值；结果条件于保存的 OOF 预测，不包括重新训练和模型选择的不确定性。输出为 `artifacts/bootstrap_ci_results.json`。

## 当前验证结果

最终模型为概率集成：文本+OCR 0.25、CLIP 晚期融合 0.25、文本+OCR+CLIP 0.50，neutral 概率乘数为 1.05。验证集 **macro-F1 0.6686、accuracy 0.7613**。固定权重重复 OOF 的 macro-F1 为 **0.6586 ± 0.0038**；嵌套 OOF 调权重为 **0.6539 ± 0.0065**。最终预测文件为 `artifacts/probability_ensemble_test_predictions.csv` 及内容相同的 `artifacts/test_predictions.csv`。

修正 OOF 预测保存的校准遗漏后，GUID 配对 bootstrap 的平均提升为 0.0068，95% 区间约 [-0.0004, 0.0140]，配对置换 p≈0.0612，未达到 5% 显著性水平。不能将固定权重 OOF 或 bootstrap 解释为完全排除了模型选择偏差。
