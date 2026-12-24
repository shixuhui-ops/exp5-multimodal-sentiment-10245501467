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

验证指标、验证预测、错误样本、图表和测试预测由运行脚本生成到 `artifacts/`。两套实验都使用默认随机种子 2025 和 20% 分层验证集。可用 `--seed` 和 `--validation-size` 指定划分设置。脚本只从压缩包读取样本，不会把课程原始数据复制进 Git 仓库。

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
requirements-pretrained.txt # CLIP/BLIP 可选依赖
requirements-ocr.txt # OCR 可选依赖
artifacts/           # 本地生成的指标、图表、缓存和预测文件（不提交原始数据）
```

打包命令会在项目目录上一级创建 `10245501467-师旭辉-实验五.zip`，包含源代码、报告 PDF 和测试集预测，并检查预测标签是否合法。课程原始数据不会进入压缩包。

## 方法与参考

- 文本特征：词级和字符级 TF-IDF，使用 scikit-learn。
- 图像特征：灰度方向梯度直方图与 HSV 颜色直方图，参考 Dalal 与 Triggs 的 HOG 描述子思路；另加入低分辨率 RGB 空间池化。
- 传统模型分类与概率融合：类别平衡逻辑回归、线性 SVM、sigmoid 概率校准，使用 scikit-learn。
- 预训练模型：`openai/clip-vit-base-patch32` 和 `Salesforce/blip-image-captioning-base`，通过 Transformers 加载公开权重。
- 未复用第三方仓库代码。方法来源包括 Dalal 与 Triggs 的 HOG、Radford 等人的 CLIP、Li 等人的 BLIP；报告列出文献和文档。

## CLIP 与 BLIP 拓展

课件将 CLIP 和 BLIP 列为可检索的融合方向。安装可选依赖后，脚本会在与主实验相同的种子和验证划分上运行 CLIP 文本/图像嵌入、CLIP 零样本图像提示、早期与晚期融合，以及 BLIP 图像描述单模态和描述+原文融合。第一次运行会从 Hugging Face 下载公开预训练权重，并缓存本地特征/描述。

```bash
# For this machine's CUDA 12.8 GPU build; use the PyTorch selector on other systems.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-pretrained.txt
python run_pretrained_experiments.py --data-zip ../project5.zip --models all
```

也可以用 `--models clip` 或 `--models blip` 单独运行。结果写入 `artifacts/pretrained_results.json`，最终预训练模型预测写入 `artifacts/pretrained_test_predictions.csv`。Windows 上如需 GPU 加速，请按 PyTorch 官网选择与本机 CUDA 驱动匹配的安装命令，再安装此文件中其余依赖。

完成两套实验并生成提交件：

```bash
python run_pretrained_experiments.py --data-zip ../project5.zip --models all
python run_dynamic_gate.py --data-zip ../project5.zip --repeats 3
python run_ocr_experiments.py --data-zip ../project5.zip
python run_ocr_quality_gate.py --data-zip ../project5.zip --repeats 3
# requires XeLaTeX
xelatex -interaction=nonstopmode -halt-on-error -output-directory=artifacts report.tex
python package_submission.py
```

动态门控根据 CLIP 文本/图像分类概率、熵、置信度间隔、预测分歧和原文-图片嵌入余弦相似度估计每条样本的文本权重。相似度消融与原门控共享相同 OOF 数据和验证折。门控只用训练分区内的交叉验证预测训练，课程验证集保持独立。默认做 3 次重复、每次 5 折外层评估，每个外层训练折再用 4 折生成门控训练概率；结果写入 `artifacts/dynamic_gate_results.json`，脚本同时输出最终测试预测。

## OCR 第三模态

`run_ocr_experiments.py` 使用 RapidOCR 从图片提取文字，比较 OCR 单模态、帖子文本+OCR、OCR+CLIP 图像，以及帖子文本+OCR+CLIP 图像三路晚期融合。OCR 结果、检测率和验证指标写入 `artifacts/ocr_results.json`；图片文字提取结果缓存到 `artifacts/ocr_text.json`。OCR 模型是可选依赖，安装后运行该脚本即可。

`run_ocr_quality_gate.py` 将帖子文本、OCR 文本和 CLIP 图像分类概率，以及 OCR 置信度、非空标记、长度、与帖子文本词项重合度、CLIP 图文相似度输入 OOF 门控。它会与固定三模态权重在同一验证划分和重复分层交叉验证中对比；最终输出写入 `artifacts/ocr_quality_gate_results.json`。

`run_ocr_crop_clip.py` 将 OCR 检测框合并成文字区域并提取区域 CLIP 特征，比较整图、区域图像以及两者联合。当前区域裁剪未超过 OCR 文本+整图 CLIP，因此最终预测仍采用后者。

`run_probability_ensemble.py` 在同一验证划分上融合文本+OCR、CLIP 晚期融合、OCR+CLIP 和图像单模态概率，并报告 OCR 有文字/无文字子组结果。最终权重、指标和分组分析写入 `artifacts/probability_ensemble_results.json`。

`run_ensemble_oof_cv.py` 用 3 次重复、每次 5 折的外层 OOF 预测评估集成稳定性。每个样本的外层预测来自没有见过该样本的模型，结果写入 `artifacts/ensemble_oof_cv_results.json`。

`run_nested_ensemble_oof.py` 在每个外层训练折内部再次用 3 折 OOF 选择集成权重，提供无外层验证泄漏的嵌套 OOF 对照。当前嵌套调权重结果略低于固定权重，最终仍采用固定权重集成。

`run_bootstrap_ci.py` 对固定 OOF 重复实验中的集成与 OCR+CLIP 预测做成对 bootstrap，输出 macro-F1 提升的 95% 置信区间和 bootstrap p 值到 `artifacts/bootstrap_ci_results.json`。

## 当前验证结果

固定划分下，传统清洗文本、图像单模态、早期融合和晚期融合的 macro-F1 分别为 0.5643、0.3662、0.5688 和 0.5735。CLIP 文本、图像、早期融合、晚期融合分别为 0.5889、0.6085、0.6343 和 0.6472；neutral 概率乘以 1.10 后为 0.6533。OOF 动态门控加 neutral 1.05 校准取得 **0.6546 macro-F1、0.7375 accuracy**。加入图文余弦相似度后，同一验证划分指标持平；重复交叉验证 macro-F1 均值从 0.64472 变为 0.64476，变化很小。最终测试预测使用加入相似度的门控。BLIP 图像描述单模态、描述+原文和晚期融合分别为 0.5010、0.6004 和 0.6164。CLIP 零样本图像提示为 0.3202。图像增强的传统早期融合为 0.5624，未改善 macro-F1。
