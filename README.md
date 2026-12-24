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
requirements-pretrained.txt # CLIP/BLIP 可选依赖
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
# requires XeLaTeX
xelatex -interaction=nonstopmode -halt-on-error -output-directory=artifacts report.tex
python package_submission.py
```

## 当前验证结果

固定划分下，传统清洗文本、图像单模态、早期融合和晚期融合的 macro-F1 分别为 0.5643、0.3662、0.5688 和 0.5735。CLIP 文本、图像、早期融合、晚期融合分别为 0.5889、0.6085、0.6343 和 0.6472；neutral 概率乘以 1.10 后最佳为 **0.6533**（accuracy 0.7250）。BLIP 图像描述单模态、描述+原文和晚期融合分别为 0.5010、0.6004 和 0.6164。CLIP 零样本图像提示为 0.3202。图像增强的传统早期融合为 0.5624，未改善 macro-F1。
