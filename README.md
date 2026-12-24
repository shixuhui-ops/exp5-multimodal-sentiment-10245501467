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
# optional: compile the report PDF (requires XeLaTeX)
xelatex -interaction=nonstopmode -halt-on-error -output-directory=artifacts report.tex
python package_submission.py
```

验证指标、验证预测、错误样本、图表和最终测试集预测由运行脚本生成到 `artifacts/`。PDF 报告从 `report.tex` 编译。默认随机种子为 2025，验证集占训练集的 20%，按标签分层。可用 `--seed` 和 `--validation-size` 指定实验设置。脚本只从压缩包读取样本，不会把课程原始数据复制进 Git 仓库。

## 目录结构

```text
run_experiments.py   # 数据读取、特征提取、受控对比、错误分析和测试集预测
requirements.txt     # Python 依赖
README.md            # 安装、运行和实验说明
report.tex           # 实验报告源文件
package_submission.py # 校验结果并打包提交文件
artifacts/           # 本地生成的指标、图表、缓存和预测文件（不提交原始数据）
```

打包命令会在项目目录上一级创建 `10245501467-师旭辉-实验五.zip`，包含源代码、报告 PDF 和测试集预测，并检查预测标签是否合法。课程原始数据不会进入压缩包。

## 方法与参考

- 文本特征：词级和字符级 TF-IDF，使用 scikit-learn。
- 图像特征：灰度方向梯度直方图与 HSV 颜色直方图，参考 Dalal 与 Triggs 的 HOG 描述子思路；另加入低分辨率 RGB 空间池化。
- 分类与概率融合：类别平衡逻辑回归、线性 SVM、sigmoid 概率校准，均由 scikit-learn 实现。
- 未复用第三方仓库代码。算法接口参考 scikit-learn 用户指南；报告中列出相关论文和文档。

## 当前验证结果

固定划分下，清洗文本模型 macro-F1 为 0.5643，图像单模态为 0.3662，早期融合为 0.5688，晚期融合为 0.5735。将 neutral 类概率乘以 1.10 后，晚期融合达到 macro-F1 0.5826、accuracy 0.6775。图像增强的早期融合 macro-F1 为 0.5624；本次增强没有改善 macro-F1，因此最终模型使用未增强图像。
