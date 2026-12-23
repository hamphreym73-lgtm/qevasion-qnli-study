# QEvasion 与 QNLI 的问答迁移实验

研究问答清晰度分类能否迁移到答案包含判断，以及目标域标注量如何影响结果。根目录为已完成实验的参考结果，实际运行会将新文件写入 results 目录。

## 复现

使用 Python 3.14 环境，在 PyCharm 中打开整个目录。建议创建独立虚拟环境。

1. 用 python -m pip install -r requirements.txt 安装依赖。
2. 运行 restore.py。该脚本按 sources.json 中的版本恢复数据及模型，并核对 SHA-256。需要连接 Hugging Face。
3. 运行 main.py 两次。程序核查来源重叠，拟合原任务与迁移分类器，生成统计图、指标、预测和复跑记录。
4. 运行 efficiency.py，按既定划分对 QNLI 进行 22 次拟合。训练池含 4,000 条样本，验证集含 1,000 条，均为两类平衡抽样。400 和 1,200 条的子集使用 7、19、42、73、101 五个种子，分类器种子始终为 42。每个种子下小集合包含于大集合。全池只训练一次。
5. 用 python verify_results.py 及 python check_budgets.py 验证结果。两种核验程序只依赖 Python 标准库，可以直接检查根目录已有结果。

## 核心结果

|模型|400 条|1,200 条|4,000 条|
|---|---:|---:|---:|
|TF-IDF + LR|0.5260 ± 0.0265|0.5484 ± 0.0111|0.5715|
|MiniLM + 句对特征 + LR|0.7155 ± 0.0107|0.7189 ± 0.0094|0.7288|

上表报告 Macro-F1 的均值和样本标准差。直接合并 QEvasion 三类预测概率在 QNLI 上为 0.6419。适配模型重新拟合分类器，未继承源任务分类器权重。主任务最佳为 TF-IDF 单词加双词的 0.4677。两项任务的分数不可直接对比。

## 结果文件

- config.json 记录主实验参数，实际常量在 lab_data.py、models.py、main.py 和 efficiency.py。
- audit.json、splits.csv、sources.json 记录数据审查、样本划分及快照。QNLI 的 test 文件使用有标签的 validation 数据。
- metrics.csv、metrics.json 和 predictions.csv 保存八组评估的汇总、逐类指标、混淆矩阵和 4,540 行预测。run_1.json、run_2.json、repeat.json 用于核对重复运行。
- budget_ids.csv、budgets.csv、budget_prob0.csv 记录嵌套子集、每次拟合的分数和每个验证样本的第 0 类概率。第 1 类概率等于 1 减去该值。矩阵以真值为行，预测为列。
- 如需回查问答，请按数据划分及原始 index 或 idx 查询。仓库未打包访谈原文、模型权重或个人信息。

## 数据及方法出处

- [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion) 和 [Thomas 等，2024](https://aclanthology.org/2024.findings-emnlp.300/)
- [QNLI](https://huggingface.co/datasets/nyu-mll/glue/tree/main/qnli) 和 [GLUE](https://aclanthology.org/W18-5446/)
- [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) 和 [Sentence-BERT](https://aclanthology.org/D19-1410/)
