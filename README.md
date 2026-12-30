# 个股波动率预测：隐含波动率与关联股票的预测价值（GNNHAR-IV）

**中山大学大学生创新创业训练计划项目（省级）结题代码、数据与佐证材料仓库**

- **立项名称**：基于多期权组合策略的资产波动率建模
- **项目编号**：校级 `20251647` / 省级 `S202510558088`
- **结题汇报主题**：个股波动率预测：隐含波动率与关联股票各有多少预测价值？
- **项目组成员**：乐绎华、容嘉、吕孜蒙、肖童仁、李科（中山大学·数学学院）
- **指导老师**：张俊玉（数学学院）、黄诒蓉（管理学院）
- **最终结题报告**：[`reports/final/大创结题报告_最终版.pdf`](reports/final/%E5%A4%A7%E5%88%9B%E7%BB%93%E9%A2%98%E6%8A%A5%E5%91%8A_%E6%9C%80%E7%BB%88%E7%89%88.pdf)
- **一键公开 Colab 复现（免网盘、免 Token，点击即跑）**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/easygl1der/GNNHAR/blob/main/notebooks/GNNHAR_IV_Public_Reproduce_Colab.ipynb)
  - 直达链接：https://colab.research.google.com/github/easygl1der/GNNHAR/blob/main/notebooks/GNNHAR_IV_Public_Reproduce_Colab.ipynb

---

## 一、核心研究问题与最终报告结果核验

本项目在 Zhang 等（2025a, 2025b）的 `GHAR` / `GNNHAR` 股票关联图波动率预测框架上，引入个股 30 日期权隐含波动率（`IV30`），在道琼斯 30、标普 100、标普 500 三个美股池上系统检验两个核心问题：
1. **加入本股隐含波动率（IV）后，次日波动率预测是否更准？**
2. **加入其他股票的历史波动（线性图聚合 GHAR / 非线性图神经聚合 GNNHAR）后，预测是否更准？**

下表将**最终结题报告（17 页）**中的每一项核心结果直接映射到本仓库的原始结果文件与运行脚本：

| 最终报告页码 | 实验与核心结论 | 原始结果 CSV | 对应运行脚本 |
|---|---|---|---|
| 第 11–12 页 | **标普 100 主实验**（91 股 × 234 测试日，QLIKE 训练）：加入 IV 后 HAR / GHAR / GNNHAR-1L 的 QLIKE 损失分别下降 **4.83% / 4.39% / 4.62%**，MSE 分别下降 **2.48% / 2.15% / 2.24%**；加入 IV 后邻居项不再带来进一步降低 | [`outputs/paper_ready_20260617/universes/sp100/tables/loss_table.csv`](outputs/paper_ready_20260617/universes/sp100/tables/loss_table.csv)<br>[`dm_tests.csv`](outputs/paper_ready_20260617/universes/sp100/tables/dm_tests.csv)<br>[`mcs_summary.csv`](outputs/paper_ready_20260617/universes/sp100/diagnostics/mcs_summary.csv) | [`scripts/analysis/gnnhar_iv_zhang_scale_pipeline.py`](scripts/analysis/gnnhar_iv_zhang_scale_pipeline.py) |
| 第 13 页 | **标普 500 市场状态分组**（223 测试日，前 10% 为高波动组）：`GHAR_M + IV` 相对 `HAR_M` 的 QLIKE 降幅在高波动日（23 天）达 **5.7%**，平静日（200 天）为 **2.4%** | [`outputs/paper_ready_20260617/universes/sp500/diagnostics/regime_loss_table.csv`](outputs/paper_ready_20260617/universes/sp500/diagnostics/regime_loss_table.csv) | [`scripts/analysis/build_zhang_style_statistics.py`](scripts/analysis/build_zhang_style_statistics.py)<br>[`autodl/run_sp500_parallel_full.sh`](autodl/run_sp500_parallel_full.sh) |
| 第 14 页 | **道指 30 置换 IV 检验**（固定切分 186 测试日）：打乱 IV 日期顺序后，HAR 的 QLIKE 由 `0.0007928` 回升至 `0.0008207`（接近无 IV 的 `0.0008220`），GHAR 回升至 `0.0008136`（差于无 IV 的 `0.0008111`） | [`outputs/paper_ready_20260617/dow30_ablation_fixed_split/iv_decomposition.csv`](outputs/paper_ready_20260617/dow30_ablation_fixed_split/iv_decomposition.csv) | [`scripts/analysis/gnnhar_iv_pipeline.py`](scripts/analysis/gnnhar_iv_pipeline.py) |
| 第 15 页 | **道指 30 随机图对照**（186 测试日）：GLASSO 估计图换成同等密度随机图后，`GHAR+IV` QLIKE 几乎不变（`0.0007849 → 0.0007843`，`-0.08%`），而 `GNNHAR-3L+IV` 明显恶化（`0.0007964 → 0.0009459`，`+18.77%`） | [`outputs/paper_ready_20260617/dow30_ablation_fixed_split/model_losses.csv`](outputs/paper_ready_20260617/dow30_ablation_fixed_split/model_losses.csv) | [`scripts/analysis/gnnhar_iv_pipeline.py`](scripts/analysis/gnnhar_iv_pipeline.py) |

---

## 二、仓库目录结构

```text
GNNHAR/
├── reports/
│   ├── final/
│   │   └── 大创结题报告_最终版.pdf              # 最终结题答辩报告（17 页 Final Report）
│   ├── history/                                 # 历史阶段性汇报与中期检查表（详见 history/README.md）
│   ├── gnnhar_results_20260615/                 # 标普 100 / 标普 500 结果报告与表格
│   ├── zhang_style_statistics_20260618/         # 统计报告与多市场实证论文稿（paper_draft/main.pdf）
│   ├── gnnhar_iv/                               # 道指 30 随机图与置换 IV 论文稿
│   ├── dow30/                                   # 2026.01 道指 30 初步实证报告
│   └── simulation/                              # 6 股模拟网络与图结构验证报告
├── data/
│   ├── DATASET_SUMMARY.csv                      # 各市场数据集覆盖范围、股票数与缺失率总表
│   ├── scale_experiment/                        # S&P 100 / S&P 500 建模面板（daily_returns, IV30, HV30）
│   └── processed/                               # 成分股列表与 AlphaQuery/VolVue 预处理数据
├── experiments/dow30/data/                      # Dow 30 建模面板（30 股，2021-06 至 2026-06）
├── outputs/
│   └── paper_ready_20260617/                    # 最终审定版输出（预测数组、损失表、DM/MCS 统计检验）
│       ├── universes/dow30/aligned_full_model_20260619/
│       ├── universes/sp100/
│       ├── universes/sp500/
│       └── dow30_ablation_fixed_split/          # 道指 30 置换 IV 与随机图对照核心 CSV
├── src/gnnhar/                                  # 核心模型库：linear.py (HAR/GHAR), models.py (GNNHAR1L-5L), mcs.py
├── scripts/
│   ├── analysis/                                # 滚动实验、消融实验、统计汇总与制表脚本
│   ├── data/                                    # VolVue / AlphaQuery / Yahoo Finance 数据构建脚本
│   └── paper_ready/recompute_diagnostics.py     # 基于保存的预测数组独立重算 MSE/QLIKE 与 MCS
├── notebooks/
│   ├── GNNHAR_IV_Public_Reproduce_Colab.ipynb   # 【推荐】零配置公开一键复现 Colab Notebook（免 Drive / 免 Token）
│   ├── paper_ready_reproduction_colab.ipynb     # 历史：原 Drive 联动全量复现 Notebook
│   ├── GNNHAR_Colab_Full_Run.ipynb              # 历史：规模实验 GPU 批量运行 Notebook
│   └── gnnhar_iv_colab_full_run.ipynb           # 历史：道指 30 置换 IV 与随机图消融 Notebook
└── autodl/                                      # AutoDL A100 并行训练脚本（S&P 500 全模型）
```

---

## 三、快速复现与核验

### 1. 独立重算统计检验与 MCS（无需重新训练，数秒完成）
基于仓库中已保存的真实值与各模型样本外预测数组，可直接独立校验 MSE、QLIKE 及 Model Confidence Set（10,000 次 bootstrap）：

```bash
pip install -r requirements-scale.txt

python scripts/paper_ready/recompute_diagnostics.py \
  --run-dir outputs/paper_ready_20260617/universes/sp100 \
  --bootstrap 10000 --block-size 2 --algorithm SQ --seed 0
```
（将 `--run-dir` 替换为 `outputs/paper_ready_20260617/universes/dow30/aligned_full_model_20260619` 或 `outputs/paper_ready_20260617/universes/sp500` 即可核验对应市场。）

### 2. 一键 Colab 公开复现（推荐）
直接点击 [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/easygl1der/GNNHAR/blob/main/notebooks/GNNHAR_IV_Public_Reproduce_Colab.ipynb) 打开 [`notebooks/GNNHAR_IV_Public_Reproduce_Colab.ipynb`](notebooks/GNNHAR_IV_Public_Reproduce_Colab.ipynb) 并点击 **Runtime → Run all**（无需挂载私有 Google Drive 或配置 Token）：
1. 自动克隆本公开仓库 `main` 分支并校验 3 个市场原始输入面板；
2. 自动打印并核验最终报告第 11–15 页全部核心表；
3. 从 `.npy` 预测数组独立重算标普 100 的 MSE / QLIKE / MCS 并自动断言一致；
4. 从原始 CSV 端到端重训道指 30 置换 IV 流水线（精确复现第 14 页）及标普 100 滚动 GLASSO + GNNHAR 流水线；
5. 最后一单元提供 `RUN_FULL_GPU = True` 开关，可在 Colab GPU 上全量重跑 234 测试日实验。

> 注：`notebooks/` 下其余旧版 Notebook（`GNNHAR_Colab_Full_Run.ipynb`、`paper_ready_reproduction_colab.ipynb`、`gnnhar_iv_colab_full_run.ipynb`）为课题组研究期间的原始 Colab 训练记录（含私人 Google Drive / Token 归档逻辑），留作过程佐证；外部审阅与复现请直接使用上方的公开版 Notebook。

---

## 四、项目完整演进与关联公开仓库

项目历经“指数传统模型 → 深度学习 → 个股关联图与期权 IV”三个阶段，所有相关历史阶段代码均已公开：

| 研究阶段 | 对应仓库 | 简要说明 |
|---|---|---|
| **结题主阶段（2026.01–2026.06）** | **本仓库 (`main` 分支)** | 个股 HAR / GHAR / GNNHAR + IV 跨市场实证、随机图与置换 IV 检验 |
| 早期：中期前/中期 GARCH-Itô-IV 代码 | [easygl1der/garch-ito-iv-1](https://github.com/easygl1der/garch-ito-iv-1) | 2025.04–2025.06 S&P 500 高频/日频/VIX 数据与 GARCH-Itô-IV 实现 |
| 早期：GARCH-Itô-IV 文献与汇报 | [easygl1der/garch-ito-iv](https://github.com/easygl1der/garch-ito-iv) | 中期汇报 Beamer 源码与文献复现整理 |
| 中后期：LSTM-GARCH 比较研究 | [easygl1der/lstm-garch-for-SPX-NDX](https://github.com/easygl1der/lstm-garch-for-SPX-NDX) | 2025.11 SPX / NDX 指数 LSTM-GARCH 实验代码、数据与结果 |
| 参考基线 Fork | [easygl1der/Graph-based-HAR](https://github.com/easygl1der/Graph-based-HAR) | Zhang 等（2025a）GHAR 原仓库 Fork |

历史阶段性汇报 PDF 总目录见 [`reports/history/README.md`](reports/history/README.md)。

---

## 参考文献

- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Zhang, C., Pu, X., Cucuringu, M., & Dong, X. (2025a). Graph-Based Methods for Forecasting Realized Covariances. *Journal of Financial Econometrics*, 23(2), nbae026.
- Zhang, C., Pu, X., Cucuringu, M., & Dong, X. (2025b). Forecasting realized volatility with spillover effects: Perspectives from graph neural networks. *International Journal of Forecasting*, 41(1), 377–397.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The Model Confidence Set. *Econometrica*, 79(2), 453–497.
