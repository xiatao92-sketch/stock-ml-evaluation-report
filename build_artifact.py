from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
OUTPUTS = PROJECT_ROOT / "stock_ml_quarterly_strategy_outputs"
DATA_DIR = ROOT / "data"
ANALYSIS_DIR = ROOT / "analysis"


def records(frame: pd.DataFrame) -> list[dict]:
    clean = frame.replace({np.nan: None, np.inf: None, -np.inf: None})
    return clean.to_dict(orient="records")


def source(source_id: str, label: str, path: str, description: str, code: str, filters: list[str], definitions: dict) -> dict:
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "DuckDB",
            "language": "sql",
            "description": description,
            "sql": code,
            "tables_used": [path],
            "filters": filters,
            "metric_definitions": definitions,
        },
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    publish_files = [
        "model_metrics.csv",
        "quarterly_strategy_returns.csv",
        "backtest_summary.csv",
        "predictive_metrics_by_quarter.csv",
        "feature_importance.csv",
        "validation_checks.csv",
    ]
    for filename in publish_files:
        shutil.copy2(OUTPUTS / filename, DATA_DIR / filename)
    for source_name in [
        "stock_ml_quarterly_strategy.py",
        "stock_ml_quarterly_strategy.ipynb",
        "stock_ml_quarterly_strategy_spec.yaml",
    ]:
        shutil.copy2(PROJECT_ROOT / source_name, ANALYSIS_DIR / source_name)

    model_metrics = pd.read_csv(DATA_DIR / "model_metrics.csv")
    quarterly = pd.read_csv(DATA_DIR / "quarterly_strategy_returns.csv")
    backtest = pd.read_csv(DATA_DIR / "backtest_summary.csv")
    predictive = pd.read_csv(DATA_DIR / "predictive_metrics_by_quarter.csv")
    importance = pd.read_csv(DATA_DIR / "feature_importance.csv")
    validation = pd.read_csv(DATA_DIR / "validation_checks.csv")

    model_order = ["Decision tree", "Random forest", "Ridge", "Hist gradient boosting"]
    metrics = model_metrics[model_metrics["Model"].isin(model_order)].copy()
    long_only = backtest[
        (backtest["Strategy"] == "top_decile_long_only_equal_weight")
        & (backtest["Model"].isin(model_order))
    ].copy()
    comparison = metrics.merge(
        long_only[
            [
                "Model",
                "CumulativeReturn",
                "BenchmarkCumulativeReturn",
                "CumulativeExcessReturn",
                "MaxDrawdown",
                "AverageTurnover",
                "CumulativeTransactionCost",
            ]
        ],
        on="Model",
        how="left",
    )
    comparison["ModelOrder"] = comparison["Model"].map({name: i for i, name in enumerate(model_order)})
    comparison = comparison.sort_values("ModelOrder").drop(columns="ModelOrder")

    benchmark_return = float(long_only["BenchmarkCumulativeReturn"].iloc[0])
    cumulative_chart = comparison[
        ["Model", "CumulativeReturn", "CumulativeExcessReturn", "MeanRankIC", "AverageTurnover"]
    ].copy()
    cumulative_chart = pd.concat(
        [
            cumulative_chart,
            pd.DataFrame(
                [
                    {
                        "Model": "Eligible-universe benchmark",
                        "CumulativeReturn": benchmark_return,
                        "CumulativeExcessReturn": 0.0,
                        "MeanRankIC": None,
                        "AverageTurnover": None,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    quarterly_long = quarterly[
        (quarterly["Strategy"] == "top_decile_long_only_equal_weight")
        & (quarterly["Model"].isin(model_order))
    ][
        [
            "SignalDate",
            "RealizedReturnPeriod",
            "Model",
            "NetReturn",
            "BenchmarkReturn",
            "ExcessReturn",
            "Turnover",
            "EligibleCount",
            "HoldingCount",
        ]
    ].copy()
    benchmark_rows = (
        quarterly_long.drop_duplicates("SignalDate")
        .assign(Model="Eligible-universe benchmark", NetReturn=lambda x: x["BenchmarkReturn"], ExcessReturn=0.0, Turnover=None, HoldingCount=lambda x: x["EligibleCount"])
    )
    quarterly_chart = pd.concat([quarterly_long, benchmark_rows], ignore_index=True)

    rank_ic = predictive[
        predictive["Model"].isin(model_order)
    ][["Date", "Model", "RankIC", "PearsonIC", "MAE", "RMSE", "R2"]].rename(columns={"Date": "SignalDate"})

    top_importance = importance[importance["Rank"] <= 5][
        ["Model", "Feature", "ImportanceMean", "ImportanceStd", "Rank", "ValidationDate", "ValidationSampleSize"]
    ].copy()

    decision_tree = comparison[comparison["Model"] == "Decision tree"].iloc[0]
    ridge = comparison[comparison["Model"] == "Ridge"].iloc[0]
    headline = pd.DataFrame(
        [
            {
                "DecisionTreeCumulativeReturn": decision_tree["CumulativeReturn"],
                "DecisionTreeExcessReturn": decision_tree["CumulativeExcessReturn"],
                "RidgeMeanRankIC": ridge["MeanRankIC"],
                "DecisionTreeMeanRankIC": decision_tree["MeanRankIC"],
                "DecisionTreeAverageTurnover": decision_tree["AverageTurnover"],
                "CostBps": 20,
                "ValidationPassed": int(validation["Passed"].astype(bool).sum()),
                "ValidationTotal": len(validation),
                "TestQuarterCount": 2,
            }
        ]
    )

    sources = [
        source(
            "src_model_metrics",
            "Model predictive metrics",
            "data/model_metrics.csv",
            "Out-of-sample predictive metrics aggregated across the two 2022 test quarters.",
            "SELECT * FROM read_csv_auto('data/model_metrics.csv') WHERE Model <> 'Dummy median'",
            ["Test signal dates: 2022-03-31 and 2022-06-30", "Exclude no-information dummy from model charts"],
            {
                "MeanRankIC": "Mean of quarter-level Spearman correlations between predicted score and realized Next_Ret.",
                "R2": "Coefficient of determination for predicted versus realized cross-sectional excess return.",
            },
        ),
        source(
            "src_backtest",
            "Backtest summary",
            "data/backtest_summary.csv",
            "Strategy metrics calculated from saved portfolio weights and quarterly returns.",
            "SELECT * FROM read_csv_auto('data/backtest_summary.csv') WHERE Strategy = 'top_decile_long_only_equal_weight'",
            ["Top 10% predicted scores", "Equal weight", "MV percentile >= 20%", "20 bps per one-way turnover"],
            {
                "CumulativeReturn": "Product of one plus quarterly net returns, minus one.",
                "CumulativeExcessReturn": "Strategy cumulative return minus eligible-universe benchmark cumulative return.",
                "AverageTurnover": "Mean one-way quarterly turnover; first investment from cash equals 100%.",
            },
        ),
        source(
            "src_quarterly",
            "Quarterly strategy returns",
            "data/quarterly_strategy_returns.csv",
            "Quarter-level top-decile portfolio return, turnover, cost, benchmark and excess return.",
            "SELECT * FROM read_csv_auto('data/quarterly_strategy_returns.csv') WHERE Strategy = 'top_decile_long_only_equal_weight'",
            ["2022 test signal dates only", "Long-only top decile", "Net of modeled transaction costs"],
            {
                "NetReturn": "Gross portfolio return minus turnover times 20 bps.",
                "BenchmarkReturn": "Equal-weight Next_Ret of the MV-filtered eligible universe.",
                "ExcessReturn": "NetReturn minus BenchmarkReturn.",
            },
        ),
        source(
            "src_predictive_quarterly",
            "Quarter-level predictive metrics",
            "data/predictive_metrics_by_quarter.csv",
            "Quarter-level Rank IC, Pearson IC and regression-error metrics for each model.",
            "SELECT * FROM read_csv_auto('data/predictive_metrics_by_quarter.csv') WHERE Model <> 'Dummy median'",
            ["Two out-of-sample test quarters", "Dummy model excluded from Rank IC chart"],
            {"RankIC": "Spearman correlation of predicted score and realized next-quarter return within one signal date."},
        ),
        source(
            "src_importance",
            "Validation feature importance",
            "data/feature_importance.csv",
            "Permutation importance measured on a fixed 1,000-row 2021-12-31 validation sample.",
            "SELECT * FROM read_csv_auto('data/feature_importance.csv') WHERE Rank <= 5",
            ["Development-period validation only", "Two permutation repeats", "Tree models only"],
            {"ImportanceMean": "Mean reduction in MAE scoring from validation-set feature permutation; descriptive, not causal."},
        ),
        source(
            "src_validation",
            "Independent validation checks",
            "data/validation_checks.csv",
            "Saved QA checks for keys, time isolation, return recomputation, turnover and figure generation.",
            "SELECT * FROM read_csv_auto('data/validation_checks.csv')",
            ["All checks must pass"],
            {"Passed": "Boolean result of each deterministic validation check."},
        ),
        {
            "id": "src_model_comparison",
            "label": "Model prediction and backtest comparison",
            "path": "data/model_metrics.csv",
            "query": {
                "engine": "DuckDB",
                "language": "sql",
                "description": "Join out-of-sample prediction metrics to the long-only strategy summary by model.",
                "sql": "WITH m AS (SELECT * FROM read_csv_auto('data/model_metrics.csv') WHERE Model <> 'Dummy median'), b AS (SELECT * FROM read_csv_auto('data/backtest_summary.csv') WHERE Strategy = 'top_decile_long_only_equal_weight') SELECT m.*, b.CumulativeReturn, b.BenchmarkCumulativeReturn, b.CumulativeExcessReturn, b.MaxDrawdown, b.AverageTurnover, b.CumulativeTransactionCost FROM m JOIN b USING (Model)",
                "tables_used": ["data/model_metrics.csv", "data/backtest_summary.csv"],
                "filters": ["Exclude dummy median", "Long-only top-decile strategy only"],
                "metric_definitions": {
                    "MeanRankIC": "Mean of quarter-level Spearman correlations between predicted score and realized Next_Ret.",
                    "CumulativeReturn": "Product of one plus quarterly net returns, minus one.",
                },
            },
        },
    ]

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    title = "股票机器学习策略评测：两季度样本显示相对收益改善，但证据不足"
    blocks = [
        {"id": "title", "type": "markdown", "body": f"# {title}"},
        {
            "id": "technical-summary",
            "type": "markdown",
            "body": """## 技术摘要

- **决策树在两季度测试中取得最好的组合结果，但仍录得 -1.05% 绝对收益。** 同期可投资代理股票池等权基准为 -8.96%，因此相对基准改善 7.91 个百分点。
- **岭回归的平均 Rank IC 最高，为 0.1345；决策树为 0.1316。** 但所有模型的测试 R² 均为负，说明模型更适合横截面排序，不适合解释预测收益的绝对数值。
- **结论只能视为研究信号。** 测试期只有 2022 年两个季度，财务字段使用滞后一季代理，且缺少成交额、停牌、ST、涨跌停、行业与真实成交价格。
""",
        },
        {"id": "headline-strip", "type": "metric-strip", "cardIds": ["card-return", "card-ic", "card-turnover", "card-validation"]},
        {
            "id": "relative-result",
            "type": "markdown",
            "body": """## 决策树相对基准领先，但没有实现正累计收益

决策树的两季度累计净收益为 -1.05%，明显好于基准的 -8.96%；随机森林和岭回归也跑赢基准，但分别仍亏损 5.93% 和 6.54%。这支持“模型排序可能包含相对信息”，不支持“策略已经具备稳定绝对收益能力”。
""",
            "sourceId": "src_backtest",
        },
        {"id": "cumulative-chart-block", "type": "chart", "chartId": "chart-cumulative-return"},
        {
            "id": "quarter-regime",
            "type": "markdown",
            "body": """## 两个季度的方向相反，单一累计值掩盖了路径风险

2022-03-31 信号期，决策树净收益为 +8.95%；2022-06-30 信号期转为 -9.18%。第二季度所有模型均为负收益。模型间差异主要来自有限的两个截面，因此不能将其中任何一个模型的领先解释为跨市场阶段的稳定性。
""",
            "sourceId": "src_quarterly",
        },
        {"id": "quarterly-chart-block", "type": "chart", "chartId": "chart-quarterly-return"},
        {
            "id": "ranking-result",
            "type": "markdown",
            "body": """## 排序能力为正，但模型校准能力较弱

决策树两个季度的 Rank IC 分别为 0.1391 和 0.1241，方向一致；岭回归和随机森林的平均值更依赖 2022-06-30 截面。所有模型 R² 均为负，因此策略使用预测分数排序，而没有把预测值当作可实现收益率。
""",
            "sourceId": "src_predictive_quarterly",
        },
        {"id": "rank-ic-chart-block", "type": "chart", "chartId": "chart-rank-ic"},
        {"id": "model-table-block", "type": "table", "tableId": "table-model-comparison"},
        {
            "id": "feature-result",
            "type": "markdown",
            "body": """## 树模型的重要性集中在估值历史与规模变量

开发期置换重要性显示，上一季度市净率排名、历史市销率排名和市值相关变量在树模型中较突出。这些结果仅描述模型在固定验证样本中的依赖关系，不代表财务变量对未来收益存在因果影响。
""",
            "sourceId": "src_importance",
        },
        {"id": "importance-table-block", "type": "table", "tableId": "table-feature-importance"},
        {
            "id": "scope-definitions",
            "type": "markdown",
            "body": """## 研究范围与指标定义

- **样本：** 39,616 条“季度末日期 × 股票代码”记录，覆盖 2020-03-31 至 2022-06-30，共 10 个季度、4,281 只股票。
- **应变量：** `Next_Ret` 减去当季股票横截面收益中位数；组合收益仍使用原始 `Next_Ret`。
- **测试期：** 2022-03-31 与 2022-06-30 两个信号截面，分别对应后续一季度收益。
- **股票池：** 排除每季市值排名最低 20%，其余股票中选择预测分数最高 10% 等权持有。
- **基准：** 同一可投资代理股票池的等权收益，不是沪深 300 或全市场指数。
- **成本：** 单边换手 20 bps；首期从现金建仓按 100% 换手计。
""",
        },
        {
            "id": "methodology",
            "type": "markdown",
            "body": """## 模型与验证设计

财务同比增长字段按股票统一滞后一季，估值字段作为当期历史截面代理。特征包括横截面缩尾排名、规模、估值有效性标记、价值与成长复合分数、估值/增长差值，以及按股票计算的 1 季滞后、变化和 4 季滚动统计。

模型包括中位数基线、岭回归、决策树、随机森林和直方图梯度提升树。参数仅依据 2021 年四个扩展窗口验证折的平均 Rank IC 选择；2022 年两个测试季度不参与调参。最终预测采用扩展窗口滚动重训。
""",
        },
        {
            "id": "limitations",
            "type": "markdown",
            "body": """## 限制、稳健性与不可外推范围

- **时间证据不足：** 只有两个独立测试季度，年化收益、Sharpe、Calmar、ICIR 和信息比率均不用于主要结论。
- **点时数据风险：** 缺少财务公告日；滞后一季只能降低、不能消除前视偏差。
- **交易可实现性不足：** 没有价格、成交额、停牌、ST、涨跌停、上市天数和冲击成本。
- **暴露控制不足：** 没有行业分类，无法判断相对收益是否由行业集中驱动。
- **换手较高：** 决策树平均季度单边换手约 93.70%，成本与成交约束可能显著侵蚀结果。
""",
        },
        {
            "id": "validation",
            "type": "markdown",
            "body": """## 计算复核全部通过，但只能评为“带限制分享”

九项确定性检查全部通过，包括预测主键、测试日期、训练截止日、组合毛收益、换手率、成本后收益、累计收益和图形产物。独立 CSV 复算的最大差异处于浮点误差量级。验证结果保证计算一致性，不弥补样本期、点时数据和可交易性缺口。
""",
            "sourceId": "src_validation",
        },
        {"id": "validation-table-block", "type": "table", "tableId": "table-validation"},
        {
            "id": "next-steps",
            "type": "markdown",
            "body": """## 下一步应先扩充时间与交易数据，再比较模型

1. 扩展到至少 20 个训练季度和 8 个测试季度，并覆盖上涨、下跌与震荡阶段。
2. 增加公告日或有效日期，按真实可得时间构造财务特征。
3. 增加成交额、停牌、ST、涨跌停、上市天数和真实调仓价格，进行可交易回测。
4. 加入行业分类并做行业/规模中性化，区分模型信号与风格暴露。
5. 再做成本敏感性、组合分位数敏感性和滚动稳定性比较；在此之前不宣布决策树长期优于随机森林。
""",
        },
        {
            "id": "further-questions",
            "type": "markdown",
            "body": """## 仍需回答的问题

- `Next_Ret` 是否包含分红并使用严格复权口径？
- 原始股票池是否保留历史退市股票，从而避免幸存者偏差？
- 估值字段是否为供应商保存的真实历史快照，而不是后续重算值？
- 行业中性化后，市净率与市值相关特征的重要性是否仍然存在？
""",
        },
    ]

    cards = [
        {
            "id": "card-return",
            "dataset": "headline_metrics",
            "description": "Decision-tree top-decile portfolio, net of modeled costs.",
            "sourceId": "src_backtest",
            "metrics": [
                {"label": "决策树累计净收益", "field": "DecisionTreeCumulativeReturn", "format": "percent"},
                {"label": "相对基准", "field": "DecisionTreeExcessReturn", "format": "percent", "signed": True},
            ],
        },
        {
            "id": "card-ic",
            "dataset": "headline_metrics",
            "description": "Mean quarterly Spearman Rank IC across the two test dates.",
            "sourceId": "src_model_metrics",
            "metrics": [
                {"label": "最高平均 Rank IC（岭回归）", "field": "RidgeMeanRankIC", "format": "number"},
                {"label": "决策树", "field": "DecisionTreeMeanRankIC", "format": "number"},
            ],
        },
        {
            "id": "card-turnover",
            "dataset": "headline_metrics",
            "description": "Average quarterly one-way turnover for the decision-tree long-only portfolio.",
            "sourceId": "src_backtest",
            "metrics": [
                {"label": "决策树平均换手", "field": "DecisionTreeAverageTurnover", "format": "percent"},
                {"label": "单边成本 bps", "field": "CostBps", "format": "number"},
            ],
        },
        {
            "id": "card-validation",
            "dataset": "headline_metrics",
            "description": "Deterministic checks passed; this is not a statistical confidence score.",
            "sourceId": "src_validation",
            "metrics": [
                {"label": "确定性检查通过", "field": "ValidationPassed", "format": "number"},
                {"label": "检查总数", "field": "ValidationTotal", "format": "number"},
            ],
        },
    ]

    charts = [
        {
            "id": "chart-cumulative-return",
            "title": "两季度累计净收益",
            "subtitle": "预测前 10% 等权多头，扣除单边换手 20 bps；基准为同股票池等权收益",
            "type": "horizontalBar",
            "intent": "comparison",
            "dataset": "cumulative_returns",
            "sourceId": "src_backtest",
            "encodings": {
                "x": {"field": "Model", "type": "nominal", "label": "模型"},
                "y": {"field": "CumulativeReturn", "type": "quantitative", "format": "percent", "label": "累计净收益"},
                "tooltip": [
                    {"field": "CumulativeExcessReturn", "type": "quantitative", "format": "percent", "label": "相对基准"},
                    {"field": "MeanRankIC", "type": "quantitative", "format": "number", "label": "平均 Rank IC"},
                    {"field": "AverageTurnover", "type": "quantitative", "format": "percent", "label": "平均换手"},
                ],
            },
            "valueFormat": "percent",
            "layout": "full",
            "palette": {"kind": "diverging", "midpoint": 0},
            "referenceLines": [{"axis": "y", "value": 0, "label": "0%", "color": "neutral"}],
            "labels": {"values": "all"},
            "settings": {"sort": "ascending", "showValues": True},
        },
        {
            "id": "chart-quarterly-return",
            "title": "各模型逐季度净收益",
            "subtitle": "两个离散测试信号日；包含可投资代理股票池等权基准",
            "type": "bar",
            "intent": "comparison",
            "dataset": "quarterly_returns",
            "sourceId": "src_quarterly",
            "encodings": {
                "x": {"field": "SignalDate", "type": "temporal", "label": "信号日"},
                "y": {"field": "NetReturn", "type": "quantitative", "format": "percent", "label": "季度净收益"},
                "color": {"field": "Model", "type": "nominal", "label": "模型"},
                "tooltip": [
                    {"field": "RealizedReturnPeriod", "type": "text", "label": "实现期"},
                    {"field": "ExcessReturn", "type": "quantitative", "format": "percent", "label": "超额收益"},
                    {"field": "Turnover", "type": "quantitative", "format": "percent", "label": "换手"},
                    {"field": "HoldingCount", "type": "quantitative", "format": "number", "label": "持仓数"},
                ],
            },
            "valueFormat": "percent",
            "layout": "full",
            "palette": {"kind": "categorical", "name": "model-comparison"},
            "legend": {"position": "bottom", "title": "模型"},
            "referenceLines": [{"axis": "y", "value": 0, "label": "0%", "color": "neutral"}],
            "settings": {"groupMode": "grouped", "showValues": True},
        },
        {
            "id": "chart-rank-ic",
            "title": "各模型逐季度 Rank IC",
            "subtitle": "预测分数与下一季度个股收益的横截面 Spearman 相关系数",
            "type": "bar",
            "intent": "comparison",
            "dataset": "rank_ic",
            "sourceId": "src_predictive_quarterly",
            "encodings": {
                "x": {"field": "SignalDate", "type": "temporal", "label": "信号日"},
                "y": {"field": "RankIC", "type": "quantitative", "format": "number", "label": "Rank IC"},
                "color": {"field": "Model", "type": "nominal", "label": "模型"},
                "tooltip": [
                    {"field": "PearsonIC", "type": "quantitative", "format": "number", "label": "Pearson IC"},
                    {"field": "MAE", "type": "quantitative", "format": "number", "label": "MAE"},
                    {"field": "R2", "type": "quantitative", "format": "number", "label": "R²"},
                ],
            },
            "valueFormat": "number",
            "layout": "full",
            "palette": {"kind": "categorical", "name": "model-comparison"},
            "legend": {"position": "bottom", "title": "模型"},
            "referenceLines": [{"axis": "y", "value": 0, "label": "0", "color": "neutral"}],
            "settings": {"groupMode": "grouped", "showValues": True},
        },
    ]

    tables = [
        {
            "id": "table-model-comparison",
            "title": "模型预测与多头策略比较",
            "subtitle": "2022 年两个测试信号日；策略收益已扣除模型化交易成本",
            "dataset": "model_comparison",
            "sourceId": "src_model_comparison",
            "columns": [
                {"field": "Model", "label": "模型"},
                {"field": "MeanRankIC", "label": "平均 Rank IC", "format": "number"},
                {"field": "RankICStd", "label": "Rank IC 标准差", "format": "number"},
                {"field": "R2", "label": "R²", "format": "number"},
                {"field": "CumulativeReturn", "label": "累计净收益", "format": "percent"},
                {"field": "CumulativeExcessReturn", "label": "相对基准", "format": "percent", "signed": True},
                {"field": "AverageTurnover", "label": "平均换手", "format": "percent"},
            ],
            "defaultSort": {"field": "CumulativeReturn", "direction": "desc"},
        },
        {
            "id": "table-feature-importance",
            "title": "树模型验证期置换重要性 Top 5",
            "subtitle": "2021-12-31 固定 1,000 行验证样本；重要性不代表因果关系",
            "dataset": "feature_importance",
            "sourceId": "src_importance",
            "columns": [
                {"field": "Model", "label": "模型"},
                {"field": "Rank", "label": "排名", "format": "number"},
                {"field": "Feature", "label": "特征"},
                {"field": "ImportanceMean", "label": "平均置换重要性", "format": "number"},
                {"field": "ImportanceStd", "label": "标准差", "format": "number"},
            ],
            "defaultSort": {"field": "ImportanceMean", "direction": "desc"},
        },
        {
            "id": "table-validation",
            "title": "确定性验证检查",
            "subtitle": "从预测、权重和收益文件独立复算的完整性检查",
            "dataset": "validation_checks",
            "sourceId": "src_validation",
            "columns": [
                {"field": "Check", "label": "检查项"},
                {"field": "Passed", "label": "通过"},
                {"field": "Evidence", "label": "证据"},
            ],
            "defaultSort": {"field": "Check", "direction": "asc"},
        },
    ]

    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "title": title,
            "generatedAt": generated_at,
            "blocks": blocks,
            "cards": cards,
            "charts": charts,
            "tables": tables,
            "sources": sources,
        },
        "snapshot": {
            "version": 1,
            "status": "ready",
            "generatedAt": generated_at,
            "datasets": {
                "headline_metrics": records(headline),
                "cumulative_returns": records(cumulative_chart),
                "quarterly_returns": records(quarterly_chart),
                "rank_ic": records(rank_ic),
                "model_comparison": records(comparison),
                "feature_importance": records(top_importance),
                "validation_checks": records(validation),
            },
            "accessIssues": [],
        },
        "sources": sources,
    }
    (ROOT / "artifact.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"WROTE {ROOT / 'artifact.json'}")


if __name__ == "__main__":
    main()
