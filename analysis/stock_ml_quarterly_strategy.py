from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


RAW_FEATURE_MAP = {
    "企业倍数(EV除EBITDA)": "ev_ebitda",
    "市净率PB(MRQ)": "pb",
    "市现率PCF(现金净流量TTM)": "pcf_net_cash",
    "市现率PCF(经营现金流TTM)": "pcf_operating_cash",
    "市盈率PE(TTM)": "pe_ttm",
    "市盈率PE(TTM,扣除非经常性损益)": "pe_ex_nonrecurring",
    "市销率PS(TTM)": "ps_ttm",
    "股息率(近12个月)": "dividend_yield",
    "MV": "mv",
    "净利润同比增长率": "net_profit_yoy",
    "净资产同比增长率": "net_assets_yoy",
    "利润总额(同比增长率)": "total_profit_yoy",
    "基本每股收益(同比增长率)": "eps_yoy",
    "总资产同比增长率": "total_assets_yoy",
    "现金净流量同比增长率": "net_cashflow_yoy",
    "经营活动产生的现金流量净额(同比增长率)": "operating_cashflow_yoy",
    "营业利润(同比增长率)": "operating_profit_yoy",
    "营业总收入(同比增长率)": "total_operating_revenue_yoy",
    "营业收入(同比增长率)": "operating_revenue_yoy",
}

GROWTH_COLUMNS = list(RAW_FEATURE_MAP.keys())[9:]
VALUATION_POSITIVE = {
    "企业倍数(EV除EBITDA)": "ev_ebitda",
    "市净率PB(MRQ)": "pb",
    "市现率PCF(现金净流量TTM)": "pcf_net_cash",
    "市现率PCF(经营现金流TTM)": "pcf_operating_cash",
    "市盈率PE(TTM)": "pe_ttm",
    "市盈率PE(TTM,扣除非经常性损益)": "pe_ex_nonrecurring",
    "市销率PS(TTM)": "ps_ttm",
}

MODEL_NAMES = {
    "dummy_median": "Dummy median",
    "ridge": "Ridge",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Hist gradient boosting",
}

MODEL_COLORS = {
    "Dummy median": "#8B8F97",
    "Ridge": "#3569A8",
    "Decision tree": "#D07A2D",
    "Random forest": "#C49A24",
    "Hist gradient boosting": "#718A3F",
    "Benchmark": "#2F343B",
}


@dataclass(frozen=True)
class AnalysisConfig:
    input_csv: Path = Path(r"D:\Downloads\model_data.csv")
    output_dir: Path = Path("stock_ml_quarterly_strategy_outputs")
    random_state: int = 42
    cost_bps: float = 20.0
    test_dates: tuple[str, ...] = ("2022-03-31", "2022-06-30")
    expected_rows: int = 39616
    expected_columns: int = 22
    min_market_cap_percentile: float = 0.20
    long_quantile: float = 0.90
    short_quantile: float = 0.10


def load_and_validate_data(config: AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(config.input_csv, dtype={"Code": str})
    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    required = ["Date", "Code", *RAW_FEATURE_MAP.keys(), "Next_Ret"]
    if list(data.columns) != required:
        raise ValueError("CSV columns do not match the approved specification.")
    if len(data) != config.expected_rows or len(data.columns) != config.expected_columns:
        raise ValueError("CSV shape changed from the approved specification.")
    numeric_columns = [*RAW_FEATURE_MAP.keys(), "Next_Ret"]
    data[numeric_columns] = data[numeric_columns].apply(pd.to_numeric, errors="raise")
    if data.duplicated(["Date", "Code"]).any():
        raise ValueError("Duplicate Date-Code keys found.")
    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite numeric values found.")
    data = data.sort_values(["Date", "Code"]).reset_index(drop=True)
    data["TargetExcess"] = data["Next_Ret"] - data.groupby("Date")["Next_Ret"].transform("median")
    data["TargetRank"] = data.groupby("Date")["Next_Ret"].rank(pct=True, method="average")
    summary = pd.DataFrame(
        [
            ("rows", len(data)),
            ("columns", len(required)),
            ("raw_features", len(RAW_FEATURE_MAP)),
            ("unique_codes", data["Code"].nunique()),
            ("quarter_count", data["Date"].nunique()),
            ("min_date", data["Date"].min().date().isoformat()),
            ("max_date", data["Date"].max().date().isoformat()),
            ("duplicate_date_code_rows", int(data.duplicated(["Date", "Code"]).sum())),
            ("missing_cells", int(data[required].isna().sum().sum())),
            ("target_min", data["Next_Ret"].min()),
            ("target_median", data["Next_Ret"].median()),
            ("target_max", data["Next_Ret"].max()),
        ],
        columns=["Metric", "Value"],
    )
    return data, summary


def _winsor_rank(values: pd.Series, dates: pd.Series, positive_only: bool = False) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    clean = values.where(values > 0) if positive_only else values.copy()
    for _, idx in dates.groupby(dates).groups.items():
        part = clean.loc[idx]
        valid = part.dropna()
        if valid.empty:
            continue
        low, high = valid.quantile([0.01, 0.99])
        result.loc[idx] = part.clip(low, high).rank(pct=True, method="average")
    return result


def _feature_row(name: str, family: str, description: str) -> dict[str, str]:
    return {"Feature": name, "Family": family, "Description": description}


def engineer_features(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame, pd.DataFrame]:
    frame = raw.copy()
    available = frame[list(RAW_FEATURE_MAP)].copy()
    # Approved research proxy: accounting growth fields are delayed by one quarter.
    for column in GROWTH_COLUMNS:
        available[column] = frame.groupby("Code", sort=False)[column].shift(1)

    features = pd.DataFrame(index=frame.index)
    dictionary: list[dict[str, str]] = []
    missing_gate_records: list[dict[str, Any]] = []

    for source, slug in RAW_FEATURE_MAP.items():
        name = f"rank__{slug}"
        features[name] = _winsor_rank(available[source], frame["Date"])
        dictionary.append(_feature_row(name, "cross_sectional_rank", f"1%-99% winsorized rank of {source}"))

    features["log_mv"] = np.log1p(available["MV"].clip(lower=0))
    features["mv_rank"] = _winsor_rank(features["log_mv"], frame["Date"])
    dictionary.extend(
        [
            _feature_row("log_mv", "size", "log1p of market value"),
            _feature_row("mv_rank", "size", "Cross-sectional percentile rank of log market value"),
        ]
    )

    positive_ranks: dict[str, str] = {}
    for source, slug in VALUATION_POSITIVE.items():
        flag = f"flag__{slug}_positive"
        rank_name = f"positive_rank__{slug}"
        features[flag] = (available[source] > 0).astype(float)
        features[rank_name] = _winsor_rank(available[source], frame["Date"], positive_only=True)
        positive_ranks[slug] = rank_name
        dictionary.extend(
            [
                _feature_row(flag, "valuation_validity", f"1 when {source} is positive"),
                _feature_row(rank_name, "valuation_validity", f"Rank of positive {source} values only"),
            ]
        )

    value_components = pd.DataFrame(
        {
            "inv_pb": 1 - features[positive_ranks["pb"]],
            "inv_ps": 1 - features[positive_ranks["ps_ttm"]],
            "inv_pe": 1 - features[positive_ranks["pe_ttm"]],
            "inv_pe_ex": 1 - features[positive_ranks["pe_ex_nonrecurring"]],
            "inv_ev": 1 - features[positive_ranks["ev_ebitda"]],
            "dividend": features["rank__dividend_yield"],
        }
    )
    features["value_score"] = value_components.mean(axis=1, skipna=True).where(value_components.notna().sum(axis=1) >= 3)

    profit_slugs = ["net_profit_yoy", "total_profit_yoy", "eps_yoy", "operating_profit_yoy"]
    revenue_slugs = ["total_operating_revenue_yoy", "operating_revenue_yoy"]
    asset_slugs = ["net_assets_yoy", "total_assets_yoy"]
    cash_slugs = ["net_cashflow_yoy", "operating_cashflow_yoy"]
    all_growth_slugs = profit_slugs + revenue_slugs + asset_slugs + cash_slugs
    for score_name, slugs in {
        "profit_growth_score": profit_slugs,
        "revenue_growth_score": revenue_slugs,
        "asset_growth_score": asset_slugs,
        "cashflow_growth_score": cash_slugs,
        "growth_score": all_growth_slugs,
    }.items():
        features[score_name] = features[[f"rank__{slug}" for slug in slugs]].mean(axis=1, skipna=True)
        dictionary.append(_feature_row(score_name, "composite", f"Mean rank across {', '.join(slugs)}"))
    features["growth_at_reasonable_price"] = features["growth_score"] + features["value_score"] - 1
    dictionary.extend(
        [
            _feature_row("value_score", "composite", "Value composite with positive-multiple rules"),
            _feature_row("growth_at_reasonable_price", "composite", "Growth score plus value score minus one"),
        ]
    )

    spread_definitions = {
        "pe_adjustment_gap": ("市盈率PE(TTM)", "市盈率PE(TTM,扣除非经常性损益)"),
        "pcf_definition_gap": ("市现率PCF(现金净流量TTM)", "市现率PCF(经营现金流TTM)"),
        "profit_vs_revenue_growth": ("营业利润(同比增长率)", "营业收入(同比增长率)"),
        "cashflow_vs_profit_growth": ("经营活动产生的现金流量净额(同比增长率)", "净利润同比增长率"),
        "total_revenue_vs_revenue_gap": ("营业总收入(同比增长率)", "营业收入(同比增长率)"),
    }
    for slug, (left, right) in spread_definitions.items():
        name = f"rank__{slug}"
        features[name] = _winsor_rank(available[left] - available[right], frame["Date"])
        dictionary.append(_feature_row(name, "spread", f"Cross-sectional rank of {left} minus {right}"))

    base_rank_columns = [f"rank__{slug}" for slug in RAW_FEATURE_MAP.values()]
    historical_features: dict[str, pd.Series] = {}
    for column in base_rank_columns:
        grouped = features[column].groupby(frame["Code"], sort=False)
        lagged = grouped.shift(1)
        derived = {
            f"lag1__{column}": lagged,
            f"change1__{column}": features[column] - lagged,
            f"roll4mean__{column}": grouped.transform(lambda x: x.rolling(4, min_periods=3).mean()),
            f"roll4std__{column}": grouped.transform(lambda x: x.rolling(4, min_periods=3).std(ddof=0)),
        }
        for name, values in derived.items():
            historical_features[name] = values
            dictionary.append(_feature_row(name, "historical_dynamics", f"Point-in-time history derived from {column}"))
    features = pd.concat([features, pd.DataFrame(historical_features, index=features.index)], axis=1)

    # Disable a feature for a quarter when more than 30% of that quarter is missing.
    for column in features.columns:
        rates = features[column].isna().groupby(frame["Date"]).mean()
        for date, rate in rates[rates > 0.30].items():
            mask = frame["Date"].eq(date)
            if features.loc[mask, column].notna().any():
                features.loc[mask, column] = np.nan
            missing_gate_records.append(
                {"Date": date, "Feature": column, "MissingRate": float(rate), "DisabledForQuarter": True}
            )

    feature_columns = list(features.columns)
    analysis = pd.concat(
        [
            frame[["Date", "Code", "Next_Ret", "TargetExcess", "TargetRank"]],
            features,
        ],
        axis=1,
    )
    feature_dictionary = pd.DataFrame(dictionary).drop_duplicates("Feature").reset_index(drop=True)
    missing_gate = pd.DataFrame(missing_gate_records)
    return analysis, feature_columns, feature_dictionary, missing_gate


def _training_target(frame: pd.DataFrame) -> pd.Series:
    result = frame["TargetExcess"].copy()
    for _, idx in frame.groupby("Date").groups.items():
        low, high = result.loc[idx].quantile([0.01, 0.99])
        result.loc[idx] = result.loc[idx].clip(low, high)
    return result


def select_training_features(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    keep = [c for c in X.columns if X[c].isna().mean() < 0.95 and X[c].nunique(dropna=True) > 1]
    filled = X[keep].replace([np.inf, -np.inf], np.nan)
    filled = filled.fillna(filled.median())
    corr = filled.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    correlated_drop = [column for column in upper.columns if (upper[column] > 0.98).any()]
    selected = [c for c in keep if c not in correlated_drop]
    if not selected:
        raise ValueError("No usable model features remain after training-only selection.")
    return selected, correlated_drop


def _pipeline(model_id: str, params: dict[str, Any], random_state: int) -> Pipeline:
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    if model_id == "dummy_median":
        estimator = DummyRegressor(strategy="median")
        return Pipeline([("imputer", imputer), ("model", estimator)])
    if model_id == "ridge":
        estimator = Ridge(alpha=params["alpha"])
        return Pipeline([("imputer", imputer), ("scaler", StandardScaler()), ("model", estimator)])
    if model_id == "decision_tree":
        estimator = DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=random_state,
        )
        return Pipeline([("imputer", imputer), ("model", estimator)])
    if model_id == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=500,
            max_features="sqrt",
            bootstrap=True,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([("imputer", imputer), ("model", estimator)])
    if model_id == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            learning_rate=params["learning_rate"],
            max_leaf_nodes=params["max_leaf_nodes"],
            l2_regularization=params["l2_regularization"],
            max_iter=200,
            early_stopping=True,
            random_state=random_state,
        )
        return Pipeline([("imputer", imputer), ("model", estimator)])
    raise KeyError(model_id)


def _parameter_candidates() -> dict[str, list[dict[str, Any]]]:
    return {
        "dummy_median": [{}],
        "ridge": [{"alpha": x} for x in [0.1, 1.0, 10.0]],
        "decision_tree": [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth, leaf in product([3, 5, 7], [50, 100, 200])
        ],
        "random_forest": [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth, leaf in product([5, 8, None], [20, 50, 100])
        ],
        "hist_gradient_boosting": [
            {"learning_rate": rate, "max_leaf_nodes": leaves, "l2_regularization": l2}
            for rate, leaves, l2 in product([0.03, 0.05], [15, 31], [0.0, 1.0])
        ],
    }


def _date(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


def tune_models(
    analysis: pd.DataFrame,
    feature_columns: list[str],
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    fold_validation_dates = [_date(x) for x in ["2021-03-31", "2021-06-30", "2021-09-30", "2021-12-31"]]
    rows: list[dict[str, Any]] = []
    for model_id, candidates in _parameter_candidates().items():
        print(f"Tuning {MODEL_NAMES[model_id]}: {len(candidates)} candidate(s)")
        for candidate_index, params in enumerate(candidates):
            for validation_date in fold_validation_dates:
                train = analysis[analysis["Date"] < validation_date]
                validation = analysis[analysis["Date"] == validation_date]
                selected, dropped = select_training_features(train[feature_columns])
                model = _pipeline(model_id, params, config.random_state)
                model.fit(train[selected], _training_target(train))
                prediction = model.predict(validation[selected])
                rank_ic = spearmanr(prediction, validation["Next_Ret"], nan_policy="omit").statistic
                rows.append(
                    {
                        "ModelId": model_id,
                        "Model": MODEL_NAMES[model_id],
                        "Candidate": candidate_index,
                        "Parameters": json.dumps(params, ensure_ascii=False, sort_keys=True),
                        "ValidationDate": validation_date,
                        "RankIC": float(rank_ic),
                        "MAE_Excess": float(mean_absolute_error(validation["TargetExcess"], prediction)),
                        "SelectedFeatureCount": len(selected),
                        "CorrelatedFeatureDropCount": len(dropped),
                    }
                )
    details = pd.DataFrame(rows)
    aggregate = (
        details.groupby(["ModelId", "Model", "Candidate", "Parameters"], as_index=False)
        .agg(MeanRankIC=("RankIC", "mean"), RankICStd=("RankIC", "std"), MeanMAE=("MAE_Excess", "mean"))
    )
    best_params: dict[str, dict[str, Any]] = {}
    for model_id in _parameter_candidates():
        ranked = aggregate[aggregate["ModelId"] == model_id].sort_values(
            ["MeanRankIC", "RankICStd", "MeanMAE"], ascending=[False, True, True], na_position="last"
        )
        best_params[model_id] = json.loads(ranked.iloc[0]["Parameters"])
    details = details.merge(
        aggregate[["ModelId", "Candidate", "MeanRankIC", "RankICStd", "MeanMAE"]],
        on=["ModelId", "Candidate"],
        how="left",
    )
    return details, best_params


def walk_forward_predict(
    analysis: pd.DataFrame,
    feature_columns: list[str],
    best_params: dict[str, dict[str, Any]],
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_frames: list[pd.DataFrame] = []
    selection_rows: list[dict[str, Any]] = []
    for test_date_text in config.test_dates:
        test_date = _date(test_date_text)
        train = analysis[analysis["Date"] < test_date]
        test = analysis[analysis["Date"] == test_date]
        selected, dropped = select_training_features(train[feature_columns])
        for model_id, params in best_params.items():
            print(f"Fitting {MODEL_NAMES[model_id]} for {test_date.date()}")
            model = _pipeline(model_id, params, config.random_state)
            model.fit(train[selected], _training_target(train))
            prediction = model.predict(test[selected])
            output = test[["Date", "Code", "Next_Ret", "TargetExcess", "TargetRank", "mv_rank"]].copy()
            output["ModelId"] = model_id
            output["Model"] = MODEL_NAMES[model_id]
            output["PredictedScore"] = prediction
            output["Eligible"] = output["mv_rank"] >= config.min_market_cap_percentile
            prediction_frames.append(output)
            selection_rows.append(
                {
                    "PredictDate": test_date,
                    "FitStart": train["Date"].min(),
                    "FitEnd": train["Date"].max(),
                    "ModelId": model_id,
                    "Model": MODEL_NAMES[model_id],
                    "Parameters": json.dumps(params, ensure_ascii=False, sort_keys=True),
                    "SelectedFeatureCount": len(selected),
                    "DroppedCorrelatedCount": len(dropped),
                    "SelectedFeatures": "|".join(selected),
                }
            )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = predictions.sort_values(["Date", "Model", "Code"]).reset_index(drop=True)
    predictions["ScoreRank"] = np.nan
    predictions["Decile"] = pd.Series(pd.NA, index=predictions.index, dtype="Int64")
    for (_, _), idx in predictions[predictions["Eligible"]].groupby(["Date", "ModelId"]).groups.items():
        ordered = predictions.loc[idx].sort_values(["PredictedScore", "Code"])
        rank = ordered["PredictedScore"].rank(method="first", pct=True)
        predictions.loc[ordered.index, "ScoreRank"] = rank
        predictions.loc[ordered.index, "Decile"] = np.ceil(rank * 10).clip(1, 10).astype(int)
    return predictions, pd.DataFrame(selection_rows)


def _turnover(current: dict[str, float], previous: dict[str, float] | None, first_long_only: bool) -> float:
    if previous is None:
        return 1.0 if first_long_only else 0.5 * sum(abs(v) for v in current.values())
    codes = set(current) | set(previous)
    return 0.5 * sum(abs(current.get(code, 0.0) - previous.get(code, 0.0)) for code in codes)


def build_strategies(
    predictions: pd.DataFrame,
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    quarterly_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    previous_weights: dict[tuple[str, str], dict[str, float]] = {}
    updated = predictions.copy()
    updated["SelectedLong"] = False
    updated["SelectedShort"] = False

    for (model_id, date), group in updated.groupby(["ModelId", "Date"], sort=True):
        eligible = group[group["Eligible"]].copy()
        benchmark_return = float(eligible["Next_Ret"].mean())
        strategies: list[tuple[str, pd.Series]] = []
        if model_id == "dummy_median":
            weights = pd.Series(1.0 / len(eligible), index=eligible.index)
            strategies.append(("eligible_universe_equal_weight_baseline", weights))
        else:
            long_idx = eligible.index[eligible["ScoreRank"] > config.long_quantile]
            short_idx = eligible.index[eligible["ScoreRank"] <= config.short_quantile]
            long_weights = pd.Series(1.0 / len(long_idx), index=long_idx)
            long_short = pd.concat(
                [
                    pd.Series(1.0 / len(long_idx), index=long_idx),
                    pd.Series(-1.0 / len(short_idx), index=short_idx),
                ]
            )
            strategies.extend(
                [
                    ("top_decile_long_only_equal_weight", long_weights),
                    ("top_bottom_decile_long_short", long_short),
                ]
            )
            updated.loc[long_idx, "SelectedLong"] = True
            updated.loc[short_idx, "SelectedShort"] = True

        for strategy_name, weights in strategies:
            current = {updated.loc[idx, "Code"]: float(weight) for idx, weight in weights.items()}
            key = (model_id, strategy_name)
            turnover = _turnover(
                current,
                previous_weights.get(key),
                first_long_only=strategy_name != "top_bottom_decile_long_short",
            )
            previous_weights[key] = current
            gross_return = float(sum(weight * updated.loc[idx, "Next_Ret"] for idx, weight in weights.items()))
            transaction_cost = turnover * config.cost_bps / 10000.0
            net_return = gross_return - transaction_cost
            rank_ic = spearmanr(group["PredictedScore"], group["Next_Ret"], nan_policy="omit").statistic
            return_period = (date.to_period("Q") + 1).strftime("%YQ%q")
            quarterly_rows.append(
                {
                    "SignalDate": date,
                    "RealizedReturnPeriod": return_period,
                    "ModelId": model_id,
                    "Model": MODEL_NAMES[model_id],
                    "Strategy": strategy_name,
                    "EligibleCount": len(eligible),
                    "HoldingCount": len(weights),
                    "LongCount": int((weights > 0).sum()),
                    "ShortCount": int((weights < 0).sum()),
                    "GrossReturn": gross_return,
                    "Turnover": turnover,
                    "TransactionCost": transaction_cost,
                    "NetReturn": net_return,
                    "BenchmarkReturn": benchmark_return,
                    "ExcessReturn": net_return - benchmark_return,
                    "RankIC": float(rank_ic),
                }
            )
            for idx, weight in weights.items():
                weight_rows.append(
                    {
                        "SignalDate": date,
                        "Code": updated.loc[idx, "Code"],
                        "ModelId": model_id,
                        "Model": MODEL_NAMES[model_id],
                        "Strategy": strategy_name,
                        "Weight": float(weight),
                        "Next_Ret": float(updated.loc[idx, "Next_Ret"]),
                    }
                )
    return updated, pd.DataFrame(quarterly_rows), pd.DataFrame(weight_rows)


def compute_metrics(
    predictions: pd.DataFrame,
    quarterly_returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictive_rows: list[dict[str, Any]] = []
    for (model_id, date), group in predictions.groupby(["ModelId", "Date"]):
        predictive_rows.append(
            {
                "ModelId": model_id,
                "Model": MODEL_NAMES[model_id],
                "Date": date,
                "RankIC": float(spearmanr(group["PredictedScore"], group["Next_Ret"]).statistic),
                "PearsonIC": float(pearsonr(group["PredictedScore"], group["Next_Ret"]).statistic),
                "MAE": float(mean_absolute_error(group["TargetExcess"], group["PredictedScore"])),
                "RMSE": float(mean_squared_error(group["TargetExcess"], group["PredictedScore"]) ** 0.5),
                "R2": float(r2_score(group["TargetExcess"], group["PredictedScore"])),
            }
        )
    predictive_by_quarter = pd.DataFrame(predictive_rows)

    model_rows: list[dict[str, Any]] = []
    for model_id, group in predictions.groupby("ModelId"):
        per_quarter = predictive_by_quarter[predictive_by_quarter["ModelId"] == model_id]
        rank_std = per_quarter["RankIC"].std(ddof=1)
        strategy_name = (
            "eligible_universe_equal_weight_baseline"
            if model_id == "dummy_median"
            else "top_decile_long_only_equal_weight"
        )
        strategy = quarterly_returns[
            (quarterly_returns["ModelId"] == model_id) & (quarterly_returns["Strategy"] == strategy_name)
        ]
        model_rows.append(
            {
                "ModelId": model_id,
                "Model": MODEL_NAMES[model_id],
                "TestQuarterCount": len(per_quarter),
                "MeanRankIC": per_quarter["RankIC"].mean(),
                "RankICStd": rank_std,
                "ICIR_diagnostic": per_quarter["RankIC"].mean() / rank_std if rank_std > 0 else np.nan,
                "MAE": mean_absolute_error(group["TargetExcess"], group["PredictedScore"]),
                "RMSE": mean_squared_error(group["TargetExcess"], group["PredictedScore"]) ** 0.5,
                "R2": r2_score(group["TargetExcess"], group["PredictedScore"]),
                "TopDecileExcessReturnGross": (strategy["GrossReturn"] - strategy["BenchmarkReturn"]).mean(),
                "TopDecileExcessReturnNet": strategy["ExcessReturn"].mean(),
            }
        )
    model_metrics = pd.DataFrame(model_rows).sort_values("MeanRankIC", ascending=False).reset_index(drop=True)

    summary_rows: list[dict[str, Any]] = []
    for (model_id, strategy_name), group in quarterly_returns.groupby(["ModelId", "Strategy"]):
        group = group.sort_values("SignalDate")
        returns = group["NetReturn"].to_numpy(dtype=float)
        benchmark = group["BenchmarkReturn"].to_numpy(dtype=float)
        cumulative = float(np.prod(1 + returns) - 1)
        annualized = float(np.prod(1 + returns) ** (4 / len(returns)) - 1) if np.prod(1 + returns) > 0 else np.nan
        annualized_vol = float(np.std(returns, ddof=1) * math.sqrt(4)) if len(returns) > 1 else np.nan
        sharpe = float(np.mean(returns) * 4 / annualized_vol) if annualized_vol and annualized_vol > 0 else np.nan
        curve = np.r_[1.0, np.cumprod(1 + returns)]
        drawdown = curve / np.maximum.accumulate(curve) - 1
        max_drawdown = float(drawdown.min())
        excess = returns - benchmark
        tracking_error = float(np.std(excess, ddof=1) * math.sqrt(4)) if len(excess) > 1 else np.nan
        information_ratio = float(np.mean(excess) * 4 / tracking_error) if tracking_error and tracking_error > 0 else np.nan
        benchmark_cumulative = float(np.prod(1 + benchmark) - 1)
        summary_rows.append(
            {
                "ModelId": model_id,
                "Model": MODEL_NAMES[model_id],
                "Strategy": strategy_name,
                "QuarterCount": len(returns),
                "CumulativeReturn": cumulative,
                "AnnualizedReturn_diagnostic": annualized,
                "AnnualizedVolatility_diagnostic": annualized_vol,
                "Sharpe_diagnostic": sharpe,
                "MaxDrawdown": max_drawdown,
                "Calmar_diagnostic": annualized / abs(max_drawdown) if max_drawdown < 0 else np.nan,
                "QuarterlyWinRate": float(np.mean(returns > 0)),
                "AverageTurnover": group["Turnover"].mean(),
                "CumulativeTransactionCost": group["TransactionCost"].sum(),
                "BenchmarkCumulativeReturn": benchmark_cumulative,
                "CumulativeExcessReturn": cumulative - benchmark_cumulative,
                "InformationRatio_diagnostic": information_ratio,
                "DiagnosticOnly": len(returns) < 8,
            }
        )
    backtest_summary = pd.DataFrame(summary_rows).sort_values(
        ["Strategy", "CumulativeReturn"], ascending=[True, False]
    )
    return predictive_by_quarter, model_metrics, backtest_summary


def compute_feature_importance(
    analysis: pd.DataFrame,
    feature_columns: list[str],
    best_params: dict[str, dict[str, Any]],
    config: AnalysisConfig,
) -> pd.DataFrame:
    validation_date = _date("2021-12-31")
    train = analysis[analysis["Date"] < validation_date]
    validation = analysis[analysis["Date"] == validation_date]
    selected, _ = select_training_features(train[feature_columns])
    sample = validation.sample(min(1000, len(validation)), random_state=config.random_state)
    rows: list[dict[str, Any]] = []
    for model_id in ["decision_tree", "random_forest", "hist_gradient_boosting"]:
        print(f"Permutation importance: {MODEL_NAMES[model_id]}")
        model = _pipeline(model_id, best_params[model_id], config.random_state)
        model.fit(train[selected], _training_target(train))
        importance = permutation_importance(
            model,
            sample[selected],
            sample["TargetExcess"],
            scoring="neg_mean_absolute_error",
            n_repeats=2,
            random_state=config.random_state,
            n_jobs=-1,
        )
        order = np.argsort(importance.importances_mean)[::-1][:20]
        for rank, position in enumerate(order, start=1):
            rows.append(
                {
                    "ModelId": model_id,
                    "Model": MODEL_NAMES[model_id],
                    "Feature": selected[position],
                    "ImportanceMean": float(importance.importances_mean[position]),
                    "ImportanceStd": float(importance.importances_std[position]),
                    "Rank": rank,
                    "ValidationDate": validation_date,
                    "ValidationSampleSize": len(sample),
                }
            )
    return pd.DataFrame(rows)


def _style_axes(ax: plt.Axes, title: str, subtitle: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color="#23272E", pad=16)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#626872", va="bottom")
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#4D535C")


def create_plots(
    predictions: pd.DataFrame,
    quarterly_returns: pd.DataFrame,
    predictive_by_quarter: pd.DataFrame,
    feature_importance: pd.DataFrame,
    config: AnalysisConfig,
) -> list[Path]:
    sns.set_theme(style="whitegrid")
    figure_dir = config.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    primary = quarterly_returns[
        quarterly_returns["Strategy"].isin(
            ["top_decile_long_only_equal_weight", "eligible_universe_equal_weight_baseline"]
        )
    ].copy()
    non_dummy = primary[primary["ModelId"] != "dummy_median"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for model, group in non_dummy.groupby("Model"):
        group = group.sort_values("SignalDate")
        x = [group["SignalDate"].min() - pd.offsets.QuarterEnd(), *group["SignalDate"].tolist()]
        y = np.r_[1.0, np.cumprod(1 + group["NetReturn"].to_numpy())]
        ax.plot(x, y, marker="o", linewidth=2, label=model, color=MODEL_COLORS[model])
    benchmark_group = non_dummy.sort_values("SignalDate").drop_duplicates("SignalDate")
    benchmark_x = [benchmark_group["SignalDate"].min() - pd.offsets.QuarterEnd(), *benchmark_group["SignalDate"].tolist()]
    benchmark_y = np.r_[1.0, np.cumprod(1 + benchmark_group["BenchmarkReturn"].to_numpy())]
    ax.plot(benchmark_x, benchmark_y, marker="s", linestyle="--", linewidth=2, label="Benchmark", color=MODEL_COLORS["Benchmark"])
    _style_axes(ax, "Test-period net asset value", "Two quarterly observations; descriptive only")
    ax.set_ylabel("Net asset value (start = 1)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    path = figure_dir / "cumulative_net_value.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    pivot = non_dummy.pivot(index="SignalDate", columns="Model", values="NetReturn")
    benchmark_series = non_dummy.drop_duplicates("SignalDate").set_index("SignalDate")["BenchmarkReturn"]
    pivot["Benchmark"] = benchmark_series
    pivot = pivot[[*MODEL_NAMES.values()][1:] + ["Benchmark"]]
    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="bar", ax=ax, color=[MODEL_COLORS[c] for c in pivot.columns], width=0.82)
    _style_axes(ax, "Quarterly net return by model", "Net of 20 bps per one-way turnover; benchmark is eligible-universe equal weight")
    ax.axhline(0, color="#2F343B", linewidth=0.9)
    ax.set_ylabel("Quarterly return")
    ax.set_xlabel("Signal date")
    ax.set_xticklabels([d.strftime("%Y-%m-%d") for d in pivot.index], rotation=0)
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    path = figure_dir / "quarterly_return_comparison.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for model, group in non_dummy.groupby("Model"):
        group = group.sort_values("SignalDate")
        curve = np.r_[1.0, np.cumprod(1 + group["NetReturn"].to_numpy())]
        drawdown = curve / np.maximum.accumulate(curve) - 1
        x = [group["SignalDate"].min() - pd.offsets.QuarterEnd(), *group["SignalDate"].tolist()]
        ax.plot(x, drawdown, marker="o", linewidth=2, label=model, color=MODEL_COLORS[model])
    _style_axes(ax, "Test-period drawdown", "Two quarterly observations; diagnostic only")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    path = figure_dir / "drawdown.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    rank_pivot = predictive_by_quarter[predictive_by_quarter["ModelId"] != "dummy_median"].pivot(
        index="Date", columns="Model", values="RankIC"
    )
    rank_pivot = rank_pivot[[*MODEL_NAMES.values()][1:]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    rank_pivot.plot(kind="bar", ax=ax, color=[MODEL_COLORS[c] for c in rank_pivot.columns], width=0.82)
    _style_axes(ax, "Quarterly rank information coefficient", "Spearman correlation between model score and realized next-quarter return")
    ax.axhline(0, color="#2F343B", linewidth=0.9)
    ax.set_ylabel("Rank IC")
    ax.set_xlabel("Signal date")
    ax.set_xticklabels([d.strftime("%Y-%m-%d") for d in rank_pivot.index], rotation=0)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    path = figure_dir / "rank_ic_by_quarter.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    deciles = (
        predictions[(predictions["Eligible"]) & (predictions["ModelId"] != "dummy_median")]
        .groupby(["Model", "Decile"], as_index=False, observed=True)["Next_Ret"]
        .mean()
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, model in zip(axes.flat, [*MODEL_NAMES.values()][1:]):
        part = deciles[deciles["Model"] == model]
        ax.bar(part["Decile"].astype(int), part["Next_Ret"], color=MODEL_COLORS[model], edgecolor="#3B4149")
        _style_axes(ax, model)
        ax.axhline(0, color="#2F343B", linewidth=0.8)
        ax.set_xlabel("Predicted score decile")
        ax.set_ylabel("Mean realized return")
        ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    fig.suptitle("Realized return by predicted score decile", x=0.07, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.07, 0.93, "Pooled across two test quarters; decile 10 has the highest predicted score", color="#626872", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    path = figure_dir / "decile_returns.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    turnover = non_dummy.pivot(index="SignalDate", columns="Model", values="Turnover")[[*MODEL_NAMES.values()][1:]]
    cost = non_dummy.pivot(index="SignalDate", columns="Model", values="TransactionCost")[[*MODEL_NAMES.values()][1:]]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    turnover.plot(kind="bar", ax=axes[0], color=[MODEL_COLORS[c] for c in turnover.columns], width=0.82)
    cost.plot(kind="bar", ax=axes[1], color=[MODEL_COLORS[c] for c in cost.columns], width=0.82)
    _style_axes(axes[0], "Quarterly one-way turnover")
    _style_axes(axes[1], "Quarterly transaction cost", "20 bps per one-way turnover")
    axes[0].yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    axes[1].yaxis.set_major_formatter(lambda x, pos: f"{x:.2%}")
    axes[0].set_xlabel("")
    axes[1].set_xlabel("Signal date")
    axes[0].legend(frameon=False, ncol=4)
    axes[1].legend().remove()
    axes[1].set_xticklabels([d.strftime("%Y-%m-%d") for d in cost.index], rotation=0)
    fig.tight_layout()
    path = figure_dir / "turnover_and_cost.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(15, 7))
    for ax, model in zip(axes, ["Decision tree", "Random forest", "Hist gradient boosting"]):
        part = feature_importance[feature_importance["Model"] == model].nsmallest(12, "Rank").sort_values("ImportanceMean")
        ax.barh(part["Feature"], part["ImportanceMean"], color=MODEL_COLORS[model], edgecolor="#3B4149")
        _style_axes(ax, model)
        ax.set_xlabel("Permutation importance (MAE decrease)")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("Validation-period feature importance", x=0.03, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.03, 0.94, "Permutation importance on a fixed 1,000-row 2021-12-31 validation sample; not causal", color="#626872", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = figure_dir / "feature_importance.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return paths


def save_outputs(
    config: AnalysisConfig,
    data_quality: pd.DataFrame,
    feature_dictionary: pd.DataFrame,
    missing_gate: pd.DataFrame,
    tuning_results: pd.DataFrame,
    best_params: dict[str, dict[str, Any]],
    predictions: pd.DataFrame,
    selection_log: pd.DataFrame,
    predictive_by_quarter: pd.DataFrame,
    model_metrics: pd.DataFrame,
    quarterly_returns: pd.DataFrame,
    portfolio_weights: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "data_quality_summary.csv": data_quality,
        "feature_dictionary.csv": feature_dictionary,
        "feature_missing_gate.csv": missing_gate,
        "model_selection_results.csv": tuning_results,
        "walk_forward_predictions.csv": predictions,
        "selected_features_by_test.csv": selection_log,
        "predictive_metrics_by_quarter.csv": predictive_by_quarter,
        "model_metrics.csv": model_metrics,
        "quarterly_strategy_returns.csv": quarterly_returns,
        "portfolio_weights.csv": portfolio_weights,
        "backtest_summary.csv": backtest_summary,
        "feature_importance.csv": feature_importance,
    }
    for filename, table in tables.items():
        table.to_csv(config.output_dir / filename, index=False, encoding="utf-8-sig")
    (config.output_dir / "best_model_parameters.json").write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def validate_outputs(
    config: AnalysisConfig,
    predictions: pd.DataFrame,
    selection_log: pd.DataFrame,
    quarterly_returns: pd.DataFrame,
    portfolio_weights: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    figure_paths: list[Path],
) -> tuple[pd.DataFrame, str]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, evidence: str) -> None:
        checks.append({"Check": name, "Passed": bool(passed), "Evidence": evidence})

    expected_prediction_rows = 5 * (4228 + 4262)
    add("prediction_row_count", len(predictions) == expected_prediction_rows, f"{len(predictions)} vs {expected_prediction_rows}")
    add(
        "prediction_key_unique",
        not predictions.duplicated(["Date", "Code", "ModelId"]).any(),
        f"duplicates={predictions.duplicated(['Date', 'Code', 'ModelId']).sum()}",
    )
    add(
        "test_dates_exact",
        set(predictions["Date"].dt.strftime("%Y-%m-%d")) == set(config.test_dates),
        ",".join(sorted(predictions["Date"].dt.strftime("%Y-%m-%d").unique())),
    )
    add(
        "walk_forward_fit_end_before_predict",
        bool((selection_log["FitEnd"] < selection_log["PredictDate"]).all()),
        f"max_gap_days={(selection_log['PredictDate'] - selection_log['FitEnd']).dt.days.max()}",
    )

    gross_differences = []
    turnover_differences = []
    for (model_id, strategy), returns_group in quarterly_returns.groupby(["ModelId", "Strategy"]):
        previous: dict[str, float] | None = None
        for _, row in returns_group.sort_values("SignalDate").iterrows():
            weights = portfolio_weights[
                (portfolio_weights["ModelId"] == model_id)
                & (portfolio_weights["Strategy"] == strategy)
                & (portfolio_weights["SignalDate"] == row["SignalDate"])
            ]
            recomputed_gross = float((weights["Weight"] * weights["Next_Ret"]).sum())
            gross_differences.append(abs(recomputed_gross - row["GrossReturn"]))
            current = dict(zip(weights["Code"], weights["Weight"]))
            recomputed_turnover = _turnover(current, previous, first_long_only=strategy != "top_bottom_decile_long_short")
            turnover_differences.append(abs(recomputed_turnover - row["Turnover"]))
            previous = current
    add("gross_return_recomputed", max(gross_differences) < 1e-12, f"max_abs_diff={max(gross_differences):.3e}")
    add("turnover_recomputed", max(turnover_differences) < 1e-12, f"max_abs_diff={max(turnover_differences):.3e}")
    net_diff = (
        quarterly_returns["NetReturn"]
        - (quarterly_returns["GrossReturn"] - quarterly_returns["Turnover"] * config.cost_bps / 10000)
    ).abs().max()
    add("net_return_formula", net_diff < 1e-12, f"max_abs_diff={net_diff:.3e}")

    cumulative_differences = []
    for _, row in backtest_summary.iterrows():
        group = quarterly_returns[
            (quarterly_returns["ModelId"] == row["ModelId"])
            & (quarterly_returns["Strategy"] == row["Strategy"])
        ].sort_values("SignalDate")
        recomputed = float(np.prod(1 + group["NetReturn"]) - 1)
        cumulative_differences.append(abs(recomputed - row["CumulativeReturn"]))
    add("cumulative_return_recomputed", max(cumulative_differences) < 1e-12, f"max_abs_diff={max(cumulative_differences):.3e}")
    bad_figures = [str(p) for p in figure_paths if not p.exists() or p.stat().st_size < 10000]
    add("figures_rendered", not bad_figures, f"count={len(figure_paths)}, bad={bad_figures}")
    checks_frame = pd.DataFrame(checks)
    assessment = "Share with caveats" if checks_frame["Passed"].all() else "Needs revision"
    report = f"""# Validation Report

## Overall Assessment: {assessment}

## Methodology Review

- The analysis follows grouped quarterly walk-forward validation and never uses a random row split.
- Accounting growth variables are lagged by one quarter under the user-approved research proxy.
- Hyperparameters are selected on 2021 development folds and frozen before the two 2022 test quarters.
- The benchmark is the equal-weight return of the eligible universe, not a market index.

## Calculation Spot-Checks

{checks_frame.to_markdown(index=False)}

## Required Caveats

- Only two independent test quarters are available; annualized return, Sharpe, Calmar, ICIR and information ratio are diagnostic only.
- Historical announcement dates are absent. The one-quarter accounting lag reduces, but does not eliminate, point-in-time risk.
- The file lacks price, liquidity, suspension, ST, limit-up/down and listing-age fields; strategy returns are theoretical.
- Industry classifications are absent, so sector exposure is not neutralized.
- The analysis is associative and does not establish causal effects of financial variables on returns.
"""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    checks_frame.to_csv(config.output_dir / "validation_checks.csv", index=False, encoding="utf-8-sig")
    (config.output_dir / "VALIDATION_REPORT.md").write_text(report, encoding="utf-8")
    return checks_frame, assessment


def make_summary(
    config: AnalysisConfig,
    model_metrics: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    quarterly_returns: pd.DataFrame,
    assessment: str,
) -> dict[str, Any]:
    ranked_model = model_metrics.iloc[0]
    long_only = backtest_summary[backtest_summary["Strategy"] == "top_decile_long_only_equal_weight"].sort_values(
        "CumulativeReturn", ascending=False
    )
    best_strategy = long_only.iloc[0]
    quarterly_best = quarterly_returns[
        (quarterly_returns["ModelId"] == best_strategy["ModelId"])
        & (quarterly_returns["Strategy"] == "top_decile_long_only_equal_weight")
    ].sort_values("SignalDate")
    return {
        "validation_assessment": assessment,
        "best_rank_ic_model": ranked_model["Model"],
        "best_mean_rank_ic": float(ranked_model["MeanRankIC"]),
        "best_long_only_model_by_test_cumulative_return": best_strategy["Model"],
        "best_long_only_cumulative_return": float(best_strategy["CumulativeReturn"]),
        "best_long_only_benchmark_cumulative_return": float(best_strategy["BenchmarkCumulativeReturn"]),
        "quarterly_net_returns": {
            row["SignalDate"].date().isoformat(): float(row["NetReturn"]) for _, row in quarterly_best.iterrows()
        },
        "test_quarter_count": 2,
        "transaction_cost_bps": config.cost_bps,
        "caveat": "Research proxy with only two test quarters; not an investable claim.",
    }


def run_full_analysis(config: AnalysisConfig | None = None) -> dict[str, Any]:
    config = config or AnalysisConfig()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw, data_quality = load_and_validate_data(config)
    analysis, feature_columns, feature_dictionary, missing_gate = engineer_features(raw)
    tuning_results, best_params = tune_models(analysis, feature_columns, config)
    predictions, selection_log = walk_forward_predict(analysis, feature_columns, best_params, config)
    predictions, quarterly_returns, portfolio_weights = build_strategies(predictions, config)
    predictive_by_quarter, model_metrics, backtest_summary = compute_metrics(predictions, quarterly_returns)
    feature_importance = compute_feature_importance(analysis, feature_columns, best_params, config)
    save_outputs(
        config,
        data_quality,
        feature_dictionary,
        missing_gate,
        tuning_results,
        best_params,
        predictions,
        selection_log,
        predictive_by_quarter,
        model_metrics,
        quarterly_returns,
        portfolio_weights,
        backtest_summary,
        feature_importance,
    )
    figure_paths = create_plots(
        predictions,
        quarterly_returns,
        predictive_by_quarter,
        feature_importance,
        config,
    )
    validation_checks, assessment = validate_outputs(
        config,
        predictions,
        selection_log,
        quarterly_returns,
        portfolio_weights,
        backtest_summary,
        figure_paths,
    )
    summary = make_summary(config, model_metrics, backtest_summary, quarterly_returns, assessment)
    (config.output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "config": config,
        "data_quality": data_quality,
        "feature_dictionary": feature_dictionary,
        "feature_columns": feature_columns,
        "tuning_results": tuning_results,
        "best_params": best_params,
        "predictions": predictions,
        "selection_log": selection_log,
        "predictive_by_quarter": predictive_by_quarter,
        "model_metrics": model_metrics,
        "quarterly_returns": quarterly_returns,
        "portfolio_weights": portfolio_weights,
        "backtest_summary": backtest_summary,
        "feature_importance": feature_importance,
        "figure_paths": figure_paths,
        "validation_checks": validation_checks,
        "summary": summary,
    }


if __name__ == "__main__":
    results = run_full_analysis()
    print(json.dumps(results["summary"], ensure_ascii=False, indent=2))
