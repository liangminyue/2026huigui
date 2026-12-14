"""模型推理：完全由 model_manifest.json 驱动的预处理与预测.

该模块不依赖平台配置与训练代码，部署包会原样拷贝本文件，确保
本地 Web、FastAPI 后端与 Streamlit Cloud 部署包使用同一套推理逻辑。

核心约束：
    - 字段清单全部来自 manifest（页面不得硬编码任何领域字段）；
    - 缺失值用训练集中位数/众数兜底；
    - 缩尾边界、标准化参数、类别映射与训练时完全一致。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from statistics import NormalDist
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _token(value: Any, missing_token: str = "__缺失__") -> str:
    """把原始类别值规范化为字符串 token（与训练期编码规则一致）。"""
    if value is None:
        return missing_token
    if isinstance(value, (float, np.floating)) and pd.isna(value):
        return missing_token
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text = str(value).strip()
    return text if text else missing_token


class ModelBundle:
    """加载模型清单、预处理参数与模型文件，并提供批量/单样本预测.

    参数:
        manifest_path (str|Path): model_manifest.json 路径。

    属性:
        manifest (dict): 模型清单。
        target (str): 结局列名。
        model (Any): 已训练模型。
        feature_schema (dict): 原始特征元数据。
        feature_names (list[str]): 模型实际使用的（筛选后）特征。
        preprocess_params (dict): 预处理参数。
        algorithm (str): 算法名。
        run_id (str): 来源运行号。
    """

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"模型清单不存在：{self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        base_dir = self.manifest_path.parent
        model_file = self.manifest.get("model_file", "")
        self.model = joblib.load(base_dir / model_file)
        self.target = self.manifest.get("target", "target")
        self.algorithm = self.manifest.get("algorithm", "unknown")
        self.run_id = self.manifest.get("run_id", "")
        self.feature_schema = self.manifest.get("feature_schema", {})
        self.feature_names = list(self.manifest.get("model_features") or self.feature_schema.get("feature_names", []))
        self.preprocess_params = self.manifest.get("preprocess_params", {})
        self.metrics = self.manifest.get("metrics", {})
        # 部署开关（与清单同目录的 deployment.json）：区间参数、参考阈值、部署模式。
        # 缺失时不影响预测，只是无法给出区间/概率（页面会明确说明）。
        self.deploy_flags: dict[str, Any] = {}
        flags_path = self.manifest_path.parent / "deployment.json"
        if flags_path.exists():
            try:
                self.deploy_flags = json.loads(flags_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.deploy_flags = {}
        # 非 GPR 模型的区间参数（代理模型按内部验证集残差分位构造，与图S6 同口径）
        self.interval_info: dict[str, Any] = dict(self.deploy_flags.get("prediction_interval") or {})
        # 概率口径的默认判定阈值：训练集结局中位数（随包写入 deployment.json）
        reference = self.deploy_flags.get("target_summary") or {}
        try:
            self.reference_threshold: float | None = (
                float(reference["median"]) if reference.get("median") is not None else None
            )
        except (TypeError, ValueError):
            self.reference_threshold = None
        self.feature_meta = {item["name"]: item for item in self.feature_schema.get("features", [])}
        self.missing_token = self.preprocess_params.get("encoder", {}).get("missing_token", "__缺失__")
        # 背景矩阵：部署包默认**不含**（脱敏口径：包内不放任何数据集行或合成背景）。
        # 树模型走 TreeExplainer，不需要背景；非树/非线性模型若组内环境自行在
        # 包根放置 background.csv，则这里会加载它，否则解释退化为零背景近似。
        self.background: np.ndarray | None = None
        background_path = base_dir / "background.csv"
        if background_path.exists():
            try:
                background = pd.read_csv(background_path)
                ordered = [name for name in self.feature_names if name in background.columns]
                if len(ordered) == len(self.feature_names):
                    self.background = background[ordered].to_numpy(dtype=float)
            except Exception as exc:  # noqa: BLE001 - 背景样本损坏只影响解释
                logger.warning("背景样本加载失败（近似 SHAP 将退化为零背景）：%s", exc)
        # 构造入模特征所需的原始输入列：one-hot 反推变量名、`__outlier` 反推来源变量。
        # 只有这些列是“必需输入”；未入模的原始列缺失时按训练统计量兜底即可。
        self.required_inputs: list[str] = []
        for name in self.feature_names:
            base = name.split("=", 1)[0]
            if base.endswith("__outlier"):
                base = base[: -len("__outlier")]
            if base and base in self.feature_meta and base not in self.required_inputs:
                self.required_inputs.append(base)
        logger.info("模型加载完成：%s（%d 个入模特征 / %d 个必需输入）",
                    self.manifest_path.name, len(self.feature_names), len(self.required_inputs))

    # ------------------------------------------------------------------
    # 预处理
    # ------------------------------------------------------------------
    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        """按训练期参数把原始特征转换为模型输入矩阵。

        参数:
            raw (pd.DataFrame): 原始特征表（列名需与 manifest 一致）。

        返回:
            pd.DataFrame: 列顺序严格等于 `feature_names` 的数值矩阵。

        逻辑:
            1. 数值列：缺失填训练集中位数 → IQR 缩尾 → 标准化；
            2. 类别列：缺失填众数/占位符 → 二分类映射或固定顺序独热；
            3. 按 feature_names 对齐并按 0 补齐缺失列。
        """
        numeric_columns = list(self.preprocess_params.get("numeric_columns", []))
        categorical_columns = list(self.preprocess_params.get("categorical_columns", []))
        outlier_bounds = self.preprocess_params.get("outlier", {}).get("bounds", {})
        scaler_stats = self.preprocess_params.get("scaler", {}).get("stats", {})
        scaler_strategy = self.preprocess_params.get("scaler", {}).get("strategy", "none")
        encoder_columns = self.preprocess_params.get("encoder", {}).get("columns", {})

        out = pd.DataFrame(index=raw.index)

        # 数值：填充 → 缩尾 → 标准化
        for column in numeric_columns:
            if column not in raw.columns:
                # 只有“构造入模特征所必需的原始列”缺失才算错误；未入模列用训练统计量兜底
                if column in self.required_inputs:
                    raise ValueError(f"缺少必需数值特征：{column}")
                raw[column] = np.nan
            info = self.feature_meta.get(column, {})
            values = pd.to_numeric(raw[column], errors="coerce")
            values = values.fillna(float(info.get("fill_value", 0.0)))
            bounds = outlier_bounds.get(column)
            if bounds:
                values = values.clip(lower=float(bounds["lower"]), upper=float(bounds["upper"]))
            stats = scaler_stats.get(column)
            if stats and scaler_strategy == "standard":
                values = (values - float(stats["mean"])) / float(stats["std"])
            elif stats and scaler_strategy == "minmax":
                span = float(stats["max"]) - float(stats["min"])
                values = (values - float(stats["min"])) / (span if span != 0 else 1.0)
            out[column] = values.astype(float)

        # 类别：缺失/未见类别按训练期规则处理
        for column in categorical_columns:
            if column not in raw.columns:
                if column in self.required_inputs:
                    raise ValueError(f"缺少必需类别特征：{column}")
                raw[column] = np.nan
            info = self.feature_meta.get(column, {})
            series = raw[column]
            fallback = info.get("fill_value", self.missing_token)
            series = series.where(series.notna(), fallback)
            tokens = series.map(lambda value: _token(value, self.missing_token))
            encoder_info = encoder_columns.get(column, {})
            if encoder_info.get("mode") == "binary" or info.get("mode") == "binary":
                mapping = encoder_info.get("mapping", info.get("mapping", {}))
                out[column] = tokens.map(lambda token, mapping=mapping: mapping.get(token, 0)).astype(float)
            else:
                categories = encoder_info.get("categories", info.get("categories", []))
                for category in categories:
                    out[f"{column}={category}"] = (tokens == category).astype(float)

        # 缩尾标识列（如 `年龄__outlier`）：仅在 flag_as_feature=true 时才会进入特征集并入选模型；
        # 一旦入选，在线推理必须按同一 IQR 边界重算，不能默认填 0（否则模型输入与训练期不一致）。
        for name in self.feature_names:
            if not name.endswith("__outlier"):
                continue
            base = name[: -len("__outlier")]
            bounds = outlier_bounds.get(base)
            if base not in raw.columns or not bounds:
                out[name] = 0.0
                continue
            values = pd.to_numeric(raw[base], errors="coerce")
            lower, upper = float(bounds["lower"]), float(bounds["upper"])
            out[name] = ((values < lower) | (values > upper)).astype(float)

        # 异常标识列（若被配置为模型特征）：在线无法判定，按 0 处理
        for name in self.feature_names:
            if name not in out.columns:
                out[name] = 0.0

        return out[self.feature_names]

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def predict(self, raw: pd.DataFrame) -> np.ndarray:
        """批量预测。

        参数:
            raw (pd.DataFrame): 原始特征表。

        返回:
            np.ndarray: 预测值（连续结局）。
        """
        matrix = self.transform(raw)
        return np.asarray(self.model.predict(matrix), dtype=float)

    # ------------------------------------------------------------------
    # 不确定度：区间与概率
    # ------------------------------------------------------------------
    @property
    def is_gaussian_process(self) -> bool:
        """当前模型是否为高斯过程回归（sklearn GPR 及其子类，如 KernelSpecGPR）。

        返回:
            bool: True 表示模型自带后验方差，可用 ``predict(return_std=True)`` 量化不确定度。
        """
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
        except Exception:  # noqa: BLE001 - 未安装 sklearn 时按“不支持”处理，不影响预测
            return False
        return isinstance(self.model, GaussianProcessRegressor)

    def _observation_noise_var(self) -> float:
        """GPR 观测噪声方差（结局原始单位）。

        sklearn 的 ``predict(return_std=True)`` 返回的是**潜在函数 f 的后验标准差**，
        不含观测噪声 α；个体预测区间需要把噪声加回去：
        σ²_pred = σ²_f + α·s_y²（``normalize_y=True`` 时 α 位于标准化结局尺度）。

        返回:
            float: 观测噪声方差；模型无 alpha 或为数组时取均值。
        """
        alpha = np.asarray(getattr(self.model, "alpha", 0.0), dtype=float).ravel()
        noise = float(alpha.mean()) if alpha.size else 0.0
        scale = float(getattr(self.model, "_y_train_std", 1.0) or 1.0)
        return max(noise, 0.0) * scale ** 2

    def predict_interval(
        self, raw: pd.DataFrame, level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """预测并给出个体预测标准差与区间口径说明。

        参数:
            raw (pd.DataFrame): 原始特征表（列名与清单一致）。
            level (float): 区间置信水平，默认 0.95。

        返回:
            tuple: (均值数组, 预测标准差数组或 None, 口径元信息 dict)

        逻辑:
            1. GPR：σ² = 后验方差 + 观测噪声方差，区间 = μ ± z·σ（后验预测分布）；
            2. 其它模型：读取 deployment.json 的 ``prediction_interval``（训练集绝对残差
               分位，split-conformal，与图S6 同口径），区间 = μ ± q；
            3. 两者都没有时返回 None 标准差，由上层明确提示“区间不可用”。
        """
        matrix = self.transform(raw)
        mean = np.asarray(self.model.predict(matrix), dtype=float).ravel()
        z = float(NormalDist().inv_cdf(0.5 + float(level) / 2.0))

        if self.is_gaussian_process:
            # 传入与训练期同名的 DataFrame，避免 sklearn 因列名丢失反复告警
            _, latent_sd = self.model.predict(matrix, return_std=True)
            latent_sd = np.asarray(latent_sd, dtype=float).ravel()
            noise_var = self._observation_noise_var()
            sd = np.sqrt(np.clip(latent_sd ** 2 + noise_var, 0.0, None))
            alpha = np.asarray(getattr(self.model, "alpha", 0.0), dtype=float).ravel()
            scale = float(getattr(self.model, "_y_train_std", 1.0) or 1.0)
            return mean, sd, {
                "method": "gpr_posterior",
                "method_cn": "GPR 后验预测分布",
                "level": float(level),
                "z": z,
                "noise_var": round(float(noise_var), 6),
                "note": (
                    f"区间 = μ ± {z:.3f}·σ，σ² = GP 后验方差 + 观测噪声 α·s_y²"
                    f"（α={float(alpha.mean()) if alpha.size else 0.0:g}，s_y={scale:.4f}）；"
                    "仅用后验方差（不含噪声）会明显偏窄，故按后验预测分布给出个体区间。"
                ),
            }

        quantile = self.interval_info.get("quantile")
        if quantile is not None and np.isfinite(float(quantile)):
            calibrated = self.interval_info.get("calibration") == "internal_validation"
            source_text = "内部验证集" if calibrated else "训练集"
            n_calibration = self.interval_info.get("n_calibration")
            size_text = f"（n={n_calibration}）" if n_calibration else ""
            return mean, np.full(mean.shape, float(quantile) / z, dtype=float), {
                "method": "residual_conformal",
                "method_cn": "残差分位（split-conformal）",
                "level": float(level),
                "z": z,
                "quantile": round(float(quantile), 6),
                "calibration": self.interval_info.get("calibration") or "training",
                "coverage": self.interval_info.get("coverage"),
                "note": (
                    f"当前部署模型不是 GPR，无法使用后验方差；区间按{source_text}绝对残差的 "
                    f"{float(level):.0%} 分位 ±{float(quantile):.4f}{size_text} 校准，"
                    "为边缘覆盖、不含个体化方差"
                    + ("；校准集同时用于性能报告，覆盖率无法独立检验。" if calibrated else "。")
                ),
            }

        return mean, None, {
            "method": "unavailable",
            "method_cn": "不可用",
            "level": float(level),
            "z": z,
            "note": "部署包未随附区间参数（deployment.json 缺少 prediction_interval），无法给出预测区间。",
        }

    def predict_one(
        self,
        record: dict[str, Any],
        top_k: int | None = None,
        explain: bool = True,
        level: float = 0.95,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """单样本预测，并给出预测值、预测区间、阈值概率与逐特征贡献。

        参数:
            record (dict): 原始特征 {列名: 值}，缺失字段自动兜底。
            top_k (int|None): 贡献展示数量；None 返回全部特征（瀑布图需完整可加性），
                默认 None。Web 接口仍按调用方传入的 top_k 截断。
            explain (bool): 是否计算逐特征贡献（来自「建模配置 → 9. 模型部署」的 SHAP 开关）。
            level (float): 预测区间置信水平，默认 0.95。
            threshold (float|None): 概率口径的判定阈值 c；None 时取部署包的训练集结局中位数。

        返回:
            dict: {
                "prediction": float,                 # 预测值（均值）
                "std": float|None,                   # 预测标准差
                "interval": {level, lower, upper, sigma, method, method_cn, note}|None,
                "probability": {definition, threshold, p_below, p_above, ...}|None,
                "contributions": [...], "base_value": float|None,
                "explain_method", "explain_note",
                "target", "algorithm"
            }

        说明:
            回归任务没有类别概率。这里的 probability 是**预测分布下的阈值概率**
            P(Y ≤ c) = Φ((c − μ)/σ)，不是分类模型的阳性概率；c 默认取训练集结局中位数。
        """
        frame = pd.DataFrame([{name: record.get(name) for name in self.feature_meta.keys()}])
        mean, sd, interval_meta = self.predict_interval(frame, level=level)
        prediction = float(mean[0])
        z = float(interval_meta.get("z") or 1.96)
        sigma = float(sd[0]) if sd is not None and np.isfinite(float(sd[0])) else None

        interval: dict[str, Any] | None = None
        if sigma is not None:
            interval = {
                "level": float(level),
                "lower": round(prediction - z * sigma, 6),
                "upper": round(prediction + z * sigma, 6),
                "sigma": round(sigma, 6),
                "method": interval_meta.get("method", ""),
                "method_cn": interval_meta.get("method_cn", ""),
                "note": interval_meta.get("note", ""),
            }

        threshold_value = threshold if threshold is not None else self.reference_threshold
        probability: dict[str, Any] | None = None
        if interval is not None and threshold_value is not None and sigma and sigma > 0:
            cutoff = float(threshold_value)
            p_below = float(NormalDist(mu=prediction, sigma=sigma).cdf(cutoff))
            probability = {
                "definition": f"P({self.target} ≤ {cutoff:g})",
                "threshold": round(cutoff, 6),
                "p_below": round(p_below, 6),
                "p_above": round(1.0 - p_below, 6),
                "sigma": round(sigma, 6),
                "method": interval_meta.get("method", ""),
                "note": (
                    "回归任务没有类别概率：此处按预测分布 N(μ, σ²) 计算结局不超过阈值 c 的概率"
                    "（Φ((c−μ)/σ)），不是分类模型的阳性概率；c 可由使用者按临床阈值调整。"
                ),
            }

        contributions: list[dict[str, Any]] = []
        if explain:
            contributions = self.contributions(frame, top_k)
        base_value = getattr(self, "last_base_value", None)
        return {
            "prediction": round(prediction, 6),
            "std": round(sigma, 6) if sigma is not None else None,
            "interval": interval,
            "probability": probability,
            "target": self.target,
            "algorithm": self.algorithm,
            "contributions": contributions,
            # SHAP 基值（背景样本上的平均预测）：预测值 = 基值 + Σ贡献；不可用时为 None
            "base_value": None if base_value is None else round(float(base_value), 6),
            # 解释方式与说明：KernelSHAP / 树 SHAP / 线性等价 / 不可用，前端据此标注
            "explain_method": getattr(self, "last_explain_method", ""),
            "explain_note": getattr(self, "last_explain_note", ""),
        }

    def contributions(
        self, raw: pd.DataFrame, top_k: int | None = 8
    ) -> list[dict[str, Any]]:
        """计算单行样本的逐特征贡献（SHAP 优先，线性系数兜底）。

        参数:
            raw (pd.DataFrame): 单行原始特征表。
            top_k (int|None): 返回数量；None 表示返回全部特征（瀑布图需要完整可加性）。

        返回:
            list[dict]: [{"feature","contribution","direction"}]，按绝对值降序。
            同时把本次解释方式、说明与基值写入实例属性
            `last_explain_method` / `last_explain_note` / `last_base_value`。

        逻辑:
            1. 转成模型矩阵；
            2. 树集成（RF/ET/GB/HGB/DT/XGB/LGBM/CatBoost）优先 TreeExplainer；
            3. 线性模型直接用 coef×值（与 LinearExplainer 等价，避免引入背景数据依赖）；
            4. GPR 及其它非树/非线性模型统一走 **KernelSHAP**（shap.KernelExplainer）：
               GPR 背景从模型自带 X_train_ 固定种子抽 ≤60 行（不新增泄露面），
               其它模型优先用包内 background.csv，缺失时退化为零背景；
            5. shap 未安装或全部失败时回退零贡献，并写明原因；
            6. 把 one-hot 编码列贡献累加回原始变量。
        """
        self.last_explain_method = ""
        self.last_explain_note = ""
        self.last_base_value = None
        matrix = self.transform(raw)
        matrix_values = matrix.to_numpy(dtype=float)
        values: np.ndarray
        model_name = type(self.model).__name__.lower()
        tree_like = any(
            hint in model_name
            for hint in ("xgb", "lgbm", "catboost", "randomforest", "extratrees",
                         "gradientboosting", "histgradient", "decisiontree", "adaboost")
        )
        try:
            import shap  # 延迟导入：未启用解释或不支持时不增加启动成本
        except Exception:  # noqa: BLE001 - 缺少 shap 时走兜底
            shap = None  # type: ignore[assignment]

        # ---- 路径 1：树模型精确 SHAP ----
        if shap is not None and tree_like:
            try:
                explainer = shap.TreeExplainer(self.model)
                explanation = explainer(matrix)
                values = np.asarray(explanation.values).ravel()
                self.last_explain_method = "shap_tree"
                self.last_explain_note = "树模型 SHAP（TreeExplainer，精确；不依赖背景样本，部署包不含背景数据）"
                self.last_base_value = self._scalar_base(explainer.expected_value)
                return self._aggregate(values, top_k)
            except Exception as exc:  # noqa: BLE001 - HGB/CatBoost 可能不支持 TreeExplainer
                logger.info("TreeExplainer 不可用，尝试通用 SHAP：%s", exc)

        # ---- 路径 2：线性模型 coef×值（LinearExplainer 等价） ----
        coef = getattr(self.model, "coef_", None)
        if coef is not None:
            coef_array = np.asarray(coef, dtype=float)
            if coef_array.ndim >= 2:
                # 多输出模型的 coef_ 形状为 (n_outputs, n_features)；
                # 单样本解释只取第 1 个输出，与单输出回归/二分类的口径保持一致。
                coef_array = coef_array[0]
            coef_flat = coef_array.ravel()
            # 形状契约：贡献数组必须严格是「一维、长度 ≤ 模型矩阵列数」，
            # 因为下游 `_aggregate` 会逐元素与 feature_names 配对并 float() 取标量。
            # 单样本矩阵形状为 (1, n)：这里必须按“列”取第 0 行（matrix_values[0, :k]）；
            # 若按行切片写成 matrix_values[:k]，结果仍是 (1, n) 二维数组，
            # 传入 `_aggregate` 后每个元素变成数组，float() 直接抛 TypeError——
            # 这正是部署包/在线预测页对线性模型做单样本解释时报错的根因。
            n_effective = min(coef_flat.size, matrix_values.shape[1])
            values = coef_flat[:n_effective] * matrix_values[0, :n_effective]
            intercept = np.asarray(getattr(self.model, "intercept_", 0.0), dtype=float).ravel()
            if np.ndim(getattr(self.model, "intercept_", 0.0)) > 0:
                values = values / max(1, len(values))
            self.last_explain_method = "linear_coef"
            self.last_explain_note = "线性模型逐特征贡献（coef × 标准化值，等价于 LinearExplainer）"
            self.last_base_value = float(intercept[0]) if intercept.size else 0.0
            return self._aggregate(values, top_k)

        # ---- 路径 3：KernelSHAP（GPR 与其它非树/非线性模型的唯一 SHAP 路径） ----
        if shap is not None:
            try:
                masker, background_note = self._kernel_background(matrix_values.shape[1])
                # KernelSHAP 的联盟采样使用 numpy 全局随机数：固定种子并在结束后恢复，
                # 保证同一条样本重复解释结果一致（不影响调用方其它随机过程）。
                random_state = np.random.get_state()
                np.random.seed(0)
                try:
                    explainer = shap.KernelExplainer(
                        lambda data: np.asarray(
                            self.model.predict(pd.DataFrame(data, columns=self.feature_names)),
                            dtype=float,
                        ).ravel(),
                        masker,
                        feature_names=self.feature_names,
                    )
                    values = self._kernel_values(explainer, matrix_values)
                    base_value = self._scalar_base(explainer.expected_value)
                finally:
                    np.random.set_state(random_state)
                self.last_explain_method = "shap_kernel"
                self.last_explain_note = (
                    f"KernelSHAP（shap.KernelExplainer，背景：{background_note}）；"
                    "SHAP 只解释本次录入的这一条样本，不代表全局特征重要性"
                )
                self.last_base_value = base_value
                return self._aggregate(values, top_k)
            except Exception as exc:  # noqa: BLE001 - 解释失败仍要保证预测可用
                logger.warning("KernelSHAP 失败，回退零贡献：%s", exc)
                self.last_explain_note = (
                    "该算法暂不支持逐特征贡献（KernelSHAP 计算失败），已回退为 0，仅保留预测值"
                )
        else:
            self.last_explain_note = "未安装 shap（或部署时关闭了 SHAP），逐特征贡献不可用，仅保留预测值"

        values = np.zeros(matrix_values.shape[1])
        self.last_explain_method = "unavailable"
        self.last_explain_note = self.last_explain_note or "逐特征贡献不可用，仅保留预测值"
        return self._aggregate(values, top_k)

    # ------------------------------------------------------------------
    # SHAP 辅助
    # ------------------------------------------------------------------
    def _kernel_background(self, n_features: int) -> tuple[np.ndarray, str]:
        """构造 KernelSHAP 的背景样本。

        参数:
            n_features (int): 模型矩阵列数。

        返回:
            tuple[np.ndarray, str]: (背景矩阵, 供页面展示的背景来源说明)。

        逻辑:
            1. 部署包随附 background.csv 时优先使用（最多 60 行）；
            2. GPR 的模型对象自带训练点（这也是它无法脱敏发布的原因），
               用固定种子 0 抽 ≤60 行作背景，不新增任何泄露面；
            3. 其它无背景模型退化为零背景，页面会明确标注仅为近似。
        """
        if self.background is not None and len(self.background) >= 2:
            background = self.background[:60]
            return background, f"部署包随附背景 {len(background)} 行"
        if self.is_gaussian_process and getattr(self.model, "X_train_", None) is not None:
            train_matrix = np.asarray(self.model.X_train_, dtype=float)
            rng = np.random.default_rng(0)
            take = min(60, len(train_matrix))
            picked = train_matrix[rng.choice(len(train_matrix), size=take, replace=False)]
            return picked, f"模型内训练点固定种子抽取 {take} 行（GPR 自带，不新增泄露面）"
        return np.zeros((1, n_features)), "零背景近似（部署包不含背景数据，结果仅供方向排序）"

    def _kernel_values(self, explainer: Any, matrix_values: np.ndarray) -> np.ndarray:
        """执行 KernelSHAP 并统一返回一维贡献数组。

        参数:
            explainer (Any): shap.KernelExplainer 实例。
            matrix_values (np.ndarray): 单行模型矩阵，形状 (1, n_features)。

        返回:
            np.ndarray: 长度等于模型矩阵列数的一维贡献数组。

        说明:
            特征数 ≤10 时 KernelExplainer 会枚举全部联盟（精确 Shapley），
            更多特征时按 nsamples 采样；两种情况都受已固定的 numpy 种子约束。
        """
        raw = explainer.shap_values(matrix_values, silent=True)
        if isinstance(raw, list):
            raw = raw[0]
        return np.asarray(raw, dtype=float).ravel()

    @staticmethod
    def _scalar_base(expected_value: Any) -> float | None:
        """把各解释器的 expected_value（标量/数组/列表）统一成 float 基值。"""
        if expected_value is None:
            return None
        array = np.asarray(expected_value, dtype=float).ravel()
        return float(array[0]) if array.size else None

    def _aggregate(self, values: np.ndarray, top_k: int | None) -> list[dict[str, Any]]:
        """把模型矩阵列贡献累加回原始变量并按绝对值排序。

        参数:
            values (np.ndarray): 逐模型矩阵列的贡献值，**契约为一维数组**
                （长度应等于 ``self.feature_names`` 的长度）。调用方必须先把
                SHAP 输出 ``ravel()`` 或只取单样本那一行，不能传二维数组。
            top_k (int): 返回的贡献条目数上限（按绝对值降序截断）。

        返回:
            list[dict]: ``[{"feature", "contribution", "direction"}]``；
                contribution 为四舍五入到 6 位小数的标量。
        """
        aggregated: dict[str, float] = {}
        for name, value in zip(self.feature_names, values, strict=False):
            raw_name = name.split("=", 1)[0]
            aggregated[raw_name] = aggregated.get(raw_name, 0.0) + float(value)
        items = [
            {
                "feature": name,
                "contribution": round(value, 6),
                "direction": "升高预测" if value > 0 else ("降低预测" if value < 0 else "无影响"),
            }
            for name, value in aggregated.items()
        ]
        items.sort(key=lambda item: abs(float(item["contribution"])), reverse=True)
        return items[:top_k]
