"""Streamlit 部署包模板（第 9 模块产物，不属于平台主界面）.

该文件会被复制为部署目录的 app.py；页面字段全部来自
models/model_manifest.json，因此不依赖任何领域硬编码。

界面设计口径（简约 + 单样本为主）：
    1. 无侧边栏、无标签页，单页纵向流：标题/指标卡 → 单样本预测（主舞台）
       → 批量预测（折叠）→ 模型信息（折叠）→ 页脚；
    2. 所有展示文案沿用平台术语：「最佳模型」与主站归一口径一致，
       与 src/mlplatform/evaluation/paper_pack/display.py 归一口径一致；
    3. 样式只做最小化美化（指标卡圆角、输入框留白），不装饰性堆积。
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from inference import ModelBundle

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "models" / "model_manifest.json"
# 部署开关（与「建模配置 → 9. 模型部署」同源，随包发布）
FLAGS_PATH = BASE_DIR / "models" / "deployment.json"

# ---- 主题色（与 .streamlit/config.toml 的 [theme] 保持一致） ----
COLOR_PRIMARY = "#8B1E1E"
COLOR_RAISE = "#E03131"   # SHAP 瀑布图：推高预测
COLOR_LOWER = "#1C7ED6"   # SHAP 瀑布图：拉低预测
COLOR_NEUTRAL = "#ADB5BD" # SHAP 瀑布图：无影响


@st.cache_data
def load_flags() -> dict:
    """读取部署开关；缺省视为开启 SHAP（与平台默认一致）。"""
    if FLAGS_PATH.exists():
        try:
            return json.loads(FLAGS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _normalize_code(value: object) -> str:
    """把原始取值规范化为匹配 token（兼容 1 / "1" / 1.0）。"""
    text = str(value).strip()
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    return str(int(number)) if number.is_integer() else text


def _label_for(labels: dict[str, str], code: object) -> str:
    """按标签表返回展示文本；未配置标签时原样返回编码（不猜测）。"""
    if not labels:
        return str(code)
    return str(labels.get(_normalize_code(code)) or code)


@st.cache_resource
def load_bundle() -> ModelBundle:
    """加载模型（Streamlit 进程内缓存，避免每次交互重复读取）。"""
    return ModelBundle(MANIFEST_PATH)


@st.cache_data
def read_uploaded(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """读取上传文件：CSV 自动尝试 utf-8-sig/gbk，Excel 直接读取。"""
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    for encoding in ("utf-8-sig", "gbk", "gb18030"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文件编码，请另存为 UTF-8 或 GBK 的 CSV")


def _numeric_bounds(item: dict) -> tuple[float | None, float | None]:
    """数值特征在页面提示/校验用的合理范围（训练集 min/max，缺失回退 IQR 缩尾边界）。"""
    low, high = item.get("min"), item.get("max")
    bounds = item.get("outlier_bounds") or {}
    if low is None:
        low = bounds.get("lower")
    if high is None:
        high = bounds.get("upper")
    return (float(low) if low is not None else None, float(high) if high is not None else None)


def _numeric_default_step(item: dict) -> tuple[float, float, bool]:
    """数值特征的默认录入值、加减步长与是否整数型。

    参数:
        item (dict): feature_schema 中单个数值特征（含 fill_value/scale/min/max）。

    返回:
        tuple[float, float, bool]: (默认值, 步长, 是否整数型)。

    逻辑:
        1. 默认值优先取训练集中位数（典型真实患者，比均值更"像真实数据"），均值兜底；
        2. 整数型判定：默认值与训练集 min/max 都接近整数、且范围跨度 ≥ 1
           （如输血量单位数、年龄、血小板计数）；此时默认取整、步长 = 1，
           输入框按整数显示（%.0f），避免出现"输血量 2.22"这类非真实数值；
        3. 非整数型按标准差量级给步长（0.01/0.1/1 …），显示保留 2 位小数。
    """
    scale = item.get("scale") or {}
    raw_default = item.get("fill_value", scale.get("mean", 0.0))
    try:
        default = float(raw_default)
    except (TypeError, ValueError):
        default = 0.0
    low, high = _numeric_bounds(item)

    def _near_int(value: float | None) -> bool:
        return value is None or abs(value - round(value)) < 1e-6

    is_int = (
        _near_int(default)
        and _near_int(low)
        and _near_int(high)
        and (low is None or high is None or (high - low) >= 1)
    )
    if is_int:
        return float(round(default)), 1.0, True
    try:
        std = abs(float(scale.get("std") or 0.0))
    except (TypeError, ValueError):
        std = 0.0
    if std > 0:
        step = 10 ** (math.floor(math.log10(std)) - 1)
    else:
        step = 0.1
    return default, float(f"{step:.6g}"), False


def _contribution_frame(contributions: list[dict], base_value: float) -> pd.DataFrame:
    """把逐特征贡献整理成瀑布图数据（按 |贡献| 降序累积）。"""
    ordered = sorted(
        contributions, key=lambda item: abs(float(item.get("contribution") or 0.0)), reverse=True
    )
    rows = []
    cursor = float(base_value)
    for item in ordered:
        value = float(item.get("contribution") or 0.0)
        rows.append(
            {
                "特征": str(item.get("feature") or ""),
                "起点": cursor,
                "终点": cursor + value,
                "标注位置": max(cursor, cursor + value),
                "贡献": value,
                "方向": "推高预测" if value > 0 else ("拉低预测" if value < 0 else "无影响"),
            }
        )
        cursor += value
    return pd.DataFrame(rows)


def _waterfall_chart(frame: pd.DataFrame, base_value: float, prediction: float) -> alt.Chart:
    """生成单样本 SHAP 瀑布图（横向条形）。"""
    order = list(frame["特征"])
    bars = (
        alt.Chart(frame)
        .mark_bar(size=18)
        .encode(
            x=alt.X(
                "起点:Q", title="预测值（结局原始单位）",
                scale=alt.Scale(zero=False), axis=alt.Axis(format=".2f"),
            ),
            x2="终点:Q",
            y=alt.Y("特征:N", sort=order, title=None),
            color=alt.Color(
                "方向:N", title=None,
                scale=alt.Scale(domain=["推高预测", "拉低预测", "无影响"],
                                range=[COLOR_RAISE, COLOR_LOWER, COLOR_NEUTRAL]),
            ),
        )
    )
    labels = (
        alt.Chart(frame)
        .mark_text(align="left", dx=4, fontSize=10, color="#495057")
        .encode(x="标注位置:Q", y=alt.Y("特征:N", sort=order, title=None),
                text=alt.Text("贡献:Q", format="+.2f"))
    )
    base_rule = alt.Chart(pd.DataFrame({"x": [base_value]})).mark_rule(strokeDash=[4, 4], color="#868E96").encode(x="x:Q")
    pred_rule = alt.Chart(pd.DataFrame({"x": [prediction]})).mark_rule(strokeDash=[2, 2], color="#2F9E44").encode(x="x:Q")
    return alt.layer(bars, labels, base_rule, pred_rule).properties(height=max(220, 26 * len(frame)))


# ---------------------------------------------------------------------------
# 界面辅助
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """最小化自定义样式：指标卡圆角 + 主区顶部留白收紧，其余保留 Streamlit 默认。"""
    st.markdown(
        """
        <style>
        .block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.2rem; max-width: 1000px; }
        [data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid #E8E2DC; border-radius: 10px;
            padding: 12px 16px; box-shadow: 0 1px 2px rgba(0,0,0,.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_algorithm(bundle: ModelBundle, flags: dict) -> str:
    """返回面向用户的算法展示文案（代理模型必须说明线上代理 vs 论文最佳模型）。"""
    if flags.get("deployment_mode") == "synthetic_gpr":
        # 合成数据重拟合的 GPR：is_proxy=False，但训练点为合成队列，
        # 算法名按「高斯过程（GPR）」展示，合成口径由页面横幅与模型信息说明。
        return "高斯过程（GPR）"
    if flags.get("is_proxy"):
        return (
            f"{flags.get('deployment_algorithm_cn') or 'XGBoost'}（线上演示代理；"
            f"论文最佳模型：{flags.get('proxy_of_cn') or '高斯过程'}）"
        )
    if bundle.is_gaussian_process:
        return "高斯过程（GPR，含后验预测区间）"
    return bundle.algorithm


def _performance_metrics(flags: dict, bundle: ModelBundle) -> tuple[float | None, float | None]:
    """返回内部验证 R² / MAE 用于首屏指标卡（代理/最佳模型自动择源）。"""
    if flags.get("is_proxy"):
        metrics = flags.get("proxy_metrics_test") or {}
    else:
        metrics = (bundle.manifest.get("metrics") or {}).get("test") or {}
    try:
        r2 = float(metrics.get("r2")) if metrics.get("r2") is not None else None
        mae = float(metrics.get("mae")) if metrics.get("mae") is not None else None
    except (TypeError, ValueError):
        r2 = mae = None
    return r2, mae


def _build_sample_row(bundle: ModelBundle) -> pd.DataFrame:
    """按 feature_schema 生成一行「示例数据」（数值取训练集填充值，类别取训练期 fill_code）。"""
    row: dict[str, object] = {}
    for item in bundle.feature_schema.get("features", []):
        fill = item.get("fill_value")
        if item["kind"] == "numeric":
            try:
                row[item["name"]] = round(float(fill), 4)
            except (TypeError, ValueError):
                row[item["name"]] = round(float((item.get("scale") or {}).get("mean", 0.0)), 4)
        else:
            categories = list(item.get("categories", []))
            code = str(fill) if fill is not None and str(fill) != "" else (
                str(categories[0]) if categories else ""
            )
            row[item["name"]] = code
    return pd.DataFrame([row])


def _feature_table(bundle: ModelBundle) -> pd.DataFrame:
    """把 feature_schema 整理成「特征明细表」（类型 / 合理范围或类别含义 / 缺失填充）。"""
    rows: list[dict[str, str]] = []
    for item in bundle.feature_schema.get("features", []):
        name = item["name"]
        if item["kind"] == "numeric":
            low, high = _numeric_bounds(item)
            scope = f"{low:g} ~ {high:g}" if (low is not None and high is not None) else "请按临床经验录入"
            fill = item.get("fill_value")
            fill_text = f"{float(fill):g}" if fill is not None else "训练集统计量"
            rows.append({"特征": name, "类型": "数值", "合理范围 / 类别": scope, "缺失填充": fill_text})
        else:
            labels = dict(item.get("category_labels") or {})
            codes = list(item.get("categories", []))
            scope = " / ".join(f"{c}={_label_for(labels, c)}" for c in codes) if codes else "未随包提供"
            fill = item.get("fill_value")
            fill_text = _label_for(labels, fill) if fill is not None else "训练集众数"
            rows.append({"特征": name, "类型": "类别", "合理范围 / 类别": scope, "缺失填充": fill_text})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 主页面
# ---------------------------------------------------------------------------
def main() -> None:
    """简约单页：标题/指标卡 → 单样本预测（主舞台） → 批量预测/模型信息（折叠） → 页脚。

    所有展示文案使用平台统一术语「最佳模型」，与
    evaluation/paper_pack/display.py 的 normalize_text 保持同口径。
    """
    st.set_page_config(
        page_title="临床回归模型在线预测",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()
    bundle = load_bundle()
    manifest = bundle.manifest
    target = bundle.target
    flags = load_flags()
    include_shap = bool(flags.get("include_shap", True))
    algorithm_text = _format_algorithm(bundle, flags)

    # ---- 标题区 ----
    st.title("🏥 临床回归模型在线预测")
    st.caption(
        f"来源运行：{bundle.run_id} ｜ 算法：{algorithm_text} ｜ 结局：{target} ｜ "
        f"入模特征：{len(bundle.feature_names)} 个"
    )

    # ---- 首屏指标卡（内部验证 R² / MAE） ----
    r2, mae = _performance_metrics(flags, bundle)
    if r2 is not None or mae is not None:
        col_r2, col_mae = st.columns(2)
        if r2 is not None:
            col_r2.metric("内部验证 R²", f"{r2:.2f}", help="越接近 1，模型解释力越强。")
        if mae is not None:
            col_mae.metric("内部验证 MAE", f"{mae:.2f}", help="平均绝对误差，与结局同单位；越小越准。")

    # ---- 代理模型声明（任何展示模型名的位置都必须说明线上代理 vs 论文最佳模型） ----
    if flags.get("is_proxy"):
        st.warning(
            f"线上演示使用 {flags.get('deployment_algorithm_cn') or 'XGBoost'} 代理，"
            f"论文报告的最佳模型为{flags.get('proxy_of_cn') or '高斯过程'}。"
            "最佳模型依赖训练点，无法在不泄露数据的前提下对外发布；"
            "如需复现最佳结果，请使用复现包内的代码与参数在自有数据上运行。"
        )
    if flags.get("deployment_mode") == "synthetic_gpr":
        # 合成数据重拟合 GPR：模型形式与论文最佳模型一致、is_proxy=False，
        # 但训练点为合成队列，属「如实说明」而非代理告警——用 info 级横幅。
        st.info(
            "本页模型为高斯过程（GPR）·合成数据重拟合：模型形式与论文最佳模型一致，"
            "训练点为合成队列，性能与论文值存在差距。"
        )
    if flags.get("deployment_mode") == "internal_champion":
        st.error(
            "本部署包为**组内使用版**：直接加载最佳模型"
            f"（{bundle.algorithm}），模型对象内含训练点，禁止对外发布或公开托管。"
        )

    # =========================================================================
    # 主舞台：单样本预测表单
    # =========================================================================
    st.markdown("---")
    st.subheader("🧮 单样本预测")
    # 只渲染模型入模特征对应的原始列（required_inputs）：未入模的原始列在线推理
    # 自动取训练统计量兜底，对预测无任何影响；全部 20 列平铺会让用户误以为都是模型特征。
    schema_items = bundle.feature_schema.get("features", [])
    required_set = set(bundle.required_inputs or [])
    form_items = [item for item in schema_items if item["name"] in required_set] or schema_items
    hidden_count = len(schema_items) - len(form_items)
    st.write(
        f"按模型入模特征录入以下 {len(form_items)} 项原始指标"
        + (f"（其余 {hidden_count} 个原始列未入模，自动按训练统计量取值，已省略）" if hidden_count > 0 else "")
        + "。鼠标悬停在输入框问号上可查看该特征的合理范围。"
    )

    with st.form("single_sample_form"):
        columns = st.columns(2)
        record: dict[str, object] = {}
        for index, item in enumerate(form_items):
            column = columns[index % 2]
            label = item["name"] + ("（数值）" if item["kind"] == "numeric" else "（类别）")
            if item["kind"] == "numeric":
                low, high = _numeric_bounds(item)
                default, step, is_int = _numeric_default_step(item)
                tip = (
                    f"训练集合理范围 [{low:g}, {high:g}]" if (low is not None and high is not None)
                    else "缺少训练集范围信息，请按临床经验录入"
                )
                record[item["name"]] = column.number_input(
                    label, value=default, step=step,
                    format="%.0f" if is_int else "%.2f", help=tip
                )
            else:
                categories = list(item.get("categories", []))
                labels = dict(item.get("category_labels") or {})
                options = ["（缺失）"] + categories
                fill_value = item.get("fill_value")
                default_index = options.index(fill_value) if fill_value in options else 0
                extra = item.get("extra_categories") or []
                tip = (
                    f"可选 {len(categories)} 类"
                    + (f"（含 {len(extra)} 个训练集未见类别，选后按“其他类”效应处理）" if extra else "")
                )

                def _format_option(code: str, labels: dict = labels) -> str:
                    """下拉框展示中文标签；返回给模型的值仍是原始编码。"""
                    if code == "（缺失）":
                        return code
                    return _label_for(labels, code)

                choice = column.selectbox(
                    label, options, index=default_index, format_func=_format_option, help=tip
                )
                record[item["name"]] = None if choice == "（缺失）" else choice

        # 判定阈值 c：折叠在高级设置里，不干扰主要录入流程
        with st.expander("⚙️ 高级设置：判定阈值 c"):
            default_threshold = bundle.reference_threshold
            threshold = st.number_input(
                f"用于计算 P({target} ≤ c)",
                value=float(default_threshold) if default_threshold is not None else 0.0,
                format="%.2f",
                help=(
                    "回归任务的「概率」是 P(Y ≤ c) = Φ((c−μ)/σ)，不是分类阳性概率。"
                    "默认取训练集结局中位数，可按临床阈值调整。"
                ),
            )
            if default_threshold is None:
                st.caption("部署包未提供训练集结局中位数，阈值默认 0，请按临床意义自行填写。")
        submitted = st.form_submit_button("🔮 开始预测", type="primary", width="stretch")

    # ---- 单样本结果区 ----
    if submitted:
        started = time.perf_counter()
        with st.spinner("正在计算预测值、区间、概率与 SHAP 贡献…"):
            result = bundle.predict_one(record, explain=include_shap, threshold=threshold)
        elapsed = time.perf_counter() - started

        interval = result.get("interval") or {}
        probability = result.get("probability") or {}
        base_value = result.get("base_value")

        # 三项核心输出
        m1, m2, m3 = st.columns(3)
        m1.metric(f"预测 {target}", f"{result['prediction']:.2f}")
        if interval:
            level_text = f"{int(round(100 * float(interval['level'])))}%"
            is_posterior = interval.get("method") == "gpr_posterior"
            m2.metric(
                f"{level_text} {'后验预测区间' if is_posterior else '预测区间'}",
                f"{interval['lower']:.2f} ~ {interval['upper']:.2f}",
                help=interval.get("note", ""),
            )
        else:
            m2.metric("预测区间", "不可用")
        if probability:
            m3.metric(
                probability["definition"],
                f"{probability['p_below']:.2%}",
                help=probability.get("note", ""),
            )
        else:
            m3.metric("预测概率", "不可用")

        if interval:
            st.caption(
                f"区间口径：{interval.get('method_cn') or interval.get('method')}；"
                f"σ={interval['sigma']:.2f}。{interval.get('note') or ''}"
            )
        if probability:
            st.caption(f"概率口径：{probability['note']}本次 c={probability['threshold']:g}。")

        # 外推校验
        violations = []
        for item in bundle.feature_schema.get("features", []):
            if item["kind"] != "numeric":
                continue
            value = record.get(item["name"])
            if value is None:
                continue
            low, high = _numeric_bounds(item)
            if low is None or high is None:
                continue
            number = float(value)
            if number < low or number > high:
                violations.append(f"{item['name']}={number:g}（合理范围 {low:g}~{high:g}）")
        if violations:
            st.warning(
                "以下输入超出训练集合理范围，属外推，预测可信度下降：" + "；".join(violations)
            )

        # SHAP 瀑布图
        if include_shap:
            contributions = result.get("contributions") or []
            st.markdown("**本次样本的逐特征 SHAP 贡献**")
            if contributions and base_value is not None:
                frame = _contribution_frame(contributions, float(base_value))
                total = float(sum(item["贡献"] for item in frame.to_dict("records")))
                st.caption(
                    f"基值={base_value:.2f}｜Σ贡献={total:+.2f}｜最终预测={result['prediction']:.2f}"
                    "（灰色虚线=基值，绿色虚线=最终预测；红色推高、蓝色拉低）"
                )
                st.altair_chart(
                    _waterfall_chart(frame, float(base_value), float(result["prediction"])),
                    width="stretch",
                )
                table = pd.DataFrame(contributions)[["feature", "contribution", "direction"]]
                table.columns = ["特征", "SHAP 贡献", "方向"]
                st.dataframe(table, width="stretch", hide_index=True)
            elif contributions:
                table = pd.DataFrame(contributions)[["feature", "contribution", "direction"]]
                table.columns = ["特征", "SHAP 贡献", "方向"]
                st.dataframe(table, width="stretch", hide_index=True)
                st.bar_chart(table.set_index("特征")["SHAP 贡献"], horizontal=True, width="stretch")
            else:
                st.info("本次未返回逐特征贡献，可能该模型不支持 SHAP 解释。")
            st.caption(result.get("explain_note") or "逐特征贡献按绝对值降序。")
            st.caption(f"本次预测耗时 {elapsed:.2f} 秒。")
            if elapsed > 3:
                st.info("耗时超过 3 秒：连续调参时建议先关注预测值与区间。")

    # =========================================================================
    # 折叠区 1：批量预测（次要入口）
    # =========================================================================
    with st.expander("📤 批量预测（上传 CSV / Excel）"):
        feature_names = [item["name"] for item in bundle.feature_schema.get("features", [])]
        st.write(
            "文件需包含以下列（缺失值自动按训练集统计量填充，多余列自动忽略）："
        )
        st.code(", ".join(feature_names), language="text")

        template = pd.DataFrame(columns=feature_names)
        sample = _build_sample_row(bundle)
        ct1, ct2 = st.columns(2)
        ct1.download_button(
            "⬇️ 下载空白模板",
            data=template.to_csv(index=False).encode("utf-8-sig"),
            file_name="批量预测模板.csv", mime="text/csv", width="stretch",
        )
        ct2.download_button(
            "⬇️ 下载示例数据（可直接试跑）",
            data=sample.to_csv(index=False).encode("utf-8-sig"),
            file_name="示例数据.csv", mime="text/csv", width="stretch",
        )

        uploaded = st.file_uploader("选择 CSV 或 Excel 文件（单文件 ≤ 64MB）", type=["csv", "xlsx", "xls"])
        if uploaded is not None:
            try:
                frame = read_uploaded(uploaded.getvalue(), uploaded.name)
            except Exception as exc:  # noqa: BLE001
                st.error(f"文件读取失败：{exc}")
            else:
                missing = [n for n in feature_names if n not in frame.columns]
                if missing:
                    st.error(f"缺少必需列：{', '.join(missing)}")
                    st.info("请对照上方列名清单或下载模板补齐列名后重新上传。")
                else:
                    st.success(f"✅ 已读取 {len(frame)} 行 × {frame.shape[1]} 列。")
                    st.dataframe(frame.head(5), width="stretch", hide_index=True)
                    if st.button("🚀 开始批量预测", type="primary"):
                        with st.spinner("正在批量计算…"):
                            predictions = bundle.predict(frame)
                        result = frame.copy()
                        result[f"预测_{target}"] = predictions.round(6)
                        st.dataframe(result.head(200), width="stretch", hide_index=True, height=360)
                        if len(result) > 200:
                            st.caption(f"仅预览前 200 行，完整结果请下载（共 {len(result)} 行）。")
                        st.download_button(
                            "⬇️ 下载预测结果 CSV",
                            data=result.to_csv(index=False).encode("utf-8-sig"),
                            file_name="批量预测结果.csv", mime="text/csv",
                        )

    # =========================================================================
    # 折叠区 2：模型信息
    # =========================================================================
    with st.expander("📊 模型信息"):
        st.subheader("基本信息")
        info_rows = [
            {"项目": "运行号", "值": bundle.run_id},
            {"项目": "算法", "值": (
                f"{flags.get('deployment_algorithm_cn') or bundle.algorithm}（合成数据重拟合；论文最佳模型指标见下方对照）"
                if flags.get("deployment_mode") == "synthetic_gpr"
                else (
                    f"{bundle.algorithm}（线上演示代理，论文最佳模型：{flags.get('proxy_of_cn') or '高斯过程'}）"
                    if flags.get("is_proxy") else bundle.algorithm
                )
            )},
            {"项目": "结局列", "值": target},
            {"项目": "入模特征数", "值": str(len(bundle.feature_names))},
            {"项目": "预测区间口径", "值": (
                "GPR 后验预测分布（μ ± z·σ）"
                if bundle.is_gaussian_process
                else (
                    f"残差分位（±{float(bundle.interval_info['quantile']):.4f}）"
                    if bundle.interval_info.get("quantile") is not None
                    else "未随包提供"
                )
            )},
            {"项目": "配置哈希", "值": manifest.get("config_sha256", "")},
        ]
        st.dataframe(pd.DataFrame(info_rows), width="stretch", hide_index=True)

        # 代理与论文最佳模型指标并排展示
        if flags.get("is_proxy"):
            orig = flags.get("proxy_of_metrics_test") or {}
            proxy = flags.get("proxy_metrics_test") or {}
            if proxy or orig:
                st.markdown("**内部验证集性能对照**")
                rows = []
                if proxy:
                    rows.append({
                        "模型": f"{flags.get('deployment_algorithm_cn') or 'XGBoost'}（线上代理）",
                        "R²": f"{float(proxy.get('r2', float('nan'))):.4f}",
                        "MAE": f"{float(proxy.get('mae', float('nan'))):.4f}",
                    })
                if orig:
                    rows.append({
                        "模型": f"{flags.get('proxy_of_cn') or '高斯过程'}（论文最佳模型）",
                        "R²": f"{float(orig.get('r2', float('nan'))):.4f}",
                        "MAE": f"{float(orig.get('mae', float('nan'))):.4f}",
                    })
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        # 组内包（deployment_mode="internal_champion"）：最佳模型直接展示
        if flags.get("deployment_mode") == "internal_champion":
            tm = (manifest.get("metrics") or {}).get("test") or {}
            if tm:
                st.markdown("**最佳模型内部验证集性能**")
                st.dataframe(
                    pd.DataFrame([{
                        "模型": f"{bundle.algorithm}（最佳模型）",
                        "R²": f"{float(tm.get('r2', float('nan'))):.4f}",
                        "MAE": f"{float(tm.get('mae', float('nan'))):.4f}",
                    }]),
                    width="stretch", hide_index=True,
                )

        st.subheader("入模特征明细")
        st.dataframe(_feature_table(bundle), width="stretch", hide_index=True, height=300)

        with st.expander("📥 下载模型资产"):
            model_file = BASE_DIR / "models" / manifest.get("model_file", "")
            if model_file.exists():
                st.download_button("下载模型文件", model_file.read_bytes(), file_name=model_file.name)
            st.download_button(
                "下载模型清单",
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="model_manifest.json",
            )

    # ---- 页脚 ----
    st.divider()
    st.caption(
        "⚠️ 本页面为科研成果演示，预测结果不构成医疗建议，临床决策请结合专业判断；"
        "上传数据仅用于本次计算，平台不写入数据库、不留存文件。"
    )
    config_sha = str(manifest.get("config_sha256") or "")
    st.caption(
        f"来源运行 {bundle.run_id} ｜ 配置哈希 {config_sha[:12]}… ｜ 由临床回归平台自动生成部署包"
    )


if __name__ == "__main__":
    main()
