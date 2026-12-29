import math
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# V5 FINAL DEMAND FORECASTING BOT
# ============================================================

st.set_page_config(
    page_title="V5 Demand Forecasting Bot",
    page_icon="📦",
    layout="wide",
)


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path(__file__).resolve().parent / "data"

MODEL_PATH = DATA_DIR / "demand_model_v5_final.txt"
TRAIN_PATH = DATA_DIR / "train.parquet"
TRAIN_FEATURE_PATH = DATA_DIR / "train_features_v5_final.parquet"

GLOBAL_CALIBRATION = 1.089999313482586
EPS = 1e-3


# ============================================================
# MODEL FEATURES
# ============================================================

FEATURES = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "stock_hour6_22_cnt",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "day_of_week",
    "day_of_month",
    "week_of_year",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "weekend_discount",
    "stockout_hours",
    "has_stockout",
    "stockout_ratio",
    "is_rainy",
    "heavy_rain",
    "pair_id",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_5",
    "lag_6",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_49",
    "lag_56",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_mean_56",
    "rolling_std_7",
    "rolling_std_28",
    "same_weekday_mean_4",
    "same_weekday_mean_8",
    "pair_prior_mean",
    "trend_7_vs_28",
    "trend_14_vs_56",
    "recent_vs_pair_mean",
    "same_weekday_vs_recent",
    "same_weekday_trend",
    "weekend_pair_ratio",
    "recent_3_vs_7",
    "recent_7_vs_14",
    "recent_14_vs_28",
    "lag1_vs_lag7",
    "volatility_ratio",
]


CATEGORICAL_FEATURES = [
    "store_id",
    "product_id",
    "pair_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "day_of_week",
    "month",
    "is_weekend",
    "holiday_flag",
    "activity_flag",
    "has_stockout",
    "is_rainy",
    "heavy_rain",
]


# ============================================================
# SAFE VALUE HELPERS
# ============================================================

def scalar_value(value, name="value"):
    """
    Convert a value to a genuine scalar.

    This function is only used for values that MUST be scalar.
    It intentionally rejects arrays with multiple values.
    """

    arr = np.asarray(value)

    if arr.size != 1:
        raise ValueError(
            f"{name} expected one value, "
            f"but received shape {arr.shape}."
        )

    return arr.reshape(-1)[0].item()


def safe_float(value, name="value"):
    return float(
        scalar_value(value, name)
    )


def safe_int(value, name="value"):
    return int(
        scalar_value(value, name)
    )


# ============================================================
# LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    return lgb.Booster(
        model_file=str(MODEL_PATH)
    )


@st.cache_data
def load_pair_map():

    if not TRAIN_FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Training feature file not found:\n"
            f"{TRAIN_FEATURE_PATH}"
        )

    df = pd.read_parquet(
        TRAIN_FEATURE_PATH,
        columns=[
            "store_id",
            "product_id",
            "pair_id",
        ],
    )

    return (
        df
        .drop_duplicates()
        .sort_values(
            [
                "store_id",
                "product_id",
            ]
        )
        .reset_index(drop=True)
    )


@st.cache_data
def load_pair_history(
    store_id,
    product_id,
):

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found:\n"
            f"{TRAIN_PATH}"
        )

    store_id = safe_int(
        store_id,
        "store_id",
    )

    product_id = safe_int(
        product_id,
        "product_id",
    )

    df = pd.read_parquet(
        TRAIN_PATH,
        columns=[
            "city_id",
            "store_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
            "product_id",
            "dt",
            "sale_amount",
            "stock_hour6_22_cnt",
            "discount",
            "holiday_flag",
            "activity_flag",
            "precpt",
            "avg_temperature",
            "avg_humidity",
            "avg_wind_level",
        ],
        filters=[
            (
                "store_id",
                "==",
                store_id,
            ),
            (
                "product_id",
                "==",
                product_id,
            ),
        ],
    )

    if df.empty:
        return df

    df["dt"] = pd.to_datetime(
        df["dt"]
    )

    return (
        df
        .sort_values("dt")
        .reset_index(drop=True)
    )


# ============================================================
# HISTORY FEATURES
# ============================================================

def build_history_features(history):

    sales = np.asarray(
        history,
        dtype=np.float32,
    ).reshape(-1)

    if len(sales) < 56:
        raise ValueError(
            "At least 56 historical daily sales "
            "are required."
        )

    out = {}

    # --------------------------------------------------------
    # LAGS
    # --------------------------------------------------------

    for lag in [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        14,
        21,
        28,
        35,
        42,
        49,
        56,
    ]:

        out[f"lag_{lag}"] = safe_float(
            sales[-lag],
            f"lag_{lag}",
        )

    # --------------------------------------------------------
    # ROLLING MEANS
    # --------------------------------------------------------

    r3 = safe_float(
        sales[-3:].mean(),
        "rolling_mean_3",
    )

    r7 = safe_float(
        sales[-7:].mean(),
        "rolling_mean_7",
    )

    r14 = safe_float(
        sales[-14:].mean(),
        "rolling_mean_14",
    )

    r28 = safe_float(
        sales[-28:].mean(),
        "rolling_mean_28",
    )

    r56 = safe_float(
        sales[-56:].mean(),
        "rolling_mean_56",
    )

    out["rolling_mean_3"] = r3
    out["rolling_mean_7"] = r7
    out["rolling_mean_14"] = r14
    out["rolling_mean_28"] = r28
    out["rolling_mean_56"] = r56

    # --------------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------------

    out["rolling_std_7"] = safe_float(
        sales[-7:].std(),
        "rolling_std_7",
    )

    out["rolling_std_28"] = safe_float(
        sales[-28:].std(),
        "rolling_std_28",
    )

    # --------------------------------------------------------
    # SAME WEEKDAY
    # --------------------------------------------------------

    same4 = np.array(
        [
            sales[-7],
            sales[-14],
            sales[-21],
            sales[-28],
        ],
        dtype=np.float32,
    )

    same8 = np.array(
        [
            sales[-7],
            sales[-14],
            sales[-21],
            sales[-28],
            sales[-35],
            sales[-42],
            sales[-49],
            sales[-56],
        ],
        dtype=np.float32,
    )

    sw4 = safe_float(
        same4.mean(),
        "same_weekday_mean_4",
    )

    sw8 = safe_float(
        same8.mean(),
        "same_weekday_mean_8",
    )

    out["same_weekday_mean_4"] = sw4
    out["same_weekday_mean_8"] = sw8

    # --------------------------------------------------------
    # PAIR BASELINE
    # --------------------------------------------------------

    pair_mean = safe_float(
        sales.mean(),
        "pair_prior_mean",
    )

    out["pair_prior_mean"] = pair_mean

    lag1 = safe_float(
        sales[-1],
        "lag_1",
    )

    lag7 = safe_float(
        sales[-7],
        "lag_7",
    )

    # --------------------------------------------------------
    # RATIOS / TRENDS
    # --------------------------------------------------------

    out["trend_7_vs_28"] = (
        r7 / max(r28, EPS)
    )

    out["trend_14_vs_56"] = (
        r14 / max(r56, EPS)
    )

    out["recent_vs_pair_mean"] = (
        r7 / max(pair_mean, EPS)
    )

    out["same_weekday_vs_recent"] = (
        sw4 / max(r7, EPS)
    )

    out["same_weekday_trend"] = (
        sw4 / max(sw8, EPS)
    )

    out["weekend_pair_ratio"] = (
        sw4 / max(pair_mean, EPS)
    )

    out["recent_3_vs_7"] = (
        r3 / max(r7, EPS)
    )

    out["recent_7_vs_14"] = (
        r7 / max(r14, EPS)
    )

    out["recent_14_vs_28"] = (
        r14 / max(r28, EPS)
    )

    out["lag1_vs_lag7"] = (
        lag1 / max(lag7, EPS)
    )

    out["volatility_ratio"] = (
        out["rolling_std_7"]
        /
        max(
            out["rolling_std_28"],
            EPS,
        )
    )

    return out


# ============================================================
# CALENDAR FEATURES
# ============================================================

def make_calendar_features(day):

    day = pd.Timestamp(day)

    dow = int(day.dayofweek)
    month = int(day.month)
    iso_week = int(day.isocalendar().week)

    return {
        "day_of_week": dow,
        "day_of_month": int(day.day),
        "week_of_year": iso_week,
        "month": month,
        "is_weekend": int(dow >= 5),
        "dow_sin": math.sin(
            2 * math.pi * dow / 7
        ),
        "dow_cos": math.cos(
            2 * math.pi * dow / 7
        ),
    }


# ============================================================
# EXOGENOUS DEFAULTS
# ============================================================

def make_exogenous_defaults(
    history_df,
    target_day,
):

    row = history_df.iloc[-1]

    # --------------------------------------------------------
    # Normal scalar features
    # --------------------------------------------------------

    stock_hours = safe_float(
        row["stock_hour6_22_cnt"],
        "stock_hour6_22_cnt",
    )

    discount = safe_float(
        row["discount"],
        "discount",
    )

    holiday_flag = safe_int(
        row["holiday_flag"],
        "holiday_flag",
    )

    activity_flag = safe_int(
        row["activity_flag"],
        "activity_flag",
    )

    precpt = safe_float(
        row["precpt"],
        "precpt",
    )

    temperature = safe_float(
        row["avg_temperature"],
        "avg_temperature",
    )

    humidity = safe_float(
        row["avg_humidity"],
        "avg_humidity",
    )

    wind = safe_float(
        row["avg_wind_level"],
        "avg_wind_level",
    )

    # --------------------------------------------------------
    # IMPORTANT FIX
    #
    # Do NOT use hours_sale or hours_stock_status here.
    #
    # Those columns can contain 24-value arrays.
    #
    # stock_hour6_22_cnt already represents the available
    # stock hours from 06:00 to 22:00, so we derive the
    # stockout features directly from it.
    # --------------------------------------------------------

    stock_hours = max(
        0.0,
        min(
            stock_hours,
            16.0,
        ),
    )

    stockout_hours = max(
        0.0,
        16.0 - stock_hours,
    )

    has_stockout = int(
        stockout_hours > 0
    )

    stockout_ratio = (
        stockout_hours / 24.0
    )

    # --------------------------------------------------------
    # Weather indicators
    # --------------------------------------------------------

    is_rainy = int(
        precpt > 0
    )

    heavy_rain = int(
        precpt >= 10
    )

    return {
        "stock_hour6_22_cnt": stock_hours,
        "discount": discount,
        "holiday_flag": holiday_flag,
        "activity_flag": activity_flag,
        "precpt": precpt,
        "avg_temperature": temperature,
        "avg_humidity": humidity,
        "avg_wind_level": wind,
        "stockout_hours": stockout_hours,
        "has_stockout": has_stockout,
        "stockout_ratio": stockout_ratio,
        "is_rainy": is_rainy,
        "heavy_rain": heavy_rain,
    }


# ============================================================
# BUILD MODEL ROW
# ============================================================

def build_feature_row(
    history_df,
    pair_id,
    target_day,
    exogenous,
):

    last = history_df.iloc[-1]

    row = {
        "city_id": safe_int(
            last["city_id"],
            "city_id",
        ),

        "store_id": safe_int(
            last["store_id"],
            "store_id",
        ),

        "management_group_id": safe_int(
            last["management_group_id"],
            "management_group_id",
        ),

        "first_category_id": safe_int(
            last["first_category_id"],
            "first_category_id",
        ),

        "second_category_id": safe_int(
            last["second_category_id"],
            "second_category_id",
        ),

        "third_category_id": safe_int(
            last["third_category_id"],
            "third_category_id",
        ),

        "product_id": safe_int(
            last["product_id"],
            "product_id",
        ),

        "pair_id": safe_int(
            pair_id,
            "pair_id",
        ),
    }

    # --------------------------------------------------------
    # Calendar
    # --------------------------------------------------------

    row.update(
        make_calendar_features(
            target_day
        )
    )

    # --------------------------------------------------------
    # Exogenous variables
    # --------------------------------------------------------

    row.update(
        exogenous
    )

    # --------------------------------------------------------
    # Historical demand features
    # --------------------------------------------------------

    row.update(
        build_history_features(
            history_df["sale_amount"].to_numpy()
        )
    )

    # --------------------------------------------------------
    # Weekend discount
    # --------------------------------------------------------

    row["weekend_discount"] = (
        safe_float(
            row["discount"],
            "discount",
        )
        if row["is_weekend"] == 1
        else 0.0
    )

    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    row = pd.DataFrame(
        [row]
    )

    # Exact model feature order
    row = row.reindex(
        columns=FEATURES
    )

    # --------------------------------------------------------
    # LightGBM categorical columns
    # --------------------------------------------------------

    for col in CATEGORICAL_FEATURES:

        row[col] = (
            pd.to_numeric(
                row[col],
                errors="coerce",
            )
            .astype("int32")
        )

    # --------------------------------------------------------
    # Numeric columns
    # --------------------------------------------------------

    for col in FEATURES:

        if col not in CATEGORICAL_FEATURES:

            row[col] = (
                pd.to_numeric(
                    row[col],
                    errors="coerce",
                )
                .astype("float32")
            )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if row.isna().any().any():

        bad = row.columns[
            row.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing values in model features: {bad}"
        )

    if len(row) != 1:

        raise ValueError(
            "Model feature row must contain "
            f"exactly one row, got {len(row)}."
        )

    return row


# ============================================================
# FORECAST ONE PAIR
# ============================================================

def forecast_pair(
    history_df,
    pair_id,
    start_date,
    horizon,
    exogenous_overrides,
):

    model = load_model()

    working = history_df.copy()

    working["dt"] = pd.to_datetime(
        working["dt"]
    )

    predictions = []

    for step in range(
        horizon
    ):

        day = (
            pd.Timestamp(start_date)
            +
            pd.Timedelta(
                days=step
            )
        )

        # ----------------------------------------------------
        # Defaults
        # ----------------------------------------------------

        defaults = make_exogenous_defaults(
            working,
            day,
        )

        exogenous = defaults.copy()

        exogenous.update(
            exogenous_overrides
        )

        # ----------------------------------------------------
        # Auto holiday
        # ----------------------------------------------------

        if (
            safe_int(
                exogenous["holiday_flag"],
                "holiday_flag",
            )
            == -1
        ):

            exogenous["holiday_flag"] = (
                defaults["holiday_flag"]
            )

        # ----------------------------------------------------
        # Auto activity
        # ----------------------------------------------------

        if (
            safe_int(
                exogenous["activity_flag"],
                "activity_flag",
            )
            == -1
        ):

            exogenous["activity_flag"] = (
                defaults["activity_flag"]
            )

        # ----------------------------------------------------
        # Recalculate stock/weather derived features
        #
        # This makes sure the user's UI inputs are reflected
        # correctly in the model.
        # ----------------------------------------------------

        stock_hours = safe_float(
            exogenous["stock_hour6_22_cnt"],
            "stock_hour6_22_cnt",
        )

        stock_hours = max(
            0.0,
            min(
                stock_hours,
                16.0,
            ),
        )

        exogenous["stock_hour6_22_cnt"] = (
            stock_hours
        )

        exogenous["stockout_hours"] = max(
            0.0,
            16.0 - stock_hours,
        )

        exogenous["has_stockout"] = int(
            exogenous["stockout_hours"] > 0
        )

        exogenous["stockout_ratio"] = (
            exogenous["stockout_hours"]
            / 24.0
        )

        precipitation = safe_float(
            exogenous["precpt"],
            "precpt",
        )

        exogenous["is_rainy"] = int(
            precipitation > 0
        )

        exogenous["heavy_rain"] = int(
            precipitation >= 10
        )

        # ----------------------------------------------------
        # Build feature row
        # ----------------------------------------------------

        x = build_feature_row(
            history_df=working,
            pair_id=pair_id,
            target_day=day,
            exogenous=exogenous,
        )

        # ----------------------------------------------------
        # LightGBM prediction
        # ----------------------------------------------------

        prediction_output = model.predict(
            x
        )

        prediction_array = np.asarray(
            prediction_output
        )

        if prediction_array.size != 1:

            raise ValueError(
                "LightGBM returned an unexpected "
                f"prediction shape: "
                f"{prediction_array.shape}"
            )

        raw = safe_float(
            prediction_array.reshape(-1)[0],
            "model prediction",
        )

        raw = max(
            raw,
            0.0,
        )

        # ----------------------------------------------------
        # Global V5 calibration
        # ----------------------------------------------------

        pred = max(
            raw * GLOBAL_CALIBRATION,
            0.0,
        )

        predictions.append(
            {
                "date": day,
                "day": day.day_name(),
                "predicted_sale_amount": pred,
            }
        )

        # ----------------------------------------------------
        # Recursive forecasting
        # ----------------------------------------------------

        new_row = (
            working.iloc[-1]
            .copy()
        )

        new_row["dt"] = day

        new_row["sale_amount"] = pred

        # Keep exogenous values scalar for recursive rows
        new_row["stock_hour6_22_cnt"] = (
            stock_hours
        )

        new_row["discount"] = (
            safe_float(
                exogenous["discount"],
                "discount",
            )
        )

        new_row["holiday_flag"] = (
            safe_int(
                exogenous["holiday_flag"],
                "holiday_flag",
            )
        )

        new_row["activity_flag"] = (
            safe_int(
                exogenous["activity_flag"],
                "activity_flag",
            )
        )

        new_row["precpt"] = (
            precipitation
        )

        new_row["avg_temperature"] = (
            safe_float(
                exogenous["avg_temperature"],
                "avg_temperature",
            )
        )

        new_row["avg_humidity"] = (
            safe_float(
                exogenous["avg_humidity"],
                "avg_humidity",
            )
        )

        new_row["avg_wind_level"] = (
            safe_float(
                exogenous["avg_wind_level"],
                "avg_wind_level",
            )
        )

        working = pd.concat(
            [
                working,
                pd.DataFrame(
                    [new_row]
                ),
            ],
            ignore_index=True,
        )

        # Keep enough history for V5 features
        working = (
            working
            .tail(90)
            .reset_index(drop=True)
        )

    return pd.DataFrame(
        predictions
    )


# ============================================================
# UI
# ============================================================

st.title(
    "📦 V5 Demand Forecasting Bot"
)

st.caption(
    "Interactive demand forecasting using "
    "the final V5 LightGBM model."
)


# ============================================================
# LOAD MODEL / PAIRS
# ============================================================

try:

    model = load_model()

    pair_map = load_pair_map()

except Exception as exc:

    st.error(
        f"Startup failed: {exc}"
    )

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "🎯 Forecast Setup"
)

stores = sorted(
    pair_map[
        "store_id"
    ]
    .astype(int)
    .unique()
    .tolist()
)

store_id = st.sidebar.selectbox(
    "Store",
    stores,
)

store_products = (
    pair_map.loc[
        pair_map["store_id"]
        .astype(int)
        ==
        int(store_id),

        [
            "product_id",
            "pair_id",
        ],
    ]
    .drop_duplicates()
    .sort_values(
        "product_id"
    )
)

product_ids = (
    store_products[
        "product_id"
    ]
    .astype(int)
    .tolist()
)

product_id = st.sidebar.selectbox(
    "Product",
    product_ids,
)

pair_match = store_products[
    store_products[
        "product_id"
    ].astype(int)
    ==
    int(product_id)
]

if pair_match.empty:

    st.error(
        "Selected store/product pair "
        "was not found."
    )

    st.stop()

pair_id = safe_int(
    pair_match.iloc[0]["pair_id"],
    "pair_id",
)

history_df = load_pair_history(
    safe_int(
        store_id,
        "store_id",
    ),
    safe_int(
        product_id,
        "product_id",
    ),
)

if history_df.empty:

    st.error(
        "No historical data found for "
        "this store/product pair."
    )

    st.stop()

latest_date = history_df[
    "dt"
].max()


# ============================================================
# FORECAST SETTINGS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.subheader(
    "📅 Forecast"
)

default_start = (
    latest_date
    +
    pd.Timedelta(days=1)
)

start_date = st.sidebar.date_input(
    "Start date",
    value=default_start.date(),
)

horizon = st.sidebar.slider(
    "Forecast days",
    min_value=1,
    max_value=7,
    value=7,
)


# ============================================================
# OPTIONAL ASSUMPTIONS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.subheader(
    "⚙️ Optional assumptions"
)

discount = st.sidebar.number_input(
    "Discount",
    min_value=0.0,
    value=safe_float(
        history_df.iloc[-1]["discount"],
        "discount",
    ),
    step=0.01,
)

stock_hours = st.sidebar.number_input(
    "Stock available hours (6–22)",
    min_value=0.0,
    max_value=16.0,
    value=safe_float(
        history_df.iloc[-1][
            "stock_hour6_22_cnt"
        ],
        "stock_hour6_22_cnt",
    ),
    step=1.0,
)

precpt = st.sidebar.number_input(
    "Precipitation",
    min_value=0.0,
    value=safe_float(
        history_df.iloc[-1]["precpt"],
        "precpt",
    ),
    step=0.1,
)

temperature = st.sidebar.number_input(
    "Average temperature",
    value=safe_float(
        history_df.iloc[-1][
            "avg_temperature"
        ],
        "avg_temperature",
    ),
    step=0.1,
)

humidity = st.sidebar.number_input(
    "Average humidity",
    min_value=0.0,
    value=safe_float(
        history_df.iloc[-1][
            "avg_humidity"
        ],
        "avg_humidity",
    ),
    step=0.1,
)

wind = st.sidebar.number_input(
    "Average wind level",
    min_value=0.0,
    value=safe_float(
        history_df.iloc[-1][
            "avg_wind_level"
        ],
        "avg_wind_level",
    ),
    step=0.1,
)

holiday_mode = st.sidebar.selectbox(
    "Holiday flag",
    [
        "Auto",
        "No holiday",
        "Holiday",
    ],
)

activity_mode = st.sidebar.selectbox(
    "Activity flag",
    [
        "Auto",
        "Inactive",
        "Active",
    ],
)


# ============================================================
# PAIR INFORMATION
# ============================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Store",
    safe_int(
        store_id,
        "store_id",
    ),
)

c2.metric(
    "Product",
    safe_int(
        product_id,
        "product_id",
    ),
)

c3.metric(
    "Pair ID",
    pair_id,
)

c4.metric(
    "Historical days",
    len(history_df),
)

st.info(
    f"Latest available historical date: "
    f"**{latest_date.date()}**. "
    "The forecast is recursive: each predicted "
    "day is fed into the next day's lag and "
    "rolling features."
)


# ============================================================
# GENERATE FORECAST
# ============================================================

if st.button(
    "🚀 Generate Forecast",
    type="primary",
    use_container_width=True,
):

    if pd.Timestamp(start_date) <= latest_date:

        st.error(
            "Start date must be after the latest "
            f"historical date "
            f"({latest_date.date()})."
        )

        st.stop()

    # --------------------------------------------------------
    # Holiday
    # --------------------------------------------------------

    if holiday_mode == "Auto":
        holiday_flag = -1

    elif holiday_mode == "Holiday":
        holiday_flag = 1

    else:
        holiday_flag = 0

    # --------------------------------------------------------
    # Activity
    # --------------------------------------------------------

    if activity_mode == "Auto":
        activity_flag = -1

    elif activity_mode == "Active":
        activity_flag = 1

    else:
        activity_flag = 0

    # --------------------------------------------------------
    # User overrides
    # --------------------------------------------------------

    overrides = {

        "stock_hour6_22_cnt": safe_float(
            stock_hours,
            "stock_hours",
        ),

        "discount": safe_float(
            discount,
            "discount",
        ),

        "precpt": safe_float(
            precpt,
            "precpt",
        ),

        "avg_temperature": safe_float(
            temperature,
            "temperature",
        ),

        "avg_humidity": safe_float(
            humidity,
            "humidity",
        ),

        "avg_wind_level": safe_float(
            wind,
            "wind",
        ),

        "holiday_flag": holiday_flag,

        "activity_flag": activity_flag,
    }

    # --------------------------------------------------------
    # Derived stock features
    # --------------------------------------------------------

    overrides["stockout_hours"] = max(
        0.0,
        16.0
        -
        safe_float(
            stock_hours,
            "stock_hours",
        ),
    )

    overrides["has_stockout"] = int(
        overrides["stockout_hours"] > 0
    )

    overrides["stockout_ratio"] = (
        overrides["stockout_hours"]
        / 24.0
    )

    # --------------------------------------------------------
    # Weather features
    # --------------------------------------------------------

    overrides["is_rainy"] = int(
        safe_float(
            precpt,
            "precpt",
        )
        > 0
    )

    overrides["heavy_rain"] = int(
        safe_float(
            precpt,
            "precpt",
        )
        >= 10
    )

    # --------------------------------------------------------
    # Run forecast
    # --------------------------------------------------------

    with st.spinner(
        "Running V5 recursive forecast..."
    ):

        try:

            forecast = forecast_pair(
                history_df=history_df,
                pair_id=pair_id,
                start_date=start_date,
                horizon=horizon,
                exogenous_overrides=overrides,
            )

        except Exception as exc:

            st.error(
                f"Forecast failed: {exc}"
            )

            st.exception(exc)

            st.stop()

    st.session_state[
        "forecast"
    ] = forecast

    st.session_state[
        "forecast_context"
    ] = {
        "store_id": safe_int(
            store_id,
            "store_id",
        ),
        "product_id": safe_int(
            product_id,
            "product_id",
        ),
        "pair_id": pair_id,
    }


# ============================================================
# RESULTS
# ============================================================

if "forecast" in st.session_state:

    forecast = (
        st.session_state[
            "forecast"
        ]
    )

    st.markdown("---")

    st.header(
        "📊 Forecast Results"
    )

    total_forecast = safe_float(
        forecast[
            "predicted_sale_amount"
        ].sum(),
        "total forecast",
    )

    average_forecast = safe_float(
        forecast[
            "predicted_sale_amount"
        ].mean(),
        "average forecast",
    )

    peak_row = forecast.loc[
        forecast[
            "predicted_sale_amount"
        ].idxmax()
    ]

    peak_value = safe_float(
        peak_row[
            "predicted_sale_amount"
        ],
        "peak forecast",
    )

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Total forecast",
        f"{total_forecast:,.2f}",
    )

    k2.metric(
        "Average daily demand",
        f"{average_forecast:,.2f}",
    )

    k3.metric(
        "Peak forecast",
        f"{peak_value:,.2f}",
        delta=peak_row[
            "date"
        ].strftime("%Y-%m-%d"),
    )

    # --------------------------------------------------------
    # Chart
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.plot(
        forecast["date"],
        forecast[
            "predicted_sale_amount"
        ],
        marker="o",
    )

    ax.set_title(
        "V5 Forecasted Daily Demand"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Predicted Sale Amount"
    )

    ax.grid(
        alpha=0.25
    )

    fig.autofmt_xdate()

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # Table
    # --------------------------------------------------------

    display_df = forecast.copy()

    display_df["date"] = (
        display_df["date"]
        .dt.strftime(
            "%Y-%m-%d"
        )
    )

    display_df[
        "predicted_sale_amount"
    ] = (
        display_df[
            "predicted_sale_amount"
        ]
        .round(4)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # Download
    # --------------------------------------------------------

    csv = (
        forecast
        .to_csv(
            index=False
        )
        .encode("utf-8")
    )

    st.download_button(
        "⬇️ Download Forecast CSV",
        data=csv,
        file_name=(
            f"forecast_store_{store_id}_"
            f"product_{product_id}.csv"
        ),
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# BOT EXPLANATION
# ============================================================

st.markdown("---")

st.header(
    "🤖 Forecast Bot"
)

question = st.selectbox(
    "What do you want to know?",
    [
        "Explain this forecast",
        "Which day has the highest demand?",
        "What is the total expected demand?",
        "How does V5 make the forecast?",
    ],
)


if question == "Explain this forecast":

    st.write(
        "V5 uses store/product identity, "
        "calendar information, recent sales lags, "
        "rolling demand statistics, weekday history, "
        "trend ratios, volatility and "
        "operational/weather variables. "
        "The forecast is recursive, so each "
        "predicted day becomes part of the history "
        "used for the next day."
    )


elif question == "Which day has the highest demand?":

    if "forecast" not in st.session_state:

        st.warning(
            "Generate a forecast first."
        )

    else:

        f = st.session_state[
            "forecast"
        ]

        r = f.loc[
            f[
                "predicted_sale_amount"
            ].idxmax()
        ]

        value = safe_float(
            r[
                "predicted_sale_amount"
            ],
            "peak forecast",
        )

        st.success(
            f"Highest expected demand is on "
            f"**{r['date'].strftime('%Y-%m-%d')} "
            f"({r['day']})**, with approximately "
            f"**{value:.2f}** units."
        )


elif question == "What is the total expected demand?":

    if "forecast" not in st.session_state:

        st.warning(
            "Generate a forecast first."
        )

    else:

        total = safe_float(
            st.session_state[
                "forecast"
            ][
                "predicted_sale_amount"
            ].sum(),
            "total forecast",
        )

        st.success(
            f"Expected total demand for "
            f"the selected period: "
            f"**{total:,.2f}**."
        )


elif question == "How does V5 make the forecast?":

    st.write(
        "The final V5 model is a LightGBM "
        "regression model. It uses store/product "
        "identity, short-memory lags, weekly and "
        "longer lags, rolling statistics, "
        "same-weekday demand, pair baselines, "
        "recent-demand ratios, calendar variables "
        "and operational/weather variables. "
        "The saved V5 global calibration factor "
        "is approximately 1.09."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

with st.expander(
    "ℹ️ Model information"
):

    st.write(
        "Final V5 seven-day evaluation: "
        "MAE 0.3414, RMSE 0.5732, "
        "R² 0.9101 on 350,000 rows."
    )

    st.write(
        "The final evaluation had "
        "0 missing predictions and "
        "50,000 unique store-product pairs."
    )

    st.write(
        "The final V5 model is loaded directly "
        "from data/demand_model_v5_final.txt."
    )

    st.write(
        "This application performs inference only. "
        "It does not retrain the model."
    )


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "V5 Final Demand Forecasting Bot • "
    "Model inference only — no retraining."
)
