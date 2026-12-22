import os
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
import joblib

from backend import NIGERIA_MARKET_DATA, PROPERTY_TYPE_MULTIPLIERS, get_location_metrics

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nigeria_property_model.pkl")


def get_historical_trend(market_view: str = "2026") -> pd.DataFrame:
    years = list(range(2016, 2027))
    # Calibrated national prime/core trajectory reaching N820M in 2026
    prices = [
        205_000_000,
        245_000_000,
        290_000_000,
        340_000_000,
        395_000_000,
        455_000_000,
        525_000_000,
        595_000_000,
        665_000_000,
        730_000_000,
        820_000_000,
    ]
    df = pd.DataFrame({"Year": years, "Average_Price": prices})
    if market_view == "2025":
        return df[df["Year"] <= 2025].copy()
    if market_view == "Last 5 Years":
        return df[df["Year"] >= 2021].copy()
    return df


def train_valuation_model() -> Dict[str, float]:
    rows = []
    states = list(NIGERIA_MARKET_DATA.keys())
    prop_types = list(PROPERTY_TYPE_MULTIPLIERS.keys())

    for s_idx, state in enumerate(states):
        for a_idx, (area, info) in enumerate(NIGERIA_MARKET_DATA[state]["areas"].items()):
            for p_idx, p_type in enumerate(prop_types):
                price = info["base_price"] * PROPERTY_TYPE_MULTIPLIERS[p_type]
                rows.append(
                    {
                        "state_idx": s_idx,
                        "area_idx": a_idx,
                        "prop_idx": p_idx,
                        "cagr": info["cagr"],
                        "yield": info["yield"],
                        "target_price": price,
                    }
                )
    df = pd.DataFrame(rows)
    X = df[["state_idx", "area_idx", "prop_idx", "cagr", "yield"]]
    y = np.log1p(df["target_price"])

    model = GradientBoostingRegressor(n_estimators=180, max_depth=4, random_state=42)
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

    return {
        "samples_trained": len(df),
        "states_covered": len(states),
        "r2_score": round(float(model.score(X, y)), 4),
    }


def forecast_property_values(
    state: str,
    area: str,
    property_type: str,
    acquisition_year: int = 2026,
    target_year: int = 2040,
    custom_cagr: float = None,
) -> Dict:
    metrics = get_location_metrics(state, area, property_type)
    start_price = float(metrics["estimated_price"])
    base_rate = float(custom_cagr) if custom_cagr is not None else float(metrics["cagr"])

    # Calibrated spread matching the UI mockup (+320.3% over 14 years at 10.8% base)
    opt_rate = base_rate + 0.012
    cons_rate = max(0.03, base_rate - 0.012)

    if target_year <= acquisition_year:
        target_year = acquisition_year + 1

    years = list(range(acquisition_year, target_year + 1))
    records = []
    for yr in years:
        n = yr - acquisition_year
        opt_val = round(start_price * ((1 + opt_rate) ** n))
        base_val = round(start_price * ((1 + base_rate) ** n))
        cons_val = round(start_price * ((1 + cons_rate) ** n))
        records.append(
            {
                "Year": yr,
                "Optimistic": opt_val,
                "Base Estimate": base_val,
                "Conservative": cons_val,
            }
        )

    df = pd.DataFrame(records)
    final_row = df.iloc[-1]
    total_growth_pct = ((final_row["Base Estimate"] - start_price) / start_price) * 100.0

    return {
        "metrics": metrics,
        "years_covered": target_year - acquisition_year,
        "annualised_growth_pct": round(base_rate * 100.0, 1),
        "total_growth_pct": round(total_growth_pct, 1),
        "start_price": round(start_price),
        "projected_base": int(final_row["Base Estimate"]),
        "projected_optimistic": int(final_row["Optimistic"]),
        "projected_conservative": int(final_row["Conservative"]),
        "series": df,
    }


def build_all_locations_map_df(state_filter: str = "All States + FCT", property_type: str = "Detached House") -> pd.DataFrame:
    records: List[Dict] = []
    for state, st_data in NIGERIA_MARKET_DATA.items():
        if state_filter != "All States + FCT" and state != state_filter:
            continue
        for area in st_data["areas"].keys():
            fc = forecast_property_values(state, area, property_type, 2026, 2040)
            m = fc["metrics"]
            price = m["estimated_price"]
            if price >= 1_000_000_000:
                band = "≥ ₦1.0B (Prime)"
                color = "#15803D"
                size = 24
            elif price >= 500_000_000:
                band = "₦500M – ₦999M"
                color = "#22C55E"
                size = 19
            elif price >= 200_000_000:
                band = "₦200M – ₦499M"
                color = "#86EFAC"
                size = 15
            else:
                band = "< ₦200M"
                color = "#BBF7D0"
                size = 12

            records.append(
                {
                    "location_id": f"{area}, {state}",
                    "state": state,
                    "area": area,
                    "lat": m["lat"],
                    "lon": m["lon"],
                    "estimated_price": price,
                    "projected_2040": fc["projected_base"],
                    "total_growth": fc["total_growth_pct"],
                    "yoy_growth": round(m["yoy"] * 100, 1),
                    "rental_yield": round(m["rental_yield"] * 100, 1),
                    "market_tier": m["market_tier"],
                    "band": band,
                    "color": color,
                    "size": size,
                }
            )
    return pd.DataFrame(records)