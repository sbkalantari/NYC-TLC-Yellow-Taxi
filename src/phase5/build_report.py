"""Render the Persian final report from the generated experiment tables."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/final"
REPORT = ROOT / "outputs/reports/final_report_fa.md"


def read(name):
    return pd.read_csv(OUT / name)


def number(x):
    return f"{float(x):,.2f}"


def table(headers, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def main():
    city = read("city_shift_stress.csv")
    clean = city[city.history_reduction == 0]
    zone = read("zone_test_metrics.csv")
    geo = read("borough_transfer.csv")
    errors = read("city_largest_errors.csv")
    ablation = read("city_ablation_march.csv")
    stress = city[city.model.isin(["Random Forest", "Seasonal naive (7 days)"])]
    ci = read("city_paired_interval.csv").iloc[0]
    zi = read("zone_paired_interval.csv").iloc[0]
    audit = json.loads((OUT / "zone_data_audit.json").read_text(encoding="utf-8"))
    rev = read("phase3_reconciliation.csv").iloc[0]
    rolling = read("weekly_refit_april.csv")
    values = {
        "REVISION": f"میانگین ۷۶ روز از ۱۵ ژانویه تا پایان مارس {number(rev.reference_mean)} و میانگین ۳۰ روز آوریل {number(rev.april_mean)} سفر بود. با تقسیم اختلاف دو میانگین بر میانگین مرجع، افزایش {rev.change_pct:.2f}٪ به دست آمد. عدد {rev.archived_pct:.2f}٪ در متن قدیمی با سری تطبیق‌یافته سازگار نیست. برای استناد از مقدار بازبینی‌شده استفاده می‌کنیم. نسخهٔ قبلی محفوظ است.",
        "ROLLING": table(["آغاز", "پایان", "روز", "خطای مطلق میانگین جنگل", "مبنای هفتگی"],
                         [[r.first,r.last,r.days,number(r.rf_mae),number(r.seasonal_mae)] for r in rolling.itertuples()]),
        "CITY_BASE": number(clean.loc[clean.model == "Seasonal naive (7 days)", "MAE"].iloc[0]),
        "CITY_RF": number(clean.loc[clean.model == "Random Forest", "MAE"].iloc[0]),
        "RAW_ROWS": f"{audit['raw_rows']:,}", "MONTH_ROWS": f"{audit['in_month_rows']:,}",
        "VALID_ROWS": f"{audit['valid_city_zone_rows']:,}",
        "CITY_MONTH": f"{audit['city_series_march_total']:,}", "DIFF": str(audit["city_minus_march_file"]),
        "CITY_TABLE": table(["روش", "روز", "MAE", "RMSE", "Bias"],
            [[r.model, r.n, number(r.MAE), number(r.RMSE), number(r.bias)] for r in clean.itertuples()]),
        "ZONE_TABLE": table(["منطقه", "روش", "منطقه‌ـ‌روز", "MAE", "WAPE"],
            [[r.zone_split, r.model, r.n, number(r.MAE), f"{100*r.WAPE:.2f}%"] for r in zone.itertuples()]),
        "GEO_TABLE": table(["منطقهٔ کنارگذاشته‌شده", "روش", "منطقه‌ـ‌روز", "MAE", "WAPE"],
            [[r.held_out_borough, r.model, r.n, number(r.MAE), f"{100*r.WAPE:.2f}%"] for r in geo.itertuples()]),
        "ERROR_TABLE": table(["تاریخ", "روش", "واقعی", "پیش‌بینی", "خطای مطلق", "جهت"],
            [[r.date, r.model, number(r.actual), number(r.prediction), number(r.abs_error), r.direction]
             for r in errors.itertuples()]),
        "ABLATION_TABLE": table(["ویژگی", "MAE", "RMSE"],
            [[r.features, number(r.MAE), number(r.RMSE)] for r in ablation.itertuples()]),
        "STRESS_TABLE": table(["افت تاریخچه", "روش", "MAE", "RMSE"],
            [[f"{r.history_reduction:.0%}", r.model, number(r.MAE), number(r.RMSE)] for r in stress.itertuples()]),
        "CITY_INTERVAL": f"از منفی {number(-ci.low_95)} تا مثبت {number(ci.high_95)} سفر در روز",
        "ZONE_INTERVAL": f"از منفی {number(-zi.low_95)} تا مثبت {number(zi.high_95)} سفر در منطقه‌ـ‌روز",
    }
    text = (ROOT / "src/phase5/report_template_fa.md").read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    if "{{" in text:
        raise ValueError("Unresolved report placeholder")
    REPORT.write_text(text, encoding="utf-8")
    print("Wrote", REPORT)


if __name__ == "__main__":
    main()
