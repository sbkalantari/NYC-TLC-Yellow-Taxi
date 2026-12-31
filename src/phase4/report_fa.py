"""Persian report writer for the phase-four analysis."""


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def num(value):
    return f"{value:,.2f}"


def write_report(path, y, cases, importance, ablation, subgroup, temporal, costs, screen,
                 reference, april, shift, rf_mae, seasonal_mae, seed):
    def group_mae(group, model):
        return subgroup.loc[(subgroup.segment == group) & (subgroup.model == model), "MAE"].iloc[0]

    rf = "Random Forest"
    baseline = "Seasonal naive (7 days)"
    weekday_rf, weekday_base = group_mae("weekday", rf), group_mae("weekday", baseline)
    weekend_rf, weekend_base = group_mae("weekend", rf), group_mae("weekend", baseline)
    imp = importance.iloc[0]
    best = ablation.iloc[0]
    close = cases.loc[cases.rf_abs_error.idxmin()]
    worst = cases.loc[cases.rf_abs_error.idxmax()]
    border = cases.loc[cases.error_gap.idxmin()]
    case_rows = []
    for label, row in (("خطای کم مدل", close), ("خطای زیاد مدل", worst), ("مقایسهٔ مرزی", border)):
        case_rows.append([label, row.pickup_date.date(), num(row.actual), num(row.rf_prediction),
                          num(row.seasonal_naive), num(row.rf_abs_error), num(row.seasonal_abs_error)])
    case_table = table(["نوع", "تاریخ", "واقعی", "مدل", "مبنای هفت‌روزه", "خطای مدل", "خطای مبنا"], case_rows)
    ab_table = table(["مجموعه", "تعداد ویژگی", "MAE مارس", "تغییر نسبت به همه"],
        [[r.feature_set, r.n_features, num(r.validation_MAE), num(r.delta_MAE_vs_all)]
         for r in ablation.itertuples()])
    group_table = table(["گروه", "روش", "روز", "MAE", "RMSE"],
        [[r.segment, r.model, r.n_days, num(r.MAE), num(r.RMSE)] for r in subgroup.itertuples()])
    time_table = table(["بازه", "روش", "روز", "MAE", "RMSE"],
        [[r.window, r.model, r.n_days, num(r.MAE), num(r.RMSE)] for r in temporal.itertuples()])
    cost_table = table(["روش", "کم‌برآوردی", "بیش‌برآوردی", "هزینهٔ برابر", "هزینهٔ فرضی ۲ به ۱"],
        [[r.model, num(r.mean_underforecast), num(r.mean_overforecast), num(r.equal_cost),
          num(r.illustrative_under_2_over_1_cost)] for r in costs.itertuples()])
    illustrative_best = costs.loc[costs.illustrative_under_2_over_1_cost.idxmin(), "model"]
    flagged = screen.loc[screen.flagged]
    anomaly_table = table(["تاریخ", "شمارش", "امتیاز مقاوم"],
        [[d.date(), num(r.trip_count), num(r.modified_z)] for d, r in flagged.iterrows()])
    from trip_quality import audit
    q = audit()
    count = lambda k: int(q.loc[k, "count"])
    report = f"""# فاز چهارم — تفسیرپذیری، تحلیل زمانی و تصمیم‌گیری

## خلاصهٔ اجرایی

پیش‌بینی روزانهٔ سفرهای تاکسی زرد نیویورک با دو روش مقایسه شد. در آزمون آوریل، خط‌مبنای فصلی هفت‌روزه MAE برابر **{num(seasonal_mae)}** و جنگل تصادفی MAE برابر **{num(rf_mae)}** داشت. با هزینهٔ یکسان برای هر واحد خطای مطلق، خط‌مبنا انتخاب مناسب‌تر کل شهر است. عملکرد زیرگروه‌ها متفاوت بود و نتیجه تنها به یک ماه آزمون محدود است.

## داده و پروتکل

ورودی ۱۲۰ شمارش روزانهٔ متوالی از ۱ ژانویه تا ۳۰ آوریل ۲۰۲۶ است. ویژگی‌ها شامل وقفه‌های ۱، ۲، ۳، ۷ و ۱۴ روزه، میانگین متحرک ۷ و ۱۴ روزه، تقویم و روند هستند. آموزش از ۱۵ ژانویه تا ۲۸ فوریه، اعتبارسنجی در مارس و آزمون قفل‌شده در آوریل است. پیش‌بینی یک‌گام‌به‌جلو از شمارش واقعی روزهای گذشته استفاده می‌کند. تنظیم مدل فقط بر اساس MAE مارس انجام شد. برای آزمون نهایی، مدل منتخب با داده‌های آموزش و مارس دوباره برازش شد. از آوریل برای تنظیم ویژگی یا ابرپارامتر استفاده نشد. ورودی پیش‌بینی، سری تجمیعی پروژه است. برای بررسی سرعت، فایل خام مارس جداگانه خوانده شد.

## تحلیل تکمیلی کیفیت سفرهای مارس

در این بررسی تکمیلی، از فایل مارس فقط {count('all'):,} سفر با تاریخ شروع در همان ماه را شمردیم. برای {count('positive_duration_distance'):,} ردیف با مدت و مسافت مثبت، مسافت به مایل را بر مدت به ساعت تقسیم کردیم. میانهٔ سرعت تقریبی {q.loc['positive_duration_distance','median_mph']:.2f} مایل بر ساعت بود. مدت نامثبت در {count('nonpositive_duration'):,} و مسافت صفر در {count('zero_distance'):,} ردیف دیده شد. این گروه‌ها هم‌پوشانی دارند.

| حد غربال سرعت متوسط (مایل بر ساعت) | تعداد بالاتر از حد | میانهٔ مدت (دقیقه) | میانهٔ مسافت (مایل) | میانهٔ کرایه (دلار) |
|---|---|---|---|---|
{chr(10).join(f"| {k} | {count('above_'+str(k)):,} | " + " | ".join(f"{q.loc['above_'+str(k),col]:.2f}" for col in ['median_minutes','median_miles','median_fare_usd']) + " |" for k in (60,80,100))}

در گروه بالای ۸۰، مدت {count('above_80_under_minute'):,} سفر کمتر از یک دقیقه و کرایهٔ {count('above_80_nonpositive_fare'):,} سفر نامثبت بود. مخرج بسیار کوچک می‌تواند سرعت محاسبه‌شده را بزرگ کند. آستانه‌ها برای بررسی حساسیت انتخاب شده‌اند و حد قانونی یا دلیل قطعی خطا نیستند. برای تشخیص، زمان‌سنج و مسافت‌سنج باید جداگانه بررسی شوند. شمارش روزانه دست‌نخورده ماند. جدول کامل در `outputs/phase4/trip_quality_march.csv` است.

## تفسیرپذیری کلی

اهمیت جایگشتی با افزایش MAE مارس پس از جابه‌جایی هر ویژگی در ۳۰ تکرار محاسبه شد. بیشترین افزایش میانگین برای `{imp.feature}` برابر **{num(imp.mae_increase_mean)}** سفر در روز بود. این معیار میزان اتکای پیش‌بینی به ویژگی را نشان می‌دهد. هم‌بستگی وقفه‌ها و میانگین‌ها می‌تواند اهمیت جداگانهٔ آن‌ها را تغییر دهد. جدول در `outputs/phase4/permutation_importance_validation.csv` است.

![اهمیت جایگشتی ویژگی‌ها](../figures/phase4/permutation_importance.png)

## حساسیت به انتخاب ویژگی

چهار مجموعه با تنظیمات ثابت مدل در مارس مقایسه شدند. حذف وقفه‌های هفت و چهارده‌روزه، حذف روند و استفاده از وقفه‌ها و میانگین‌های متحرک به‌تنهایی، انتخاب‌های جایگزین هستند. بهترین MAE این مقایسه برای `{best.feature_set}` برابر **{num(best.validation_MAE)}** بود. این مقایسه به انتخاب مجدد مدل با آزمون آوریل منجر نشد.

{ab_table}

جدول کامل در `outputs/phase4/feature_ablation_validation.csv` قرار دارد. اختلاف‌های کوچک در یک ماه اعتبارسنجی ممکن است در ماه‌های دیگر پایدار نباشند.

## تغییر زمانی و عملکرد در پنجره‌های آینده

میانگین آوریل **{num(april.mean())}** سفر در روز و میانگین مرجع ۱۵ ژانویه تا ۳۱ مارس **{num(reference.mean())}** بود. تغییر توصیفی **{shift.relative_change_pct.iloc[0]:+.2f}٪** است. جدول زیر برای مقایسهٔ زمانی، همان مدل برازش‌شده روی ژانویه و فوریه را در هر دو پنجره نگه می‌دارد. امتیاز مارس به دلیل استفاده در انتخاب ابرپارامتر خوش‌بینانه است. امتیاز مدل منجمد آوریل با امتیاز مدل بازبرازش‌شدهٔ آزمون نهایی یکسان نیست.

{time_table}

خلاصه‌های ماهانه و تغییر میانگین در `outputs/phase4/monthly_temporal_profile.csv` و `outputs/phase4/temporal_shift_summary.csv` و ارزیابی پنجره‌ها در `outputs/phase4/temporal_model_performance.csv` ثبت شده‌اند. یک ماه آزمون برای اثبات فصل‌مندی تکرارشونده کافی نیست.

![پیش‌بینی و مقدار واقعی آوریل](../figures/phase4/april_forecasts.png)

## بررسی روزهای غیرعادی

برای غربال گذشته‌نگر ژانویه و فوریه، میانهٔ هر روز هفته از شمارش کم شد. امتیاز مقاوم از فاصلهٔ باقیمانده از میانه، تقسیم بر انحراف مطلق میانه و ضرب در ۰٫۶۷۴۵ به دست آمد. قدرمطلق امتیاز بالاتر از ۳٫۵ علامت‌گذاری شد. نتیجه در `outputs/phase4/anomaly_screen_jan_feb.csv` ثبت شده است.

{anomaly_table}

پنجرهٔ هفت‌روزهٔ اطراف هر تاریخ علامت‌خورده و مرجع همان روز هفته در `outputs/phase4/flagged_event_windows.csv` آمده‌اند. دادهٔ روزانه به‌تنهایی اختلال واقعی، شرایط محیطی و استخراج ناقص داده را از هم تفکیک نمی‌کند. بررسی شمارش ردیف‌های خام، پوشش زمانی فایل‌ها و شواهد مستقل رویداد برای تشخیص لازم است. این روزها حذف نشدند و افت شمارش به رویداد مشخصی نسبت داده نمی‌شود.

![پنجرهٔ اطراف شمارش‌های پایین](../figures/phase4/flagged_event_windows.png)

## زیرگروه‌ها و مرور موردی

در روزهای کاری MAE مدل **{num(weekday_rf)}** و مبنا **{num(weekday_base)}** بود. در آخر هفته این مقادیر به‌ترتیب **{num(weekend_rf)}** و **{num(weekend_base)}** بودند. تفاوت ممکن است با الگوی هفتگی و تأخیر ویژگی‌های گذشته در بازتاب تغییرات تقاضا مرتبط باشد. تنها ۸ روز آخر هفته در آزمون وجود دارد و این توضیح فرضیه است.

{group_table}

در جدول موردی، نمونهٔ مرزی روزی است که اختلاف خطای مطلق دو روش کمترین مقدار را دارد. نمونهٔ کم‌خطا نشان می‌دهد مدل گاهی نزدیک به مقدار واقعی است و نمونهٔ پرخطا اندازهٔ شکست پیش‌بینی را نشان می‌دهد. جهت خطا و همهٔ روزها در `outputs/phase4/case_review_april.csv` آمده‌اند.

{case_table}

## سناریوی تصمیم و هزینهٔ خطا

برای برنامه‌ریزی روزانهٔ ظرفیت، کم‌برآوردی می‌تواند کمبود ظرفیت و بیش‌برآوردی می‌تواند ظرفیت بلااستفاده ایجاد کند. جدول زیر میانگین خطاهای جهت‌دار و هزینهٔ فرضی به‌ازای روز را نشان می‌دهد. ستون آخر صرفاً سناریویی با هزینهٔ دوبرابری کم‌برآوردی است و هزینهٔ واقعی عملیاتی محسوب نمی‌شود.

{cost_table}

در حالت هزینهٔ برابر، خط‌مبنای هفت‌روزه برای کل شهر پیشنهاد می‌شود. در سناریوی فرضی ۲ به ۱، روش `{illustrative_best}` هزینهٔ کمتری دارد. برای تصمیم عملیاتی باید هزینه‌ها با مسئولان برنامه‌ریزی برآورد و قاعدهٔ تصمیم در ماه‌های آینده ارزیابی شود. پیش‌بینی‌ها همراه با پایش کیفیت داده و بررسی تغییرات ناگهانی استفاده شوند.

## هم‌بستگی، علیت و محدودیت‌ها

اهمیت ویژگی، تفاوت زیرگروه و تغییر میانگین شواهد پیش‌بینانه یا توصیفی هستند. برای ادعای علّی دربارهٔ اثر رویداد یا مداخله، دادهٔ مستقل رویداد، گروه مقایسهٔ مناسب و طراحی شناسایی با کنترل عوامل مخدوش‌کننده لازم است. تجمیع روزانه تفاوت محله‌ها و ساعت‌ها را پنهان می‌کند. چهار ماه داده و یک ماه آزمون برای تعمیم گسترده کافی نیست. بازهٔ بوت‌استرپ در `outputs/phase4/test_mae_bootstrap.csv` از خطاهای روزانه نمونه‌گیری می‌کند و وابستگی زمانی و تغییر بین ماه‌ها را کامل پوشش نمی‌دهد.

## بازتولید

اسکریپت در صورت نیاز فایل خام مارس را از TLC دریافت می‌کند. پس از نصب وابستگی‌ها و قرار دادن ورودی در `outputs/tables/daily_demand_2026_jan_apr.csv`، از ریشهٔ مخزن فرمان‌های زیر را اجرا کنید.

```bash
python -m pip install -r requirements-phase4.txt
python src/phase4/advanced_analysis.py
python src/phase4/render_report.py
```

بذر تصادفی {seed} است. تنظیمات منتخب در `outputs/phase4/run_metadata.json` ثبت می‌شوند. اسکریپت تحلیل گزارش فارسی، جدول‌ها و نمودارها را بازسازی می‌کند. ساخت PDF به Pandoc و Edge یا Chromium نیاز دارد.
"""
    path.write_text(report, encoding="utf-8")
