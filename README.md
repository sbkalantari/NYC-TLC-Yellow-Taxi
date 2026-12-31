# NYC TLC Yellow Taxi — پروژهٔ نهایی

## تحویل نهایی فاز پنجم

گزارش فارسی نهایی در [گزارش نهایی](outputs/reports/final_report_fa.pdf) و راه اجرای کامل در [README_PHASE5.md](README_PHASE5.md) قرار دارد. [راهنمای ضبط شخصی](VIDEO_DEFENSE_GUIDE_FA.md) ترتیب نمایش فایل‌ها و پرسش‌های تمرینی دفاع را پوشش می‌دهد. برچسب تحویل `phase-5-final` است.

آزمایش نهایی شامل تعمیم منطقه‌ای، انتقال به منهتن، افت مصنوعی تاریخچه، حذف ویژگی و بازه‌های عدم‌قطعیت است. دادهٔ خام چهار ماه با سری روزانه تطبیق داده شد. علت افت‌های شدید ثبت هنوز تأیید نشده است.

## معرفی پروژه

این پروژه تحلیل داده‌های سفر تاکسی‌های زرد شهر نیویورک (NYC TLC Yellow Taxi) را پوشش می‌دهد. فازهای اول و دوم بر داده‌های مارس ۲۰۲۶ متمرکز هستند؛ فاز سوم از شمار روزانه سفرها در ژانویه تا آوریل ۲۰۲۶ برای پیش‌بینی تقاضا استفاده می‌کند. هدف اصلی، بررسی کیفیت داده‌ها، تحلیل الگوهای تقاضای سفر، مهندسی ویژگی‌ها، شناسایی الگوهای رفتاری سفرها از طریق خوشه‌بندی و تشخیص سفرهای غیرعادی است.

پروژه در پنج فاز سازمان‌دهی شده است.

- **فاز اول:** ممیزی داده‌ها، تحلیل اکتشافی و پیش‌بینی تقاضا
- **فاز دوم:** مهندسی ویژگی‌ها، خوشه‌بندی پایه، خوشه‌بندی مکانی و تشخیص ناهنجاری
- **فاز سوم:** پیش‌بینی تقاضای روزانه، مقایسه baseline و مدل‌های رگرسیون، تحلیل تغییر زمانی و ارزیابی خطا
- **فاز چهارم:** تفسیرپذیری، تحلیل حساسیت، خطا و تصمیم‌گیری
- **فاز پنجم:** تعمیم منطقه‌ای، پایداری در برابر افت ثبت و گزارش نهایی

---

## ساختار پروژه

```text
NYC-TLC-Yellow-Taxi/
│
├── README.md
├── PROJECT_CARD.md
├── AI_USAGE.md
├── AI_USAGE.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── external/
│
├── notebooks/
│
├── src/
│   ├── audit_data.py
│   └── phase2/
│       ├── feature_engineering.py
│       ├── clustering.py
│       ├── clustering_spatial.py
│       └── anomaly_detection.py
│
└── outputs/
    ├── figures/
    ├── tables/
    ├── reports/
    └── phase2/
```

---

## داده‌های مورد استفاده

- **منبع:** NYC Taxi & Limousine Commission (TLC)
- **مجموعه‌داده:** Yellow Taxi Trip Records
- **بازه فازهای ۱ و ۲:** مارس ۲۰۲۶
- **بازه فاز ۳:** ۱ ژانویه تا ۳۰ آوریل ۲۰۲۶ (۱۲۰ روز)
- **داده‌های جغرافیایی تکمیلی:** Taxi Zone Shapefile و Taxi Zone Lookup Table

داده‌های خام و فایل‌های جغرافیایی مورد استفاده در این پروژه در پوشه‌ی `data/` قرار دارند. فایل Parquet مربوط به سفرهای Yellow Taxi در پوشه‌ی `data/raw/` و فایل‌های Taxi Zone Shapefile و Taxi Zone Lookup Table در پوشه‌ی `data/external/` ذخیره شده‌اند. فایل‌های خام و جغرافیایی به‌دلیل حجم و سیاست مخزن در Git ثبت نشده‌اند؛ آن‌ها را جداگانه از منبع رسمی دریافت کنید و در مسیرهای محلی مشخص‌شده قرار دهید.
---

## راه‌اندازی محیط اجرا

نسخه پیشنهادی Python، نسخه 3.11 یا جدیدتر است.

### ایجاد محیط مجازی

```bash
python -m venv .venv
```

### فعال‌سازی در Windows

```cmd
.venv\Scripts\activate
```

### فعال‌سازی در macOS و Linux

```bash
source .venv/bin/activate
```

### نصب وابستگی‌ها

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

# فاز اول — ممیزی داده‌ها و تحلیل اکتشافی

هدف فاز اول، شناخت ساختار داده‌ها و ارزیابی کیفیت آن‌ها پیش از انجام تحلیل‌های پیشرفته است.

فعالیت‌های اصلی این فاز عبارت‌اند از:

- بارگذاری و بررسی اولیه داده‌ها
- بررسی ساختار ستون‌ها و نوع داده‌ها
- تحلیل مقادیر گمشده
- بررسی رکوردهای تکراری و نامعتبر
- محاسبه آمار توصیفی
- تحلیل زمانی تقاضای سفر
- تحلیل جغرافیایی و مسیرهای سفر
- تولید نمودارهای اکتشافی
- پیش‌بینی تقاضا و ارزیابی عملکرد مدل‌های پیش‌بینی

### اسکریپت اصلی

```bash
python src/audit_data.py
```

دفترچه Jupyter و گزارش فاز اول شامل تحلیل‌ها و تفسیرهای تکمیلی هستند.

---

# فاز دوم — تحلیل پیشرفته

فاز دوم با هدف استخراج ویژگی‌های تحلیلی، شناسایی گروه‌های رفتاری سفرها و تشخیص الگوهای غیرعادی طراحی شده است.

این فاز شامل چهار مرحله مستقل و متوالی است:

1. Feature Engineering
2. Base Clustering
3. Spatial Clustering
4. Anomaly Detection

## مرحله اول: Feature Engineering

در این مرحله، داده‌های اولیه پردازش شده و ویژگی‌های مورد نیاز برای مدل‌های بعدی ایجاد می‌شوند.

اسکریپت اجرا:

```bash
python src/phase2/feature_engineering.py
```

ویژگی‌ها و شاخص‌های ایجادشده شامل موارد زیر هستند:

- مدت سفر (Trip Duration)
- ساعت، روز، روز هفته و ماه شروع سفر
- شاخص آخر هفته (Weekend Indicator)
- ویژگی‌های چرخه‌ای ساعت و روز هفته
- شاخص‌های کیفیت داده
- Missingness Profile
- شاخص `payment_type_zero`

ویژگی `missing_profile` رکوردهایی را مشخص می‌کند که در فیلدهای انتخاب‌شده دارای الگوی مشخصی از مقادیر گمشده هستند.

ویژگی `payment_type_zero` نیز رکوردهایی را مشخص می‌کند که مقدار `payment_type` آن‌ها برابر صفر است.

این دو شاخص در داده‌های تولیدشده با یکدیگر اعتبارسنجی شده‌اند:

- تعداد رکوردهای دارای Missingness Profile: 945,748
- تعداد رکوردهای دارای `payment_type = 0`: 945,748
- تعداد موارد عدم تطابق: صفر

مقادیر گمشده به‌صورت خودکار خطا در نظر گرفته نمی‌شوند و بدون توجه به هدف تحلیل، به‌طور یکسان جایگزین نمی‌شوند. نحوه برخورد با آن‌ها به کاربرد تحلیلی هر ویژگی بستگی دارد.

خروجی‌های اصلی این مرحله:

```text
outputs/phase2/yellow_taxi_phase2_features.parquet
outputs/phase2/missingness_validation.csv
## مرحله دوم: Base Clustering

در این مرحله، مدل پایه خوشه‌بندی با استفاده از ویژگی‌های رفتاری و عددی سفرها اجرا می‌شود.

هدف، شناسایی گروه‌های اصلی سفرها بر اساس ویژگی‌هایی مانند مدت سفر، مسافت و هزینه است.

اسکریپت اجرا:

```bash
python src/phase2/clustering.py
```

مراحل اصلی مدل عبارت‌اند از:

- فیلتر کردن رکوردهای واجد شرایط
- آماده‌سازی و مقیاس‌بندی ویژگی‌ها
- کاهش ابعاد با Principal Component Analysis (PCA)
- اجرای الگوریتم KMeans
- ارزیابی مدل با Silhouette Score، Davies–Bouldin Index و Calinski–Harabasz Index
- تحلیل ویژگی‌های هر خوشه
- بررسی مناطق مبدأ و مقصد
- تحلیل مسیرهای پرتکرار
- ارزیابی پایداری خوشه‌بندی

در مدل پایه، ۶ مؤلفه PCA حدود 95.79 درصد از واریانس داده‌ها را توضیح می‌دهند.

راه‌حل منتخب شامل دو خوشه است و Silhouette Score آن تقریباً 0.250 است. این مقدار نشان‌دهنده جدایی محدود خوشه‌هاست و نباید به‌عنوان تفکیک کاملاً واضح گروه‌ها تفسیر شود.

### تفسیر خوشه‌های مدل پایه

**Cluster 0**

این خوشه شامل سفرهای کوتاه‌تر و کم‌هزینه‌تر است. میانگین مدت سفر، مسافت، کرایه و مبلغ کل در این گروه پایین‌تر است.

**Cluster 1**

این خوشه شامل سفرهای طولانی‌تر و پرهزینه‌تر است. میانگین مدت سفر، مسافت، کرایه و مبلغ کل در این گروه بیشتر است.

بنابراین، در مدل پایه، Cluster 0 نمایانگر سفرهای کوتاه‌تر و Cluster 1 نمایانگر سفرهای طولانی‌تر است.

## مرحله سوم: Spatial Clustering

در این مرحله، مدل خوشه‌بندی توسعه‌یافته مکانی به‌صورت مستقل از مدل پایه اجرا می‌شود.

هدف این مدل، بررسی نقش اطلاعات جغرافیایی در شناسایی الگوهای سفر و ارزیابی تفاوت نتایج مدل مکانی با مدل پایه است.

اسکریپت اجرا:

```bash
python src/phase2/clustering_spatial.py
```

در این مدل، اطلاعات مکانی مربوط به مناطق مبدأ و مقصد سفر به مجموعه ویژگی‌ها اضافه می‌شوند. اطلاعات مربوط به Borough مناطق مبدأ و مقصد با استفاده از Taxi Zone Lookup Table استخراج شده و به کمک One-Hot Encoding به ویژگی‌های عددی تبدیل می‌شوند.

مراحل اصلی مدل عبارت‌اند از:

- بارگذاری داده‌های مهندسی ویژگی‌شده
- اتصال اطلاعات جغرافیایی به مناطق مبدأ و مقصد
- ایجاد ویژگی‌های مکانی
- آماده‌سازی و مقیاس‌بندی ویژگی‌ها
- کاهش ابعاد با PCA
- اجرای KMeans
- ارزیابی مدل با شاخص‌های خوشه‌بندی
- تحلیل ویژگی‌های هر خوشه
- تحلیل مناطق مبدأ و مقصد و مسیرهای پرتکرار
- بررسی پایداری خوشه‌بندی

در مدل مکانی، ۲۳ ویژگی شامل ۱۴ ویژگی مکانی مورد استفاده قرار گرفته‌اند. تعداد ۱۷ مؤلفه PCA حدود 96.18 درصد از واریانس داده‌ها را توضیح می‌دهند.

راه‌حل منتخب شامل دو خوشه است و Silhouette Score آن تقریباً 0.260 است.

### تفسیر خوشه‌های مدل مکانی

**Cluster 0**

این خوشه شامل سفرهای کوتاه‌تر و کم‌هزینه‌تر است. میانگین مدت سفر، مسافت، کرایه و مبلغ کل در این گروه پایین‌تر است.

**Cluster 1**

این خوشه شامل سفرهای طولانی‌تر و پرهزینه‌تر است. میانگین مدت سفر، مسافت، کرایه و مبلغ کل در این گروه بیشتر است.

بنابراین، در مدل مکانی، Cluster 0 نمایانگر سفرهای کوتاه‌تر و Cluster 1 نمایانگر سفرهای طولانی‌تر است.

**نکته مهم:** شماره خوشه‌ها در دو مدل پایه و مکانی مستقل از یکدیگر هستند. بنابراین، تفسیر Cluster 0 و Cluster 1 باید با استفاده از جدول آماری همان مدل انجام شود. صرفاً یکسان بودن شماره خوشه به معنای یکسان بودن الگوی رفتاری آن نیست.

خروجی‌های مدل مکانی در مسیرهای زیر ذخیره می‌شوند:

```text
outputs/phase2/spatial_clustering/
outputs/figures/spatial_clustering/
```

## مرحله چهارم: Anomaly Detection

در این مرحله، از الگوریتم Isolation Forest برای شناسایی سفرهایی استفاده می‌شود که از نظر آماری با الگوهای معمول تفاوت دارند.

اسکریپت اجرا:

```bash
python src/phase2/anomaly_detection.py
```

مدل با استفاده از نمونه‌ای شامل ۱۵۰ هزار مشاهده اجرا شده است.

هشت ویژگی مورد استفاده در مدل عبارت‌اند از:

1. Log Duration
2. Log Distance
3. Log Fare
4. Log Total Amount
5. Log Tip Amount
6. Log Average Speed
7. Pickup Hour Sin
8. Pickup Hour Cos

پارامترهای اصلی مدل:

- تعداد نمونه: 150,000
- تعداد درخت‌ها: 200
- Contamination: 0.02
- Random State: 42

### نتایج تشخیص ناهنجاری

- تعداد کل مشاهدات: 150,000
- مشاهدات عادی: 147,000
- مشاهدات شناسایی‌شده به‌عنوان ناهنجاری: 3,000
- سهم ناهنجاری‌ها: 2 درصد

تحلیل تکمیلی شامل بررسی ویژگی‌های سفرهای ناهنجار، توزیع زمانی آن‌ها و الگوهای جغرافیایی مناطق مبدأ و مقصد است. همچنین ارتباط سفرهای ناهنجار با مناطق فرودگاهی بررسی می‌شود.

**توجه:** شناسایی یک سفر به‌عنوان ناهنجاری آماری، به معنای اثبات تقلب، خطای ثبت یا نامعتبر بودن آن سفر نیست. سفرهای فرودگاهی و سایر الگوهای مشروع سفر نیز ممکن است به دلیل مسافت، مدت یا هزینه متفاوت، به‌عنوان ناهنجاری شناسایی شوند.

---

## اجرای کامل فاز دوم

برای بازتولید نتایج، اسکریپت‌ها باید از مسیر اصلی پروژه و به ترتیب زیر اجرا شوند:

**مرحله اول — مهندسی ویژگی‌ها**

```bash
python src/phase2/feature_engineering.py
```

**مرحله دوم — خوشه‌بندی پایه**

```bash
python src/phase2/clustering.py
```

**مرحله سوم — خوشه‌بندی مکانی**

```bash
python src/phase2/clustering_spatial.py
```

**مرحله چهارم — تشخیص ناهنجاری**

```bash
python src/phase2/anomaly_detection.py
```

اجرای مرحله Feature Engineering پیش از مدل‌های خوشه‌بندی و تشخیص ناهنجاری ضروری است؛ زیرا این مدل‌ها از داده‌های تولیدشده در مرحله اول استفاده می‌کنند.

همچنین، برای اجرای مدل مکانی، فایل `taxi_zone_lookup.csv` باید در مسیر زیر موجود باشد:

```text
data/external/taxi_zone_lookup.csv
```

---

## خروجی‌های پروژه

خروجی‌های پروژه در پوشه‌های زیر سازمان‌دهی شده‌اند:

- `outputs/figures/` — نمودارهای فاز اول و دوم
- `outputs/tables/` — جداول آماری و تحلیلی
- `outputs/reports/` — گزارش‌های پروژه
- `outputs/phase2/` — داده‌های مهندسی ویژگی، نتایج مدل پایه و خروجی‌های تشخیص ناهنجاری
- `outputs/phase2/spatial_clustering/` — جداول و داده‌های خروجی مدل مکانی
- `outputs/figures/spatial_clustering/` — نمودارهای مدل مکانی

### خروجی‌های مهم مدل پایه

- `clustering_model_selection.csv`
- `cluster_profile_summary.csv`
- `clustered_trip_sample.parquet`
- `clustering_stability_summary.csv`
- `clustering_ari_stability.csv`
- `cluster_pickup_zone_summary.csv`
- `cluster_dropoff_zone_summary.csv`
- `cluster_route_summary.csv`

### خروجی‌های مهم مدل مکانی

در مسیر `outputs/phase2/spatial_clustering/`:

- `clustering_model_selection.csv`
- `cluster_profile_summary.csv`
- `clustered_trip_sample.parquet`
- `clustering_stability_summary.csv`
- `clustering_ari_stability.csv`
- `cluster_pickup_zone_summary.csv`
- `cluster_dropoff_zone_summary.csv`
- `cluster_route_summary.csv`

### خروجی‌های تشخیص ناهنجاری

- `anomaly_profile_summary.csv`
- `anomaly_trip_sample.parquet`
- `top_1000_anomalies.csv`
- `anomaly_pickup_zone_summary.csv`
- `anomaly_dropoff_zone_summary.csv`
- `anomaly_airport_summary.csv`
- `anomaly_hourly_summary.csv`

### نمودارهای مهم

نمودارهای فاز دوم شامل موارد زیر هستند:

- `phase2_pca_variance.png`
- `phase2_pca_clusters_2d.png`
- `phase2_cluster_sizes.png`
- `phase2_anomaly_score_distribution.png`
- `phase2_anomaly_duration_distance.png`
- `phase2_anomaly_top_pickup_zones.png`
- `phase2_anomaly_top_dropoff_zones.png`
- `phase2_anomaly_rate_by_hour.png`

نمودارهای مدل مکانی در پوشه `outputs/figures/spatial_clustering/` ذخیره می‌شوند.

### گزارش فاز دوم

گزارش تحلیلی فاز دوم در مسیر زیر قرار دارد:

```text
outputs/reports/phase_2_report.md
```

نسخه PDF گزارش نیز در همین پوشه قرار می‌گیرد.

---

## قابلیت بازتولید نتایج

برای بازتولید نتایج پروژه:

- وابستگی‌های مورد نیاز از طریق `requirements.txt` نصب شوند.
- داده‌های خام و فایل‌های جغرافیایی در مسیرهای مورد انتظار قرار گیرند.
- اسکریپت‌ها از مسیر اصلی پروژه اجرا شوند.
- ترتیب اجرای چهار مرحله فاز دوم رعایت شود.
- مقادیر تصادفی تعریف‌شده در اسکریپت‌ها تغییر نکنند، مگر آنکه هدف بررسی پایداری مدل باشد.
- نتایج مدل پایه و مدل مکانی با جداول خروجی مستقل خودشان تفسیر شوند.

---

## محدودیت‌های تحلیل

- تحلیل حاضر تنها داده‌های ماه مارس ۲۰۲۶ را پوشش می‌دهد.
- نتایج به کیفیت و کامل بودن داده‌های اولیه وابسته هستند.
- نتایج خوشه‌بندی به انتخاب ویژگی‌ها، روش پیش‌پردازش و نمونه‌گیری وابسته‌اند.
- Silhouette Score حدود 0.250 در مدل پایه و 0.260 در مدل مکانی نشان‌دهنده جدایی محدود خوشه‌ها است.
- مدل پایه و مدل مکانی از مجموعه ویژگی‌های متفاوت استفاده می‌کنند و نتایج آن‌ها الزاماً یکسان نیست.
- نتایج تشخیص ناهنجاری به پارامترهای مدل و مقدار Contamination وابسته‌اند.
- ناهنجاری آماری به‌تنهایی نشان‌دهنده تقلب یا خطای داده نیست.
- الگوهای جغرافیایی باید با در نظر گرفتن ساختار تقاضای سفر و سفرهای فرودگاهی نیویورک تفسیر شوند.

---

## فاز سوم — پیش‌بینی تقاضای روزانه (ژانویه تا آوریل ۲۰۲۶)

این فاز از چهار فایل ماهانه Yellow Taxi Parquet که توسط نویسنده پروژه فراهم شده‌اند، شمار روزانه سفرها را بر اساس `tpep_pickup_datetime` استخراج می‌کند. فایل تجمیعی ۱۲۰ تاریخ متوالی از ۲۰۲۶-۰۱-۰۱ تا ۲۰۲۶-۰۴-۳۰ را در بر می‌گیرد. پنج تاریخ خارج از بازه از خروجی اولیه کنار گذاشته شدند.

خلاصه شمار سفرهای بازسازی‌شده:

| ماه | روز | سفر |
|---|---:|---:|
| ژانویه | ۳۱ | 3,724,894 |
| فوریه | ۲۸ | 3,399,866 |
| مارس | ۳۱ | 3,952,443 |
| آوریل | ۳۰ | 3,831,230 |
| **مجموع** | **۱۲۰** | **14,908,433** |

دو مقدار روزانه به‌طور غیرمعمول پایین‌اند (۲۵ ژانویه: 44,858 و ۲۳ فوریه: 26,039) و علت آن‌ها با تجمیع روزانه به‌تنهایی مشخص نمی‌شود؛ پیش از تفسیر باید در برابر رکوردهای منبع بررسی شوند.

تقسیم زمانی: آموزش ۱۵ ژانویه تا ۲۸ فوریه؛ اعتبارسنجی ۱ تا ۳۱ مارس؛ آزمون قفل‌شده ۱ تا ۳۰ آوریل. پیش‌بینی‌ها یک‌گام‌به‌جلو هستند. در آزمون آوریل، Seasonal Naive (7 days) با MAE برابر 7,750.50 اندکی بهتر از Random Forest با MAE برابر 7,859.92 عمل کرد؛ بنابراین مدل پیچیده‌تر برتری روشنی نسبت به baseline ندارد.

برای اجرا:

```bash
python -m pip install pandas numpy scikit-learn
python src/phase3/build_daily_series.py  # requires monthly Parquet files in data/raw/
python src/phase3/forecasting.py
```

گزارش و خروجی‌ها در `outputs/reports/phase_3_report.md` و `outputs/phase3/` قرار دارند. فایل‌های Parquet خام به مخزن اضافه نمی‌شوند؛ راهنمای دریافت و مسیر ذخیره‌سازی داده‌ها را در مستندات پروژه ببینید.

## نسخه‌ها و نقاط عطف پروژه

نقاط عطف فازها در تاریخچه Git و برچسب‌های نسخه ثبت می‌شوند. برای وضعیت واقعی tagها، صفحه Tags مخزن را بررسی کنید.

---

## مجوز و ارجاع به منبع داده

داده‌های اولیه توسط NYC Taxi & Limousine Commission (TLC) ارائه شده‌اند. هنگام استفاده یا انتشار مجدد داده‌ها، شرایط استفاده و الزامات ارجاع به منبع رسمی TLC باید رعایت شوند.

# Phase 3 — Predictive Modeling and Experimental Design (January–April 2026)

Phase 3 extends daily citywide Yellow Taxi pickup-demand forecasting to **120 consecutive daily observations** (January 1–April 30, 2026).

- **Training:** January 15–February 28 (45 supervised dates; first 14 days initialize lag features).
- **Validation:** March 1–31 (31 dates), used for Random Forest hyperparameter selection.
- **Locked test:** April 1–30 (30 dates).
- **Forecast horizon:** one-step-ahead; prior observed daily counts are available for lag features.
- **Models:** previous-day naive, 7-day seasonal naive, Ridge regression, and Random Forest.
- **Metrics:** MAE, RMSE, and R².

April test results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| 7-day seasonal naive | 7,750.50 | 9,221.05 | 0.560 |
| Random Forest | 7,860.17 | 10,137.50 | 0.469 |
| Ridge | 10,522.22 | 13,113.60 | 0.111 |
| Previous-day naive | 11,697.40 | 14,871.08 | -0.143 |

The seasonal-naive baseline slightly outperformed Random Forest on April MAE. The ensemble therefore does not demonstrate a clear gain over the strongest simple baseline. The report also documents temporal shift, weekday/weekend results, exploratory uncertainty, and limitations.

Run from the repository root:

```bash
python -m pip install pandas numpy scikit-learn
python src/phase3/forecasting.py
```

Main Phase 3 artifacts:
- `src/phase3/forecasting.py`
- `configs/phase3_config.json`
- `outputs/tables/daily_demand_2026_jan_apr.csv`
- `outputs/reports/phase_3_report.md`
- `outputs/phase3/test_benchmark.csv`
- `outputs/phase3/test_predictions.csv`
- `outputs/phase3/validation_hyperparameter_search.csv`
- `outputs/phase3/monthly_data_audit.csv`
- `outputs/phase3/subgroup_evaluation.csv`
- `outputs/phase3/temporal_shift_summary.csv`
- `outputs/phase3/test_uncertainty.csv`

**Limitations:** four months and one held-out test month are not sufficient to establish annual seasonality or long-term generalization. The forecasts are one-step-ahead citywide daily totals, not zone-level or multi-day-ahead predictions. Raw Parquet source files are not committed; the compact daily aggregation is included.

## GitHub milestones

- `phase-1` — data audit and exploratory analysis
- `phase-2` — feature engineering, clustering, and anomaly detection
- `phase-3` — January–April daily demand forecasting


# فاز چهارم — تفسیرپذیری و تحلیل زمانی

فاز چهارم از پیش‌بینی «صرفاً دارای عملکرد» به تفسیر، تحلیل حساسیت و کاربرد تصمیمی می‌پردازد. تنظیم و ارزیابی حساسیت فقط با آموزش ژانویه–فوریه و اعتبارسنجی مارس انجام می‌شود؛ آوریل به‌عنوان آزمون قفل‌شده برای تحلیل زیرگروه و خطا حفظ شده است.

اجرا:

```bash
python src/phase4/advanced_analysis.py
```

خروجی‌ها در `outputs/phase4/` و نمودارها در `outputs/figures/phase4/` هستند. گزارش کامل: `outputs/reports/phase_4_report.md`. پیکربندی: `configs/phase4_config.json` و دفترچه: `notebooks/phase4_advanced_analysis.ipynb`.

یافته اصلی: در آوریل، MAE baseline فصلی هفت‌روزه 7,750.50 و MAE جنگل تصادفی 7,859.92 سفر/روز است؛ بنابراین برای هزینه خطای متقارن، baseline ساده انتخاب citywide باقی می‌ماند. مقایسه زیرگروه‌ها، permutation importance، ablation ویژگی و پنجره‌های دو روز کم‌شمارش علامت‌گذاری‌شده نیز در گزارش آمده‌اند. این یافته‌ها توصیفی و پیش‌بینانه‌اند و ادعای علیت نمی‌کنند.
