"""Download the IBM Telco Customer Churn CSV into data/."""
from pathlib import Path
from urllib.request import urlretrieve

URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/IBM/Customer-Churn-Prediction/master/data/Telco-Customer-Churn.csv",
]
destination = Path("data/Telco-Customer-Churn.csv")
destination.parent.mkdir(parents=True, exist_ok=True)
for url in URLS:
    try:
        print(f"Trying {url}")
        urlretrieve(url, destination)
        if destination.stat().st_size > 10_000:
            print(f"Downloaded dataset to {destination}")
            break
    except Exception as exc:
        print(f"Download failed: {exc}")
else:
    raise SystemExit(
        "Could not download automatically. Obtain the IBM Telco Customer Churn CSV "
        "and save it as data/Telco-Customer-Churn.csv. See README.md."
    )
