import pandas as pd

PATH = "data/raw/ptb-xl/ptbxl_database.csv"

df = pd.read_csv(PATH)

reports = df["report"].fillna("").astype(str).str.strip()

nonempty = reports[reports != ""]
empty_count = int((reports == "").sum())

print("===== REPORT COVERAGE =====")
print("Total records:", len(df))
print("Non-empty reports:", len(nonempty))
print("Empty reports:", empty_count)
print("Coverage:", round(len(nonempty) / len(df) * 100, 2), "%")

print("\n===== REPORT LENGTH =====")
lengths = nonempty.str.len()
print(lengths.describe(percentiles=[0.25, 0.5, 0.75, 0.9]))

print("\n===== REPORT EXAMPLES =====")
for i, report in enumerate(nonempty.head(15), 1):
    print(f"{i}. {report}")

print("\n===== REPORT COVERAGE BY FOLD =====")
df["report_nonempty"] = reports != ""

print(
    df.groupby("strat_fold")["report_nonempty"]
      .agg(["count", "sum", "mean"])
      .to_string()
)

print("\n===== REPORT LANGUAGE / CONTENT REVIEW =====")
print("Inspect the examples above for German, English, or other languages.")
