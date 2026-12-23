import csv

path = "12sl_features.csv"
opfile= "12sl_features_output.csv"

x = open(opfile, "w", encoding="utf-8-sig", newline="")
with open(path, encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print("Total records:", len(rows))
print("\nTotal columns:", len(reader.fieldnames))

print("\nAll column names:")
for i, col in enumerate(reader.fieldnames, 1):
    print(f"{i:3}. {col}")
    x.writelines(str(i) + ". " + str(col) + "\n")

    
print("\nFirst record:")
for key, value in rows[0].items():
    print(f"{key:30} = {value}")
    x.writelines(str(key) + " = " + str(value) + "\n")

x.close()



