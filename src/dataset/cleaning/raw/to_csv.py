import csv
import json

INPUT_FILE = "laptop_olx_raw.json"
OUTPUT_FILE = "laptop_olx_raw.csv"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

if not data:
    raise SystemExit("Data JSON kosong.")

# Ambil semua kolom dari objek pertama
fieldnames = list(data[0].keys())

# encoding='utf-8-sig' biar rapi saat dibuka di Excel
with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(data)

print(f"Selesai! {len(data)} baris disimpan ke {OUTPUT_FILE}")