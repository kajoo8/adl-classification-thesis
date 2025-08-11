import os
import pandas as pd
from glob import glob
from collections import defaultdict

folder_path = f"C:\\Users\\jezna\\Desktop\\mgr\\ruchy-poprawne-bez-gender-related-full-rec\\test-data-classes\\017"
csv_files = glob(os.path.join(folder_path, "*.csv"))

# Grupowanie wg (osoba, powtórzenie, typ): np. ('001', '00', 'NO')
grouped = defaultdict(list)

for file in csv_files:
    basename = os.path.basename(file)
    parts = basename.replace(".csv", "").split("-")  # ['001', '01', '00', 'NO']
    if len(parts) != 4:
        continue
    osoba, segment, powt, typ = parts
    grouped[(osoba, powt, typ)].append(file)

# Folder wyjściowy
output_folder = os.path.join(folder_path, "scalone_powtorzenia")
os.makedirs(output_folder, exist_ok=True)

# Łączenie danych
for (osoba, powt, typ), files in grouped.items():
    files = sorted(files)  # np. 001-01-00-NO.csv, 001-02-00-NO.csv, 001-03-00-NO.csv

    dfs = [pd.read_csv(f) for f in files]
    full_df = pd.concat(dfs, ignore_index=True)

    # Nazwa pliku wynikowego: 001-00-NO.csv
    output_file = os.path.join(output_folder, f"{osoba}-{powt}-{typ}.csv")
    full_df.to_csv(output_file, index=False)
    print(f"✔️ Zapisano: {output_file}")
