import os
import shutil
from glob import glob

folder_path = f"C:\\Users\\jezna\\Desktop\\mgr\\ruchy-poprawne-bez-gender-related-full-rec\\test-data-classes\\017"

scalone_folder = os.path.join(folder_path, "scalone_powtorzenia")

# 1. Usuń wszystkie .csv z folderu głównego (ale nie z podfolderów)
csv_files = glob(os.path.join(folder_path, "*.csv"))
for file_path in csv_files:
    os.remove(file_path)
    print(f"🗑️ Usunięto: {file_path}")

# 2. Przenieś wszystkie .csv z scalone_powtorzenia do folderu głównego
scalone_csvs = glob(os.path.join(scalone_folder, "*.csv"))
for src_file in scalone_csvs:
    dst_file = os.path.join(folder_path, os.path.basename(src_file))
    shutil.move(src_file, dst_file)
    print(f"📁 Przeniesiono: {src_file} → {dst_file}")

# 3. Usuń pusty folder scalone_powtorzenia
if os.path.isdir(scalone_folder) and not os.listdir(scalone_folder):
    os.rmdir(scalone_folder)
    print(f"🧹 Usunięto pusty folder: {scalone_folder}")
else:
    print(f"⚠️ Folder {scalone_folder} nie jest pusty lub nie istnieje.")
