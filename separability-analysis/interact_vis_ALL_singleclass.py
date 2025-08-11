import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from scipy import signal
import seaborn as sns
import scipy.interpolate as interp
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
import mplcursors
from sklearn.manifold import TSNE
from mpl_toolkits.mplot3d import Axes3D
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import argparse

parser = argparse.ArgumentParser(description="Wybór metody wizualizacji.")
parser.add_argument("-tsne", action="store_true")
parser.add_argument("-pca", action="store_true")
parser.add_argument("-lda", action="store_true")
parser.add_argument("-class_id", type=str, help="Numer klasy do wizualizacji (001-022)")
args = parser.parse_args()

def find_csv_files(directory, class_id):
    csv_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.csv') and str(class_id) in file:
                csv_files.append(os.path.join(root, file))
    return csv_files

def interpolate_data(df, desired_samples):
    resampled_df = pd.DataFrame()
    for column in df.columns:
        original_data = df[column].dropna().values  # Pobranie danych i usunięcie NaN
        original_indices = np.arange(len(original_data))  # Oryginalne indeksy rzeczywiste
        desired_indices = np.linspace(0, len(original_data) - 1, desired_samples)  # Nowa siatka próbek
        
        interpolator = interp.interp1d(original_indices, original_data, kind='linear')  # Tworzenie interpolatora
        resampled_data = interpolator(desired_indices)  # Interpolacja danych
        
        resampled_df[column] = resampled_data
    return resampled_df

# Docelowa liczba próbek po interpolacji
desired_samples = 60
# Listy do przechowywania danych i etykiet
data_list = []
labels = []
dofs_mean = []

folder_path = 'C:\\Users\\jezna\\Desktop\\mgr\\ruchy-poprawne\\train-data-classes'
#folder_path = 'C:\\Users\\jezna\\Desktop\\mgr\\ruchy-poprawne\\test-data-classes'
all_files = find_csv_files(folder_path, args.class_id)

print(args.class_id)

for file in all_files:
    df = pd.read_csv(file)
    
    dofs = df[['DOF1', 'DOF2', 'DOF3', 'DOF4', 'DOF5']]
    dofs_mean.append(dofs.shape[0])
    resampled_dofs = interpolate_data(dofs, desired_samples)
    
    label = df['Label'].values[0]
    
    data_list.append(resampled_dofs)
    labels.append(label)

X = np.array(data_list)
y = np.array(labels)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

data_reshaped = X.reshape(X.shape[0], -1, order='F')

#Standaryzacja
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_reshaped)

if args.tsne:
    perplexity = 5

    # t-SNE 2D
    fig1 = plt.figure(figsize=(8,6))
    tsne2 = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    data_tsne2 = tsne2.fit_transform(data_scaled)

    sc = sns.scatterplot(x=data_tsne2[:, 0], y=data_tsne2[:, 1], hue=y_encoded, palette="viridis", alpha=0.6, legend=False)
    plt.title(f"t-SNE - projekcja na 2D (perplexity={perplexity})")
    plt.xlabel("t-SNE1")
    plt.ylabel("t-SNE2")
    cursor = mplcursors.cursor(sc.collections, hover=True)
    cursor.connect("add", lambda sel: sel.annotation.set_text(f"Klasa: {y_encoded[sel.index]}"))

    plt.show(block=False)


    # t-SNE 3D
    fig2 = plt.figure(figsize=(8,6))
    ax = fig2.add_subplot(111, projection='3d')
    tsne3 = TSNE(n_components=3, perplexity=perplexity, random_state=42)
    data_tsne3 = tsne3.fit_transform(data_scaled)

    sc = ax.scatter(data_tsne3[:, 0], data_tsne3[:, 1], data_tsne3[:, 2], c=y_encoded, cmap="viridis", alpha=0.6)
    cbar = plt.colorbar(sc, pad=0.1)
    cbar.set_label("Klasy")
    ax.set_xlabel("t-SNE1")
    ax.set_ylabel("t-SNE2")
    ax.set_zlabel("t-SNE3")
    plt.title(f"t-SNE - projekcja na 3D (perplexity={perplexity})")
    cursor = mplcursors.cursor(sc, hover=True)
    cursor.connect("add", lambda sel: sel.annotation.set_text(f"Klasa: {y_encoded[sel.index]}"))

    plt.show()

elif args.pca:
    pca_2d = PCA(n_components=2)
    data_pca_2d = pca_2d.fit_transform(data_scaled)

    pca_3d = PCA(n_components=3)
    data_pca_3d = pca_3d.fit_transform(data_scaled)

    # Wizka 2D
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    sc1 = sns.scatterplot(x=data_pca_2d[:, 0], y=data_pca_2d[:, 1], hue=y_encoded, palette="viridis", alpha=0.6, legend=False, ax=ax1)
    ax1.set_title("PCA - projekcja na 2D")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    cursor1 = mplcursors.cursor(sc1.collections, hover=True)
    cursor1.connect("add", lambda sel: sel.annotation.set_text(f"Klasa: {y_encoded[sel.index]}"))
    print(pca_2d.explained_variance_ratio_)

    # Wizka 3D
    fig2 = plt.figure(figsize=(8, 6))
    ax2 = fig2.add_subplot(111, projection='3d')
    sc2 = ax2.scatter(data_pca_3d[:, 0], data_pca_3d[:, 1], data_pca_3d[:, 2], c=y_encoded, cmap="viridis", alpha=0.6)
    cbar = plt.colorbar(sc2, pad=0.1)
    cbar.set_label("Klasy")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")
    ax2.set_title("PCA - projekcja na 3D")
    cursor2 = mplcursors.cursor(sc2, hover=True)
    cursor2.connect("add", lambda sel: sel.annotation.set_text(f"Klasa: {y_encoded[sel.index]}"))
    print(pca_3d.explained_variance_ratio_)

    plt.show()

elif args.lda:
    lda2 = LinearDiscriminantAnalysis(n_components=2)
    data_lda2 = lda2.fit_transform(data_scaled, y_encoded)

    lda3 = LinearDiscriminantAnalysis(n_components=3)
    data_lda3 = lda3.fit_transform(data_scaled, y_encoded)

    # Wizka 2D
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    sc1 = sns.scatterplot(x=data_lda2[:, 0], y=data_lda2[:, 1], hue=y_encoded, palette="viridis", alpha=0.6, legend=False, ax=ax1)
    ax1.set_title("LDA - projekcja na 2D")
    ax1.set_xlabel("LD1")
    ax1.set_ylabel("LD2")
    cursor1 = mplcursors.cursor(sc1.collections, hover=True)
    cursor1.connect("add", lambda sel: sel.annotation.set_text(f"Klasa: {y_encoded[sel.index]}"))
    print(lda2.explained_variance_ratio_)

    # Wizka 3D
    fig2 = plt.figure(figsize=(8, 6))
    ax2 = fig2.add_subplot(111, projection='3d')
    sc2 = ax2.scatter(data_lda3[:, 0], data_lda3[:, 1], data_lda3[:, 2], c=y_encoded, cmap="viridis", alpha=0.6)
    cbar = plt.colorbar(sc2, pad=0.1)
    cbar.set_label("Klasy")
    ax2.set_xlabel("LD1")
    ax2.set_ylabel("LD2")
    ax2.set_zlabel("LD3")
    ax2.set_title("LDA - projekcja na 3D")
    cursor2 = mplcursors.cursor(sc2, hover=True)
    cursor2.connect("add", lambda sel: sel.annotation.set_text(f"Klasa: {y_encoded[sel.index]}"))
    print(lda3.explained_variance_ratio_)

    plt.show()

else:
    print("Musisz wybrać jedną z flag: -tsne, -pca, -lda")