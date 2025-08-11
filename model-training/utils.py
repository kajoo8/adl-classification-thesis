import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from scipy import signal
import seaborn as sns
import scipy.interpolate as interp
from keras.models import Sequential
from keras.layers import *
from keras.optimizers import Adam, Adagrad
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical, pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint, Callback
import tensorflow as tf
import joblib
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold
from tensorflow.keras.metrics import SparseTopKCategoricalAccuracy
from sklearn.metrics import f1_score, accuracy_score, top_k_accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.preprocessing.sequence import pad_sequences
from scipy.stats import iqr, skew, kurtosis, entropy
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import mlflow, mlflow.sklearn

# GLOBAL VARIABLES FOR TRAINING PURPOSES
DESIRED_SAMPLES = 120
N_EPOCHS = 30
BATCHSIZE = 16

def find_csv_files(directory):
    csv_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(os.path.join(root, file))
    return csv_files

def find_NO_csv_files(directory):
    csv_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.csv') and 'NO' in file:
                csv_files.append(os.path.join(root, file))
    return csv_files

def find_TO_csv_files(directory):
    csv_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.csv') and 'TO' in file:
                csv_files.append(os.path.join(root, file))
    return csv_files

def interpolate_data(df, DESIRED_SAMPLES):
    resampled_df = pd.DataFrame()
    for column in df.columns:
        original_data = df[column].dropna().values  # Pobranie danych i usunięcie NaN
        original_indices = np.arange(len(original_data))  # Oryginalne indeksy rzeczywiste
        desired_indices = np.linspace(0, len(original_data) - 1, DESIRED_SAMPLES)  # Nowa siatka próbek
        
        interpolator = interp.interp1d(original_indices, original_data, kind='linear')  # Tworzenie interpolatora
        resampled_data = interpolator(desired_indices)  # Interpolacja danych
        
        resampled_df[column] = resampled_data
    return resampled_df

def normalize_columns(X_train, X_test, X_val=None):
    num_features = X_train.shape[-1]
    scalers = {}

    X_train_normalized = np.empty_like(X_train, dtype=np.float32)
    X_test_normalized = np.empty_like(X_test, dtype=np.float32)
    X_val_normalized = None

    if X_val is not None:
        X_val_normalized = np.empty_like(X_val, dtype=np.float32)
    
    for i in range(num_features):
        # Stworzenie instancji MinMaxScaler dla każdej kolumny, w przedziale -1,1
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scalers[i] = scaler
        
        X_train_col = X_train[:, :, i].reshape(-1, 1)
        X_train_normalized_col = scaler.fit_transform(X_train_col)
        X_train_normalized[:, :, i] = X_train_normalized_col.reshape(X_train.shape[0], -1)
        
        X_test_col = X_test[:, :, i].reshape(-1, 1)
        X_test_normalized_col = scaler.transform(X_test_col)
        X_test_normalized[:, :, i] = X_test_normalized_col.reshape(X_test.shape[0], -1)

        if X_val is not None:
            X_val_col = X_val[:, :, i].reshape(-1, 1)
            X_val_normalized_col = scaler.transform(X_val_col)
            X_val_normalized[:, :, i] = X_val_normalized_col.reshape(X_val.shape[0], -1)

    joblib.dump(scalers, 'scalers.pkl')

    if X_val is not None:
        return X_train_normalized, X_test_normalized, X_val_normalized, scalers
    else:
        return X_train_normalized, X_test_normalized, scalers

#========================================NOWOŚĆ========================================#
def normalize_per_sample(X_train, X_test, X_val=None):
    def normalize_single_sample(sample):
        """
        Funkcja do normalizacji pojedynczej próbki (poziom próbki).
        Normalizuje każdy wymiar (cechę) osobno.
        
        Args:
            sample (numpy array): Próbka, shape = (czas, cechy)
        
        Returns:
            numpy array: Znormalizowana próbka, shape = (czas, cechy)
        """
        # Inicjalizacja MinMaxScaler dla każdego dofa
        n_features = sample.shape[1]
        normalized_sample = np.empty_like(sample, dtype=np.float32)

        # Normalizacja każdego z dofów
        for i in range(n_features):
            scaler = MinMaxScaler(feature_range=(-1, 1))
            normalized_sample[:, i] = scaler.fit_transform(sample[:, i].reshape(-1, 1)).flatten()

        return normalized_sample

    X_train_norm = np.array([normalize_single_sample(sample) for sample in X_train], dtype=np.float32)
    X_test_norm = np.array([normalize_single_sample(sample) for sample in X_test], dtype=np.float32)

    X_val_norm = None
    if X_val is not None:
        X_val_norm = np.array([normalize_single_sample(sample) for sample in X_val], dtype=np.float32)

    return (X_train_norm, X_test_norm, X_val_norm) if X_val is not None else (X_train_norm, X_test_norm)

'''
Funkcja do transformacji nowych danych do modelu, najpierw jednak należy je zinterpolować wedle funkcji interpolate_data
'''
def transform_new_data(new_data, scalers):
    num_samples, num_time_steps, num_features = new_data.shape
    new_data_normalized = np.empty_like(new_data, dtype=np.float32)
    
    for i in range(num_features):
        # Pobierz odpowiedni scaler dla kolumny
        scaler = scalers[i]

        new_data_col = new_data[:, :, i].reshape(-1, 1)
        new_data_normalized_col = scaler.transform(new_data_col)
        new_data_normalized[:, :, i] = new_data_normalized_col.reshape(new_data.shape[0], -1)
    
    return new_data_normalized

def augment_time_series(data):
    """
    Augmentacja szeregu czasowego (N, 5) przez dodanie offsetu i przesunięcie w czasie.
    """
    assert data.shape[1] == 5, "Oczekiwano 5 cech (DOFów)"

    N = data.shape[0]

    # 1. Offset per DOF (uniform)
    offset = np.random.uniform(-0.1, 0.1, size=(1, 5))
    data_augmented = data + offset  # broadcasting

    # 2. Jittering (noise per punkt)
    jitter = np.random.normal(loc=0.0, scale=0.03, size=data.shape)
    data_augmented += jitter

    # Przesunięcie czasowe
    shift = np.random.randint(-12, 13)
    if shift > 0:
        data_augmented = np.pad(data_augmented, ((shift, 0), (0, 0)), mode='edge')[:N]
    elif shift < 0:
        data_augmented = np.pad(data_augmented, ((0, -shift), (0, 0)), mode='edge')[-N:]

    data_augmented = np.clip(data_augmented, -1, 1)

    return data_augmented

def data_generator(X, y, batch_size):
    num_samples = len(X)
    while True:
        # Losowe mieszanie danych
        indices = np.random.permutation(num_samples)
        X = X[indices]
        y = y[indices]
        
        for offset in range(0, num_samples, batch_size):
            batch_X = X[offset:offset + batch_size]
            batch_y = y[offset:offset + batch_size]
            
            # Augmentacja danych
            augmented_batch_X = np.array([augment_time_series(sample) for sample in batch_X])
            
            yield augmented_batch_X, batch_y

def data_generator_with_features(X_signal, X_features, y, batch_size):
    num_samples = len(X_signal)
    while True:
        # Losowe mieszanie danych
        indices = np.random.permutation(num_samples)
        X_signal = X_signal[indices]
        X_features = X_features[indices]
        y = y[indices]
        
        for offset in range(0, num_samples, batch_size):
            batch_X_signal = X_signal[offset:offset + batch_size]
            batch_X_features = X_features[offset:offset + batch_size]
            batch_y = y[offset:offset + batch_size]
            
            # Augmentacja danych
            augmented_batch_X_signal = np.array([augment_time_series(sample) for sample in batch_X_signal])
            
            yield {'signal_input': augmented_batch_X_signal, 'feature_input': batch_X_features}, batch_y

def prepare_data_for_training(all_files):
    '''
    all_files to wynik funkcji find_csv_files lub find_NO_csv_files lub find_TO_csv_files
    '''
    for file in all_files:
        df = pd.read_csv(file)
        
        dofs = df[['DOF1', 'DOF2', 'DOF3', 'DOF4', 'DOF5']]
        
        resampled_dofs = interpolate_data(dofs, DESIRED_SAMPLES)
        
        label = df['Label'].values[0]
        
        # Dodaj dane i etykiety do listy
        data_list.append(resampled_dofs)
        labels.append(label)

    X = np.array(data_list)
    y = np.array(labels)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    return X, y, y_encoded

class MacroF1Callback(Callback):
    def __init__(self, x_val_signal, y_val, x_val_features=None):
        super().__init__()
        self.x_val_signal = x_val_signal
        self.x_val_features = x_val_features
        self.y_val = y_val

    def on_epoch_end(self, epoch, logs=None):
        if self.x_val_features is not None:
            val_input = {
                'signal_input': self.x_val_signal,
                'feature_input': self.x_val_features
            }
        else:
            val_input = self.x_val_signal

        val_preds = self.model.predict(val_input, verbose=0)
        val_preds_labels = np.argmax(val_preds, axis=1)

        f1_macro = f1_score(self.y_val, val_preds_labels, average='macro')
        print(f" — val_macro_f1: {f1_macro:.4f}")

def extract_features(signal: np.ndarray) -> np.ndarray:
    features = []
    
    # długość sygnału jako feature
    features.append(signal.shape[0])
    
    for i in range(signal.shape[1]):
        x = signal[:, i]
        
        # czasowe
        mean_val = np.mean(x)
        std_val = np.std(x)
        min_val = np.min(x)
        max_val = np.max(x)
        median_val = np.median(x)
        iqr_val = iqr(x)
        range_val = max_val - min_val
        
        # prędkość
        vel = np.diff(x)
        sign_changes = np.diff(np.sign(vel))
        monotonic_changes = np.sum(sign_changes != 0)

        max_velocity = np.max(np.abs(vel))
        min_velocity = np.min(np.abs(vel))
        mean_velocity = np.mean(np.abs(vel))

        # częstotliwościowe
        X = np.fft.rfft(x)  # tylko część dodatnia
        X_magnitude = np.abs(X)
        power = np.sum(X_magnitude ** 2) / len(X_magnitude)
        spectrum_max = np.max(X_magnitude)
        spectrum_skew = skew(X_magnitude)
        spectrum_kurtosis = kurtosis(X_magnitude)

        features.extend([
            mean_val,
            std_val,
            min_val,
            max_val,
            median_val,
            iqr_val,
            range_val,
            monotonic_changes,
            max_velocity,
            min_velocity,
            mean_velocity,
            power,
            spectrum_max,
            spectrum_skew,
            spectrum_kurtosis])
    
    return np.array(features)

def save_confusion_matrix(cm, labels, title, filename, output_dir="confusion_matrices", cmap=plt.cm.Blues, label_encoder=None):
    """
    Zapisuje macierz pomyłek do pliku.

    Args:
        cm (array-like): macierz pomyłek.
        labels (list/array): etykiety klas (zakodowane lub tekstowe).
        title (str): tytuł wykresu.
        filename (str): nazwa pliku do zapisu (z rozszerzeniem, np. 'cm.png').
        output_dir (str, optional): folder do zapisu plików. Domyślnie 'confusion_matrices'.
        cmap (matplotlib colormap, optional): kolorystyka wykresu.
        label_encoder (LabelEncoder, optional): jeśli labels są zakodowane, podaj encoder do odkodowania.
    """
    os.makedirs(output_dir, exist_ok=True)

    if label_encoder is not None:
        display_labels = label_encoder.inverse_transform(labels)
    else:
        display_labels = labels

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(cmap=cmap)
    plt.title(title)

    plt.xticks(rotation=45)
    plt.tight_layout()

    path = os.path.join(output_dir, filename)
    plt.savefig(path)
    plt.close()