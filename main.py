import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.model_selection import LeaveOneOut, cross_val_score, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, f1_score
import time
import os   
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
import warnings
from tqdm import tqdm  

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DATA_DIR = r'C:\KULIAH\SMT 5\MACHINE VISION\UTS\DATA'
FILE_PATH = os.path.join(DATA_DIR, 'emnist-letters-train.csv')

OUTPUT_DIR = r'C:\KULIAH\SMT 5\MACHINE VISION\UTS\PROGRAM UTS'
LOG_FILE = os.path.join(OUTPUT_DIR, 'FINAL RESULT LOOCV.txt')

SAMPLES_PER_CLASS = 500
TOTAL_SAMPLES = 26 * SAMPLES_PER_CLASS
IMAGE_SIZE = 28

RUN_TUNING_MODE = False      
RUN_LOOCV_FINAL = True       

HOG_PARAMS_FINAL = {'orientations': 9, 'ppc': (8, 8), 'cpb': (2, 2)}
SVM_PARAMS_FINAL = {'C': 1, 'kernel': 'linear'}

def write_log(message):
    print(message)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(LOG_FILE, 'a') as f:
        f.write(message + '\n')

def plot_confusion_matrix(y_true, y_pred, kernel_name):
    labels_az = [chr(ord('A') + i) for i in range(26)] 
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(18, 15))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels_az, yticklabels=labels_az,
                cbar=True, cbar_kws={'shrink': 0.8})
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    title = f'Confusion Matrix (LOOCV + HOG + SVM {kernel_name.capitalize()})'
    plt.title(title, fontsize=16)
    plt.tight_layout() 

    filename = f'Result_confusion_matrix.png'
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=300)
    write_log(f"\n[VISUALIZATION] Confusion Matrix saved to: {filepath}")
    plt.close()

def load_and_sample_data(file_path):
    write_log("Loading and sampling balanced data...")
    df = pd.read_csv(file_path, header=None)
    X_full = df.iloc[:, 1:].values.astype('float32') / 255.0 
    y_full = df.iloc[:, 0].values - 1  # labels 0–25

    X_sampled_list, y_sampled_list = [], []

    for class_label in range(26):
        class_indices = np.where(y_full == class_label)[0]
        if len(class_indices) >= SAMPLES_PER_CLASS:
            selected_indices = np.random.choice(class_indices, SAMPLES_PER_CLASS, replace=False)
        else:
            selected_indices = class_indices
        X_sampled_list.append(X_full[selected_indices])
        y_sampled_list.append(y_full[selected_indices])

    X_sampled = np.concatenate(X_sampled_list, axis=0)
    y_sampled = np.concatenate(y_sampled_list, axis=0)

    write_log(f"Total final samples: {len(X_sampled)} ({len(np.unique(y_sampled))} classes)")
    return X_sampled, y_sampled

def extract_hog_features(images, orientations, ppc, cpb):
    hog_features = []
    write_log(f"\n[HOG] Extracting features: Orient={orientations}, PPC={ppc}, CPB={cpb}...")

    for image in tqdm(images, desc="HOG Extraction"):
        image_2d = image.reshape(IMAGE_SIZE, IMAGE_SIZE)
        features = hog(image_2d, 
                       orientations=orientations, 
                       pixels_per_cell=ppc,
                       cells_per_block=cpb, 
                       transform_sqrt=True,
                       feature_vector=True)
        hog_features.append(features)

    X_features = np.array(hog_features)
    write_log(f"HOG feature dimensions: {X_features.shape}")
    return X_features

#-LOOCV-

def evaluate_loocv(X_features, y_labels, C_param, kernel_param):
    write_log(f"\n[LOOCV] Starting final evaluation (Kernel={kernel_param}, C={C_param})...")
    
    model_svm = SVC(C=C_param, kernel=kernel_param, gamma='scale', random_state=42, max_iter=30000)
    loocv = LeaveOneOut()

    write_log(f"WARNING: LOOCV on {len(X_features)} samples will take a long time!")
    start_time = time.time()

    y_pred = cross_val_predict(model_svm, X_features, y_labels, cv=loocv, n_jobs=-1, verbose=1)

    end_time = time.time()
    total_hours = (end_time - start_time) / 3600
    acc = accuracy_score(y_labels, y_pred)

    prec = precision_score(y_labels, y_pred, average='macro')
    f1 = f1_score(y_labels, y_pred, average='macro')

    write_log("\n--- FINAL LOOCV ---")
    write_log(f"Total LOOCV computation time: {total_hours:.2f} hours")
    write_log(f"LOOCV Accuracy: {acc * 100:.2f}%")
    write_log(f"Precision (macro): {prec * 100:.2f}%")
    write_log(f"F1-Score (macro): {f1 * 100:.2f}%")
    plot_confusion_matrix(y_labels, y_pred, kernel_param)

    return acc

if __name__ == "__main__":
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    STUDENT_NAME = "Shalwa Putri Amira"
    STUDENT_ID = "4212301086"
    CLASS_NAME = "Mechatronics Reguler C"

    write_log("=======================================================")
    write_log(f"EMNIST Classification Program Started at {time.ctime()}")
    write_log(f"Student Name    : {STUDENT_NAME}")
    write_log(f"Student ID      : {STUDENT_ID}")
    write_log(f"Class           : {CLASS_NAME}")
    write_log(f"Log Output      : {LOG_FILE}")
    write_log("=======================================================")

    if not os.path.exists(FILE_PATH):
        write_log(f"ERROR: File {FILE_PATH} not found.")
    else:
        X, y = load_and_sample_data(FILE_PATH)

        X_features_final = extract_hog_features(X, **HOG_PARAMS_FINAL)

        if RUN_LOOCV_FINAL:
            write_log("\n---------- PHASE: FINAL LOOCV EVALUATION ----------")
            final_acc = evaluate_loocv(X_features_final, y,
                                       SVM_PARAMS_FINAL['C'],
                                       SVM_PARAMS_FINAL['kernel'])
            write_log(f"\nFinal LOOCV Accuracy: {final_acc * 100:.2f}%")
            write_log("\n--- DONE ---")
