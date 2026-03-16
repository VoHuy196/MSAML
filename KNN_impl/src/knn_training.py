import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import joblib
import os
import datetime
import json
import pandas as pd
import gc

# ========== PATHS ==========
BASE_DIR = os.path.dirname(__file__)
KNN_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

MODELS_DIR = os.path.join(KNN_DIR, "models")
LOGS_DIR = os.path.join(KNN_DIR, "logs")
REPORTS_DIR = os.path.join(LOGS_DIR, "reports")
DATA_DIR = os.path.join(KNN_DIR, "data") 

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ========== LOAD DATA & LABEL MAP ==========
label_map_path = os.path.join(KNN_DIR, "label_map.json")
with open(label_map_path, "r", encoding="utf-8") as f:
    label_map = json.load(f)

# Đọc cục dữ liệu khổng lồ
X_full = np.load(os.path.join(DATA_DIR, "X.npy"))
y_plant_full = np.load(os.path.join(DATA_DIR, "y_plant.npy"))
y_disease_full = np.load(os.path.join(DATA_DIR, "y_disease.npy"))

# ========== HELPER FUNCTION ==========
def run_knn(task_name, X_train, y_train, X_test, y_test, target_names, k_values, log_file):
    best_model, best_f1, best_k, best_pca = None, -1, None, None

    for k in k_values:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{task_name}] Training KNN (k={k}) ...")

        try:
            pca = PCA(n_components=0.95)
            X_train_pca = pca.fit_transform(X_train)
            X_test_pca = pca.transform(X_test)

            model = KNeighborsClassifier(n_neighbors=k, weights='distance', n_jobs=-1)
            model.fit(X_train_pca, y_train)

            y_pred = model.predict(X_test_pca)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
            acc = accuracy_score(y_test, y_pred)
            
            labels_in_y = np.unique(np.concatenate((y_train, y_test)))
            current_target_names = [target_names[i] for i in labels_in_y] if len(labels_in_y) <= len(target_names) else target_names

            report = classification_report(y_test, y_pred, target_names=current_target_names, zero_division=0)
            cm = confusion_matrix(y_test, y_pred)
            print(f"  -> Accuracy : {acc:.4f} | F1 Score : {f1:.4f}")

            if f1 > best_f1:
                best_f1, best_model, best_k, best_pca = f1, model, k, pca

            # --- 1. GHI FILE LOG (CSV) ---
            log_entry = pd.DataFrame([{"Time": timestamp, "Task": task_name, "k": k, "Accuracy": acc, "F1": f1}])
            log_entry.to_csv(log_file, mode="a" if os.path.isfile(log_file) else "w", header=not os.path.isfile(log_file), index=False)

            # --- 2. GHI FILE REPORT CHI TIẾT (TXT) - ĐÃ THÊM LẠI ---
            time_str = datetime.datetime.now().strftime("%H%M%S")
            report_name = os.path.join(REPORTS_DIR, f"report_knn_{task_name}_k{k}_{time_str}.txt")
            
            with open(report_name, "w", encoding="utf-8") as f:
                f.write(f"EXPERIMENT REPORT - {timestamp}\nTask: {task_name}\n")
                f.write(f"Model: KNeighborsClassifier (n_neighbors={k}, weights='distance')\n")
                f.write("=" * 40 + "\nCLASSIFICATION REPORT:\n")
                f.write(report)
                f.write("\nCONFUSION MATRIX:\n")
                f.write(np.array2string(cm))

        except Exception as e:
            print(f"[ERROR] k={k}: {e}")
            
    return best_f1, best_model, best_k, best_pca

# ========== MAIN SCRIPT ==========
log_file = os.path.join(LOGS_DIR, "training_history_knn.csv")
k_values = [3, 5, 7, 9, 11]

# ==========================================
# 1. TRAIN TỔNG QUÁT: NHẬN DIỆN LOẠI CÂY
# ==========================================
print("="*50 + "\nSTARTING PLANT CLASSIFICATION\n" + "="*50)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_full, y_plant_full, test_size=0.2, stratify=y_plant_full, random_state=42)

scaler_plant = StandardScaler()
X_train_p_scaled = scaler_plant.fit_transform(X_train_p)
X_test_p_scaled = scaler_plant.transform(X_test_p)

plant_names_dict = {v: k for k, v in label_map["plant"].items()}
plant_labels = [plant_names_dict[i] for i in range(len(plant_names_dict))]

_, best_plant_model, best_plant_k, best_plant_pca = run_knn(
    "plant", X_train_p_scaled, y_train_p, X_test_p_scaled, y_test_p, plant_labels, k_values, log_file
)

if best_plant_model:
    joblib.dump(best_plant_model, os.path.join(MODELS_DIR, f"knn_best_plant_k{best_plant_k}.pkl"))
    joblib.dump(scaler_plant, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(best_plant_pca, os.path.join(MODELS_DIR, "pca_plant.pkl"))

# ==========================================
# 2. TRAIN CHUYÊN KHOA: NHẬN DIỆN BỆNH THEO CÂY
# ==========================================
print("\n" + "="*50 + "\nSTARTING DISEASE CLASSIFICATION PER PLANT\n" + "="*50)

for plant_name, disease_dict in label_map.get("disease_by_plant", {}).items():
    plant_idx = label_map["plant"][plant_name]
    
    # Đã xóa emoji và chữ tiếng Việt có dấu
    print(f"\n -> Dang hoc cac benh cua cay: {plant_name}")
    
    mask = (y_plant_full == plant_idx)
    X_dis_full = X_full[mask]
    y_dis_full = y_disease_full[mask]
    
    if len(np.unique(y_dis_full)) <= 1:
        # Đã xóa chữ có dấu
        print(f"  -> Bo qua {plant_name}: Chi co 1 loai nhan (vd: toan la khoe).")
        continue

    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_dis_full, y_dis_full, test_size=0.2, stratify=y_dis_full, random_state=42)

    scaler_dis = StandardScaler()
    X_train_d_scaled = scaler_dis.fit_transform(X_train_d)
    X_test_d_scaled = scaler_dis.transform(X_test_d)

    dis_names_dict = {v: k for k, v in disease_dict.items()}
    dis_labels = [dis_names_dict.get(i, f"Class_{i}") for i in range(len(dis_names_dict))]

    task_name = f"disease_{plant_name}"
    _, best_dis_model, best_dis_k, best_dis_pca = run_knn(
        task_name, X_train_d_scaled, y_train_d, X_test_d_scaled, y_test_d, dis_labels, k_values, log_file
    )

    if best_dis_model:
        joblib.dump(best_dis_model, os.path.join(MODELS_DIR, f"knn_best_{task_name}_k{best_dis_k}.pkl"))
        joblib.dump(scaler_dis, os.path.join(MODELS_DIR, f"scaler_{task_name}.pkl"))
        joblib.dump(best_dis_pca, os.path.join(MODELS_DIR, f"pca_{task_name}.pkl"))

# Đã xóa emoji và chữ có dấu
print("\n[HOAN TAT] Toan bo Model, Scaler, PCA da duoc luu vao KNN_impl/models.")