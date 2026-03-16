import sys
import os
import glob
import cv2
import json
import joblib
import warnings

warnings.filterwarnings("ignore")

# Trỏ đường dẫn để import hàm trích xuất đặc trưng
sys.path.append(os.path.join(os.path.dirname(__file__), "RandomForest_impl", "src"))

try:
    from feature_extraction import extract_features
except ImportError:
    print("[❌ LỖI] Không thể nạp hàm trích xuất đặc trưng.")
    sys.exit(1)

def main(image_path):
    print(f"\n🔍 Đang phân tích ảnh: {image_path} bằng mô hình [KNN + PCA]...")

    # 1. Đọc file mapping nhãn
    map_path = os.path.join("KNN_impl", "label_map.json")
    if not os.path.exists(map_path):
        print(f"[❌ LỖI] Không tìm thấy file {map_path}")
        return

    with open(map_path, "r", encoding="utf-8") as f:
        lmap = json.load(f)

    plant_names = {int(v): k for k, v in lmap["plant"].items()}
    disease_by_plant = lmap["disease_by_plant"]

    # 2. Đọc ảnh
    img = cv2.imread(image_path)

    if img is None:
        print(f"[❌ LỖI] Không thể đọc được ảnh. Kiểm tra lại đường dẫn: {image_path}")
        return

    # 3. Trích xuất đặc trưng trực tiếp từ ảnh gốc
    feat = extract_features(img)

    models_dir = os.path.join("KNN_impl", "models")

    # ==========================================
    # 4. Nhận diện Loại Cây
    # ==========================================
    try:
        scaler_plant = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        pca_plant = joblib.load(os.path.join(models_dir, "pca_plant.pkl"))
        plant_model_files = glob.glob(os.path.join(models_dir, "knn_best_plant_*.pkl"))

        if not plant_model_files:
            print("[❌ LỖI] Không tìm thấy mô hình Cây của KNN.")
            return

        model_plant = joblib.load(plant_model_files[0])

        feat_scaled_plant = scaler_plant.transform([feat])
        feat_pca_plant = pca_plant.transform(feat_scaled_plant)

        plant_idx = int(model_plant.predict(feat_pca_plant)[0])
        plant_name = plant_names.get(plant_idx, f"Unknown({plant_idx})")

        print(f"🌿 Nhận diện Loại Cây : {plant_name.replace('_', ' ')}")

    except Exception as e:
        print(f"[❌ LỖI] Thất bại ở bước nhận diện cây: {e}")
        return

    # ==========================================
    # 5. Nhận diện Bệnh
    # ==========================================
    try:
        d_map = disease_by_plant.get(plant_name, {})

        if len(d_map) == 1 and "healthy" in [d.lower() for d in d_map.keys()]:
            print("✅ Kết quả Chẩn đoán : Healthy (Khỏe mạnh)\n")
            return

        scaler_disease_path = os.path.join(models_dir, f"scaler_disease_{plant_name}.pkl")
        pca_disease_path = os.path.join(models_dir, f"pca_disease_{plant_name}.pkl")
        disease_model_files = glob.glob(os.path.join(models_dir, f"knn_best_disease_{plant_name}_*.pkl"))

        if not disease_model_files or not os.path.exists(scaler_disease_path) or not os.path.exists(pca_disease_path):
            print(f"⚠️ Chưa có đủ bộ file chẩn đoán bệnh cho cây {plant_name}.\n")
            return

        scaler_disease = joblib.load(scaler_disease_path)
        pca_disease = joblib.load(pca_disease_path)
        model_disease = joblib.load(disease_model_files[0])

        feat_scaled_disease = scaler_disease.transform([feat])
        feat_pca_disease = pca_disease.transform(feat_scaled_disease)

        disease_idx = int(model_disease.predict(feat_pca_disease)[0])

        idx_to_disease = {v: k for k, v in d_map.items()}
        disease_name = idx_to_disease.get(disease_idx, "Unknown")

        if disease_name.lower() == "healthy":
            print("✅ Kết quả Chẩn đoán : Healthy (Khỏe mạnh)\n")
        else:
            print(f"⚠️ Kết quả Chẩn đoán : Bệnh {disease_name.replace('_', ' ')}\n")

    except Exception as e:
        print(f"[❌ LỖI] Thất bại ở bước chẩn đoán bệnh: {e}")
        return


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\n💡 Hướng dẫn sử dụng: python cli_predict_knn.py <đường_dẫn_tới_bức_ảnh>\n")
    else:
        main(sys.argv[1])