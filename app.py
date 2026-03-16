import glob
import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk
from skimage import color
from skimage.feature import hog
from skimage.transform import resize

from RandomForest_impl.src.feature_extraction import extract_features as rf_extract_features
from SVM_impl.feature_extraction import final_vector


def is_healthy_label(label):
    clean = str(label).strip().lstrip("_").lower()
    return clean == "healthy"


def prettify_text(raw):
    return " ".join(str(raw).strip().lstrip("_").replace("_", " ").split())


class RandomForestService:
    def __init__(self, project_dir):
        base_dir = os.path.join(project_dir, "RandomForest_impl")
        self.plant_model_path = os.path.join(base_dir, "models", "rf_best_plant_n300_depth20.pkl")
        self.scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
        self.label_map_path = os.path.join(base_dir, "label_map.json")
        self.disease_models_dir = os.path.join(base_dir, "models", "disease_per_plant")

        self.model_plant = None
        self.scaler = None
        self.disease_models = {}
        self.plant_names = {}
        self.disease_by_plant = {}
        self.ready = False

    @staticmethod
    def plant_to_safe_name(plant_name):
        return plant_name.replace(",", "").replace(" ", "_").replace("(", "").replace(")", "")

    def load(self):
        self.model_plant = joblib.load(self.plant_model_path)
        self.scaler = joblib.load(self.scaler_path)

        with open(self.label_map_path, "r", encoding="utf-8") as f:
            label_map = json.load(f)

        self.plant_names = {v: k for k, v in label_map["plant"].items()}
        self.disease_by_plant = label_map["disease_by_plant"]

        self.disease_models = {}
        if os.path.isdir(self.disease_models_dir):
            for model_file in glob.glob(os.path.join(self.disease_models_dir, "rf_disease_*.pkl")):
                basename = os.path.basename(model_file)
                for plant_name in self.disease_by_plant:
                    safe = self.plant_to_safe_name(plant_name)
                    if basename.startswith(f"rf_disease_{safe}_"):
                        self.disease_models[plant_name] = joblib.load(model_file)
                        break

        self.ready = True
        return f"OK ({len(self.disease_models)} disease models)"

    def predict(self, image):
        feat = rf_extract_features(image)
        feat_scaled = self.scaler.transform([feat])

        plant_idx = int(self.model_plant.predict(feat_scaled)[0])
        plant_name = self.plant_names.get(plant_idx, f"Unknown({plant_idx})")

        disease_model = self.disease_models.get(plant_name)
        if disease_model is None:
            d_map = self.disease_by_plant.get(plant_name, {})
            if len(d_map) == 1:
                disease_name = next(iter(d_map))
            else:
                disease_name = "No disease model"
            return plant_name, disease_name

        disease_idx = int(disease_model.predict(feat_scaled)[0])
        idx_to_d = {v: k for k, v in self.disease_by_plant.get(plant_name, {}).items()}
        disease_name = idx_to_d.get(disease_idx, f"Unknown({disease_idx})")
        return plant_name, disease_name


class SVMService:
    def __init__(self, project_dir):
        base_dir = os.path.join(project_dir, "SVM_impl")
        self.model_dir = os.path.join(base_dir, "model")
        self.scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        self.pca_path = os.path.join(self.model_dir, "pca.pkl")
        self.root_model_glob = os.path.join(self.model_dir, "model_root_plant_species_C*.pkl")
        self.plant_model_glob = os.path.join(self.model_dir, "model_*_C*.pkl")

        self.scaler = None
        self.pca = None
        self.root_model = None
        self.disease_models = {}
        self.ready = False

    @staticmethod
    def normalize_plant_key(plant_name):
        return "_".join(str(plant_name).strip().lower().replace(" ", "_").split())

    @staticmethod
    def plant_key_from_model_filename(filename):
        stem = os.path.splitext(os.path.basename(filename))[0]
        if not stem.startswith("model_") or stem.startswith("model_root_plant_species_"):
            return None
        body = stem[len("model_") :]
        if "_C" not in body:
            return None
        plant_part = body.rsplit("_C", 1)[0]
        return SVMService.normalize_plant_key(plant_part)

    def get_latest_file(self, pattern):
        candidates = glob.glob(pattern)
        if not candidates:
            return None
        return max(candidates, key=os.path.getmtime)

    def load(self):
        self.scaler = joblib.load(self.scaler_path)
        self.pca = joblib.load(self.pca_path)

        root_model_path = self.get_latest_file(self.root_model_glob)
        if root_model_path is None:
            raise FileNotFoundError(f"Root plant model not found: {self.root_model_glob}")
        self.root_model = joblib.load(root_model_path)

        self.disease_models = {}
        for model_path in glob.glob(self.plant_model_glob):
            plant_key = self.plant_key_from_model_filename(model_path)
            if plant_key and plant_key not in self.disease_models:
                self.disease_models[plant_key] = joblib.load(model_path)

        self.ready = True
        return f"OK ({len(self.disease_models)} disease models)"

    def predict(self, image):
        feat = final_vector(image).astype(np.float32)
        feat_scaled = self.scaler.transform([feat])
        feat_pca = self.pca.transform(feat_scaled)

        plant_raw = str(self.root_model.predict(feat_pca)[0])
        plant_display = prettify_text(plant_raw)

        candidates = {
            self.normalize_plant_key(plant_raw),
            self.normalize_plant_key(plant_raw).replace(",", ""),
            self.normalize_plant_key(plant_raw).replace(",", "_"),
            self.normalize_plant_key(plant_raw).replace("(", "").replace(")", ""),
        }

        disease_model = None
        for key in candidates:
            disease_model = self.disease_models.get(key)
            if disease_model is not None:
                break

        if disease_model is None:
            return plant_display, "Healthy (no disease model)"

        disease_raw = str(disease_model.predict(feat_pca)[0])
        return plant_display, prettify_text(disease_raw)


class KNNService:
    def __init__(self, project_dir):
        self.base_dir = os.path.join(project_dir, "KNN_impl")
        self.models_dir = os.path.join(self.base_dir, "models")
        self.label_map_path = os.path.join(self.base_dir, "label_map.json")

        self.model_plant = None
        self.scaler_plant = None
        self.pca_plant = None
        self.plant_names = {}
        self.disease_map = {}
        self.disease_artifacts = {}
        self.ready = False

    @staticmethod
    def extract_color_histogram(image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h_hist = cv2.normalize(cv2.calcHist([hsv], [0], None, [32], [0, 180]), None).flatten()
        s_hist = cv2.normalize(cv2.calcHist([hsv], [1], None, [32], [0, 256]), None).flatten()
        v_hist = cv2.normalize(cv2.calcHist([hsv], [2], None, [32], [0, 256]), None).flatten()
        return np.concatenate([h_hist, s_hist, v_hist])

    @staticmethod
    def extract_hog(image):
        image_resized = resize(image, (128, 128))
        gray = color.rgb2gray(image_resized)
        return hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")

    @staticmethod
    def extract_shape(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return np.zeros(4)
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        _, _, w, h = cv2.boundingRect(c)
        aspect_ratio = float(w) / h
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area != 0 else 0
        return np.array([area, perimeter, aspect_ratio, solidity])

    @classmethod
    def extract_features(cls, image):
        image_standard = cv2.resize(image, (256, 256))
        color_feat = cls.extract_color_histogram(image_standard)
        texture_feat = cls.extract_hog(image_standard)
        shape_feat = cls.extract_shape(image_standard)
        return np.concatenate([color_feat, texture_feat, shape_feat])

    def load(self):
        with open(self.label_map_path, "r", encoding="utf-8") as f:
            label_data = json.load(f)

        self.plant_names = {v: k for k, v in label_data["plant"].items()}
        self.disease_map = label_data.get("disease_by_plant", {})

        plant_model_files = [f for f in os.listdir(self.models_dir) if f.startswith("knn_best_plant")]
        if not plant_model_files:
            raise FileNotFoundError("KNN plant model not found. Run training script first.")

        self.model_plant = joblib.load(os.path.join(self.models_dir, plant_model_files[0]))
        self.scaler_plant = joblib.load(os.path.join(self.models_dir, "scaler.pkl"))
        self.pca_plant = joblib.load(os.path.join(self.models_dir, "pca_plant.pkl"))
        self.ready = True
        return "OK"

    def get_disease_artifacts(self, plant_name):
        if plant_name in self.disease_artifacts:
            return self.disease_artifacts[plant_name]

        disease_model_files = [
            f for f in os.listdir(self.models_dir) if f.startswith(f"knn_best_disease_{plant_name}")
        ]
        scaler_disease_path = os.path.join(self.models_dir, f"scaler_disease_{plant_name}.pkl")
        pca_disease_path = os.path.join(self.models_dir, f"pca_disease_{plant_name}.pkl")

        if disease_model_files and os.path.exists(scaler_disease_path) and os.path.exists(pca_disease_path):
            artifacts = (
                joblib.load(os.path.join(self.models_dir, disease_model_files[0])),
                joblib.load(scaler_disease_path),
                joblib.load(pca_disease_path),
            )
            self.disease_artifacts[plant_name] = artifacts
            return artifacts

        self.disease_artifacts[plant_name] = None
        return None

    def predict(self, image):
        feat = self.extract_features(image)
        feat_scaled_plant = self.scaler_plant.transform([feat])
        feat_pca_plant = self.pca_plant.transform(feat_scaled_plant)

        plant_idx = int(self.model_plant.predict(feat_pca_plant)[0])
        plant_name = self.plant_names.get(plant_idx, f"Unknown({plant_idx})")

        disease_artifacts = self.get_disease_artifacts(plant_name)
        if disease_artifacts is None:
            return prettify_text(plant_name), "Healthy (no disease model)"

        model_disease, scaler_disease, pca_disease = disease_artifacts
        feat_scaled_disease = scaler_disease.transform([feat])
        feat_pca_disease = pca_disease.transform(feat_scaled_disease)
        disease_idx = int(model_disease.predict(feat_pca_disease)[0])

        disease_dict = {v: k for k, v in self.disease_map.get(plant_name, {}).items()}
        disease_name = disease_dict.get(disease_idx, f"Unknown({disease_idx})")
        return prettify_text(plant_name), prettify_text(disease_name)


class MultiModelPlantDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Plant Disease Detection - RF + SVM + KNN")
        self.root.geometry("1180x640")

        self.project_dir = os.path.dirname(__file__)
        self.cv_image = None

        self.rf_service = RandomForestService(self.project_dir)
        self.svm_service = SVMService(self.project_dir)
        self.knn_service = KNNService(self.project_dir)

        self.build_ui()
        self.root.after(250, self.load_all_models)

    def build_ui(self):
        self.left_frame = tk.Frame(self.root, width=380, bg="#f5f5f5", padx=20, pady=20)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(
            self.left_frame,
            text="Plant Disease Detection",
            font=("Arial", 14, "bold"),
            bg="#f5f5f5",
        ).pack(pady=(0, 8))

        tk.Label(
            self.left_frame,
            text="Upload 1 anh, hien thi ket qua Random Forest / SVM / KNN",
            font=("Arial", 10),
            bg="#f5f5f5",
            fg="gray",
            wraplength=320,
            justify="left",
        ).pack(anchor="w", pady=(0, 10))

        self.btn_load = tk.Button(
            self.left_frame,
            text="Select Leaf Image",
            command=self.load_image,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 12, "bold"),
            height=2,
        )
        self.btn_load.pack(fill=tk.X, pady=(0, 12))

        self.lbl_status = tk.Label(
            self.left_frame,
            text="Dang tai model...",
            font=("Arial", 10),
            bg="#f5f5f5",
            fg="orange",
            wraplength=320,
            justify="left",
        )
        self.lbl_status.pack(anchor="w", pady=(0, 10))

        self.rf_card = self._create_result_card("Random Forest")
        self.svm_card = self._create_result_card("SVM")
        self.knn_card = self._create_result_card("KNN")

        self.right_frame = tk.Frame(self.root, bg="black")
        self.right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

        self.canvas_label = tk.Label(
            self.right_frame,
            text="Select a leaf image to start.",
            bg="black",
            fg="white",
            font=("Arial", 12),
        )
        self.canvas_label.pack(expand=True)

    def _create_result_card(self, title):
        frame = tk.LabelFrame(self.left_frame, text=title, bg="#f5f5f5", font=("Arial", 10, "bold"), padx=10, pady=8)
        frame.pack(fill=tk.X, pady=6)

        plant_lbl = tk.Label(frame, text="Plant: -", bg="#f5f5f5", anchor="w", justify="left", wraplength=300)
        plant_lbl.pack(fill=tk.X)

        disease_lbl = tk.Label(frame, text="Disease: -", bg="#f5f5f5", anchor="w", justify="left", wraplength=300)
        disease_lbl.pack(fill=tk.X)

        return {"plant": plant_lbl, "disease": disease_lbl}

    def load_all_models(self):
        statuses = []

        for name, service in (
            ("RF", self.rf_service),
            ("SVM", self.svm_service),
            ("KNN", self.knn_service),
        ):
            try:
                msg = service.load()
                statuses.append(f"{name}: {msg}")
            except Exception as e:
                statuses.append(f"{name}: ERROR - {e}")

        ready_count = sum([self.rf_service.ready, self.svm_service.ready, self.knn_service.ready])
        if ready_count == 0:
            self.lbl_status.config(text="Khong tai duoc model nao.", fg="red")
            messagebox.showerror("Model Error", "Khong tai duoc model nao. Kiem tra duong dan model.")
        else:
            self.lbl_status.config(text=" | ".join(statuses), fg="blue")

    @staticmethod
    def set_card_result(card, plant, disease):
        card["plant"].config(text=f"Plant: {plant}")
        if is_healthy_label(disease):
            card["disease"].config(text=f"Disease: {prettify_text(disease)}", fg="green")
        else:
            card["disease"].config(text=f"Disease: {prettify_text(disease)}", fg="red")

    @staticmethod
    def set_card_error(card, error_text):
        card["plant"].config(text="Plant: -")
        card["disease"].config(text=f"Disease: {error_text}", fg="orange")

    def load_image(self):
        if not any([self.rf_service.ready, self.svm_service.ready, self.knn_service.ready]):
            messagebox.showwarning("Not Ready", "Chua co model nao san sang.")
            return

        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
        if not file_path:
            return

        self.cv_image = cv2.imread(file_path)
        if self.cv_image is None:
            messagebox.showerror("Error", "Cannot read image file.")
            return

        self.display_image(self.cv_image)

        self.run_service(self.rf_service, self.rf_card)
        self.run_service(self.svm_service, self.svm_card)
        self.run_service(self.knn_service, self.knn_card)

        self.lbl_status.config(text="Prediction complete.", fg="green")

    def run_service(self, service, card):
        if not service.ready:
            self.set_card_error(card, "Model not loaded")
            return

        try:
            plant_name, disease_name = service.predict(self.cv_image)
            self.set_card_result(card, prettify_text(plant_name), disease_name)
        except Exception as e:
            self.set_card_error(card, f"Error - {e}")

    def display_image(self, img):
        h, w = img.shape[:2]
        new_w = 760
        new_h = int(h * (new_w / w))
        resized = cv2.resize(img, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas_label.config(image=tk_img, text="")
        self.canvas_label.image = tk_img


if __name__ == "__main__":
    root = tk.Tk()
    app = MultiModelPlantDiseaseApp(root)
    root.mainloop()