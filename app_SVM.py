import glob
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk

from SVM_impl.feature_extraction import final_vector

# ========== PATHS ==========
BASE_DIR = os.path.join(os.path.dirname(__file__), "SVM_impl")
MODEL_DIR = os.path.join(BASE_DIR, "model")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
PCA_PATH = os.path.join(MODEL_DIR, "pca.pkl")
ROOT_MODEL_GLOB = os.path.join(MODEL_DIR, "model_root_plant_species_C*.pkl")
PLANT_MODEL_GLOB = os.path.join(MODEL_DIR, "model_*_C*.pkl")


def normalize_plant_key(plant_name):
    """Normalize plant names from model outputs to model filename keys."""
    return "_".join(plant_name.strip().lower().replace(" ", "_").split())


def plant_key_candidates(plant_name):
    """Return possible normalized keys to avoid small naming mismatches."""
    base = normalize_plant_key(plant_name)
    candidates = {
        base,
        base.replace(",", ""),
        base.replace(",", "_"),
        base.replace("__", "_"),
        base.replace("(", "").replace(")", ""),
    }
    return [k for k in candidates if k]


def prettify_plant_name(plant_name):
    return plant_name.replace("_", " ")


def prettify_disease_name(disease_name):
    # Disease labels from training have a leading underscore, e.g. "_healthy".
    cleaned = disease_name.strip().lstrip("_").replace("_", " ")
    return " ".join(cleaned.split())


def get_latest_file(pattern):
    candidates = glob.glob(pattern)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def plant_key_from_model_filename(filename):
    """Extract plant key from model_<plant>_C*.pkl safely (works with () , and _)."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    if not stem.startswith("model_") or stem.startswith("model_root_plant_species_"):
        return None
    body = stem[len("model_") :]
    if "_C" not in body:
        return None
    plant_part = body.rsplit("_C", 1)[0]
    return normalize_plant_key(plant_part)


class PlantDiseaseSVMApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Plant Disease Detection - SVM")
        self.root.geometry("1000x580")

        self.cv_image = None
        self.scaler = None
        self.pca = None
        self.root_model = None
        self.disease_models = {}
        self.is_model_ready = False

        # --- LEFT PANEL ---
        self.left_frame = tk.Frame(root, width=320, bg="#f5f5f5", padx=20, pady=20)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(
            self.left_frame,
            text="PLANT DISEASE DETECTION",
            font=("Arial", 13, "bold"),
            bg="#f5f5f5",
            wraplength=260,
        ).pack(pady=10)

        tk.Label(
            self.left_frame,
            text="Model: Linear SVM",
            font=("Arial", 10),
            bg="#f5f5f5",
            fg="gray",
        ).pack()

        self.btn_load = tk.Button(
            self.left_frame,
            text="📂 Select Leaf Image",
            command=self.load_image,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 12, "bold"),
            height=2,
        )
        self.btn_load.pack(pady=20, fill=tk.X)

        tk.Label(
            self.left_frame,
            text="Plant Type:",
            font=("Arial", 11, "bold"),
            bg="#f5f5f5",
        ).pack(anchor="w")
        self.lbl_plant = tk.Label(
            self.left_frame,
            text="-",
            font=("Arial", 13, "bold"),
            bg="#f5f5f5",
            fg="#2196F3",
            wraplength=260,
            justify="left",
        )
        self.lbl_plant.pack(anchor="w", pady=(0, 10))

        tk.Label(
            self.left_frame,
            text="Disease:",
            font=("Arial", 11, "bold"),
            bg="#f5f5f5",
        ).pack(anchor="w")
        self.lbl_disease = tk.Label(
            self.left_frame,
            text="-",
            font=("Arial", 13, "bold"),
            bg="#f5f5f5",
            fg="red",
            wraplength=260,
            justify="left",
        )
        self.lbl_disease.pack(anchor="w", pady=(0, 10))

        self.lbl_status = tk.Label(
            self.left_frame,
            text="Loading models...",
            font=("Arial", 10),
            bg="#f5f5f5",
            fg="orange",
        )
        self.lbl_status.pack(pady=10)

        # --- RIGHT PANEL ---
        self.right_frame = tk.Frame(root, bg="black")
        self.right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

        self.canvas_label = tk.Label(
            self.right_frame,
            text="Select a leaf image to start.",
            bg="black",
            fg="white",
            font=("Arial", 12),
        )
        self.canvas_label.pack(expand=True)

        self.root.after(300, self.load_models)

    def load_models(self):
        """Load scaler, PCA, root model, and all plant-specific disease models."""
        try:
            self.scaler = joblib.load(SCALER_PATH)
            self.pca = joblib.load(PCA_PATH)

            root_model_path = get_latest_file(ROOT_MODEL_GLOB)
            if root_model_path is None:
                raise FileNotFoundError(f"Root plant model not found: {ROOT_MODEL_GLOB}")
            self.root_model = joblib.load(root_model_path)

            loaded = 0

            for model_path in glob.glob(PLANT_MODEL_GLOB):
                plant_key = plant_key_from_model_filename(model_path)
                if not plant_key:
                    continue
                if plant_key not in self.disease_models:
                    self.disease_models[plant_key] = joblib.load(model_path)
                    loaded += 1

            self.is_model_ready = True
            self.lbl_status.config(text=f"Models loaded. {loaded} disease models ready.", fg="green")
            self.canvas_label.config(
                text=f"Models ready ({loaded} disease classifiers).\nSelect a leaf image to start."
            )
        except Exception as e:
            messagebox.showerror("Model Error", str(e))
            self.lbl_status.config(text="Model loading failed!", fg="red")

    def load_image(self):
        if not self.is_model_ready:
            messagebox.showwarning("Not Ready", "Models are still loading. Please wait.")
            return

        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
        if not file_path:
            return

        self.cv_image = cv2.imread(file_path)
        if self.cv_image is None:
            messagebox.showerror("Error", "Cannot read image file.")
            return

        self.display_image(self.cv_image)

        # Feature extraction pipeline used in training: raw feature -> scaler -> PCA -> SVM.
        feat = final_vector(self.cv_image).astype(np.float32)
        feat_scaled = self.scaler.transform([feat])
        feat_pca = self.pca.transform(feat_scaled)

        # --- Step 1: Predict plant species ---
        plant_raw = str(self.root_model.predict(feat_pca)[0])
        self.lbl_plant.config(text=prettify_plant_name(plant_raw))

        # --- Step 2: Predict disease with plant-specific model ---
        disease_model = None
        for key in plant_key_candidates(plant_raw):
            disease_model = self.disease_models.get(key)
            if disease_model is not None:
                break

        if disease_model is None:
            self.lbl_disease.config(text="Healthy (no disease model)", fg="green")
            self.lbl_status.config(text="Prediction complete.", fg="blue")
            return

        disease_raw = str(disease_model.predict(feat_pca)[0])
        disease_name = prettify_disease_name(disease_raw)

        if disease_name.lower() == "healthy":
            self.lbl_disease.config(text="✅ Healthy", fg="green")
        else:
            self.lbl_disease.config(text=f"⚠️ {disease_name}", fg="red")

        self.lbl_status.config(text="Prediction complete.", fg="blue")

    def display_image(self, img):
        h, w = img.shape[:2]
        new_w = 650
        new_h = int(h * (new_w / w))
        resized = cv2.resize(img, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tk_img = ImageTk.PhotoImage(pil_img)

        self.canvas_label.config(image=tk_img, text="")
        self.canvas_label.image = tk_img


if __name__ == "__main__":
    root = tk.Tk()
    app = PlantDiseaseSVMApp(root)
    root.mainloop()

