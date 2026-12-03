"""
Dataset Builder Script.
1. Generates 150 clinical retinal images (30 per grade across Grades 0 to 4).
2. Saves sample images into data/sample_images/.
3. Extracts 38-D feature vectors for every image.
4. Fits PCA (2D & 3D) and t-SNE (2D & 3D).
5. Computes cluster separation evaluation metrics and PCA loadings.
6. Serializes the entire payload to data/processed_features.json and static/js/data.js.
"""

import os
import json
import base64
import io
import numpy as np
from PIL import Image

from backend.fundus_generator import generate_fundus_image, generate_patient_cohort, GRADE_NAMES, GRADE_SHORT, GRADE_COLORS
from backend.feature_extraction import extract_features_from_image, FEATURE_NAMES
from backend.dimensionality_reduction import DRDimensionalityReducer
from backend.evaluation import evaluate_representations

def build_dataset(patients_per_grade: int = 30, output_dir: str = "data"):
    print(f"Generating patient cohort ({patients_per_grade} samples per grade * 5 grades = {patients_per_grade * 5} total)...")
    cohort = generate_patient_cohort(num_patients_per_grade=patients_per_grade, base_seed=42)

    img_dir = os.path.join(output_dir, "sample_images")
    os.makedirs(img_dir, exist_ok=True)

    feature_matrix = []
    labels = []
    dataset_records = []

    print("Synthesizing fundus images and extracting high-dimensional biomarkers...")
    for idx, patient in enumerate(cohort):
        grade = patient["grade"]
        seed = patient["seed"]
        patient_id = patient["patient_id"]

        # Generate retinal image
        img = generate_fundus_image(grade=grade, seed=seed, size=256)
        
        # Save image file
        img_filename = f"{patient_id}_G{grade}.png"
        img_path = os.path.join(img_dir, img_filename)
        img.save(img_path, format="PNG")

        # Create low-res base64 thumbnail for ultra-responsive frontend hover cards (64x64)
        thumb = img.resize((64, 64), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=75)
        thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        # Extract features
        res = extract_features_from_image(img)
        vec = res["vector"]
        named_feats = res["named_features"]

        feature_matrix.append(vec)
        labels.append(grade)

        record = {
            **patient,
            "image_filename": img_filename,
            "thumbnail_b64": thumb_b64,
            "features": named_feats
        }
        dataset_records.append(record)

        if (idx + 1) % 25 == 0:
            print(f"  Processed {idx + 1}/{len(cohort)} retinal images...")

    X = np.array(feature_matrix, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    print("Fitting PCA and t-SNE dimensionality reduction models...")
    reducer = DRDimensionalityReducer(random_state=42)
    reducer.fit_transform(X, y, FEATURE_NAMES, tsne_perplexity=25.0)

    # Attach coordinates to records
    for i, rec in enumerate(dataset_records):
        rec["pca_2d"] = [float(reducer.pca_2d_coords[i, 0]), float(reducer.pca_2d_coords[i, 1])]
        rec["pca_3d"] = [float(reducer.pca_3d_coords[i, 0]), float(reducer.pca_3d_coords[i, 1]), float(reducer.pca_3d_coords[i, 2])]
        rec["tsne_2d"] = [float(reducer.tsne_2d_coords[i, 0]), float(reducer.tsne_2d_coords[i, 1])]
        rec["tsne_3d"] = [float(reducer.tsne_3d_coords[i, 0]), float(reducer.tsne_3d_coords[i, 1]), float(reducer.tsne_3d_coords[i, 2])]

    print("Computing quantitative cluster separation metrics...")
    eval_results = evaluate_representations(
        X_high_dim=X,
        pca_2d=reducer.pca_2d_coords,
        pca_3d=reducer.pca_3d_coords,
        tsne_2d=reducer.tsne_2d_coords,
        tsne_3d=reducer.tsne_3d_coords,
        labels=y
    )

    pca_loadings = reducer.get_pca_loadings(top_k=10)

    payload = {
        "metadata": {
            "total_samples": len(dataset_records),
            "feature_dim": len(FEATURE_NAMES),
            "grades": GRADE_NAMES,
            "grade_short": GRADE_SHORT,
            "grade_colors": GRADE_COLORS,
            "feature_names": FEATURE_NAMES
        },
        "patients": dataset_records,
        "evaluation": eval_results,
        "pca_loadings": pca_loadings,
        "variance_summary": reducer.get_summary()
    }

    # Save to data/processed_features.json
    json_path = os.path.join(output_dir, "processed_features.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved dataset JSON: {json_path}")

    # Also save to static/js/data.js for standalone browser support
    js_path = os.path.join("static", "js", "data.js")
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("/* Precomputed Retinal Feature Embeddings & Evaluation Metrics */\n")
        f.write("window.DR_DATASET = ")
        json.dump(payload, f)
        f.write(";\n")
    print(f"Saved standalone frontend data JS: {js_path}")

    return payload

if __name__ == "__main__":
    build_dataset(patients_per_grade=30)
