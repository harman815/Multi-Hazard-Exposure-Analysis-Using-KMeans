"""
FastAPI REST Service for Explainable Diabetic Retinopathy Screening.
Provides real-time endpoints for dataset retrieval, dynamic t-SNE recomputation,
PCA loadings analysis, and uploaded fundus image diagnostic feature projection.
"""

import os
import io
import json
import base64
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend.feature_extraction import extract_features_from_image, FEATURE_NAMES
from backend.dimensionality_reduction import DRDimensionalityReducer
from backend.fundus_generator import GRADE_NAMES, GRADE_SHORT, GRADE_COLORS

app = FastAPI(
    title="Explainable Diabetic Retinopathy Screening API",
    description="PCA and t-SNE Manifold Visualization & Feature Extraction for Retinal Images",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global dataset cache and reducer instance
DATA_PATH = os.path.join("data", "processed_features.json")
cached_data = None
reducer_instance = None

def load_or_init_data():
    global cached_data, reducer_instance
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            cached_data = json.load(f)

        # Initialize and fit reducer instance for live query projections
        patients = cached_data["patients"]
        X = np.array([[p["features"][fn] for fn in FEATURE_NAMES] for p in patients], dtype=np.float32)
        y = np.array([p["grade"] for p in patients], dtype=np.int32)

        reducer_instance = DRDimensionalityReducer(random_state=42)
        reducer_instance.fit_transform(X, y, FEATURE_NAMES, tsne_perplexity=25.0)
        print(f"Loaded {len(patients)} retinal patient records into memory.")
    else:
        print("Warning: data/processed_features.json not found yet. Run dataset_builder first.")

@app.on_event("startup")
def startup_event():
    load_or_init_data()

@app.get("/api/dataset")
def get_dataset():
    if not cached_data:
        load_or_init_data()
    if not cached_data:
        raise HTTPException(status_code=503, detail="Dataset not initialized yet")
    return cached_data

@app.get("/api/metrics")
def get_metrics():
    if not cached_data:
        load_or_init_data()
    return cached_data.get("evaluation", {})

@app.get("/api/pca-loadings")
def get_pca_loadings():
    if not cached_data:
        load_or_init_data()
    return cached_data.get("pca_loadings", {})

class TSNEParams(BaseModel):
    perplexity: float = 25.0
    learning_rate: str = "auto"
    n_iter: int = 1000

@app.post("/api/recompute-tsne")
def recompute_tsne(params: TSNEParams):
    global reducer_instance, cached_data
    if not reducer_instance:
        load_or_init_data()
    if not reducer_instance:
        raise HTTPException(status_code=503, detail="Reducer not initialized")

    res = reducer_instance.recompute_tsne(
        perplexity=params.perplexity,
        learning_rate=params.learning_rate,
        n_iter=params.n_iter
    )

    # Update patient coordinates in cached_data
    new_coords = res["tsne_2d"]
    for i, p in enumerate(cached_data["patients"]):
        p["tsne_2d"] = new_coords[i]

    return {
        "status": "success",
        "kl_divergence": res["kl_divergence"],
        "perplexity_used": res["perplexity_used"],
        "coordinates": new_coords
    }

@app.post("/api/analyze-image")
async def analyze_image(
    file: UploadFile = File(None),
    image_base64: str = Form(None)
):
    global reducer_instance
    if not reducer_instance:
        load_or_init_data()
    if not reducer_instance:
        raise HTTPException(status_code=503, detail="Reducer not initialized")

    try:
        if file:
            contents = await file.read()
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        elif image_base64:
            if "," in image_base64:
                image_base64 = image_base64.split(",")[1]
            contents = base64.b64decode(image_base64)
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        else:
            raise HTTPException(status_code=400, detail="No image provided")

        # 1. High-dimensional biomarker extraction
        feat_res = extract_features_from_image(pil_img)
        vec = feat_res["vector"]
        named_feats = feat_res["named_features"]

        # 2. Out-of-sample projection into PCA and t-SNE spaces
        proj = reducer_instance.project_query(vec)

        # 3. Clinical explainability report generation
        pred_grade = proj["predicted_grade"]
        confidences = proj["confidence_scores"]

        # Clinical biomarker risk assessment
        biomarker_risks = {
            "microaneurysms": {
                "val": round(named_feats.get("microaneurysm_count_est", 0), 1),
                "severity": "High" if named_feats.get("microaneurysm_count_est", 0) > 20 else "Moderate" if named_feats.get("microaneurysm_count_est", 0) > 5 else "Low",
                "normal_range": "< 3 lesions"
            },
            "hemorrhages": {
                "val": round(named_feats.get("hemorrhage_area_ratio", 0) * 100, 2),
                "severity": "Severe" if named_feats.get("hemorrhage_area_ratio", 0) > 0.05 else "Moderate" if named_feats.get("hemorrhage_area_ratio", 0) > 0.01 else "Minimal",
                "normal_range": "< 0.5% area"
            },
            "hard_exudates": {
                "val": round(named_feats.get("hard_exudate_area_ratio", 0) * 100, 2),
                "severity": "Significant" if named_feats.get("hard_exudate_area_ratio", 0) > 0.03 else "Mild" if named_feats.get("hard_exudate_area_ratio", 0) > 0.005 else "None",
                "normal_range": "0.0% area"
            },
            "vessel_tortuosity": {
                "val": round(named_feats.get("vessel_tortuosity_proxy", 0), 2),
                "severity": "High" if named_feats.get("vessel_tortuosity_proxy", 0) > 18 else "Normal",
                "normal_range": "8 - 14"
            },
            "texture_contrast": {
                "val": round(named_feats.get("glcm_contrast", 0), 2),
                "severity": "Elevated" if named_feats.get("glcm_contrast", 0) > 6 else "Normal",
                "normal_range": "1.0 - 4.5"
            }
        }

        # Nearest patient profiles
        nearest_patients = []
        for n_idx in proj["neighbor_indices"]:
            p = cached_data["patients"][n_idx]
            nearest_patients.append({
                "patient_id": p["patient_id"],
                "grade": p["grade"],
                "grade_name": p["grade_name"],
                "age": p["age"],
                "hba1c": p["hba1c"],
                "tsne_2d": p["tsne_2d"],
                "pca_2d": p["pca_2d"]
            })

        return {
            "status": "success",
            "prediction": {
                "grade": pred_grade,
                "grade_name": GRADE_NAMES[pred_grade],
                "grade_short": GRADE_SHORT[pred_grade],
                "grade_color": GRADE_COLORS[pred_grade],
                "confidence": round(confidences.get(pred_grade, 0.0) * 100, 1),
                "confidence_distribution": {g: round(v * 100, 1) for g, v in confidences.items()}
            },
            "projections": {
                "pca_2d": proj["pca_2d"],
                "pca_3d": proj["pca_3d"],
                "tsne_2d": proj["tsne_2d"],
                "tsne_3d": proj["tsne_3d"]
            },
            "biomarker_risks": biomarker_risks,
            "nearest_neighbors": nearest_patients,
            "raw_features": named_feats
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class BiomarkerInput(BaseModel):
    age: float = 58.0
    diabetes_duration_years: float = 10.0
    hba1c: float = 7.5
    systolic_bp: float = 135.0
    microaneurysm_count_est: float = 8.0
    hemorrhage_area_ratio: float = 0.015
    hard_exudate_area_ratio: float = 0.008
    vessel_density: float = 0.14
    vessel_tortuosity_proxy: float = 12.5
    glcm_contrast: float = 3.2
    shannon_entropy: float = 4.1

@app.post("/api/analyze-biomarkers")
def analyze_biomarkers(data: BiomarkerInput):
    global reducer_instance, cached_data
    if not reducer_instance:
        load_or_init_data()
    if not reducer_instance:
        raise HTTPException(status_code=503, detail="Reducer not initialized")

    try:
        # Create full 38-D feature vector matching FEATURE_NAMES
        # Use mean feature vector of nearest matching grade from dataset as background baseline
        # and override with provided numerical values
        in_dict = data.dict()
        
        # Estimate likely baseline grade from microaneurysms, hemorrhages, exudates
        ma = in_dict["microaneurysm_count_est"]
        hm = in_dict["hemorrhage_area_ratio"]
        he = in_dict["hard_exudate_area_ratio"]
        tort = in_dict["vessel_tortuosity_proxy"]

        if tort > 22 or hm > 0.07 or ma > 45:
            baseline_grade = 4
        elif hm > 0.035 or ma > 25:
            baseline_grade = 3
        elif he > 0.005 or hm > 0.008 or ma > 10:
            baseline_grade = 2
        elif ma > 2:
            baseline_grade = 1
        else:
            baseline_grade = 0

        # Grab representative patient features as baseline template
        template_patient = next((p for p in cached_data["patients"] if p["grade"] == baseline_grade), cached_data["patients"][0])
        synthetic_features = template_patient["features"].copy()

        # Update with direct user numerical inputs
        synthetic_features["microaneurysm_count_est"] = in_dict["microaneurysm_count_est"]
        synthetic_features["hemorrhage_area_ratio"] = in_dict["hemorrhage_area_ratio"]
        synthetic_features["hard_exudate_area_ratio"] = in_dict["hard_exudate_area_ratio"]
        synthetic_features["vessel_density"] = in_dict["vessel_density"]
        synthetic_features["vessel_tortuosity_proxy"] = in_dict["vessel_tortuosity_proxy"]
        synthetic_features["glcm_contrast"] = in_dict["glcm_contrast"]
        synthetic_features["shannon_entropy"] = in_dict["shannon_entropy"]
        synthetic_features["green_vessel_gradient"] = in_dict["vessel_tortuosity_proxy"] * 1.2
        synthetic_features["bottom_hat_red_energy"] = in_dict["microaneurysm_count_est"] * 15.0

        vec = [synthetic_features[fn] for fn in FEATURE_NAMES]

        # Project into PCA & t-SNE
        proj = reducer_instance.project_query(vec)
        pred_grade = proj["predicted_grade"]
        confidences = proj["confidence_scores"]

        # Clinical referral recommendations
        referral_plans = {
            0: {
                "action": "Annual Routine Diabetic Eye Exam",
                "urgency": "Routine",
                "timeline": "12 Months",
                "details": "No evidence of retinopathy. Maintain optimal glycemic (HbA1c < 7.0%) and blood pressure control."
            },
            1: {
                "action": "Close Monitoring & Glycemic Optimization",
                "urgency": "Low",
                "timeline": "9 - 12 Months",
                "details": "Isolated microaneurysms detected. Repeat dilated fundus exam in 9-12 months. Primary care review of diabetes regimen."
            },
            2: {
                "action": "Comprehensive Ophthalmology Consultation",
                "urgency": "Moderate",
                "timeline": "3 - 6 Months",
                "details": "Moderate NPDR with exudates/hemorrhages. High risk of progression. Optical Coherence Tomography (OCT) recommended to rule out Diabetic Macular Edema (DME)."
            },
            3: {
                "action": "Urgent Retinal Specialist Referral",
                "urgency": "High",
                "timeline": "2 - 4 Weeks",
                "details": "Severe NPDR (high conversion risk to PDR within 1 year). Immediate fluorescein angiography and evaluation for proactive intervention."
            },
            4: {
                "action": "Immediate Vitreoretinal Intervention",
                "urgency": "Critical",
                "timeline": "Within 48 - 72 Hours",
                "details": "Proliferative Diabetic Retinopathy. High risk of catastrophic vision loss. Candidate for Panretinal Photocoagulation (PRP) laser or Intravitreal Anti-VEGF injections."
            }
        }

        # Nearest patient profiles
        nearest_patients = []
        for n_idx in proj["neighbor_indices"]:
            p = cached_data["patients"][n_idx]
            nearest_patients.append({
                "patient_id": p["patient_id"],
                "grade": p["grade"],
                "grade_name": p["grade_name"],
                "age": p["age"],
                "hba1c": p["hba1c"],
                "tsne_2d": p["tsne_2d"],
                "pca_2d": p["pca_2d"]
            })

        return {
            "status": "success",
            "prediction": {
                "grade": pred_grade,
                "grade_name": GRADE_NAMES[pred_grade],
                "grade_short": GRADE_SHORT[pred_grade],
                "grade_color": GRADE_COLORS[pred_grade],
                "confidence": round(confidences.get(pred_grade, 0.0) * 100, 1),
                "confidence_distribution": {g: round(v * 100, 1) for g, v in confidences.items()}
            },
            "referral_plan": referral_plans[pred_grade],
            "projections": {
                "pca_2d": proj["pca_2d"],
                "pca_3d": proj["pca_3d"],
                "tsne_2d": proj["tsne_2d"],
                "tsne_3d": proj["tsne_3d"]
            },
            "nearest_neighbors": nearest_patients,
            "biomarker_summary": in_dict
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Static file serving
app.mount("/static", StaticFiles(directory="static"), name="static")
if os.path.exists("assets"):
    app.mount("/assets", StaticFiles(directory="assets"), name="assets")
if os.path.exists("sample_images"):
    app.mount("/sample_images", StaticFiles(directory="sample_images"), name="sample_images")
if os.path.exists("css"):
    app.mount("/css", StaticFiles(directory="css"), name="css")
if os.path.exists("js"):
    app.mount("/js", StaticFiles(directory="js"), name="js")
app.mount("/data/sample_images", StaticFiles(directory="data/sample_images"), name="sample_images_data")

@app.get("/")
def serve_index():
    return FileResponse("static/index.html")
