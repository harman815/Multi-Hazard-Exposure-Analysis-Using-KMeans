"""
Main Application Runner for Explainable Diabetic Retinopathy Screening.
Starts the FastAPI backend and serves the interactive frontend.
"""

import sys
import os
import uvicorn

if __name__ == "__main__":
    # Ensure project root is in python path
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    print("=" * 70)
    print("  EXPLAINABLE DIABETIC RETINOPATHY SCREENING")
    print("  PCA & t-SNE High-Dimensional Feature Visualization System")
    print("=" * 70)
    print("  Server starting on: http://127.0.0.1:8000")
    print("  Web Portal:         http://127.0.0.1:8000")
    print("  API Docs:           http://127.0.0.1:8000/docs")
    print("=" * 70)

    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=False)
