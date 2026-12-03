"""
Generate high-fidelity aesthetic visual assets:
1. Annotated Retinal Fundus Hero Image with glowing clinical callouts
2. Close-up lesion gallery images (Microaneurysm, Hard Exudate, Hemorrhage, Cotton Wool Spot, Neovascularization)
3. Base64 dataset embedding for instant 100% offline image rendering
"""

import os
import base64
import io
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from backend.fundus_generator import generate_fundus_image

def create_visual_assets(output_dir="static/assets"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    # 1. Generate 5 High-Res Showcase Retinal Images (Grades 0 to 4) at 512x512
    showcase_images = {}
    print("Generating 512x512 high-resolution showcase fundus images...")
    for grade in range(5):
        img_512 = generate_fundus_image(grade=grade, seed=100 + grade * 77, size=512)
        fname = f"showcase_grade_{grade}.png"
        path_static = os.path.join(output_dir, fname)
        path_root = os.path.join("assets", fname)
        img_512.save(path_static, "PNG")
        img_512.save(path_root, "PNG")

        buf = io.BytesIO()
        img_512.save(buf, "JPEG", quality=85)
        showcase_images[f"grade_{grade}"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    # 2. Generate Annotated AI Hero Retinal Scan
    print("Creating annotated AI Retinal Fundus hero banner image...")
    hero_base = generate_fundus_image(grade=2, seed=999, size=512)
    hero_annotated = hero_base.copy()
    draw = ImageDraw.Draw(hero_annotated)

    # Draw clinical bounding boxes with futuristic medical cyan/amber accents
    # Optic disc box
    draw.rectangle([60, 200, 160, 310], outline=(6, 182, 212), width=3)
    # Foveal zone
    draw.ellipse([300, 220, 380, 300], outline=(59, 130, 246), width=2)
    # Hard exudates cluster
    draw.rectangle([340, 160, 420, 230], outline=(245, 158, 11), width=3)
    # Blot hemorrhages
    draw.rectangle([180, 110, 260, 190], outline=(239, 68, 68), width=3)

    hero_path_static = os.path.join(output_dir, "hero_retinal_scan.png")
    hero_path_root = os.path.join("assets", "hero_retinal_scan.png")
    hero_annotated.save(hero_path_static, "PNG")
    hero_annotated.save(hero_path_root, "PNG")

    buf_hero = io.BytesIO()
    hero_annotated.save(buf_hero, "JPEG", quality=85)
    showcase_images["hero_annotated"] = "data:image/jpeg;base64," + base64.b64encode(buf_hero.getvalue()).decode("utf-8")

    # 3. Generate Lesion Close-Up Crops (128x128)
    print("Generating microscopic lesion crops...")
    # Microaneurysm crop
    crop_ma = Image.new("RGB", (128, 128), (160, 60, 25))
    d_ma = ImageDraw.Draw(crop_ma)
    d_ma.ellipse([58, 58, 70, 70], fill=(70, 8, 8))
    d_ma.ellipse([80, 35, 88, 43], fill=(75, 10, 10))
    d_ma.ellipse([30, 75, 38, 83], fill=(80, 12, 12))
    crop_ma = crop_ma.filter(ImageFilter.GaussianBlur(0.6))
    crop_ma.save(os.path.join(output_dir, "crop_microaneurysm.png"), "PNG")
    crop_ma.save(os.path.join("assets", "crop_microaneurysm.png"), "PNG")

    # Hard Exudates crop
    crop_he = Image.new("RGB", (128, 128), (155, 55, 20))
    d_he = ImageDraw.Draw(crop_he)
    for _ in range(18):
        x = np.random.randint(20, 108)
        y = np.random.randint(20, 108)
        d_he.ellipse([x, y, x + np.random.randint(3, 7), y + np.random.randint(3, 7)], fill=(250, 235, 90))
    crop_he = crop_he.filter(ImageFilter.GaussianBlur(0.5))
    crop_he.save(os.path.join(output_dir, "crop_hard_exudate.png"), "PNG")
    crop_he.save(os.path.join("assets", "crop_hard_exudate.png"), "PNG")

    # Hemorrhages crop
    crop_hm = Image.new("RGB", (128, 128), (150, 50, 20))
    d_hm = ImageDraw.Draw(crop_hm)
    d_hm.ellipse([30, 35, 85, 75], fill=(60, 5, 5))
    d_hm.ellipse([70, 65, 105, 95], fill=(55, 4, 4))
    crop_hm = crop_hm.filter(ImageFilter.GaussianBlur(0.8))
    crop_hm.save(os.path.join(output_dir, "crop_hemorrhage.png"), "PNG")
    crop_hm.save(os.path.join("assets", "crop_hemorrhage.png"), "PNG")

    # Cotton Wool Spot crop
    crop_cws = Image.new("RGB", (128, 128), (160, 65, 25))
    d_cws = ImageDraw.Draw(crop_cws)
    d_cws.ellipse([35, 35, 95, 85], fill=(225, 220, 210))
    crop_cws = crop_cws.filter(ImageFilter.GaussianBlur(2.0))
    crop_cws.save(os.path.join(output_dir, "crop_cotton_wool.png"), "PNG")
    crop_cws.save(os.path.join("assets", "crop_cotton_wool.png"), "PNG")

    # Neovascularization crop
    crop_nv = Image.new("RGB", (128, 128), (150, 50, 20))
    d_nv = ImageDraw.Draw(crop_nv)
    for _ in range(12):
        pts = [(np.random.randint(20, 100), np.random.randint(20, 100)) for _ in range(5)]
        d_nv.line(pts, fill=(120, 15, 10), width=2)
    crop_nv = crop_nv.filter(ImageFilter.GaussianBlur(0.7))
    crop_nv.save(os.path.join(output_dir, "crop_neovascular.png"), "PNG")
    crop_nv.save(os.path.join("assets", "crop_neovascular.png"), "PNG")

    # Save b64 dictionary into static/js/assets.js so frontend has 100% instant access
    assets_js_path = os.path.join("static", "js", "assets.js")
    with open(assets_js_path, "w", encoding="utf-8") as f:
        f.write("/* High-Resolution Embedded Showcase Retinal Images */\n")
        f.write("window.RETINAL_ASSETS = ")
        json.dump(showcase_images, f)
        f.write(";\n")
    print(f"Saved embedded assets JS: {assets_js_path}")

    # Also update static/js/data.js to include full local relative image paths AND thumbnails
    data_json_path = os.path.join("data", "processed_features.json")
    if os.path.exists(data_json_path):
        with open(data_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Add showcase images to metadata
        data["metadata"]["showcase_b64"] = showcase_images

        with open(data_json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        data_js_path = os.path.join("static", "js", "data.js")
        with open(data_js_path, "w", encoding="utf-8") as f:
            f.write("/* Precomputed Retinal Feature Embeddings & Evaluation Metrics */\n")
            f.write("window.DR_DATASET = ")
            json.dump(data, f)
            f.write(";\n")
        print(f"Updated data.js with showcase images.")

if __name__ == "__main__":
    create_visual_assets()
