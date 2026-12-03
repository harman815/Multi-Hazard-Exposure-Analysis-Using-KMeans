"""
Synthetic Retinal Fundus Image Generator for Diabetic Retinopathy Simulation.
Generates realistic 256x256 fundus images for the 5 international clinical DR grades:
Grade 0: No DR (Normal Retina)
Grade 1: Mild NPDR (Microaneurysms only)
Grade 2: Moderate NPDR (Microaneurysms, hemorrhages, hard exudates)
Grade 3: Severe NPDR (Severe 4-quadrant hemorrhages, cotton wool spots)
Grade 4: Proliferative DR (Neovascularization, extensive hemorrhages, vitreous haze)
"""

import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GRADE_NAMES = {
    0: "No Diabetic Retinopathy (Grade 0)",
    1: "Mild Non-Proliferative DR (Grade 1)",
    2: "Moderate Non-Proliferative DR (Grade 2)",
    3: "Severe Non-Proliferative DR (Grade 3)",
    4: "Proliferative Diabetic Retinopathy (Grade 4)"
}

GRADE_SHORT = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR"
}

GRADE_COLORS = {
    0: "#10b981",  # Emerald Green
    1: "#06b6d4",  # Cyan
    2: "#f59e0b",  # Amber
    3: "#f97316",  # Orange
    4: "#ef4444"   # Crimson Red
}

def generate_fundus_image(grade: int, seed: int = None, size: int = 256) -> Image.Image:
    """
    Synthesize an anatomically and pathologically realistic retinal fundus image.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # 1. Base retinal canvas (circular aperture with fundus hue)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    center = size / 2.0
    radius = (size / 2.0) - 8.0

    y, x = np.ogrid[:size, :size]
    dist_from_center = np.sqrt((x - center)**2 + (y - center)**2)
    fundus_mask = dist_from_center <= radius

    # Background pigmentation: warm reddish-orange fundus with subtle peripheral darkening
    base_r = 175.0 + random.uniform(-10, 10)
    base_g = 70.0 + random.uniform(-6, 8)
    base_b = 30.0 + random.uniform(-5, 5)

    vignette = np.clip(1.0 - 0.45 * (dist_from_center / radius)**2, 0.2, 1.0)
    canvas[:, :, 0] = base_r * vignette
    canvas[:, :, 1] = base_g * vignette
    canvas[:, :, 2] = base_b * vignette

    # Subtle choroidal texture / pigmentation mottling
    noise = np.random.normal(0, 4.0, (size, size))
    canvas[:, :, 0] += noise * 0.8
    canvas[:, :, 1] += noise * 0.4
    canvas[:, :, 2] += noise * 0.2

    # 2. Optic Disc (bright yellowish oval, nasal side)
    disc_x = int(center - radius * 0.48)
    disc_y = int(center + random.uniform(-12, 12))
    disc_rx = int(size * 0.08)
    disc_ry = int(size * 0.09)

    disc_dist = ((x - disc_x) / disc_rx)**2 + ((y - disc_y) / disc_ry)**2
    disc_mask = disc_dist <= 1.0
    cup_mask = disc_dist <= 0.35

    # Disc color: pale pinkish-yellow
    canvas[disc_mask, 0] = np.clip(canvas[disc_mask, 0] + 75.0, 0, 255)
    canvas[disc_mask, 1] = np.clip(canvas[disc_mask, 1] + 80.0, 0, 240)
    canvas[disc_mask, 2] = np.clip(canvas[disc_mask, 2] + 45.0, 0, 200)

    # Physiological cup (central brightness)
    canvas[cup_mask, 0] = np.clip(canvas[cup_mask, 0] + 25.0, 0, 255)
    canvas[cup_mask, 1] = np.clip(canvas[cup_mask, 1] + 30.0, 0, 255)
    canvas[cup_mask, 2] = np.clip(canvas[cup_mask, 2] + 20.0, 0, 255)

    # 3. Fovea & Macula (dark, avascular reddish brown zone, temporal side)
    macula_x = int(center + radius * 0.25)
    macula_y = int(center + random.uniform(-6, 6))
    macula_rx = int(size * 0.12)
    macula_ry = int(size * 0.12)

    macula_dist = ((x - macula_x) / macula_rx)**2 + ((y - macula_y) / macula_ry)**2
    macula_gradient = np.clip(1.0 - np.exp(-macula_dist * 1.8), 0.55, 1.0)
    canvas[:, :, 0] *= macula_gradient
    canvas[:, :, 1] *= macula_gradient * 0.95
    canvas[:, :, 2] *= macula_gradient * 0.9

    # Convert to PIL Image for drawing vascular tree & pathological lesions
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # 4. Vascular Tree (branching retinal arterioles & venules radiating from optic disc)
    vessel_color = (110, 25, 15)  # Dark deoxygenated red
    arcade_routes = [
        # Superior temporal arcade (curves towards macula)
        [(disc_x, disc_y), (disc_x + 35, disc_y - 45), (disc_x + 95, disc_y - 60), (disc_x + 155, disc_y - 35), (disc_x + 190, disc_y - 10)],
        # Inferior temporal arcade (curves below macula)
        [(disc_x, disc_y), (disc_x + 40, disc_y + 45), (disc_x + 100, disc_y + 60), (disc_x + 160, disc_y + 35), (disc_x + 195, disc_y + 10)],
        # Superior nasal arcade
        [(disc_x, disc_y), (disc_x - 30, disc_y - 45), (disc_x - 65, disc_y - 75)],
        # Inferior nasal arcade
        [(disc_x, disc_y), (disc_x - 30, disc_y + 45), (disc_x - 65, disc_y + 75)],
        # Central retinal branches
        [(disc_x, disc_y), (disc_x + 45, disc_y - 8)],
        [(disc_x, disc_y), (disc_x + 50, disc_y + 10)]
    ]

    for route in arcade_routes:
        # Draw main trunk
        draw.line(route, fill=vessel_color, width=3)
        # Draw tributary branches
        for i in range(1, len(route) - 1):
            pt = route[i]
            bx = pt[0] + random.randint(10, 25)
            by = pt[1] + random.randint(-20, 20)
            draw.line([pt, (bx, by)], fill=vessel_color, width=2)
            # Capillary offshoot
            if random.random() > 0.4:
                cx = bx + random.randint(8, 18)
                cy = by + random.randint(-15, 15)
                draw.line([(bx, by), (cx, cy)], fill=vessel_color, width=1)

    # Pathological lesions injected according to DR severity grade
    # Grade 0: Pristine retina, no lesions.
    # Grade 1: Microaneurysms only (3-8 tiny punctate dark red dots, 1-2 pixels)
    if grade >= 1:
        ma_count = {1: random.randint(4, 9), 2: random.randint(14, 25), 3: random.randint(28, 45), 4: random.randint(35, 60)}[grade]
        for _ in range(ma_count):
            mx = int(center + random.uniform(-radius * 0.75, radius * 0.75))
            my = int(center + random.uniform(-radius * 0.75, radius * 0.75))
            if (mx - center)**2 + (my - center)**2 < (radius - 15)**2:
                # Don't place directly in optic disc center
                if (mx - disc_x)**2 + (my - disc_y)**2 > disc_rx**2:
                    draw.ellipse([mx-1, my-1, mx+1, my+1], fill=(85, 12, 10))

    # Grade 2: Moderate NPDR (Hard Exudates + Blot Hemorrhages + few Cotton Wool spots)
    if grade >= 2:
        # Hard exudates: clusters of bright, sharp yellow-white lipid deposits
        he_clusters = {2: random.randint(3, 6), 3: random.randint(7, 14), 4: random.randint(10, 18)}[grade]
        for _ in range(he_clusters):
            cx = int(macula_x + random.uniform(-40, 50))
            cy = int(macula_y + random.uniform(-40, 40))
            for _ in range(random.randint(4, 10)):
                hx = cx + random.randint(-12, 12)
                hy = cy + random.randint(-12, 12)
                if (hx - center)**2 + (hy - center)**2 < (radius - 20)**2:
                    # Bright yellowish lipid puncta
                    draw.ellipse([hx-1, hy-1, hx+2, hy+2], fill=(245, 230, 95))

        # Blot & flame hemorrhages (larger irregular dark red lesions)
        hm_count = {2: random.randint(3, 7), 3: random.randint(12, 22), 4: random.randint(18, 30)}[grade]
        for _ in range(hm_count):
            hx = int(center + random.uniform(-radius * 0.7, radius * 0.7))
            hy = int(center + random.uniform(-radius * 0.7, radius * 0.7))
            rw = random.randint(3, 7)
            rh = random.randint(2, 6)
            if (hx - center)**2 + (hy - center)**2 < (radius - 20)**2:
                draw.ellipse([hx-rw, hy-rh, hx+rw, hy+rh], fill=(70, 8, 8))

    # Grade 3: Severe NPDR (Extensive 4-quadrant hemorrhages, Cotton Wool Spots, venous dilation)
    if grade >= 3:
        # Cotton Wool Spots: fluffy pale gray/white patches with feathered borders
        cws_count = {3: random.randint(4, 8), 4: random.randint(6, 12)}[grade]
        for _ in range(cws_count):
            wx = int(center + random.uniform(-radius * 0.65, radius * 0.65))
            wy = int(center + random.uniform(-radius * 0.65, radius * 0.65))
            rw = random.randint(5, 10)
            rh = random.randint(4, 8)
            draw.ellipse([wx-rw, wy-rh, wx+rw, wy+rh], fill=(225, 220, 210, 180))

        # Additional multi-quadrant severe blot hemorrhages
        for _ in range(random.randint(10, 18)):
            hx = int(center + random.uniform(-radius * 0.8, radius * 0.8))
            hy = int(center + random.uniform(-radius * 0.8, radius * 0.8))
            rw = random.randint(4, 9)
            rh = random.randint(3, 8)
            draw.ellipse([hx-rw, hy-rh, hx+rw, hy+rh], fill=(60, 6, 6))

    # Grade 4: Proliferative DR (Neovascularization fronds, preretinal hemorrhage, vitreous haze)
    if grade == 4:
        # Neovascularization (NVD at optic disc and NVE along arcades)
        for _ in range(random.randint(3, 6)):
            base_x = disc_x if random.random() > 0.4 else int(disc_x + random.uniform(30, 90))
            base_y = disc_y + random.randint(-30, 30)
            # Tangled delicate vessel net
            net_points = [(base_x, base_y)]
            for _ in range(random.randint(5, 10)):
                last = net_points[-1]
                net_points.append((last[0] + random.randint(-8, 12), last[1] + random.randint(-10, 10)))
            draw.line(net_points, fill=(135, 20, 15), width=1)
            # Second crossing branch
            for pt in net_points[::2]:
                draw.line([pt, (pt[0] + random.randint(-6, 8), pt[1] + random.randint(-8, 8))], fill=(130, 18, 12), width=1)

        # Vitreous / preretinal boat-shaped hemorrhage obscuring retinal details
        vh_x = int(center + random.uniform(-radius * 0.4, radius * 0.4))
        vh_y = int(center + random.uniform(-radius * 0.3, radius * 0.4))
        draw.chord([vh_x-22, vh_y-14, vh_x+22, vh_y+14], start=0, end=180, fill=(50, 4, 4))

    # Apply slight gaussian smooth for natural optical blur
    img = img.filter(ImageFilter.GaussianBlur(radius=0.7))

    # Clean circular aperture cutout (black background outside fundus lens)
    mask_im = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask_im)
    mask_draw.ellipse([int(center - radius), int(center - radius), int(center + radius), int(center + radius)], fill=255)

    final_img = Image.new("RGB", (size, size), (0, 0, 0))
    final_img.paste(img, (0, 0), mask_im)

    return final_img

def generate_patient_cohort(num_patients_per_grade: int = 40, base_seed: int = 42):
    """
    Generate an entire synthetic cohort of retinal fundus images and clinical metadata.
    Returns list of dicts with patient_id, grade, grade_name, grade_color, image_path, metadata.
    """
    cohort = []
    patient_idx = 1001

    for grade in range(5):
        for i in range(num_patients_per_grade):
            seed = base_seed + (grade * 1000) + i
            patient_id = f"RET-{patient_idx:04d}"
            
            # Clinical simulated demographics
            age = int(np.random.normal(58, 9))
            age = max(35, min(84, age))
            diabetes_duration_years = int(max(1, np.random.normal(5 + grade * 3.5, 3)))
            hba1c = round(float(np.clip(np.random.normal(6.5 + grade * 0.8, 0.7), 5.4, 13.5)), 1)
            systolic_bp = int(np.clip(np.random.normal(122 + grade * 7, 10), 105, 195))

            cohort.append({
                "patient_id": patient_id,
                "grade": grade,
                "grade_name": GRADE_NAMES[grade],
                "grade_short": GRADE_SHORT[grade],
                "grade_color": GRADE_COLORS[grade],
                "age": age,
                "diabetes_duration_years": diabetes_duration_years,
                "hba1c": hba1c,
                "systolic_bp": systolic_bp,
                "seed": seed
            })
            patient_idx += 1

    return cohort
