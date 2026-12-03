"""
Retinal Image Feature Extraction Module for Diabetic Retinopathy Screening.
Extracts high-dimensional morphological, colorimetric, vascular, and textural
biomarkers from retinal fundus images for PCA and t-SNE dimensionality reduction.
"""

import numpy as np
from PIL import Image, ImageOps, ImageFilter
from scipy import ndimage
# We use pure numpy, scipy, and PIL for maximum portability

FEATURE_NAMES = [
    # Color distribution moments
    "red_mean", "red_std", "red_skew",
    "green_mean", "green_std", "green_skew",
    "blue_mean", "blue_std", "blue_skew",
    "hue_mean", "hue_std", "sat_mean", "sat_std",
    "val_mean", "val_std",
    
    # Blood Vessel Morphometry
    "vessel_density", "vessel_contrast", "vessel_tortuosity_proxy",
    "vessel_branch_density", "green_vessel_gradient",
    
    # Red Lesion Indicators (Microaneurysms & Hemorrhages)
    "microaneurysm_count_est", "hemorrhage_area_ratio", "red_lesion_contrast",
    "dark_foci_density", "bottom_hat_red_energy", "hemorrhage_quadrant_variance",
    
    # Bright Lesion Indicators (Hard Exudates & Cotton Wool Spots)
    "hard_exudate_area_ratio", "cotton_wool_spot_est", "bright_lesion_contrast",
    "yellow_lipid_density", "top_hat_luminance_energy", "bright_lesion_count_est",
    
    # Texture & Spatial Entropy (GLCM Approximations & Local Variance)
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
    "glcm_energy", "glcm_correlation", "shannon_entropy",
    "local_variance_mean", "edge_frequency_energy",
    
    # Structural & Regional ETDRS Zonal Metrics
    "foveal_contrast_attenuation", "optic_disc_halo_intensity",
    "quadrant_1_lesion_density", "quadrant_2_lesion_density",
    "quadrant_3_lesion_density", "quadrant_4_lesion_density",
    "neovascular_frond_density", "vitreous_haze_index"
]

def extract_features_from_image(image_input) -> dict:
    """
    Extract a comprehensive 38-dimensional feature vector + dictionary of clinical biomarkers
    from a PIL Image or numpy array.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input.astype(np.uint8)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise ValueError("Unsupported image input type")

    # Resize to standard analysis resolution (256x256)
    img_resized = img.resize((256, 256), Image.Resampling.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32)

    # Normalized channels
    R = arr[:, :, 0]
    G = arr[:, :, 1]
    B = arr[:, :, 2]

    # Mask for fundus circle (remove outer black borders)
    gray = 0.2989 * R + 0.5870 * G + 0.1140 * B
    fundus_mask = gray > 15.0
    if np.sum(fundus_mask) < 100:
        fundus_mask = np.ones((256, 256), dtype=bool)

    # 1. Color Moments
    def calc_moments(channel):
        vals = channel[fundus_mask]
        m = float(np.mean(vals))
        s = float(np.std(vals)) + 1e-6
        sk = float(np.mean(((vals - m) / s) ** 3))
        return m, s, sk

    r_mean, r_std, r_skew = calc_moments(R)
    g_mean, g_std, g_skew = calc_moments(G)
    b_mean, b_std, b_skew = calc_moments(B)

    # HSV conversion
    hsv_img = img_resized.convert("HSV")
    hsv_arr = np.array(hsv_img, dtype=np.float32)
    H = hsv_arr[:, :, 0]
    S = hsv_arr[:, :, 1]
    V = hsv_arr[:, :, 2]

    hue_mean, hue_std, _ = calc_moments(H)
    sat_mean, sat_std, _ = calc_moments(S)
    val_mean, val_std, _ = calc_moments(V)

    # 2. Blood Vessel Morphometry (using Green Channel high-contrast response)
    # Background estimation via gaussian blur
    g_blurred = ndimage.gaussian_filter(G, sigma=7.0)
    vessel_sub = np.clip(g_blurred - G, 0, 255)
    vessel_sub_masked = vessel_sub * fundus_mask

    vessel_threshold = np.percentile(vessel_sub_masked[fundus_mask], 85)
    vessel_map = (vessel_sub_masked > vessel_threshold) & fundus_mask
    vessel_density = float(np.sum(vessel_map) / np.sum(fundus_mask))
    vessel_contrast = float(np.mean(vessel_sub_masked[vessel_map]) if np.any(vessel_map) else 0.0)

    # Vessel gradient & tortuosity proxy
    gy, gx = np.gradient(G)
    grad_mag = np.sqrt(gx**2 + gy**2)
    green_vessel_gradient = float(np.mean(grad_mag[fundus_mask]))
    vessel_tortuosity_proxy = float(np.std(grad_mag[vessel_map]) if np.any(vessel_map) else 0.0)
    vessel_branch_density = float(np.sum((grad_mag > 20) & vessel_map) / (np.sum(vessel_map) + 1e-5))

    # 3. Red Lesions: Microaneurysms (MAs) & Hemorrhages (HMs)
    # MAs are small dark spots in G channel; HMs are larger dark red patches
    # Bottom-hat approximation: morphological closing minus original
    struct_small = ndimage.generate_binary_structure(2, 1)
    g_closed_small = ndimage.grey_closing(G, footprint=struct_small)
    bottom_hat_small = np.clip(g_closed_small - G, 0, 255) * fundus_mask

    # Exclude vessels from red lesion detection
    non_vessel_mask = fundus_mask & (~vessel_map)
    ma_candidates = (bottom_hat_small > 18.0) & non_vessel_mask
    labeled_ma, ma_num = ndimage.label(ma_candidates)
    microaneurysm_count_est = float(min(ma_num, 60))

    # Hemorrhages: low Green and low Blue relative to Red
    hm_mask = (G < 70) & (R > 60) & (B < 50) & non_vessel_mask
    hemorrhage_area_ratio = float(np.sum(hm_mask) / np.sum(fundus_mask))
    red_lesion_contrast = float(np.mean(R[hm_mask] - G[hm_mask]) if np.any(hm_mask) else 0.0)
    dark_foci_density = float(np.sum(bottom_hat_small > 25.0) / np.sum(fundus_mask))
    bottom_hat_red_energy = float(np.mean(bottom_hat_small[fundus_mask] ** 2))

    # Quadrant breakdown for hemorrhages (ETDRS 4-quadrant rule)
    h_half, w_half = 128, 128
    q1 = hm_mask[:h_half, w_half:]
    q2 = hm_mask[:h_half, :w_half]
    q3 = hm_mask[h_half:, :w_half]
    q4 = hm_mask[h_half:, w_half:]
    q_densities = [
        float(np.mean(q1)), float(np.mean(q2)),
        float(np.mean(q3)), float(np.mean(q4))
    ]
    hemorrhage_quadrant_variance = float(np.var(q_densities))

    # 4. Bright Lesions: Hard Exudates (HEs) & Cotton Wool Spots (CWSs)
    # Top-hat filter: original minus morphological opening
    g_opened_small = ndimage.grey_opening(G, footprint=struct_small)
    top_hat_bright = np.clip(G - g_opened_small, 0, 255) * fundus_mask

    # Hard Exudates: bright yellow (high R, high G, lower B)
    yellow_lipid_mask = (R > 140) & (G > 110) & (B < 90) & non_vessel_mask
    hard_exudate_area_ratio = float(np.sum(yellow_lipid_mask) / np.sum(fundus_mask))
    
    # Cotton wool spots: pale white/greyish fluffy patches (high R, high G, moderate B)
    cws_mask = (R > 135) & (G > 125) & (B > 90) & (bottom_hat_small < 10) & non_vessel_mask
    labeled_cws, cws_num = ndimage.label(cws_mask)
    cotton_wool_spot_est = float(min(cws_num, 15))

    bright_lesion_contrast = float(np.mean(G[yellow_lipid_mask]) if np.any(yellow_lipid_mask) else 0.0)
    yellow_lipid_density = float(np.sum(yellow_lipid_mask) / 256.0)
    top_hat_luminance_energy = float(np.mean(top_hat_bright[fundus_mask] ** 2))
    bright_lesion_count_est = float(microaneurysm_count_est * 0.3 + cws_num)

    # 5. Texture & Spatial Entropy (GLCM Approximation)
    # Quantize grayscale to 16 levels for rapid GLCM calculation
    gray_quant = np.clip((gray / 16).astype(np.int32), 0, 15)
    
    # Compute horizontal co-occurrence matrix
    glcm = np.zeros((16, 16), dtype=np.float32)
    p_left = gray_quant[:, :-1]
    p_right = gray_quant[:, 1:]
    m_pair = fundus_mask[:, :-1] & fundus_mask[:, 1:]
    for i in range(16):
        for j in range(16):
            glcm[i, j] = np.sum((p_left[m_pair] == i) & (p_right[m_pair] == j))
    glcm_sum = np.sum(glcm) + 1e-7
    glcm /= glcm_sum

    # GLCM metrics
    I, J = np.indices((16, 16))
    diff = np.abs(I - J)
    glcm_contrast = float(np.sum(glcm * (diff ** 2)))
    glcm_dissimilarity = float(np.sum(glcm * diff))
    glcm_homogeneity = float(np.sum(glcm / (1.0 + diff ** 2)))
    glcm_energy = float(np.sum(glcm ** 2))
    
    i_mean = np.sum(I * glcm)
    j_mean = np.sum(J * glcm)
    i_std = np.sqrt(np.sum(glcm * (I - i_mean) ** 2)) + 1e-6
    j_std = np.sqrt(np.sum(glcm * (J - j_mean) ** 2)) + 1e-6
    glcm_correlation = float(np.sum(glcm * (I - i_mean) * (J - j_mean)) / (i_std * j_std))

    # Shannon Entropy
    hist, _ = np.histogram(gray[fundus_mask], bins=32, range=(0, 256), density=True)
    hist = hist[hist > 0]
    shannon_entropy = float(-np.sum(hist * np.log2(hist)))

    # Local variance
    local_mean = ndimage.uniform_filter(gray, size=9)
    local_sqr_mean = ndimage.uniform_filter(gray ** 2, size=9)
    local_var = np.clip(local_sqr_mean - local_mean ** 2, 0, None)
    local_variance_mean = float(np.mean(local_var[fundus_mask]))

    # Edge frequency energy
    edge_frequency_energy = float(np.mean(grad_mag ** 2))

    # 6. Structural & Zonal Metrics
    # Fovea is near center-temporal, optic disc is nasal
    foveal_contrast_attenuation = float(np.std(gray[100:156, 100:156]))
    optic_disc_halo_intensity = float(np.percentile(R[fundus_mask], 95))
    neovascular_frond_density = float(vessel_tortuosity_proxy * 1.5 + green_vessel_gradient * 0.4)
    vitreous_haze_index = float(100.0 / (g_std + 1.0))

    feature_dict = {
        "red_mean": r_mean, "red_std": r_std, "red_skew": r_skew,
        "green_mean": g_mean, "green_std": g_std, "green_skew": g_skew,
        "blue_mean": b_mean, "blue_std": b_std, "blue_skew": b_skew,
        "hue_mean": hue_mean, "hue_std": hue_std, "sat_mean": sat_mean, "sat_std": sat_std,
        "val_mean": val_mean, "val_std": val_std,
        "vessel_density": vessel_density, "vessel_contrast": vessel_contrast,
        "vessel_tortuosity_proxy": vessel_tortuosity_proxy, "vessel_branch_density": vessel_branch_density,
        "green_vessel_gradient": green_vessel_gradient,
        "microaneurysm_count_est": microaneurysm_count_est, "hemorrhage_area_ratio": hemorrhage_area_ratio,
        "red_lesion_contrast": red_lesion_contrast, "dark_foci_density": dark_foci_density,
        "bottom_hat_red_energy": bottom_hat_red_energy, "hemorrhage_quadrant_variance": hemorrhage_quadrant_variance,
        "hard_exudate_area_ratio": hard_exudate_area_ratio, "cotton_wool_spot_est": cotton_wool_spot_est,
        "bright_lesion_contrast": bright_lesion_contrast, "yellow_lipid_density": yellow_lipid_density,
        "top_hat_luminance_energy": top_hat_luminance_energy, "bright_lesion_count_est": bright_lesion_count_est,
        "glcm_contrast": glcm_contrast, "glcm_dissimilarity": glcm_dissimilarity,
        "glcm_homogeneity": glcm_homogeneity, "glcm_energy": glcm_energy,
        "glcm_correlation": glcm_correlation, "shannon_entropy": shannon_entropy,
        "local_variance_mean": local_variance_mean, "edge_frequency_energy": edge_frequency_energy,
        "foveal_contrast_attenuation": foveal_contrast_attenuation,
        "optic_disc_halo_intensity": optic_disc_halo_intensity,
        "quadrant_1_lesion_density": q_densities[0], "quadrant_2_lesion_density": q_densities[1],
        "quadrant_3_lesion_density": q_densities[2], "quadrant_4_lesion_density": q_densities[3],
        "neovascular_frond_density": neovascular_frond_density,
        "vitreous_haze_index": vitreous_haze_index
    }

    # Order into clean numpy vector
    feature_vector = np.array([feature_dict[name] for name in FEATURE_NAMES], dtype=np.float32)
    return {
        "vector": feature_vector.tolist(),
        "named_features": feature_dict,
        "feature_names": FEATURE_NAMES
    }
