import cv2
import numpy as np
import os
import glob
from skimage.filters import threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import thin
from skimage.transform import radon

def gabor_filter_enhancement(img, theta_angle):
    theta = np.deg2rad(theta_angle)
    ksize = 31
    sigma = 4.0
    lambd = 10.0
    gamma = 0.5
    psi = 0
    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)
    gabor_img = cv2.filter2D(img, cv2.CV_8UC3, kernel)
    return gabor_img

def hysteresis_thresholding_filter(gabor_img):
    t_otsu = threshold_otsu(gabor_img)
    th = min(1.2 * t_otsu, 255)
    tl = 0.8 * t_otsu
    ht_edges = apply_hysteresis_threshold(gabor_img, tl, th)
    return (ht_edges * 255).astype(np.uint8)

def image_thinning_zhang_suen(edges_img):
    binary_img = edges_img > 0
    skeleton = thin(binary_img)
    return (skeleton * 255).astype(np.uint8)

def extract_fascicle_slope(skeleton_img):
    theta = np.linspace(0., 180., max(skeleton_img.shape), endpoint=False)
    sinogram = radon(skeleton_img, theta=theta, circle=False)

    max_idx = np.unravel_index(np.argmax(sinogram), sinogram.shape)
    alpha_peak_deg = theta[max_idx[1]]
    alpha_peak_rad = np.deg2rad(alpha_peak_deg)

    if alpha_peak_rad == 0:
        alpha_peak_rad += 1e-6

    k = np.tan(np.pi / 2 - alpha_peak_rad)
    return k, alpha_peak_deg

if __name__ == "__main__":
    input_folder = "./ultrasound_roi_frames"
    image_paths = sorted(glob.glob(os.path.join(input_folder, "*.[pj][np]g")))

    if not image_paths:
        print(f"No images found in folder {input_folder}, please check the path.")
    else:
        print(f"Found {len(image_paths)} ultrasound ROI images for processing. Starting temporal feature extraction...\n")

        fascicle_slope_sequence = []
        current_theta = 45.0

        for idx, img_path in enumerate(image_paths):
            roi_image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if roi_image is None:
                print(f"Failed to read image: {img_path}, skipped.")
                continue

            enhanced_img = gabor_filter_enhancement(roi_image, current_theta)
            edge_img = hysteresis_thresholding_filter(enhanced_img)
            skeleton_img = image_thinning_zhang_suen(edge_img)
            slope_k, peak_angle = extract_fascicle_slope(skeleton_img)

            fascicle_slope_sequence.append(slope_k)
            print(f"Frame [{os.path.basename(img_path)}] | Fascicle angle: {peak_angle:5.2f}° | Slope feature (k): {slope_k:7.4f}")

            current_theta = peak_angle

        print("\nFeature extraction completed!")
        print(f"Length of generated fascicle slope feature sequence: {len(fascicle_slope_sequence)}")