import cv2
import numpy as np
import os
import glob

def crop_roi_with_zero_padding(image, center_x, center_y, target_w=128, target_h=64):
    img_h, img_w = image.shape[:2]

    x1 = int(center_x - target_w // 2)
    x2 = int(center_x + target_w // 2)
    y1 = int(center_y - target_h // 2)
    y2 = int(center_y + target_h // 2)

    if len(image.shape) == 3:
        canvas = np.zeros((target_h, target_w, image.shape[2]), dtype=image.dtype)
    else:
        canvas = np.zeros((target_h, target_w), dtype=image.dtype)

    valid_x1 = max(0, x1)
    valid_x2 = min(img_w, x2)
    valid_y1 = max(0, y1)
    valid_y2 = min(img_h, y2)

    if valid_x1 >= valid_x2 or valid_y1 >= valid_y2:
        return canvas

    canvas_x1 = valid_x1 - x1
    canvas_x2 = canvas_x1 + (valid_x2 - valid_x1)
    canvas_y1 = valid_y1 - y1
    canvas_y2 = canvas_y1 + (valid_y2 - valid_y1)

    canvas[canvas_y1:canvas_y2, canvas_x1:canvas_x2] = image[valid_y1:valid_y2, valid_x1:valid_x2]

    return canvas

def batch_process_cropping(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_paths = glob.glob(os.path.join(input_folder, "*.[pj][np]g"))

    if not image_paths:
        print(f"Warning: No images found in {input_folder}!")
        return

    print(f"Starting processing, found {len(image_paths)} images in total...")

    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img_h, img_w = img.shape[:2]

        cx = img_w // 2
        cy = img_h // 2

        cropped_img = crop_roi_with_zero_padding(img, cx, cy, target_w=128, target_h=64)

        filename = os.path.basename(img_path)
        save_path = os.path.join(output_folder, f"cropped_{filename}")
        cv2.imwrite(save_path, cropped_img)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    INPUT_DIR = "./raw_ultrasound_images"
    OUTPUT_DIR = "./cropped_128x64_images"

    batch_process_cropping(INPUT_DIR, OUTPUT_DIR)