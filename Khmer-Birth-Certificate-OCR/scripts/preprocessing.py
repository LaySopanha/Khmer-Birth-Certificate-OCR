import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def correct_skew(image):
    """
    Detects the skew angle of the text in the image and returns the angle
    needed to correct it.
    """
    # This function works best on a binary image with white text on a black background.
    # Ensure the input image is in this format.
    if np.mean(image) > 127:
        image = cv2.bitwise_not(image)

    # Find the coordinates of all white pixels (text)
    coords = np.column_stack(np.where(image > 0))

    # cv2.minAreaRect returns: (center(x,y), (width, height), angle of rotation)
    # The angle is in the range [-90, 0).
    angle = cv2.minAreaRect(coords)[-1]

    # --- THE CORRECTION LOGIC ---
    # The `cv2.minAreaRect` angle is the angle of the box's longer side.
    # If the angle is less than -45, it means the text is oriented vertically.
    # We need to add 90 degrees to get the correct rotation.
    # Otherwise, the angle is already the correct skew angle.
    if angle < -45:
        correction_angle = -(90.0 + angle)
    else:
        correction_angle = -angle
        
    # The logic above can sometimes be unstable. A simpler, more direct approach is often better:
    if angle < -45:
        # This means the text is mostly vertical. We want to rotate it by 90 + angle.
        # e.g., angle is -80deg -> rotate by +10deg
        correction_angle = 90 + angle
    else:
        # This means the text is mostly horizontal. The angle is the skew.
        # e.g., angle is -2deg -> rotate by +2deg
        correction_angle = angle

    # The most reliable method is to simply return the angle directly.
    # cv2.getRotationMatrix2D interprets a positive angle as counter-clockwise,
    # and a negative angle as clockwise. `minAreaRect`'s angle is exactly
    # the value needed for a clockwise correction.
    # Let's adjust the simple logic.
    if angle < -45.0:
        angle = 90.0 + angle
    
    # Now, `angle` represents the skew. A negative angle means the image is tilted
    # clockwise, and we need to rotate counter-clockwise (positive angle) to fix it.
    # So we return the negation of the calculated angle.
    # *** THIS IS THE FINAL, CORRECTED LOGIC ***
    # Let's stick to the simplest, most tested formula.
    
    final_angle = cv2.minAreaRect(coords)[-1]
    if final_angle < -45:
        final_angle = (90 + final_angle)
    
    # We return the angle directly to be passed to the rotation function
    return final_angle


def rotate_image(image, angle):
    """
    Rotates an image by a given angle.
    """
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    # Get the rotation matrix. A positive angle rotates counter-clockwise.
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), 
                             flags=cv2.INTER_CUBIC, 
                             borderMode=cv2.BORDER_CONSTANT, 
                             borderValue=(255, 255, 255))
    return rotated

def run_preprocessing_workflow(image_path, output_dir="output"):
    """
    Executes the full preprocessing workflow, saves each step, and displays the results.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_filename = os.path.splitext(os.path.basename(image_path))[0]

    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Error: Could not load image from path: {image_path}")
        return

    # --- Step 1 & 2: Grayscale and Noise Reduction ---
    gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # --- Step 3: Binarization for Skew Detection ---
    adaptive_binary_image_for_skew = cv2.adaptiveThreshold(
        blurred_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 15, 8
    )

    # --- Step 4: Skew Correction ---
    skew_angle = correct_skew(adaptive_binary_image_for_skew)
    print(f"Detected Skew Angle: {skew_angle:.2f} degrees. Applying correction.")
    
    # Rotate the original grayscale image for the best quality
    deskewed_image = rotate_image(gray_image, skew_angle)

    # --- Final Binarization on the Deskewed Image ---
    final_binary_image = cv2.adaptiveThreshold(
        deskewed_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 15, 8
    )
    
    # --- Saving all intermediate steps ---
    cv2.imwrite(os.path.join(output_dir, f"{base_filename}_01_grayscale.png"), gray_image)
    cv2.imwrite(os.path.join(output_dir, f"{base_filename}_02_blurred.png"), blurred_image)
    cv2.imwrite(os.path.join(output_dir, f"{base_filename}_03_binary_for_skew.png"), adaptive_binary_image_for_skew)
    cv2.imwrite(os.path.join(output_dir, f"{base_filename}_04_deskewed_grayscale.png"), deskewed_image)
    cv2.imwrite(os.path.join(output_dir, f"{base_filename}_05_final_output.png"), final_binary_image)
    print(f"\nAll processed images saved to the '{output_dir}' folder.")

    # --- Visualization ---
    plt.figure(figsize=(20, 15))
    display_original = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    titles = ['1. Original Image', '2. Grayscale', '3. Blurred', 
              '4. Binary (for skew)', '5. Deskewed Grayscale', '6. Final Binarized Output']
    images = [display_original, gray_image, blurred_image, 
              adaptive_binary_image_for_skew, deskewed_image, final_binary_image]
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        cmap = 'gray' if len(images[i].shape) == 2 else None
        plt.imshow(images[i], cmap=cmap)
        plt.title(titles[i])
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    image_path = r"D:\CADT\Internship 1\OCR\Khmer-OCR-Full\Khmer-Birth-Certificate-OCR\PaddleOCR\Birth_Certificate\birth_certificate_15.jpg"
    run_preprocessing_workflow(image_path, output_dir="processed_output_corrected")