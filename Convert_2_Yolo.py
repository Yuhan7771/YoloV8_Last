import os
import cv2
import numpy as np

# Define base paths and splits
dataset_base = "dataset/cracks"
splits = ["train", "test"]  # Add "val" if you have a validation split

def mask_to_yolo_seg(mask_path, img_shape, class_id=0, min_area=100, epsilon_factor=0.01):
    """
    Convert binary mask to YOLO segmentation format with proper error handling
    
    Args:
        mask_path: Path to binary mask
        img_shape: Shape of corresponding image (h, w, c)
        class_id: Class ID for the object
        min_area: Minimum contour area to keep (filters noise)
        epsilon_factor: Polygon approximation factor (0.01 = 1% of perimeter)
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"⚠️ Could not load mask: {mask_path}")
        return []
    
    h, w = img_shape[:2]
    
    # Ensure binary mask (threshold at 127)
    _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # Find contours - FIXED: Use correct OpenCV version syntax
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    yolo_labels = []
    
    for contour in contours:
        # Filter small contours (noise)
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
            
        # Approximate polygon to reduce points (important for YOLO)
        epsilon = epsilon_factor * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Need at least 3 points for a polygon
        if len(approx) < 3:
            continue
            
        # Convert to normalized coordinates
        polygon = []
        for point in approx:
            x, y = point[0]  # approxPolyDP returns shape (n, 1, 2)
            
            # Normalize to [0, 1] and clamp to valid range
            norm_x = max(0.0, min(1.0, x / w))
            norm_y = max(0.0, min(1.0, y / h))
            
            polygon.extend([norm_x, norm_y])
        
        # Only add if we have a valid polygon
        if len(polygon) >= 6:  # At least 3 points (6 coordinates)
            yolo_labels.append(f"{class_id} " + " ".join(f"{coord:.6f}" for coord in polygon))
    
    return yolo_labels

def validate_conversion(img_path, mask_path, label_path):
    """Validate the conversion by checking if labels make sense"""
    if not os.path.exists(label_path):
        return False
        
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        print(f"⚠️ No labels generated for {os.path.basename(mask_path)}")
        return False
        
    # Check if coordinates are valid
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:  # class_id + at least 3 points (6 coords)
            print(f"⚠️ Invalid label format in {os.path.basename(label_path)}")
            return False
            
        try:
            coords = [float(x) for x in parts[1:]]
            # Check if coordinates are normalized properly
            if any(coord < 0 or coord > 1 for coord in coords):
                print(f"⚠️ Coordinates out of range in {os.path.basename(label_path)}")
                return False
        except ValueError:
            print(f"⚠️ Invalid coordinate values in {os.path.basename(label_path)}")
            return False
    
    return True

# Statistics tracking
total_files = 0
successful_conversions = 0
files_with_labels = 0

print("🔄 Starting mask to YOLO conversion...")

# Process each split (train, test, val)
for split in splits:
    print(f"\n📁 Processing {split} split...")
    
    img_dir = os.path.join(dataset_base, split, "images")
    mask_dir = os.path.join(dataset_base, split, "masks")
    label_dir = os.path.join(dataset_base, split, "labels")
    
    # Create labels directory if it doesn't exist
    os.makedirs(label_dir, exist_ok=True)
    
    # Check if directories exist
    if not os.path.exists(img_dir):
        print(f"⚠️ Images directory not found: {img_dir}")
        continue
    if not os.path.exists(mask_dir):
        print(f"⚠️ Masks directory not found: {mask_dir}")
        continue
    
    split_total = 0
    split_successful = 0
    split_with_labels = 0
    
    # Loop through all masks in this split
    for fname in os.listdir(mask_dir):
        if not fname.endswith((".png", ".jpg", ".jpeg")):
            continue
        
        split_total += 1
        mask_path = os.path.join(mask_dir, fname)
        
        # Find corresponding image (handle different extensions)
        base_name = fname.rsplit(".", 1)[0]
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            potential_path = os.path.join(img_dir, base_name + ext)
            if os.path.exists(potential_path):
                img_path = potential_path
                break
        
        if img_path is None:
            print(f"⚠️ Missing image for {fname} in {split}")
            continue
        
        label_path = os.path.join(label_dir, base_name + ".txt")
        
        # Load image to get dimensions
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Could not load image: {img_path}")
            continue
        
        # Convert mask to YOLO format
        labels = mask_to_yolo_seg(mask_path, img.shape)
        
        # Write labels to file
        with open(label_path, "w") as f:
            f.write("\n".join(labels))
        
        split_successful += 1
        
        # Validate conversion
        if validate_conversion(img_path, mask_path, label_path) and labels:
            split_with_labels += 1
        
        # Progress indicator
        if split_total % 50 == 0:
            print(f"  Processed {split_total} files in {split}...")
    
    print(f"  {split.upper()} - Processed: {split_successful}/{split_total}, With labels: {split_with_labels}")
    total_files += split_total
    successful_conversions += split_successful
    files_with_labels += split_with_labels

print("\n" + "="*50)
print("📊 Conversion Summary:")
print(f"Total mask files found: {total_files}")
print(f"Successfully processed: {successful_conversions}")
print(f"Files with valid labels: {files_with_labels}")
print(f"Files with no labels: {successful_conversions - files_with_labels}")

if files_with_labels == 0:
    print("\n⚠️ WARNING: No labels were generated!")
    print("Possible issues:")
    print("- Masks are completely black (no white pixels)")
    print("- Mask resolution doesn't match image resolution")
    print("- Contours are too small (try reducing min_area)")
    
elif files_with_labels < total_files * 0.8:
    print(f"\n⚠️ WARNING: Only {files_with_labels}/{total_files} files have labels")
    print("This could indicate issues with mask quality")

print(f"\n✅ Conversion complete! YOLO labels saved in {label_dir}")

# Optional: Create a sample visualization
print("\n💡 Tip: Run the validation script below to visualize a few samples")