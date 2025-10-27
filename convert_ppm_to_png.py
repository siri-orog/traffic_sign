import os
from PIL import Image

# ✅ Your input folder path (where .ppm images are stored)
input_folder = "data/train"
# ✅ Output folder (where converted .png images will be saved)
output_folder = "dataset/train_png"

# Create the output folder if it doesn’t exist
os.makedirs(output_folder, exist_ok=True)

# Walk through all subfolders inside data/train
for root, _, files in os.walk(input_folder):
    for file in files:
        if file.lower().endswith(".ppm"):
            ppm_path = os.path.join(root, file)

            # Recreate the same subfolder structure inside output folder
            relative_path = os.path.relpath(root, input_folder)
            output_subfolder = os.path.join(output_folder, relative_path)
            os.makedirs(output_subfolder, exist_ok=True)

            # Output file name (.png instead of .ppm)
            png_path = os.path.join(output_subfolder, file.replace(".ppm", ".png"))

            try:
                img = Image.open(ppm_path)
                img.save(png_path)
                print(f"✅ Converted: {ppm_path} → {png_path}")
            except Exception as e:
                print(f"⚠️ Error converting {ppm_path}: {e}")

print("\n🎉 All .ppm images have been converted to .png successfully!")


