
import nibabel as nib
import numpy as np

base = "/users/2/sehga060/datasets/topcow/case008/"

seg_path = base + "topcow_ct_008.nii.gz"
roi_path = base + "topcow_ct_008.txt"

# Load segmentation
img = nib.load(seg_path)
data = np.asanyarray(img.dataobj)

# Read ROI metadata
with open(roi_path) as f:
    lines = f.readlines()

size = tuple(map(int, lines[1].split(":")[1].split()))
origin = tuple(map(int, lines[2].split(":")[1].split()))

x, y, z = origin
sx, sy, sz = size

roi = data[x:x+sx, y:y+sy, z:z+sz]

labels = {
    1: "BA",
    2: "R-PCA",
    3: "L-PCA",
    4: "R-ICA",
    5: "R-MCA",
    6: "L-ICA",
    7: "L-MCA",
    8: "R-Pcom",
    9: "L-Pcom",
    10: "Acom",
    11: "R-ACA",
    12: "L-ACA",
    15: "3rd-A2"
}

print("\n===== ROI VALIDATION =====")
print("Full volume:", data.shape)
print("ROI origin:", origin)
print("ROI size:", size)
print("Extracted ROI shape:", roi.shape)

print("\n===== VESSEL LABELS =====")

for label, name in labels.items():
    full_count = np.count_nonzero(data == label)
    roi_count = np.count_nonzero(roi == label)

    print(
        f"{name:8s} | "
        f"Full: {full_count:5d} | "
        f"ROI: {roi_count:5d} | "
        f"Outside: {full_count - roi_count:5d}"
    )

print("\n===== VALIDATION COMPLETE =====")
