import nibabel as nib
import numpy as np

mask = nib.load("patient0002_4CH_ED_gt.nii.gz")
data = mask.get_fdata()

print(np.unique(data))