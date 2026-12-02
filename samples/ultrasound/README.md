# BUSI ultrasound demo samples

This folder contains ten public BUSI breast ultrasound image samples: five labeled benign and five labeled malignant. Each image has a corresponding lesion mask. The images and masks can be selected from the app's **Image review** page.

These are demonstration examples only. They are not a project-specific training or evaluation set, and their labels must not be treated as medical advice. The BUSI collection has documented data-quality limitations; do not use these ten examples to claim model performance.

## Attribution and license

The samples are from the BUSI dataset, collected at Baheya Hospital and originally distributed by the dataset authors; downloaded from the [MedOtter BUSI mirror](https://huggingface.co/datasets/MedOtter/BUSI). The dataset card identifies the data as CC BY 4.0. Preserve this attribution when reusing the samples:

> Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief, 28*, 104863. https://doi.org/10.1016/j.dib.2019.104863

The image file is named `<class>_<case>_image.jpg`; the matching `<class>_<case>_mask.jpg` is its lesion mask. `samples.json` maps filenames to the dataset labels and original image identifiers.
