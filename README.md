3D Brain Tumor Segmentation Viewer

A Streamlit app that runs a pretrained 3D AI model on brain MRI scans, highlights where tumor regions appear, and compares the model’s outlines with expert outlines. It is designed to be understandable to someone who has never looked at a brain MRI.

App developed by Faith Ambaye, with AI-assisted coding. The model was not trained by me (see Credits).

Research and educational prototype only. Not for clinical diagnosis.

Features
Intro screen with a plain-English color legend
Top-down, front-to-back and side views with crosshairs
Four MRI scan types: T1, T1ce, T2 and FLAIR
Prediction, ground truth and side-by-side modes
Dice scores (overlap from 0 to 1) and CPU inference time
Upload of prepared .npz scans
Experimental upload of .nii.gz scans
Color	Region	Meaning
Blue	Whole Tumor	Full affected area, including swelling
Orange	Tumor Core	Main tumor mass
Red	Enhancing Tumor	Part that lights up with contrast dye
Setup

You need Python and these files:

app.py
model.onnx
model.onnx.data
samples/          (.npz files)

Install the packages and start the app:

bash
pip install streamlit numpy onnxruntime nibabel
streamlit run app.py --theme.base dark --theme.primaryColor "#2fb4ff"
Input format

Each .npz file contains:

image: shape (4, 128, 128, 96), in the order T1, T1ce, T2, FLAIR
label (optional for uploads): shape (3, 128, 128, 96), in the order Whole Tumor, Tumor Core, Enhancing Tumor

The model takes an input named mri with shape (1, 4, 128, 128, 96) and returns one output channel per region. A voxel is highlighted when its probability is at least 0.5.

Limitations
The .nii.gz conversion uses assumed preprocessing that has not been confirmed to match the model’s training. Its outlines may be wrong.
Scans need to be BraTS-style: all four types, aligned and skull-stripped.
Sample scans may overlap with the model’s training data, so their Dice scores are not a measure of accuracy on new patients.
The model cannot diagnose a tumor or identify its type.
Credits

Model and BraTS 2021 data copy: Darien Schettler on Kaggle

Profile: https://www.kaggle.com/dschettler8845
Dataset: https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1

Original data: RSNA-ASNR-MICCAI Brain Tumor Segmentation (BraTS) 2021 Challenge (Synapse ID syn25829067)

Data citations
U. Baid et al., “The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification,” arXiv:2107.02314, 2021.
B. H. Menze et al., “The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS),” IEEE Transactions on Medical Imaging, 34(10), 1993–2024, 2015. doi:10.1109/TMI.2014.2377694
S. Bakas et al., “Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features,” Scientific Data, 4:170117, 2017. doi:10.1038/sdata.2017.117
S. Bakas et al., “Segmentation Labels and Radiomic Features for the Pre-operative Scans of the TCGA-GBM collection,” The Cancer Imaging Archive, 2017. doi:10.7937/K9/TCIA.2017.KLXWJJ1Q
S. Bakas et al., “Segmentation Labels and Radiomic Features for the Pre-operative Scans of the TCGA-LGG collection,” The Cancer Imaging Archive, 2017. doi:10.7937/K9/TCIA.2017.GJQ7R0EF
