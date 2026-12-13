# Sunkoshi-landslide-susceptibility-model
PS-InSAR-corroborated deep learning and hybrid ensemble machine learning models for landslide susceptibility mapping in the upper part of the Sunkoshi River basin, Nepal. The study integrates deep learning (DL), hybrid ensemble machine learning (ML), and PS-InSAR deformation analysis to generate high-resolution landslide susceptibility maps (LSMs)and to enhance model validation using ground deformation evidence.
This repository is made publicly available to ensure transparency, reproducibility, and reusability, in line with the data and code availability requirements of Results in Engineering.

Repository Contents 
Preprocessing scripts for landslide conditioning factors

Deep learning models: DNN, BPNN, RNN, and 2D-CNN

Hybrid ensemble machine learning models: Voting, Stacking, Hybrid Bagging–Boosting, and Meta-learning

Model evaluation scripts, including 5-fold spatial block cross-validation (2 km × 2 km blocks) and ROC–AUC analysis

SHAP-based interpretation of the final DNN model

Susceptibility mapping scripts and post-hoc PS-InSAR comparison

Study Area
The study focuses on the upper Sunkoshi River basin, Nepal, a tectonically active Himalayan region characterized by:

Steep topography

Complex lithology

High seismicity

Intense monsoonal rainfall

Frequent landslide activity along river corridors and major highways

 Methodological Framework
 The workflow consists of the following steps:
 
.Compile the landslide inventory (2000–2024) from satellite image interpretation and field surveys, and add an equal number of non-landslide points sampled outside a 500 m buffer around mapped landslides.

Derive and preprocess the landslide conditioning factors (LCFs) from 22 candidates.

Remove redundant factors using Pearson correlation analysis and check the remaining 18 factors with VIF and tolerance (TOL).

.Deep learning models: DNN, BPNN, RNN, and 2D-CNN

.Hybrid ensemble models: Voting, Stacking, Hybrid Bagging–Boosting, and Meta-learning

.Assess the models with 5-fold spatial block cross-validation, using accuracy, precision, recall, F1-score, Cohen's kappa, and ROC–AUC.

.Explain the final DNN with SHAP.

.Generate susceptibility maps and classify them into five classes using fixed thresholds (0.2, 0.4, 0.6, 0.8).

.Compare the DNN susceptibility map with Sentinel-1 PS-InSAR deformation (2024) as qualitative corroboration. PS-InSAR is not used as a model input and does not constitute independent validation.
