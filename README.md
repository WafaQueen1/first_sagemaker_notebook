# Orthopedic Patient Abnormality Detection

This project builds a Machine Learning workflow using Amazon SageMaker to predict and classify structural abnormalities in orthopedic patients. Utilizing data on biomechanical features, the project processes data, handles environment prerequisites, and trains an optimized binary classifier.

## Business Scenario
You work for a healthcare provider aiming to improve the detection and proactive identification of orthopedic abnormalities in patients. The objective is to use data-driven methods to replace manual assessment rules with a high-precision predictive model. Identifying structural defects earlier assists medical staff in selecting the most appropriate treatment plans efficiently.

## Dataset Overview
The project processes a dataset consisting of 6 distinct biomechanical attributes collected from orthopedic patients, alongside a binary classification target:

* **Pelvic Incidence:** Angle determined by the relative orientation of the pelvis.
* **Pelvic Tilt:** Spatial orientation factor of the pelvis.
* **Lumbar Lordosis Angle:** Measure of the curve inward of the lower back.
* **Sacral Slope:** Slope angle relative to the horizontal plane.
* **Pelvic Radius:** Geometric metric measuring pelvic symmetry.
* **Grade of Spondylolisthesis:** Degree of forward displacement of a vertebra over a lower vertebra.
* **Class (Target):** Classified as `Abnormal` (1) or `Normal` (0).

## Pipeline Architecture
The workflow implemented inside the notebook follows standard MLOps best practices tailored for AWS infrastructure:

1.  **Data Extraction:** Programmatically retrieves compressed ARFF data packages from the UCI Machine Learning Repository.
2.  **Preprocessing:** Converts raw bytes into a `pandas` DataFrame, decodes target labels from byte strings into numerical format, and reshapes data structure constraints (repositioning the label column to the first index position as required by specific AWS algorithms like XGBoost).
3.  **Stratified Splitting:** Uses `scikit-learn` to split instances into Train, Validation, and Test subsets while carefully maintaining structural class ratios across subsets.
4.  **AWS Integration:** Interacts directly with managed AWS buckets to archive datasets inside specific paths prior to launching training nodes.

## Prerequisites & Dependencies
The notebook requires python packages that are missing from default SageMaker standard compute environments. Run these command hooks before starting processing routines:

```bash
pip install matplotlib scikit-learn scipy pandas boto3 sagemaker