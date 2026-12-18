# Reliability-Aware Spatio-Temporal Graph Learning for Road Accident Risk Prediction in India

## 1. Project Overview

This project develops a machine learning and deep learning framework to classify road accident risk across Indian states and Union Territories.

It uses historical Indian road accident datasets, feature engineering and geographical graph relationships to predict three accident-risk categories:

- Low Risk
- Medium Risk
- High Risk

The current implementation focuses on **annual state-level accident-risk classification**. Next-hour and real-time accident forecasting are future extensions, not completed features.

## 2. Project Objectives

- Collect publicly available Indian road accident data.
- Clean and preprocess historical accident records.
- Extract accident-related features.
- Construct a geographical graph of Indian states.
- Train and evaluate machine learning and deep learning models.
- Compare model performance using classification metrics.
- Explore spatial and temporal learning architectures.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- PyTorch Geometric (where applicable)
- TabNet
- TabM
- TabICL
- AutoGluon (Mitra experiment)
- Matplotlib

## 4. Dataset Sources

The project uses Indian accident data from:

- OpenCity
- NCRB / ADSI
- Historical Indian road accident datasets

The prepared state-year dataset contains 179 records covering 36 states and Union Territories across the available years.

### Main Features

| Feature | Description |
|---|---|
| State | State or Union Territory |
| Year | Historical observation year |
| Accidents | Number of reported accidents |
| Previous_Year_Accidents | Previous year's accident count |
| Accident_Change | Change in accident count |
| Accident_Percentage_Change | Percentage change |
| Node_ID | Geographical graph node identifier |
| Risk_Category | Target class |

### Target Classes

| Risk category | Meaning |
|---|---|
| Low | Low accident-count category |
| Medium | Medium accident-count category |
| High | High accident-count category |

The categories are based on accident-count thresholds, not exposure-adjusted safety rates.

## 5. Geographical Graph Construction

The project represents Indian states and Union Territories as graph nodes.

- Nodes: 36
- Geographical edges: 66
- Adjacency matrix: 36 × 36

The graph represents geographical connections between neighbouring states.

Important files:

- `state_graph_nodes.csv`
- `state_graph_edges.csv`
- `state_adjacency_matrix.csv`
- `graph_aligned_accidents.csv`

## 6. Project Architecture

```text
Indian Road Accident Datasets
            |
            v
Data Collection
            |
            v
Data Preprocessing
            |
            v
Feature Engineering
            |
            v
Geographical Graph Construction
            |
            v
Classification Dataset Preparation
            |
            v
Machine Learning and Deep Learning Models
            |
            v
Model Evaluation and Comparison
            |
            v
Accident Risk Classification
            |
            v
Low / Medium / High
```

## 7. VS Code Project Structure

```text
india_road_accident_forecasting/
|
|-- dataset/
|   |-- raw/
|   |   |-- opencity/
|   |   |-- ncrb/
|   |   `-- historical/
|   |
|   |-- external/
|   |   `-- india_states/
|   |
|   `-- processed/
|       |-- state_year_accidents.csv
|       |-- state_year_features.csv
|       |-- reliability_aware_dataset.csv
|       |-- state_graph_nodes.csv
|       |-- state_graph_edges.csv
|       |-- state_adjacency_matrix.csv
|       |-- graph_aligned_accidents.csv
|       |-- forecasting_dataset.csv
|       |-- model_ready_dataset.csv
|       |-- classification_train.csv
|       |-- classification_validation.csv
|       `-- classification_test.csv
|
|-- src/
|   |-- preprocessing/
|   |-- graph/
|   |-- models/
|   |   |-- random_forest_classifier.py
|   |   |-- mlp_classifier.py
|   |   |-- tabnet_classifier.py
|   |   |-- tabular_transformer.py
|   |   |-- dual_graph_gcn_gru.py
|   |   |-- tabm_classifier.py
|   |   |-- tabicl_classifier.py
|   |   |-- stgode_classifier.py
|   |   `-- mitra_classifier.py
|   |
|   `-- evaluation/
|       `-- compare_models.py
|
|-- models_saved/
|-- results/
|-- requirements.txt
|-- .gitignore
`-- README.md
```

This is the intended structure; check the actual files in the repository before assuming every listed file is present.

## 8. Models Implemented

| Model | Test Accuracy |
|---|---:|
| TabICL | 97.22% |
| Random Forest | 91.67% |
| MLP | 83.33% |
| GCN-GRU | 83.33% |
| Tabular Transformer | 80.56% |
| STGODE-inspired | 77.78% |
| TabM | 66.67% |
| TabNet | 55.56% |
| Mitra | Not trained |

MegaCRN is a planned experiment and has not yet been implemented.

**Note:** STGODE is a custom STGODE-inspired classification adaptation, not an exact reproduction of the original architecture. Mitra training was blocked by insufficient available RAM.

## 9. Model Evaluation

The models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix
- Classification Report

TabICL achieved the highest reported test accuracy of 97.22%.

The test set contains only 36 observations, so these results are preliminary and require validation on larger datasets.

## 10. Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd india_road_accident_forecasting
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run a model

Example:

```bash
python src/models/tabicl_classifier.py
```

Run the comparison script:

```bash
python src/evaluation/compare_models.py
```

The required processed datasets must be placed in `dataset/processed/` before running the scripts.

## 11. Current Limitations

- The classification dataset contains only 107 records.
- The test set contains 36 records.
- The available accident observations are annual, not hourly.
- Risk categories are based on absolute accident counts.
- The model results require validation on larger independent datasets.
- Next-hour accident prediction is not currently implemented.
- Real-time traffic and weather data integration is future work.

## 12. Future Enhancements

- Collect more detailed Indian accident datasets.
- Integrate hourly traffic and weather information.
- Develop next-hour accident-risk forecasting.
- Implement and evaluate MegaCRN.
- Add SHAP-based explainability.
- Add uncertainty estimation.
- Develop a state-wise and road-wise risk visualisation dashboard.

## 13. Project Outcome

The current system compares multiple machine learning and deep learning approaches for annual state-level accident-risk classification in India. It provides a foundation for future spatial-temporal accident forecasting research.

---

**Project Category:** Artificial Intelligence and Machine Learning  
**Programming Language:** Python  
**Application Domain:** Road Safety and Accident Risk Analysis
