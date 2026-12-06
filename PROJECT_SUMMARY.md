# QGeoSense — Quantum-Enhanced Spatio-Temporal Flood Risk Prediction

## 1. Project goal

QGeoSense is a flood-risk forecasting project designed to predict flood occurrence from spatio-temporal features built from synthetic geographic grid data. The project compares a classical spatio-temporal model, a quantum-enhanced version, and classical baselines to answer a strict scientific question:

> Does adding a 4-qubit variational quantum prediction head provide a measurable improvement over classical baselines and the equivalent classical HQST architecture?

The project was designed around scientific fairness: all models were evaluated on the same data split, the same feature set, the same training/validation/test protocol, and the same threshold selection logic. No claim of quantum superiority was assumed beforehand.

---

## 2. Core problem and approach

Flood risk prediction is a binary classification task with spatial and temporal structure:

- Temporal patterns over time steps matter.
- Spatial relationships between neighboring grid cells matter.
- The target is imbalanced, so threshold choice and ranking metrics matter.
- A good solution should be judged not only by a fixed threshold but also by ranking quality and calibration.

The project therefore uses a spatio-temporal architecture that combines:

- a temporal component for sequential dynamics,
- a spatial component for graph-based neighborhood interactions,
- a classification head that produces risk probabilities.

This is implemented in a classical HQST model and a parallel HQST-Quantum model that swaps the final head with a 4-qubit variational quantum circuit.

---

## 3. Dataset and modeling setup

The synthetic flood dataset is generated under controlled conditions to mimic realistic flood patterns across a grid over time. It contains:

- spatial grid structure,
- temporal sequences,
- class imbalance,
- deterministic generation with seeded reproducibility.

### Dataset logic in detail

The synthetic dataset is built to represent a grid-based geographic field where each grid cell or node changes over time. Each sample is not just a single static feature vector; it contains a temporal sequence that captures how conditions evolve across time steps. This is essential because flood risk is rarely a single instantaneous event. It is driven by trends such as increasing rainfall, rising runoff, changing drainage conditions, and the spread of risk across neighboring regions.

In other words, the dataset is designed to reflect the real-world idea that flood risk depends on both:

- what is happening over time, and
- what is happening across nearby spatial regions.

Each observation therefore contains information about:

- temporal trends across time steps,
- local spatial variation across neighboring cells,
- event imbalance between normal conditions and flood conditions.

This is exactly why a model combining temporal and spatial structure is more appropriate than a standard tabular classifier alone.

### Why chronological splits matter

The project uses chronological train/validation/test splitting rather than random shuffling, which is essential for time-series forecasting and prevents leakage.

This matters because:

- future information should not leak into training,
- the model must be tested on genuinely unseen future periods,
- time-based evaluation reflects real deployment conditions more accurately than random cross-validation.

So the data pipeline is designed to reflect realistic operational forecasting, where the model is asked to predict future flood risk conditions from historical observations.

### Class imbalance and threshold fairness

Flood events are less frequent than non-flood cases, which creates class imbalance. In such tasks, naive accuracy can be misleading because a model may achieve a high score by mostly predicting the majority class. This is why the project focuses on more informative metrics such as ROC-AUC, PR-AUC, precision, recall, F1, and calibration.

The evaluation logic is intentionally strict:

- model probabilities are evaluated using ROC-AUC and PR-AUC,
- validation data is used to select the classification threshold,
- the test set is evaluated using that chosen threshold without re-optimizing,
- calibration and probability summaries are saved as artifacts.

This prevents the common mistake of using a fixed threshold such as 0.5 or tuning threshold on test data.

---

## 4. Model training methodology

### HQST (classical flagship model)

The HQST model was trained as the primary architecture for the spatio-temporal flood-risk task. It uses a two-stream design:

- a temporal stream based on GRU layers to model sequential dependencies across time steps,
- a spatial stream using graph-based message passing over the grid structure to model neighborhood interactions,
- a fusion layer that combines the temporal and spatial representations before the final prediction layer.

The idea is that temporal sequences tell us how conditions evolve, while the graph structure tells us how local neighborhoods influence one another. By combining both, the model builds a richer latent representation than either stream alone.

Training setup:

- binary cross-entropy loss,
- Adam optimizer,
- learning-rate scheduling,
- early stopping based on validation ROC-AUC,
- validation-selected threshold for final test-time probability thresholding,
- deterministic seeding for reproducibility.

### HQST-Quantum

The HQST-Quantum model uses the same classical HQST backbone as the baseline, but replaces the final classical classification head with a 4-qubit variational quantum head. The idea was to test whether quantum parameterization provides better expressiveness or representation power for the final risk decision boundary.

The logic behind this experiment is simple but important: if the classical backbone already learns the right spatio-temporal representation, then the performance difference should come primarily from the final decision layer. By keeping everything else the same, the project isolates the effect of the quantum head.

Training setup:

- same train/validation/test split as HQST,
- same temporal and spatial inputs,
- same optimizer and early stopping strategy,
- same loss function,
- same evaluation pipeline,
- only the prediction head differs.

This is the critical fairness condition: if the quantum head is better, it must be better under otherwise identical conditions.

### GRU baseline

The GRU baseline is a pure temporal model. It consumes sliding-window temporal sequences and learns sequential dependencies without explicit graph-based spatial modeling. This helps evaluate whether spatial structure truly matters for flood prediction.

The model focuses only on the temporal relationship between current and previous conditions. It does not explicitly reason over neighboring cells, which means if it performs poorly compared with the fusion model, that indicates spatial context is valuable.

### GNN baseline

The GNN baseline focuses on spatial relationships over the grid graph while using less explicit temporal modeling. It helps isolate the value of spatial structure alone and shows whether the temporal component is essential to the final performance.

The GNN treats the spatial map as a graph and allows nodes to share features with neighbors. This helps model local propagation patterns, such as how flood risk in one region may be influenced by nearby areas.

### Random Forest and XGBoost baselines

These are classical tabular baselines trained on engineered features. They were used as conventional machine-learning comparators, particularly to evaluate whether the deep spatio-temporal models outperform standard ensemble methods on the same task.

These models are useful because they bring a simpler and more interpretable comparison point. They help answer a practical scientific question: does the added complexity of the deep spatio-temporal and hybrid quantum models actually pay off over strong classical baselines?

---

## 5. How GRU, GNN, and quantum were integrated

### GRU integration

The GRU was used to encode temporal dependencies before spatial fusion. Each time window is passed through the GRU to produce a latent temporal summary. This stage captures how conditions evolve over time and helps the model understand dynamics such as rapid increases in rainfall, water accumulation, or flood propagation trends.

The output of the GRU is a compact representation of the historical trend, which is then combined with the spatial representation. In effect, the GRU answers: “What is happening over time?” while the GNN answers: “What is happening across the neighborhood?”

### GNN integration

The GNN component models spatial relations among neighboring cells in the geographic grid. Each node corresponds to a spatial location, and edges encode local relationships such as adjacency. Message passing allows information to propagate across nearby regions, so the model learns local flood risk patterns across the map rather than treating each grid cell independently.

This is important because flood risk is not isolated to one site; it often spreads through connected geography. The GNN makes that spatial propagation explicit in the architecture.

### Fusion strategy

The HQST design combines temporal and spatial information by fusing the GRU output with the graph-based spatial representation. This gives a joint representation that captures both the temporal evolution and the spatial structure of flood risk.

The fusion layer acts like a learned decision-maker: it decides which temporal and spatial features are jointly relevant for predicting risk. This is why HQST is stronger than single-stream models in principle.

### Quantum integration

In HQST-Quantum, the classical fusion representation is not discarded. It is passed into a parameterized quantum circuit with four qubits. The circuit uses variational rotations and entanglement to transform the latent representation into a quantum feature space. The measurement output is then converted back into a probability score for flood risk.

This makes the experiment a true hybrid model: a classical backbone learns the spatial-temporal feature representation, and the quantum layer acts as a trainable decision head. The comparison is fair because both HQST and HQST-Quantum receive the same inputs and training protocol.

The important scientific point is that the quantum block is not added to an entirely different pipeline. It is inserted into the same architecture with the same backbone, so any performance difference is much more interpretable.

---

## 6. Metrics explained for resume and interview use

### ROC-AUC

ROC-AUC measures the model’s ability to rank positive examples above negative examples across all possible thresholds. It is threshold-independent and is especially useful for imbalanced classification.

Why it matters:

- it tells how well the model separates floods from non-floods,
- it is not distorted by one fixed probability cutoff,
- it is a strong metric for comparing models fairly.

In flood-risk prediction, a model may have good ranking ability even if the chosen threshold is not ideal. ROC-AUC captures that capability directly.

### PR-AUC

PR-AUC focuses on the positive class and is especially useful when positives are rare. It measures precision-recall tradeoff across thresholds and is often more informative than ROC-AUC for imbalanced data.

Why it matters:

- it better reflects performance when the positive class is small,
- it penalizes models that predict floods too broadly without precision,
- it is highly relevant in disaster-risk forecasting.

This is often more useful than standard accuracy in flood detection because the class of interest is the rare event.

### Accuracy

Accuracy is the fraction of all predictions that are correct. It is easy to understand but can be misleading in imbalanced data because a model can get high accuracy by simply favoring the majority class.

This is why the project does not rely on accuracy alone as the main decision criterion.

### Precision

Precision tells how many predicted flood events were actually floods.

Interpretation:

- high precision means fewer false alarms,
- important where false alarms are costly or reduce trust in the system.

### Recall

Recall tells how many actual flood events were correctly identified.

Interpretation:

- high recall means fewer missed floods,
- critical in emergency-risk forecasting.

### F1-score

F1 combines precision and recall into a single metric. It is a useful summary when both false alarms and missed detections matter.

This gives a balanced view when positive cases are rare but high recall is important.

### Brier score

Brier score measures calibration quality, meaning how close predicted probabilities are to actual outcomes. Lower is better.

Interpretation:

- a model with good ROC-AUC but poor Brier score may rank events well but still output poorly calibrated probabilities,
- for decision support, calibration matters almost as much as ranking.

This matters especially in risk forecasting because decision-makers may act on the model’s probability estimates, not only the label decision.

---

## 7. How to present this in a resume or interview

### Resume-style positioning

A strong resume summary would sound like this:

> Applied scientist / ML engineer with experience building and benchmarking spatio-temporal flood-risk prediction models using GRU, GNN, and hybrid quantum-classical architectures. Evaluated model fairness using chronologically split data, validation-selected thresholds, and threshold-independent metrics such as ROC-AUC and PR-AUC. Compared classical HQST, HQST-Quantum, GRU, GNN, XGBoost, and Random Forest baselines, and used evidence-driven model selection to assess whether the quantum head added measurable value.

### Interview-ready explanation

> I built a flood-risk prediction pipeline where temporal dynamics and spatial interactions matter. I used GRU to model time evolution, a graph neural network to capture spatial neighborhoods, and a fusion architecture to combine both. I then compared a classical HQST model against a quantum-enhanced version that replaced the final head with a 4-qubit variational quantum layer. The key point was not to assume quantum would work better; I kept the data, splits, and training protocol identical and measured the outcome honestly.

This phrasing is effective because it shows:

- both technical depth and experimental discipline,
- awareness of scientific fairness,
- ability to validate claims with evidence.

---

## 8. Common interview questions and strong answers

### Q1: Why did you choose GRU instead of LSTM or a transformer?

Answer:

> I chose GRU because it is lighter, faster to train, and well-suited for moderate-length temporal sequences while still capturing temporal dependencies effectively. In this project, the goal was not to maximize model complexity but to build a controlled benchmark where the key comparison was the effect of the spatial fusion and the quantum head. GRU gave a good balance of efficiency, stability, and interpretability.

### Q2: Why did you use a GNN for spatial modeling?

Answer:

> Flood risk is inherently spatially correlated across neighboring regions. A graph representation is a natural fit because each grid cell has local dependencies with nearby cells. The GNN captures these spatial relationships through message passing, which a standard MLP or fully tabular model would not model effectively.

### Q3: Why did you compare against classical baselines?

Answer:

> Because a quantum model is only interesting if it beats strong classical baselines under the same conditions. Without classical baselines, the study would not be scientifically meaningful. Comparing against GRU, GNN, XGBoost, and Random Forest helps demonstrate whether the quantum component adds real value or simply adds complexity.

### Q4: Why were validation-selected thresholds important?

Answer:

> Flood risk is imbalanced, so using a fixed threshold like 0.5 can be misleading. I selected the threshold using validation data and then applied it to the test set without retraining. This avoids leakage and provides a fair operational decision point for the final comparison.

### Q5: Why did you prioritize ROC-AUC and PR-AUC over just accuracy?

Answer:

> Accuracy can be misleading in imbalanced classification. ROC-AUC measures ranking quality, and PR-AUC focuses on the positive class under class imbalance. In flood-risk prediction, a model that predicts too many positives might look accurate but still be operationally poor. These ranking metrics better reflect real predictive quality.

### Q6: What was the conclusion of the project?

Answer:

> The classical HQST model was the strongest performer, while the quantum-enhanced version was effectively tied within noise. That means the quantum head did not provide a measurable gain under the same protocol. The main lesson was that quantum enhancement should be judged with the same scientific rigor as any other architecture—through fair comparison, not by assumption.

### Q7: What would you improve next?

Answer:

> I would next expand the study to multiple datasets, larger grid sizes, and additional random seeds, and then test whether the quantum head helps under a more expressive architecture or a different data distribution. I would also compare calibration and uncertainty estimates more systematically to understand whether quantum models provide value in probability quality rather than only ranking.

### Q8: Why should an employer believe this project is valuable?

Answer:

> Because it combines rigorous ML engineering with scientific discipline. I did not just build a model; I built an evaluation system, compared against strong baselines, controlled for fairness, and interpreted results honestly. That is exactly the type of work employers value in applied AI and data science roles: careful experimentation, strong model understanding, and evidence-based decision making.

---

## 9. Final professional takeaway

This project demonstrates more than just model building. It shows that I can:

- work across classical ML and deep learning,
- integrate temporal and spatial modeling,
- design fair evaluation pipelines,
- compare hybrid quantum-classical models honestly,
- explain model behavior in business and technical terms,
- communicate results confidently in interviews and project reviews.

This is a strong story for a resume, portfolio, or technical interview because it combines model design, experimentation rigor, and scientific honesty—qualities that are especially valuable in applied ML, AI research, and decision-support roles.

---

## 10. Conclusion

QGeoSense is a rigorous experimental research project in flood-risk prediction that blends classical spatio-temporal modeling with a variational quantum head. The stack was chosen to maximize scientific validity, reproducibility, and comparability rather than convenience alone.

The key technical choices—Python, PyTorch, PyG, PennyLane, scikit-learn, XGBoost, and NumPy—were selected because they best support a high-quality hybrid research pipeline, especially when the central goal is honest model comparison.

The final result is not that quantum is automatically better; the evidence shows that the quantum enhancement did not provide a meaningful practical benefit in this project’s benchmark setting.

---

## 4. Model training methodology

### HQST (classical flagship model)

The HQST model was trained as the primary architecture for the spatio-temporal flood-risk task. It uses a two-stream design:

- a temporal stream based on GRU layers to model sequential dependencies across time steps,
- a spatial stream using graph-based message passing over the grid structure to model neighborhood interactions,
- a fusion layer that combines the temporal and spatial representations before the final prediction layer.

Training setup:

- binary cross-entropy loss,
- Adam optimizer,
- learning-rate scheduling,
- early stopping based on validation ROC-AUC,
- validation-selected threshold for final test-time probability thresholding,
- deterministic seeding for reproducibility.

### HQST-Quantum

The HQST-Quantum model uses the same classical HQST backbone as the baseline, but replaces the final classical classification head with a 4-qubit variational quantum head. The idea was to test whether quantum parameterization provides better expressiveness or representation power for the final risk decision boundary.

Training setup:

- same train/validation/test split as HQST,
- same temporal and spatial inputs,
- same optimizer and early stopping strategy,
- same loss function,
- same evaluation pipeline,
- only the prediction head differs.

This is the critical fairness condition: if the quantum head is better, it must be better under otherwise identical conditions.

### GRU baseline

The GRU baseline is a pure temporal model. It consumes sliding-window temporal sequences and learns sequential dependencies without explicit graph-based spatial modeling. This helps evaluate whether spatial structure truly matters for flood prediction.

### GNN baseline

The GNN baseline focuses on spatial relationships over the grid graph while using less explicit temporal modeling. It helps isolate the value of spatial structure alone and shows whether the temporal component is essential to the final performance.

### Random Forest and XGBoost baselines

These are classical tabular baselines trained on engineered features. They were used as conventional machine-learning comparators, particularly to evaluate whether the deep spatio-temporal models outperform standard ensemble methods on the same task.

---

## 5. How GRU, GNN, and quantum were integrated

### GRU integration

The GRU was used to encode temporal dependencies before spatial fusion. Each time window is passed through the GRU to produce a latent temporal summary. This stage captures how conditions evolve over time and helps the model understand dynamics such as rapid increases in rainfall, water accumulation, or flood propagation trends.

### GNN integration

The GNN component models spatial relations among neighboring cells in the geographic grid. Each node corresponds to a spatial location, and edges encode local relationships such as adjacency. Message passing allows information to propagate across nearby regions, so the model learns local flood risk patterns across the map rather than treating each grid cell independently.

### Fusion strategy

The HQST design combines temporal and spatial information by fusing the GRU output with the graph-based spatial representation. This gives a joint representation that captures both the temporal evolution and the spatial structure of flood risk.

### Quantum integration

In HQST-Quantum, the classical fusion representation is not discarded. It is passed into a parameterized quantum circuit with four qubits. The circuit uses variational rotations and entanglement to transform the latent representation into a quantum feature space. The measurement output is then converted back into a probability score for flood risk.

This makes the experiment a true hybrid model: a classical backbone learns the spatial-temporal feature representation, and the quantum layer acts as a trainable decision head. The comparison is fair because both HQST and HQST-Quantum receive the same inputs and training protocol.

---

## 6. Metrics explained for resume and interview use

### ROC-AUC

ROC-AUC measures the model’s ability to rank positive examples above negative examples across all possible thresholds. It is threshold-independent and is especially useful for imbalanced classification.

Why it matters:

- it tells how well the model separates floods from non-floods,
- it is not distorted by one fixed probability cutoff,
- it is a strong metric for comparing models fairly.

### PR-AUC

PR-AUC focuses on the positive class and is especially useful when positives are rare. It measures precision-recall tradeoff across thresholds and is often more informative than ROC-AUC for imbalanced data.

Why it matters:

- it better reflects performance when the positive class is small,
- it penalizes models that predict floods too broadly without precision,
- it is highly relevant in disaster-risk forecasting.

### Accuracy

Accuracy is the fraction of all predictions that are correct. It is easy to understand but can be misleading in imbalanced data because a model can get high accuracy by simply favoring the majority class.

### Precision

Precision tells how many predicted flood events were actually floods.

Interpretation:

- high precision means fewer false alarms,
- important where false alarms are costly or reduce trust in the system.

### Recall

Recall tells how many actual flood events were correctly identified.

Interpretation:

- high recall means fewer missed floods,
- critical in emergency-risk forecasting.

### F1-score

F1 combines precision and recall into a single metric. It is a useful summary when both false alarms and missed detections matter.

### Brier score

Brier score measures calibration quality, meaning how close predicted probabilities are to actual outcomes. Lower is better.

Interpretation:

- a model with good ROC-AUC but poor Brier score may rank events well but still output poorly calibrated probabilities,
- for decision support, calibration matters almost as much as ranking.

---

## 7. How to present this in a resume or interview

### Resume-style positioning

A strong resume summary would sound like this:

> Applied scientist / ML engineer with experience building and benchmarking spatio-temporal flood-risk prediction models using GRU, GNN, and hybrid quantum-classical architectures. Evaluated model fairness using chronologically split data, validation-selected thresholds, and threshold-independent metrics such as ROC-AUC and PR-AUC. Compared classical HQST, HQST-Quantum, GRU, GNN, XGBoost, and Random Forest baselines, and used evidence-driven model selection to assess whether the quantum head added measurable value.

### Interview-ready explanation

> I built a flood-risk prediction pipeline where temporal dynamics and spatial interactions matter. I used GRU to model time evolution, a graph neural network to capture spatial neighborhoods, and a fusion architecture to combine both. I then compared a classical HQST model against a quantum-enhanced version that replaced the final head with a 4-qubit variational quantum layer. The key point was not to assume quantum would work better; I kept the data, splits, and training protocol identical and measured the outcome honestly.

This phrasing is effective because it shows:

- both technical depth and experimental discipline,
- awareness of scientific fairness,
- ability to validate claims with evidence.

---

## 8. Common interview questions and strong answers

### Q1: Why did you choose GRU instead of LSTM or a transformer?

Answer:

> I chose GRU because it is lighter, faster to train, and well-suited for moderate-length temporal sequences while still capturing temporal dependencies effectively. In this project, the goal was not to maximize model complexity but to build a controlled benchmark where the key comparison was the effect of the spatial fusion and the quantum head. GRU gave a good balance of efficiency, stability, and interpretability.

### Q2: Why did you use a GNN for spatial modeling?

Answer:

> Flood risk is inherently spatially correlated across neighboring regions. A graph representation is a natural fit because each grid cell has local dependencies with nearby cells. The GNN captures these spatial relationships through message passing, which a standard MLP or fully tabular model would not model effectively.

### Q3: Why did you compare against classical baselines?

Answer:

> Because a quantum model is only interesting if it beats strong classical baselines under the same conditions. Without classical baselines, the study would not be scientifically meaningful. Comparing against GRU, GNN, XGBoost, and Random Forest helps demonstrate whether the quantum component adds real value or simply adds complexity.

### Q4: Why were validation-selected thresholds important?

Answer:

> Flood risk is imbalanced, so using a fixed threshold like 0.5 can be misleading. I selected the threshold using validation data and then applied it to the test set without retraining. This avoids leakage and provides a fair operational decision point for the final comparison.

### Q5: Why did you prioritize ROC-AUC and PR-AUC over just accuracy?

Answer:

> Accuracy can be misleading in imbalanced classification. ROC-AUC measures ranking quality, and PR-AUC focuses on the positive class under class imbalance. In flood-risk prediction, a model that predicts too many positives might look accurate but still be operationally poor. These ranking metrics better reflect real predictive quality.

### Q6: What was the conclusion of the project?

Answer:

> The classical HQST model was the strongest performer, while the quantum-enhanced version was effectively tied within noise. That means the quantum head did not provide a measurable gain under the same protocol. The main lesson was that quantum enhancement should be judged with the same scientific rigor as any other architecture—through fair comparison, not by assumption.

### Q7: What would you improve next?

Answer:

> I would next expand the study to multiple datasets, larger grid sizes, and additional random seeds, and then test whether the quantum head helps under a more expressive architecture or a different data distribution. I would also compare calibration and uncertainty estimates more systematically to understand whether quantum models provide value in probability quality rather than only ranking.

### Q8: Why should an employer believe this project is valuable?

Answer:

> Because it combines rigorous ML engineering with scientific discipline. I did not just build a model; I built an evaluation system, compared against strong baselines, controlled for fairness, and interpreted results honestly. That is exactly the type of work employers value in applied AI and data science roles: careful experimentation, strong model understanding, and evidence-based decision making.

---

## 9. Final professional takeaway

This project demonstrates more than just model building. It shows that I can:

- work across classical ML and deep learning,
- integrate temporal and spatial modeling,
- design fair evaluation pipelines,
- compare hybrid quantum-classical models honestly,
- explain model behavior in business and technical terms,
- communicate results confidently in interviews and project reviews.

This is a strong story for a resume, portfolio, or technical interview because it combines model design, experimentation rigor, and scientific honesty—qualities that are especially valuable in applied ML, AI research, and decision-support roles.

---

## 10. Conclusion

QGeoSense is a rigorous experimental research project in flood-risk prediction that blends classical spatio-temporal modeling with a variational quantum head. The stack was chosen to maximize scientific validity, reproducibility, and comparability rather than convenience alone.

The key technical choices—Python, PyTorch, PyG, PennyLane, scikit-learn, XGBoost, and NumPy—were selected because they best support a high-quality hybrid research pipeline, especially when the central goal is honest model comparison.

The final result is not that quantum is automatically better; the evidence shows that the quantum enhancement did not provide a meaningful practical benefit in this project’s benchmark setting.

### Python

Python is the primary language because it is the default ecosystem for research, ML pipelines, and scientific experimentation.

Why Python was chosen:

- broad support for deep learning and classical ML libraries,
- simple integration with NumPy, PyTorch, scikit-learn, and PennyLane,
- fast iteration for experiments and analysis,
- strong ecosystem for reproducible research and model artifact generation.

Python was preferred over Java, C++, or Rust for this project because the pipeline needed rapid experimentation, not maximum low-level performance at the cost of engineering speed.

### PyTorch

PyTorch was selected as the deep learning framework because it provides:

- flexible model definitions for custom spatio-temporal layers,
- efficient automatic differentiation,
- support for training loops and schedulers,
- easy interoperability with custom graph-based and quantum-enhanced layers.

PyTorch was chosen over TensorFlow because of its research-friendly API, easier custom architecture design, and better fit for a mixed classical/quantum experimentation workflow.

### PyTorch Geometric (PyG)

PyTorch Geometric was used for graph-based spatial modeling because the flood system is naturally represented as a grid graph with local spatial interactions.

Why PyG instead of a custom raw adjacency implementation:

- it provides efficient message passing and graph operations,
- it is well integrated with PyTorch,
- it simplifies spatial neighborhood aggregation,
- it reduces implementation complexity while keeping the model explicit and interpretable.

A custom graph implementation could have been used, but PyG reduces the chance of graph-related bugs and is more standard for spatial-temporal graph learning.

### PennyLane

PennyLane was used for the variational quantum prediction head because the project specifically tests a quantum-enhanced architecture rather than only a classical network.

Why PennyLane was chosen:

- it is designed for differentiable quantum machine learning,
- it integrates cleanly with PyTorch,
- it makes a variational circuit easy to embed into a classical training loop,
- it is widely used in hybrid quantum-classical research.

Other quantum frameworks were not chosen because PennyLane’s PyTorch integration and hybrid optimization model fit the project’s research goals most directly.

### scikit-learn

scikit-learn was used for the evaluation pipeline and threshold selection logic because it provides robust and well-tested metrics:

- ROC-AUC,
- PR-AUC,
- precision/recall/F1,
- confusion matrices,
- threshold selection workflows.

Why not implement all metrics manually:

- scikit-learn ensures correct metric definitions,
- it provides stable, standard evaluation behavior,
- it reduces the risk of mistakes in threshold selection, ranking metrics, and calibration analysis.

### XGBoost and Random Forest

Classical ensemble baselines were included to anchor the study in standard non-neural machine learning methods.

Why these were used:

- they are strong, widely accepted baselines,
- they are fast to train on tabular inputs,
- they provide comparison points that are not just deep learning variants,
- they help assess whether the spatial-temporal architecture really adds value.

XGBoost was preferred over other classical models because it is often the strongest tabular baseline, while Random Forest provides a simpler and very interpretable benchmark.

### NumPy

NumPy was used extensively for:

- synthetic data generation,
- slicing and preprocessing,
- metric computation,
- array-based operations necessary for temporal windows and probability summaries.

It is the foundation for numerical work in Python and is more efficient and less error-prone than hand-written loops for scientific data processing.

---

## 5. Why this project uses a hybrid classical-quantum design

The project uses a hybrid design because the goal is not simply to build a quantum model, but to test whether quantum layers add value in a controlled, comparable setting.

This design choice was justified by three considerations:

1. Strict comparability
   - A hybrid quantum model can be inserted into the same classical architecture and evaluated under the same protocol.
   - That makes the comparison meaningful.

2. Research relevance
   - Quantum machine learning is most credible when evaluated against a strong classical baseline under identical data and optimization conditions.

3. Practicality
   - The quantum layer can be trained using backpropagation through a hybrid loss function, which is realistic for research but still computationally tractable on a synthetic benchmark.

This is why the project did not choose a fully quantum-only pipeline: that would remove the direct comparison needed for a scientifically meaningful claim.

---

## 6. Why the project did not choose other alternatives

### Not a pure CNN-only model

A CNN-based approach is useful for images but less natural for explicit time-varying graph structure with neighborhood dependencies. The project required spatial and temporal reasoning together, which a graph-based spatio-temporal model handles more directly.

### Not a pure transformer-only model

Transformers can model temporal dependencies well, but the project needed a graph-aware spatial component and a fair comparison to the existing HQST design. The transformer route would have changed the architecture too much and would not isolate the quantum effect.

### Not a random threshold approach

Fixed 0.5 thresholds are misleading for imbalanced binary classification. The project explicitly avoids this because it produces biased conclusions. Validation-selected thresholds provide a more realistic operating point.

### Not a single-run benchmark

A one-off score can be misleading because model performance depends on initialization and optimization noise. The project therefore evaluates multiple seeds and reports mean ± standard deviation when appropriate.

### Not a “quantum must be better” assumption

This is one of the key scientific decisions: the project was designed to test the quantum head honestly rather than justify it. The results are not assumed; they are measured.

---

## 7. Main project findings

The project’s actual empirical evidence shows that:

- the classical HQST model is the strongest model under the fair protocol,
- the quantum head is statistically indistinguishable from HQST in practice on the current synthetic benchmark,
- the classical parity head fails to match the performance of the HQST variants,
- the quantum layer does not provide a measurable improvement under this setup.

This is a scientifically important outcome: it demonstrates that a quantum component must be validated against a strong classical baseline, not assumed to be superior.

---

## 8. Why the project matters

This project matters because it combines three important ideas:

1. fair benchmarking,
2. spatio-temporal flood-risk prediction,
3. rigorous evaluation of whether quantum enhancement provides real value.

The broader lesson is that quantum machine learning should be judged with the same discipline as any other architecture: equivalent data, equivalent splits, equivalent optimization, and honest metrics.

A model is only worth adopting if it consistently demonstrates improvement under strict experimental controls.

---

## 9. Conclusion

QGeoSense is a rigorous experimental research project in flood-risk prediction that blends classical spatio-temporal modeling with a variational quantum head. The stack was chosen to maximize scientific validity, reproducibility, and comparability rather than convenience alone.

The key technical choices—Python, PyTorch, PyG, PennyLane, scikit-learn, XGBoost, and NumPy—were selected because they best support a high-quality hybrid research pipeline, especially when the central goal is honest model comparison.

The final result is not that quantum is automatically better; the evidence shows that the quantum enhancement did not provide a meaningful practical benefit in this project’s benchmark setting.
