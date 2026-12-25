# CI/CD Build Failure Prediction

A random forest model that predicts whether a CI/CD build will succeed or fail. It runs as a Docker container on Kubernetes.

| File | Purpose |
|---|---|
| `train.py` | Trains the model and saves `model.pkl` |
| `inference.py` | Reads `/input/data/cicd_build_test_data.csv`, writes `/output/predictions.csv` and serves new predictions |
| `Dockerfile` | Builds the inference container |
| `k8s/pv-pvc.yaml` | Storage for input logs, predictions and alerts |
| `k8s/deployment.yaml` | Runs two pods of the container |
| `k8s/service.yaml` | Distributes incoming traffic to the pods (port 30081) |

In the data, `build_status` 1 means the build failed and 0 means it succeeded.
