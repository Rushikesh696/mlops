# Iris MLflow Project

### Introduction

This project demonstrates end-to-end MLOps practices on the classic Iris dataset using MLflow.
It covers:

MLflow Basics – Understanding what MLflow is and why it’s useful.

Experiment Tracking – Logging and comparing different ML experiments.

MLflow Pipelines – Automating ML workflows (data preprocessing → model training → evaluation).

Workflow Orchestration – Managing and scheduling ML pipelines for production.

### What is MLflow?

MLflow
 is an open-source platform for managing the ML lifecycle.
It has four main components:

MLflow Tracking

Logs experiments, parameters, metrics, models.

Lets you compare multiple runs.

MLflow Projects

Standardizes code packaging to make ML projects reproducible.

MLflow Models

A model packaging format to deploy models anywhere (local, cloud, Docker, REST API).

MLflow Registry

Centralized model store for versioning, staging, and production deployment.

### Key Learnings

MLflow makes ML experiments organized & reproducible.

Experiment tracking helps avoid the “which notebook gave me this result?” problem.

Pipelines ensure consistency across training and evaluation.

Orchestration makes ML production-ready with automation.

**Experiment Tracking →**

You train different models (say KNN, SVM, RF).

Log metrics (accuracy, F1), parameters (neighbors, depth), artifacts (plots, confusion matrix).

Compare experiments in the MLflow Tracking UI.

**Select Best Model →**

Based on metrics from experiment tracking.

**Register Best Model →**

Push it into the Model Registry.

Assign a stage (Staging, Production).

**Model Deployment / Orchestration →**

Use the registered model for inference in apps, pipelines, APIs.
