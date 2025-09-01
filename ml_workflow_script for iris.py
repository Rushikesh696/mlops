import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

from prefect import task, flow

@task
def load_data(data):
    iris=pd.DataFrame(data.data, columns=data.feature_names)
    iris['species']=data.target
    iris["species_names"]=iris["species"].map(lambda i :data.target_names[i])
    return iris

@task
def split_inputs_outputs(data, inputs, output):
    "split features and target variables"
    x=data[inputs]
    y=data[output]
    return x, y


@task
def split_train_test(x, y, test_size=0.2, random_state=0):
    return train_test_split(x,y, test_size=test_size, random_state=random_state)

@task
def preprocess_data(x_train, x_test, y_train, y_test):
    scaled = MinMaxScaler()
    x_train_scaled = scaled.fit_transform(x_train)
    x_test_scaled = scaled.transform(x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test

@task
def train_model(x_train_scaled, y_train, hyperparameters):
    knn = KNeighborsClassifier(**hyperparameters)
    knn.fit(x_train_scaled,y_train)
    return knn

@task
def evaluate_model(model, x_train_scaled, x_test_scaled, y_train, y_test):
    y_train_pred = model.predict(x_train_scaled)
    y_test_pred = model.predict(x_test_scaled)

    train_score = metrics.accuracy_score(y_train, y_train_pred)
    test_score = metrics.accuracy_score(y_test, y_test_pred)
    return train_score, test_score

# workflow
@flow(name="knn_training_flow")
def workflow():
    inputs = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    output = ['species_names']
    hyperparameters = {'n_neighbors': 5, 'p': 2}

    # Load data
    iris = load_data(load_iris())

    # Split inputs and outputs
    x, y = split_inputs_outputs(iris, inputs, output)

    # Train-test split
    x_train, x_test, y_train, y_test = split_train_test(x, y)

    # Preprocess
    x_train_scaled, x_test_scaled, y_train, y_test = preprocess_data(x_train, x_test, y_train, y_test)

    # Train model
    model = train_model(x_train_scaled, y_train, hyperparameters)

    # Evaluate
    train_score, test_score = evaluate_model(model, x_train_scaled, x_test_scaled, y_train, y_test)

    print("Training Accuracy:", train_score)
    print("Testing Accuracy:", test_score)


if __name__ == "__main__":
    workflow.serve(
        name="my-first-deployment",
        cron="* * * * *"
    )