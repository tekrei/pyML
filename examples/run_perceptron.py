from pyml.models import Perceptron


def main():
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 1, 1]  # OR gate

    model = Perceptron(verbose=True, random_state=42)
    model.fit(X, y, learning_rate=0.1, max_iter=20)
    print("Predictions:", model.predict(X))


if __name__ == "__main__":
    main()
