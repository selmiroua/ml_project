import argparse

from model_pipeline import (
    load_data,
    clean_data,
    encode_data,
    split_features_target,
    split_data,
    scale_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--load_data", action="store_true", help="Load the CSV only")
    parser.add_argument("--clean", action="store_true", help="Load + clean the data")
    parser.add_argument("--encode", action="store_true", help="Load + clean + encode")
    parser.add_argument(
        "--split", action="store_true", help="Run steps up to the train/test split"
    )
    parser.add_argument("--scale", action="store_true", help="Run steps up to scaling")
    parser.add_argument(
        "--prepare", action="store_true", help="Prepare the data (all steps)"
    )
    parser.add_argument("--train", action="store_true", help="Train and save the model")
    parser.add_argument(
        "--evaluate", action="store_true", help="Evaluate the saved model"
    )
    parser.add_argument(
        "--predict", action="store_true", help="Predict on the test set"
    )
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the saved model")
    parser.add_argument("--all", action="store_true", help="Run the whole pipeline")
    args = parser.parse_args()

    # --all : une seule ligne qui active tous les arguments du pipeline
    if args.all:
        args.prepare = args.train = args.evaluate = args.predict = True

    # --- Étapes de préparation, une par une ---
    if args.load_data:
        data = load_data()
        print(f"Data loaded: {data.shape[0]} rows, {data.shape[1]} columns.")

    if args.clean:
        data = clean_data(load_data())
        print(f"Data cleaned: {data.shape[0]} rows, {data.shape[1]} columns.")

    if args.encode:
        data = encode_data(clean_data(load_data()))
        print("Gender encoded:", sorted(data["Gender"].unique().tolist()))

    if args.split:
        X, y = split_features_target(encode_data(clean_data(load_data())))
        x_train, x_test, y_train, y_test = split_data(X, y)
        print(f"Split done: train={len(x_train)}, test={len(x_test)}.")

    if args.scale:
        X, y = split_features_target(encode_data(clean_data(load_data())))
        x_train, x_test, y_train, y_test = split_data(X, y)
        scale_data(x_train, x_test)
        print("Data scaled, scaler saved to scaler.joblib.")

    # --- Les données sont préparées UNE seule fois pour toutes les étapes suivantes ---
    if args.prepare or args.train or args.save or args.evaluate or args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        print("Data prepared.")

    if args.train or args.save:
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        print("First 10 predictions:", predict(x_test)[:10])

    if args.load:
        load_model()


if __name__ == "__main__":
    main()
