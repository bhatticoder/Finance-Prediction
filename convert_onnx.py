import os
import tensorflow as tf
from pathlib import Path
import shutil
import subprocess

MODEL_DIR = Path("G:/Projects/Financial Prediction/models")

def convert_to_onnx():
    def get_keras_path(name):
        path = MODEL_DIR / name
        if path.suffix == '.zip':
            new_path = MODEL_DIR / path.stem
            shutil.copy(path, new_path)
            return new_path
        return path

    models = {
        "gru": "gru.keras.zip",
        "lstm": "lstm_financial_model.keras.zip",
        "rnn": "stable_rnn_model.keras"
    }

    for key, filename in models.items():
        print(f"Converting {filename} to ONNX...")
        keras_path = get_keras_path(filename)
        model = tf.keras.models.load_model(keras_path, compile=False)

        # export to SavedModel
        saved_model_dir = MODEL_DIR / f"{key}_saved_model"
        tf.saved_model.save(model, str(saved_model_dir))
        
        output_path = MODEL_DIR / f"{key}.onnx"
        
        # run tf2onnx from subprocess
        subprocess.run([
            "python", "-m", "tf2onnx.convert",
            "--saved-model", str(saved_model_dir),
            "--output", str(output_path)
        ], check=True)
        print(f"Saved {output_path}")

if __name__ == "__main__":
    convert_to_onnx()
