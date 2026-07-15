import os
import zipfile
import tensorflow as tf
from pathlib import Path

MODEL_DIR = Path("G:/Projects/Financial Prediction/models")

def convert_to_tflite():
    # Helper to extract zip if needed
    def get_keras_path(name):
        path = MODEL_DIR / name
        if path.suffix == '.zip':
            new_path = MODEL_DIR / path.stem
            import shutil
            shutil.copy(path, new_path)
            return new_path
        return path

    models = {
        "gru": "gru.keras.zip",
        "lstm": "lstm_financial_model.keras.zip",
        "rnn": "stable_rnn_model.keras"
    }

    for key, filename in models.items():
        print(f"Converting {filename}...")
        keras_path = get_keras_path(filename)
        
        # Load the model
        model = tf.keras.models.load_model(keras_path, compile=False)
        
        # Convert the model
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # Select ops if necessary
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        
        # Experimental RNN conversion
        converter.experimental_enable_resource_variables = True
        
        tflite_model = converter.convert()
        
        # Save the model
        tflite_path = MODEL_DIR / f"{key}.tflite"
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        
        print(f"Saved {tflite_path}")

if __name__ == "__main__":
    convert_to_tflite()
