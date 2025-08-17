from pathlib import Path
import subprocess, sys

def test_train_runs():
    # run the training script
    subprocess.check_call([sys.executable, "src/train.py"])
    # check that output files exist
    assert Path("runs/model.joblib").exists()
    assert Path("artifacts/confusion_matrix.png").exists()
