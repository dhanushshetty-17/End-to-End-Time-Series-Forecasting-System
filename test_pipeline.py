import sys
import os

# Add project root to python path so we can import app
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.models.pipeline import run_pipeline

if __name__ == "__main__":
    print("Testing the pipeline...")
    run_pipeline()
    print("Pipeline completed successfully!")
