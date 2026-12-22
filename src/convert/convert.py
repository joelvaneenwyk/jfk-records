import os
import pickle
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from difflib import SequenceMatcher
from pdf2image import convert_from_path

# Install required packages if not already installed
# pip install pytesseract easyocr keras-ocr pdf2image paddleocr opencv-python pandas matplotlib

# Import OCR libraries (wrapped in try-except to handle potential import errors)
try:
    import pytesseract
    import easyocr
    from paddleocr import PaddleOCR
    import keras_ocr
except ImportError as e:
    print(f"Error importing OCR libraries: {e}")
    print(
        "Please install missing packages using pip install pytesseract easyocr keras-ocr paddleocr"
    )
    exit(1)


class OCRComparisonTool:
    def __init__(self, output_dir="ocr_results"):
        """Initialize the OCR comparison tool with checkpointing capabilities."""
        self.output_dir = output_dir
        self.checkpoint_file = os.path.join(output_dir, "checkpoint.pkl")
        self.image_dir = os.path.join(output_dir, "images")
        self.results_dir = os.path.join(output_dir, "results")

        # Create necessary directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # Initialize state
        self.state = {
            "pdf_processed": False,
            "engines_initialized": False,
            "processed_pages": [],
            "evaluation_complete": False,
            "pdf_path": None,
            "ground_truth_path": None,
            "image_paths": [],
            "all_results": {},
            "evaluations": None,
        }

        # Load previous state if exists
        self.load_checkpoint()

    def load_checkpoint(self):
        """Load checkpoint if it exists."""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, "rb") as f:
                    self.state = pickle.load(f)
                print(
                    f"Resuming from checkpoint. State: PDF processed: {self.state['pdf_processed']}, "
                    f"Engines initialized: {self.state['engines_initialized']}, "
                    f"Pages processed: {len(self.state['processed_pages'])}/{len(self.state['image_paths'])}, "
                    f"Evaluation complete: {self.state['evaluation_complete']}"
                )
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting fresh")

    def save_checkpoint(self):
        """Save current state to checkpoint file."""
        try:
            with open(self.checkpoint_file, "wb") as f:
                pickle.dump(self.state, f)
        except Exception as e:
            print(f"Error saving checkpoint: {e}")

    def convert_pdf_to_images(self, pdf_path):
        """Convert PDF to images if not already done."""
        if self.state["pdf_processed"] and self.state["pdf_path"] == pdf_path:
            print("PDF already processed, using existing images")
            return self.state["image_paths"]

        print(f"Converting PDF to images: {pdf_path}")
        self.state["pdf_path"] = pdf_path

        # Convert PDF to images
        pages = convert_from_path(pdf_path, dpi=300)

        # Save images
        image_paths = []
        for i, page in enumerate(pages):
            image_path = os.path.join(self.image_dir, f"page_{i + 1}.jpg")
            page.save(image_path, "JPEG")
            image_paths.append(image_path)

        self.state["image_paths"] = image_paths
        self.state["pdf_processed"] = True
        self.save_checkpoint()

        return image_paths

    def setup_ocr_engines(self):
        """Initialize OCR engines if not already done."""
        if self.state["engines_initialized"]:
            print("OCR engines already initialized")
            return

        print("Initializing OCR engines...")

        engines = {}

        # Initialize Tesseract
        engines["tesseract"] = pytesseract

        # Initialize EasyOCR
        try:
            easyocr_reader = easyocr.Reader(["en"])
            engines["easyocr"] = easyocr_reader
        except Exception as e:
            print(f"Error initializing EasyOCR: {e}")

        # Initialize Keras-OCR
        try:
            keras_pipeline = keras_ocr.pipeline.Pipeline()
            engines["keras-ocr"] = keras_pipeline
        except Exception as e:
            print(f"Error initializing Keras-OCR: {e}")

        # Initialize PaddleOCR
        try:
            paddle_ocr = PaddleOCR(use_angle_cls=True, lang="en")
            engines["paddleocr"] = paddle_ocr
        except Exception as e:
            print(f"Error initializing PaddleOCR: {e}")

        self.engines = engines
        self.state["engines_initialized"] = True
        self.save_checkpoint()

    def process_with_ocr(self, image_path, page_num):
        """Process an image with all OCR engines and save results."""
        if page_num in self.state["processed_pages"]:
            print(f"Page {page_num} already processed, skipping")
            return self.state["all_results"].get(f"page_{page_num}", {})

        print(f"Processing page {page_num} with OCR engines...")
        results = {}

        # Read image
        image = cv2.imread(image_path)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process with Tesseract
        try:
            results["tesseract"] = self.engines["tesseract"].image_to_string(rgb_image)
        except Exception as e:
            print(f"Error with Tesseract: {e}")
            results["tesseract"] = ""

        # Process with EasyOCR
        if "easyocr" in self.engines:
            try:
                easyocr_result = self.engines["easyocr"].readtext(image_path)
                results["easyocr"] = "\n".join(
                    [detection[1] for detection in easyocr_result]
                )
            except Exception as e:
                print(f"Error with EasyOCR: {e}")
                results["easyocr"] = ""

        # Process with Keras-OCR
        if "keras-ocr" in self.engines:
            try:
                keras_result = self.engines["keras-ocr"].recognize([rgb_image])[0]
                results["keras-ocr"] = "\n".join([text for _, text in keras_result])
            except Exception as e:
                print(f"Error with Keras-OCR: {e}")
                results["keras-ocr"] = ""

        # Process with PaddleOCR
        if "paddleocr" in self.engines:
            try:
                paddle_result = self.engines["paddleocr"].ocr(image_path, cls=True)
                paddle_text = []
                for line in paddle_result:
                    if line:
                        for word_info in line:
                            if len(word_info) >= 2 and isinstance(word_info[1], tuple):
                                paddle_text.append(word_info[1][0])
                results["paddleocr"] = "\n".join(paddle_text)
            except Exception as e:
                print(f"Error with PaddleOCR: {e}")
                results["paddleocr"] = ""

        # Save results to file
        result_path = os.path.join(self.results_dir, f"page_{page_num}_results.txt")
        with open(result_path, "w", encoding="utf-8") as f:
            for engine, text in results.items():
                f.write(f"--- {engine} ---\n")
                f.write(text)
                f.write("\n\n")

        # Update state
        self.state["all_results"][f"page_{page_num}"] = results
        self.state["processed_pages"].append(page_num)
        self.save_checkpoint()

        return results

    def evaluate_ocr(self, ground_truth_path):
        """Evaluate OCR performance against ground truth."""
        if self.state["evaluation_complete"]:
            print("Evaluation already complete")
            return self.state["evaluations"]

        print("Evaluating OCR performance...")
        self.state["ground_truth_path"] = ground_truth_path

        if not os.path.exists(ground_truth_path):
            print(f"Ground truth file not found: {ground_truth_path}")
            return None

        with open(ground_truth_path, "r", encoding="utf-8") as f:
            ground_truth = f.read()

        # Combine all OCR results for full document comparison
        engines = set()
        for page_results in self.state["all_results"].values():
            engines.update(page_results.keys())

        combined_results = {
            engine: "\n".join(
                [
                    page_results.get(engine, "")
                    for page_results in self.state["all_results"].values()
                ]
            )
            for engine in engines
        }

        evaluations = {}
        for engine, text in combined_results.items():
            # Calculate character-level similarity ratio
            similarity = SequenceMatcher(None, ground_truth, text).ratio()

            # Calculate word accuracy
            gt_words = set(ground_truth.lower().split())
            result_words = set(text.lower().split())
            word_overlap = len(gt_words.intersection(result_words))
            word_accuracy = word_overlap / len(gt_words) if gt_words else 0

            evaluations[engine] = {
                "similarity_ratio": similarity,
                "word_accuracy": word_accuracy,
            }

        # Save evaluation results
        eval_path = os.path.join(self.results_dir, "evaluation_results.txt")
        with open(eval_path, "w") as f:
            for engine, metrics in evaluations.items():
                f.write(f"{engine}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric}: {value:.4f}\n")

        self.state["evaluations"] = evaluations
        self.state["evaluation_complete"] = True
        self.save_checkpoint()

        return evaluations

    def visualize_results(self):
        """Visualize comparison results."""
        if not self.state["evaluation_complete"]:
            print("Cannot visualize results: evaluation not complete")
            return

        print("Visualizing results...")
        evaluations = self.state["evaluations"]

        # Create DataFrame
        df_data = {}
        for engine, metrics in evaluations.items():
            df_data[engine] = metrics

        df = pd.DataFrame.from_dict(df_data).T

        # Plot results
        fig, ax = plt.subplots(figsize=(10, 6))
        df.plot(kind="bar", ax=ax)
        ax.set_title("OCR Engine Comparison")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(self.results_dir, "ocr_comparison.png")
        plt.savefig(plot_path)
        plt.show()

        print(f"Results visualization saved to {plot_path}")

    def run(self, pdf_path, ground_truth_path=None):
        """Run the complete OCR comparison pipeline with checkpointing."""
        try:
            # Step 1: Convert PDF to images
            self.convert_pdf_to_images(pdf_path)

            # Step 2: Setup OCR engines
            self.setup_ocr_engines()

            # Step 3: Process each page with OCR
            for i, image_path in enumerate(self.state["image_paths"]):
                page_num = i + 1
                results = self.process_with_ocr(image_path, page_num)

                # Display brief summary of results
                print(f"=== Page {page_num} Results ===")
                for engine, text in results.items():
                    preview = text[:100] + "..." if len(text) > 100 else text
                    print(f"--- {engine} ---")
                    print(preview)
                    print()

            # Step 4: Evaluate if ground truth is provided
            if ground_truth_path:
                self.evaluate_ocr(ground_truth_path)
                self.visualize_results()

            print("OCR comparison completed successfully!")
            # Optionally remove checkpoint after successful completion
            if os.path.exists(self.checkpoint_file):
                os.remove(self.checkpoint_file)
                print("Checkpoint removed")

            return self.state["all_results"]

        except Exception as e:
            print(f"Error during processing: {e}")
            self.save_checkpoint()
            raise


# Example usage
if __name__ == "__main__":
    import argparse
    import glob

    def find_pdf_in_resources():
        """Find the first PDF in resources directory by looking up for uv.lock"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        while current_dir and os.path.basename(current_dir) != "":
            if os.path.exists(os.path.join(current_dir, "uv.lock")):
                resources_dir = os.path.join(current_dir, "records")
                if os.path.exists(resources_dir):
                    pdf_files = glob.glob(os.path.join(resources_dir, "*.pdf"))
                    if pdf_files:
                        return pdf_files[0]
                break
            parent_dir = os.path.dirname(current_dir)
            if parent_dir == current_dir:  # We've reached the root
                break
            current_dir = parent_dir
        return None

    parser = argparse.ArgumentParser(description="Compare OCR engines on PDF documents")
    parser.add_argument("pdf_path", nargs="?", help="Path to the PDF file", default=None)
    parser.add_argument(
        "--ground-truth", "-g", help="Path to ground truth text file (optional)"
    )
    parser.add_argument(
        "--output-dir", "-o", default="ocr_results", help="Output directory"
    )

    args = parser.parse_args()

    # If pdf_path wasn't provided, try to find a PDF
    if not args.pdf_path:
        pdf_path = find_pdf_in_resources()
        if not pdf_path:
            print("No PDF file specified and couldn't find a PDF in resources directory")
            exit(1)
        print(f"Using PDF found at: {pdf_path}")
        args.pdf_path = pdf_path

    ocr_tool = OCRComparisonTool(output_dir=args.output_dir)
    ocr_tool.run(args.pdf_path, args.ground_truth)
