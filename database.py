import os
import pandas as pd
from datetime import datetime
import logging

# Configure logging for this module
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DetectionDatabase:
    def __init__(self, reports_folder):
        """
        Initialize the DetectionDatabase with the directory for saving reports.
        Auto-creation of the reports folder is performed only if its absolute path includes "tasks".
        
        Args:
            reports_folder (str): Directory where reports will be saved.
        """
        self.reports_folder = reports_folder
        abs_path = os.path.abspath(self.reports_folder)
        if "tasks" in abs_path:
            try:
                os.makedirs(self.reports_folder, exist_ok=True)
                logging.info(f"Created or validated reports folder: {self.reports_folder}")
            except Exception as e:
                logging.error(f"Error creating reports folder {self.reports_folder}: {e}")
        else:
            logging.info(f"Skipped auto-creation for reports folder outside tasks: {self.reports_folder}")
        self.detections = []  # List to store detection records

    def add_detection(self, detection_info):
        """
        Add a detection record to the database.
        
        Args:
            detection_info (dict): Dictionary containing detection details.
                Expected keys: 'frame', 'timestamp', 'image_path', 'confidence', 'mask'
        """
        self.detections.append(detection_info)
        logging.info(f"Added detection: Frame {detection_info.get('frame')}, "
                     f"Confidence {detection_info.get('confidence') * 100:.2f}%")

    def generate_text_report(self):
        """
        Generate a text report of all detections and save it in the reports folder.
        
        Returns:
            str: The path to the generated text report.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(self.reports_folder, f"detection_report_{timestamp}.txt")
        try:
            with open(report_path, "w") as f:
                f.write("Enhanced Face Recognition Detection Report\n")
                f.write("=" * 50 + "\n")
                for idx, data in enumerate(self.detections, start=1):
                    f.write(f"Detection #{idx}\n")
                    f.write(f"Frame: {data.get('frame')}\n")
                    f.write(f"Timestamp: {data.get('timestamp')}\n")
                    f.write(f"Confidence: {data.get('confidence') * 100:.2f}%\n")
                    f.write(f"Mask: {'Yes' if data.get('mask') else 'No'}\n")
                    f.write(f"Image Path: {data.get('image_path')}\n")
                    f.write("-" * 50 + "\n")
            logging.info(f"Generated text report: {report_path}")
        except Exception as e:
            logging.error(f"Error generating text report: {e}")
        return report_path

    def generate_csv_report(self):
        """
        Generate a CSV report of all detections using pandas and save it in the reports folder.
        
        Returns:
            str: The path to the generated CSV report.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(self.reports_folder, f"detection_report_{timestamp}.csv")
        try:
            df = pd.DataFrame(self.detections)
            df.to_csv(report_path, index=False)
            logging.info(f"Generated CSV report: {report_path}")
        except Exception as e:
            logging.error(f"Error generating CSV report: {e}")
        return report_path

    def generate_reports(self):
        """
        Generate both text and CSV reports.
        
        Returns:
            tuple: A tuple containing paths to the text and CSV reports respectively.
        """
        text_report = self.generate_text_report()
        csv_report = self.generate_csv_report()
        return text_report, csv_report

if __name__ == "__main__":
    # Example usage when run directly:
    # The reports folder should be inside a tasks folder to trigger auto-creation.
    db = DetectionDatabase("tasks/ExampleTask/reports")
    
    # Adding a sample detection record
    sample_detection = {
        "frame": 42,
        "timestamp": "00:00:42",
        "image_path": os.path.join("tasks/ExampleTask/detected_faces", "sample_detection.jpg"),
        "confidence": 0.92,
        "mask": True
    }
    db.add_detection(sample_detection)
    
    # Generate both reports
    text_report_path, csv_report_path = db.generate_reports()
    print(f"Text Report: {text_report_path}")
    print(f"CSV Report: {csv_report_path}")
