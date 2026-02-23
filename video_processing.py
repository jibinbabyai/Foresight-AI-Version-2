import os
import logging
import ffmpeg

# Configure logging for this module
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class VideoProcessor:
    def __init__(self, video_path, output_folder, frame_skip=5, quality=2):
        """
        Initialize the VideoProcessor with the video path, output folder, and frame skip rate.
        
        Args:
            video_path (str): Path to the source video file.
            output_folder (str): Directory where processed outputs will be saved.
                                  (Auto-creation is done only if this folder is inside a task.)
            frame_skip (int): Process every nth frame. Default is 5.
            quality (int): JPEG quality (lower is better, range 2-31). Default is 2.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        self.video_path = video_path
        self.output_folder = output_folder
        self.frame_skip = frame_skip
        self.quality = quality
        
        # Only create the output folder if it is within a task (i.e. path contains "tasks")
        if "tasks" in os.path.abspath(self.output_folder):
            os.makedirs(self.output_folder, exist_ok=True)
            logging.info(f"Created or validated output folder: {self.output_folder}")
        else:
            logging.info(f"Skipped auto-creation of output folder outside tasks: {self.output_folder}")

    def extract_frames(self):
        """
        Extract frames from the video using ffmpeg, skipping frames based on frame_skip.
        The frames are saved in the output folder as JPEG images.
        """
        output_pattern = os.path.join(self.output_folder, 'frame_%04d.jpg')
        try:
            (
                ffmpeg
                .input(self.video_path)
                .filter('select', f'not(mod(n\\,{self.frame_skip}))')
                .output(output_pattern, vsync='vfr', qscale=self.quality)
                .run(capture_stdout=True, capture_stderr=True)
            )
            logging.info(f"Frames extracted successfully to {self.output_folder}")
        except ffmpeg.Error as e:
            logging.error(f"Error extracting frames: {e.stderr.decode()}")

    def create_video_clip(self, start_time, duration, output_filename, codec="libx264"):
        """
        Create a video clip from the source video using ffmpeg.
        
        Args:
            start_time (float): Start time (in seconds) from which to create the clip.
            duration (float): Duration (in seconds) of the clip.
            output_filename (str): Name of the output clip file.
            codec (str): Codec for encoding (default: "libx264").
        """
        output_path = os.path.join(self.output_folder, output_filename)
        try:
            (
                ffmpeg
                .input(self.video_path, ss=start_time, t=duration)
                .output(output_path, vcodec=codec, preset="ultrafast")
                .run(capture_stdout=True, capture_stderr=True)
            )
            logging.info(f"Video clip created successfully: {output_path}")
        except ffmpeg.Error as e:
            logging.error(f"Error creating video clip: {e.stderr.decode()}")

# Example usage if run directly:
if __name__ == "__main__":
    # Update 'example_video.mp4' to your source video file path.
    video_file = "example_video.mp4"
    # Specify an output folder (ideally inside a task folder to trigger auto-creation)
    output_dir = "tasks/ExampleTask/temp"
    processor = VideoProcessor(video_file, output_dir, frame_skip=5, quality=2)
    
    # Extract frames from the video
    processor.extract_frames()
    
    # Create a 5-second clip starting from 10 seconds into the video
    processor.create_video_clip(start_time=10, duration=5, output_filename="clip_example.mp4")
