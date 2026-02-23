import os
import logging
import threading
import shutil
import cv2
import streamlit as st
from PIL import Image
import time
from datetime import datetime
from config import Config
from detection import EnhancedDetectionEngine
from database import DetectionDatabase

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Page configuration
st.set_page_config(
    page_title="Foresight AI - Missing Person Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Shared State Class for Thread Safety
class SharedState:
    def __init__(self):
        self.progress = 0.0
        self.latest_frame = None
        self.match_count = 0
        self.running = False
        self.paused = False
        self.complete = False
        self.error = None

# Initialize session state
def init_session_state():
    """Initialize all session state variables"""
    if 'config_obj' not in st.session_state:
        st.session_state.config_obj = Config()
    if 'video_path' not in st.session_state:
        st.session_state.video_path = ""
    if 'reference_image_paths' not in st.session_state:
        st.session_state.reference_image_paths = []
    if 'task_folder' not in st.session_state:
        st.session_state.task_folder = None
    if 'detector' not in st.session_state:
        st.session_state.detector = None
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "main"
    if 'selected_folder' not in st.session_state:
        st.session_state.selected_folder = None
    if 'video_uploaded' not in st.session_state:
        st.session_state.video_uploaded = False
    if 'temp_video_path' not in st.session_state:
        st.session_state.temp_video_path = None
    if 'shared_state' not in st.session_state:
        st.session_state.shared_state = SharedState()

init_session_state()

# Helper functions
def create_new_task(task_name):
    """Create a new task folder with required subfolders."""
    if not task_name:
        st.error("Please enter a task name.")
        return False
    
    base_folder = os.path.join(os.getcwd(), "tasks", task_name)
    subfolders = ["detected_faces", "reports", "temp", "reference_image", "cctv_footage"]
    
    try:
        for sub in subfolders:
            os.makedirs(os.path.join(base_folder, sub), exist_ok=True)
        st.session_state.task_folder = base_folder
        st.success(f"Task '{task_name}' created at: {base_folder}")
        logging.info(f"Created new task folder structure at {base_folder}")
        return True
    except Exception as e:
        logging.exception(f"Error creating task folder: {e}")
        st.error(f"Error creating task folder: {e}")
        return False

def run_detection_thread(video_path, detector, shared_state):
    """Run detection in a separate thread"""
    try:
        logging.info("Starting detection thread")
        count = detector.process_video(video_path)
        shared_state.complete = True
        shared_state.running = False
        shared_state.match_count = count
        logging.info(f"Detection complete. Matches: {count}")
    except Exception as e:
        logging.exception(f"Error during detection: {e}")
        shared_state.running = False
        shared_state.error = str(e)

def start_detection():
    """Start the detection process"""
    video_path = st.session_state.temp_video_path
    
    if not video_path or not os.path.exists(video_path):
        st.error("Please upload a valid video file.")
        return
    
    if not st.session_state.reference_image_paths:
        st.error("Please add at least one reference image.")
        return
    
    if not st.session_state.task_folder:
        st.error("Please create a new task first.")
        return
    
    # Update config paths to task-specific folders
    st.session_state.config_obj.data["paths"]["output_folder"] = os.path.join(st.session_state.task_folder, "detected_faces")
    st.session_state.config_obj.data["paths"]["reports"] = os.path.join(st.session_state.task_folder, "reports")
    st.session_state.config_obj.data["paths"]["temp"] = os.path.join(st.session_state.task_folder, "temp")
    
    # Copy reference images into task folder
    reference_dest_folder = os.path.join(st.session_state.task_folder, "reference_image")
    os.makedirs(reference_dest_folder, exist_ok=True)
    for image_path in st.session_state.reference_image_paths:
        try:
            shutil.copy(image_path, reference_dest_folder)
        except Exception as e:
            logging.exception(f"Error copying reference image {image_path}: {e}")
    
    # Copy video into task's cctv_footage folder
    cctv_dest_folder = os.path.join(st.session_state.task_folder, "cctv_footage")
    os.makedirs(cctv_dest_folder, exist_ok=True)
    try:
        # Use a safe filename to avoid character issues
        safe_video_name = f"footage_{datetime.now().strftime('%Y%m%d%H%M%S')}{os.path.splitext(video_path)[1]}"
        persistent_video_path = os.path.join(cctv_dest_folder, safe_video_name)
        shutil.copy(video_path, persistent_video_path)
    except Exception as e:
        logging.exception(f"Error copying video file {video_path}: {e}")
        st.error(f"Failed to copy video file: {e}")
        return
    
    # Reset shared state
    shared = st.session_state.shared_state
    shared.progress = 0.0
    shared.latest_frame = None
    shared.running = True
    shared.paused = False
    shared.complete = False
    shared.match_count = 0
    shared.error = None
    
    # Define callbacks that update the local 'shared' object
    def progress_callback(value):
        shared.progress = value
        
    def frame_callback(frame):
        shared.latest_frame = frame

    # Initialize detector
    st.session_state.detector = EnhancedDetectionEngine(
        st.session_state.config_obj,
        progress_callback=progress_callback,
        video_frame_callback=frame_callback
    )
    
    if not st.session_state.detector.load_reference_images(st.session_state.reference_image_paths):
        st.error("Failed to load reference images.")
        return
    
    # Start detection in a thread using the PERSISTENT path
    detection_thread = threading.Thread(
        target=run_detection_thread, 
        args=(persistent_video_path, st.session_state.detector, shared)
    )
    detection_thread.start()
    st.success("Detection started!")

# Main UI
def main_page():
    """Main page with task creation and detection controls"""
    st.title("🔍 Foresight AI")
    st.markdown("### Missing Person Detection System")
    
    # Task Creation
    st.markdown("---")
    st.subheader("📁 Task Management")
    col1, col2 = st.columns([3, 1])
    with col1:
        task_name = st.text_input("Task Name", key="task_name_input", placeholder="Enter task name...")
    with col2:
        st.write("")  # Spacer
        st.write("")  # Spacer
        if st.button("Create New Task", width="stretch"):
            if create_new_task(task_name):
                st.rerun()
    
    if st.session_state.task_folder:
        st.info(f"📂 Current Task: `{os.path.basename(st.session_state.task_folder)}`")
    
    # Video Upload
    st.markdown("---")
    st.subheader("🎥 Video Upload")
    uploaded_video = st.file_uploader("Select Video File", type=['mp4', 'avi', 'mov'], key="video_uploader")
    
    if uploaded_video is not None:
        # Save uploaded video to temp location
        temp_dir = "temp_uploads"
        os.makedirs(temp_dir, exist_ok=True)
        temp_video_path = os.path.join(temp_dir, uploaded_video.name)
        
        with open(temp_video_path, "wb") as f:
            f.write(uploaded_video.getbuffer())
        
        st.session_state.temp_video_path = temp_video_path
        st.session_state.video_uploaded = True
        st.success(f"✅ Video uploaded: {uploaded_video.name}")
    
    # Reference Images
    st.markdown("---")
    st.subheader("👤 Reference Images")
    st.info("Upload up to 4 reference images of the person to detect")
    
    uploaded_refs = st.file_uploader(
        "Add Reference Images", 
        type=['jpg', 'jpeg', 'png'], 
        accept_multiple_files=True,
        key="ref_uploader"
    )
    
    if uploaded_refs:
        if len(uploaded_refs) > 4:
            st.warning("Maximum 4 reference images allowed. Only the first 4 will be used.")
            uploaded_refs = uploaded_refs[:4]
        
        # Save reference images to temp location
        temp_dir = "temp_uploads"
        os.makedirs(temp_dir, exist_ok=True)
        st.session_state.reference_image_paths = []
        
        for ref_img in uploaded_refs:
            temp_ref_path = os.path.join(temp_dir, ref_img.name)
            with open(temp_ref_path, "wb") as f:
                f.write(ref_img.getbuffer())
            st.session_state.reference_image_paths.append(temp_ref_path)
        
        st.success(f"✅ {len(st.session_state.reference_image_paths)} reference image(s) added")
        
        # Display thumbnails
        cols = st.columns(4)
        for idx, img_path in enumerate(st.session_state.reference_image_paths):
            with cols[idx]:
                img = Image.open(img_path)
                st.image(img, caption=f"Ref {idx+1}", width="stretch")
    
    # Video Preview Section (Moved ABOVE controls)
    shared = st.session_state.shared_state
    
    if shared.running or shared.complete:
        st.markdown("---")
        st.subheader("🎬 Video Preview & Progress")
        
        # Video review
        if shared.running and shared.latest_frame is not None:
             try:
                 rgb_frame = cv2.cvtColor(shared.latest_frame, cv2.COLOR_BGR2RGB)
                 st.image(rgb_frame, width="stretch")
             except Exception:
                 pass
        
        # Progress Bar
        st.progress(shared.progress)
        st.write(f"Progress: {shared.progress * 100:.1f}%")
        
        if shared.error:
            st.error(f"Error: {shared.error}")
        
        if shared.complete:
            if shared.match_count == 0:
                st.info("Detection complete: Person not found.")
            else:
                st.success(f"Detection complete: Total Matches: {shared.match_count}")

    # Detection Controls (Moved BELOW video)
    st.markdown("---")
    st.subheader("🎯 Detection Controls")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Start button
        if st.button("▶️ Start Detection", disabled=shared.running, width="stretch"):
            start_detection()
    
    with col2:
        # Resume button (Visible only when Paused)
        if shared.running and shared.paused:
            if st.button("▶️ Resume", width="stretch"):
                if st.session_state.detector:
                    st.session_state.detector.resume()
                    shared.paused = False
                    st.info("Detection resumed")
        # Pause button (Visible only when Running and NOT Paused)
        elif shared.running and not shared.paused:
            if st.button("⏸️ Pause", width="stretch"):
                if st.session_state.detector:
                    st.session_state.detector.pause()
                    shared.paused = True
                    st.info("Detection paused")
        else:
            # Disabled button when not running
            st.button("⏸️ Pause", disabled=True, width="stretch")
    
    with col3:
        if st.button("⏹️ Stop", disabled=not shared.running, width="stretch"):
            if st.session_state.detector:
                st.session_state.detector.stop()
                shared.running = False
                shared.paused = False
                st.warning("Detection stopped")
    
    with col4:
        if st.button("📊 View Results", disabled=not shared.complete, width="stretch"):
            st.session_state.current_page = "results"
            st.rerun()

def results_page():
    """Results page showing all content categories"""
    st.title("📊 Results")
    
    if not st.session_state.task_folder:
        st.warning("No task folder selected. Please create or select a task first.")
        return
    
    st.markdown("---")
    st.subheader(f"Task: {os.path.basename(st.session_state.task_folder)}")
    
    # Create buttons for each folder
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📹 CCTV Footage", width="stretch"):
            st.session_state.selected_folder = "cctv_footage"
            st.session_state.current_page = "folder_view"
            st.rerun()
        
        if st.button("👤 Detected Faces", width="stretch"):
            st.session_state.selected_folder = "detected_faces"
            st.session_state.current_page = "folder_view"
            st.rerun()
        
        if st.button("🖼️ Reference Images", width="stretch"):
            st.session_state.selected_folder = "reference_image"
            st.session_state.current_page = "folder_view"
            st.rerun()
    
    with col2:
        if st.button("📄 Reports", width="stretch"):
            st.session_state.selected_folder = "reports"
            st.session_state.current_page = "folder_view"
            st.rerun()
        
        if st.button("🎬 Shot Videos", width="stretch"):
            st.session_state.selected_folder = "temp"
            st.session_state.current_page = "folder_view"
            st.rerun()

def folder_view_page():
    """Display contents of a selected folder"""
    st.title(f"📁 {st.session_state.selected_folder}")
    
    if not st.session_state.task_folder or not st.session_state.selected_folder:
        st.warning("No folder selected.")
        return
    
    folder_path = os.path.join(st.session_state.task_folder, st.session_state.selected_folder)
    
    if not os.path.exists(folder_path):
        st.warning("Folder does not exist.")
        return
    
    try:
        files = os.listdir(folder_path)
    except Exception as e:
        st.error(f"Error accessing folder: {e}")
        return
    
    if not files:
        st.info("No files found in this folder.")
        return
    
    st.markdown("---")
    
    # Display files in a grid (2 columns)
    for idx in range(0, len(files), 2):
        cols = st.columns(2)
        
        for col_idx, col in enumerate(cols):
            file_idx = idx + col_idx
            if file_idx >= len(files):
                break
            
            file = files[file_idx]
            file_path = os.path.join(folder_path, file)
            ext = os.path.splitext(file)[1].lower()
            
            with col:
                st.markdown(f"**{file}**")
                
                # Display preview based on file type
                if ext in [".jpg", ".jpeg", ".png", ".gif"]:
                    try:
                        img = Image.open(file_path)
                        # Reduced width to 300px
                        st.image(img, width=300)
                    except Exception as e:
                        st.error(f"Error loading image: {e}")
                elif ext in [".txt"]:
                    if st.button(f"📄 View", key=f"view_{file_idx}"):
                        try:
                            with open(file_path, 'r') as f:
                                content = f.read()
                            st.text_area("File Content", content, height=300, key=f"content_{file_idx}")
                        except Exception as e:
                            st.error(f"Error reading file: {e}")
                elif ext in [".mp4", ".avi", ".mov"]:
                    st.video(file_path)
                
                # Action buttons
                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button("🗑️ Delete", key=f"del_{file_idx}"):
                        try:
                            os.remove(file_path)
                            st.success(f"Deleted {file}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error deleting file: {e}")
                
                st.markdown("---")

def tasks_page():
    """Tasks management page"""
    st.title("📋 Tasks")
    
    tasks_folder = os.path.join(os.getcwd(), "tasks")
    
    if not os.path.exists(tasks_folder) or not os.listdir(tasks_folder):
        st.info("No tasks available. Create a new task from the main page.")
        return
    
    st.markdown("---")
    
    for task in os.listdir(tasks_folder):
        task_path = os.path.join(tasks_folder, task)
        
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            st.markdown(f"### 📁 {task}")
        
        with col2:
            if st.button("Open", key=f"open_{task}"):
                st.session_state.task_folder = task_path
                st.session_state.current_page = "results"
                st.rerun()
        
        with col3:
            if st.button("Delete", key=f"delete_{task}"):
                try:
                    shutil.rmtree(task_path)
                    st.success(f"Task '{task}' deleted successfully.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error deleting task: {e}")
        
        st.markdown("---")

# Sidebar Navigation
with st.sidebar:
    # Back Button at the top
    if st.session_state.current_page != "main":
        if st.button("⬅️ Back", width="stretch", key="sidebar_back"):
            if st.session_state.current_page == "folder_view":
                st.session_state.current_page = "results"
            elif st.session_state.current_page in ["results", "tasks"]:
                st.session_state.current_page = "main"
            st.rerun()
        st.markdown("---")

    st.title("🧭 Navigation")
    
    if st.button("🏠 Main", width="stretch"):
        st.session_state.current_page = "main"
        st.rerun()
    
    if st.button("📋 Tasks", width="stretch"):
        st.session_state.current_page = "tasks"
        st.rerun()
    
    if st.button("📊 Results", width="stretch", disabled=not st.session_state.task_folder):
        st.session_state.current_page = "results"
        st.rerun()
    
    st.markdown("---")
    # Theme settings removed
    
    st.markdown("### ℹ️ About")
    st.markdown("**Foresight AI**")
    st.markdown("Missing Person Detection System")
    st.markdown("Version 2.0 (Streamlit)")

# Page Router
if st.session_state.current_page == "main":
    main_page()
elif st.session_state.current_page == "results":
    results_page()
elif st.session_state.current_page == "folder_view":
    folder_view_page()
elif st.session_state.current_page == "tasks":
    tasks_page()

# Continuous reruns while running to update UI from shared state
if st.session_state.shared_state.running:
    time.sleep(0.5)
    st.rerun()