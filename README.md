# vehicle_drowsiness_system
# 🚗 Vehicle Driver Drowsiness Detection System

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

## 📌 Project Overview

The Vehicle Driver Drowsiness Detection System is an AI-powered
computer vision application designed to monitor a driver's eye
condition and identify signs of drowsiness using deep learning.

Driver fatigue is a major road safety concern. A driver who
experiences prolonged eye closure may lose awareness of the
surroundings, increasing the risk of accidents.

This project uses a camera to capture facial information, detects
the eyes using OpenCV, and classifies eye images using a trained
Convolutional Neural Network (CNN).

The system identifies whether the driver's eyes are open or closed.
When the eyes remain closed beyond a configured threshold, the
application can trigger a visual warning and an audible alarm.

The application is developed with a Streamlit graphical user
interface to make the system easy to operate and monitor.

> This project is an educational driver-monitoring prototype.
> It is not a certified automotive safety system and should not
> be relied upon to prevent accidents.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Objectives](#-objectives)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [System Architecture](#-system-architecture)
- [Working Methodology](#-working-methodology)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Project Folder Structure](#-project-folder-structure)
- [Installation](#-installation)
- [Requirements](#-requirements)
- [How to Run](#-how-to-run)
- [Application Interface](#-application-interface)
- [Drowsiness Detection Logic](#-drowsiness-detection-logic)
- [Model Evaluation](#-model-evaluation)
- [Common Errors and Solutions](#-common-errors-and-solutions)
- [Advantages](#-advantages)
- [Limitations](#-limitations)
- [Applications](#-applications)
- [Future Enhancements](#-future-enhancements)
- [Conclusion](#-conclusion)
- [Author](#-author)

---

## 🎯 Problem Statement

Driver drowsiness can lead to delayed reactions, reduced attention
and serious road accidents.

Traditional approaches to identifying driver fatigue may require
specialized hardware or continuous human supervision.

The aim of this project is to develop a low-cost, camera-based
system that automatically monitors the driver's eye condition
and provides an alert when prolonged eye closure is detected.

The system should:

- Detect the driver's face using a camera.
- Identify and extract the eye regions.
- Classify eyes as open or closed.
- Monitor eye closure over consecutive frames.
- Trigger an alert when the configured threshold is reached.
- Display the detection results through a user-friendly GUI.

---

## 🎯 Objectives

- Develop a real-time driver drowsiness detection application.
- Implement deep learning for eye-state classification.
- Use OpenCV for face and eye detection.
- Perform image preprocessing for CNN prediction.
- Monitor continuous eye closure.
- Generate visual and audio warnings.
- Build an interactive Streamlit web application.
- Reduce the cost and complexity of a basic monitoring prototype.
- Evaluate model performance using classification metrics.

---

## ✨ Features

### 1. Real-Time Webcam Detection

- Captures live video using a webcam.
- Processes frames continuously.
- Detects facial and eye regions.
- Predicts eye status in real time.

### 2. Eye-State Classification

The trained model classifies eye images into two categories:

| Class | Description |
|---|---|
| Open | Eye is open |
| Closed | Eye is closed |

### 3. Drowsiness Detection

- Tracks consecutive closed-eye predictions.
- Avoids triggering an alarm for every normal blink.
- Detects prolonged eye closure using a configurable threshold.
- Displays the current monitoring status.

### 4. Alarm System

- Generates an audible warning when drowsiness is suspected.
- Displays a visual warning on the interface.
- Helps notify the driver to stop safely and rest.

### 5. Graphical User Interface

- Interactive Streamlit application.
- Project title and monitoring dashboard.
- Live camera display.
- Eye-state prediction.
- Driver alert status.
- Start and stop monitoring controls.

### 6. Image Preprocessing

- Converts images to the required colour format.
- Resizes eye images to 64 × 64 pixels.
- Normalizes pixel values.
- Converts images into model-compatible arrays.

### 7. Visual Detection

- Draws bounding boxes around detected faces and eyes.
- Displays eye-state information.
- Shows the current driver monitoring status.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and real-time video capture |
| TensorFlow | Deep learning framework |
| Keras | CNN model development and loading |
| NumPy | Numerical operations and image arrays |
| Streamlit | Interactive web application |
| Haar Cascade | Face and eye detection |
| CNN | Eye-state classification |
| Pygame | Optional audio alarm playback |
| VS Code | Development environment |
| Git and GitHub | Version control and project hosting |

---

## 🏗️ System Architecture

```text
              Webcam / Camera
                     |
                     v
             Real-Time Video
                     |
                     v
              Frame Capture
                     |
                     v
              Face Detection
                     |
                     v
              Eye Detection
                     |
                     v
            Image Preprocessing
           Resize and Normalize
                     |
                     v
              CNN Classifier
                     |
            +--------+--------+
            |                 |
            v                 v
         Eye Open         Eye Closed
            |                 |
            v                 v
       Reset Counter    Increase Counter
            |                 |
            |                 v
            |          Threshold Reached?
            |             /         \
            |           No           Yes
            |            |            |
            v            v            v
         Monitoring Status      Drowsiness Alert
                                      |
                                      v
                               Visual + Audio
```

---

## ⚙️ Working Methodology

### Step 1: Video Acquisition

The webcam captures real-time video of the driver's face.

OpenCV reads the video as a sequence of individual frames using
the `cv2.VideoCapture()` function.

### Step 2: Face Detection

The captured frame is processed to identify the face.

A Haar Cascade classifier can be used to locate facial regions
and draw a bounding box around the detected face.

### Step 3: Eye Detection

The eye regions are detected within the facial bounding box.

The detected eye images are extracted for further processing.

### Step 4: Image Preprocessing

Before passing the eye image to the CNN model:

- Resize the image to 64 × 64 pixels.
- Convert BGR to RGB if required by the training pipeline.
- Convert pixel values to floating-point format.
- Normalize pixel values to the range 0–1 if used in training.
- Add a batch dimension.

Expected model input shape:

```python
(1, 64, 64, 3)
```

### Step 5: CNN Prediction

The preprocessed eye image is passed to the trained CNN model.

The model predicts whether the eye is open or closed.

The prediction must be interpreted according to the model's
actual training labels and output activation.

### Step 6: Continuous Monitoring

The system monitors eye-state predictions across consecutive
video frames.

- Open eyes: Reset the closed-eye counter.
- Closed eyes: Increase the closed-eye counter.
- Prolonged closure: Trigger a warning.
- No detectable eyes: Show an unavailable or uncertain status
  rather than assuming that the driver is alert.

### Step 7: Alert Generation

When the configured closure threshold is reached:

- A warning is displayed.
- An audible alarm can be activated.
- The interface changes to an alert state.

---

## 📊 Dataset

The dataset contains labelled images of open and closed eyes.

### Dataset Classes

```text
dataset/
├── Closed/
│   ├── closed_001.jpg
│   ├── closed_002.jpg
│   └── ...
└── Open/
    ├── open_001.jpg
    ├── open_002.jpg
    └── ...
```

### Dataset Sources

Possible sources for training or reproducing the model:

- [Kaggle – Drowsiness Detection Dataset](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd)
- [Kaggle – Closed Eyes in the Wild](https://www.kaggle.com/datasets/ajaykumar7779/closed-eyes-in-the-wild)
- [Kaggle – Eye State Detection Datasets](https://www.kaggle.com/datasets?search=eye+open+closed)

Check each dataset's availability, class definitions and license
before downloading and using it.

### Dataset Preprocessing

- Remove corrupted or unreadable images.
- Remove duplicate images.
- Organize images into labelled folders.
- Resize images to 64 × 64 pixels.
- Normalize pixel values.
- Split the dataset into training, validation and testing sets.
- Apply suitable augmentation to the training set.

### Suggested Dataset Split

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Testing | 10% |

Where possible, split by person or recording session to prevent
data leakage between training and testing.

---

## 🧠 Model Architecture

A Convolutional Neural Network is used to extract visual
features from eye images and classify their state.

### Example CNN Architecture

| Layer | Configuration |
|---|---|
| Input | 64 × 64 × 3 |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 128 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | Feature vector |
| Dense | 128 neurons, ReLU |
| Dropout | 0.5 |
| Output | 1 neuron, Sigmoid |

This is an example architecture. The saved model's actual
architecture may differ.

### Model Workflow

```text
Eye Image (64 × 64 × 3)
           |
           v
    Convolution Layer
           |
           v
      ReLU Activation
           |
           v
      Max Pooling
           |
           v
   Feature Extraction
           |
           v
        Flatten
           |
           v
      Dense Layer
           |
           v
        Dropout
           |
           v
    Sigmoid Prediction
           |
           v
      Open / Closed
```

### Suggested Training Parameters

| Parameter | Value |
|---|---|
| Image Size | 64 × 64 |
| Batch Size | 32 |
| Epochs | 20 |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Hidden Activation | ReLU |
| Output Activation | Sigmoid |
| Evaluation Metric | Accuracy |

Use the actual values from your training notebook when
documenting the final trained model.

---

## 📂 Project Folder Structure

```text
Vehicle_Drowsiness_Detection/
│
├── app.py
├── train_model.py
├── drowsiness_model.keras
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   ├── Closed/
│   └── Open/
│
├── assets/
│   ├── alarm.wav
│   └── project_banner.png
│
├── cascades/
│   ├── haarcascade_frontalface_default.xml
│   └── haarcascade_eye.xml
│
├── notebooks/
│   └── model_training.ipynb
│
├── results/
│   ├── accuracy.png
│   ├── loss.png
│   └── confusion_matrix.png
│
└── screenshots/
    ├── home.png
    ├── eye_open.png
    └── drowsiness_alert.png
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `train_model.py` | CNN training script |
| `drowsiness_model.keras` | Trained deep learning model |
| `requirements.txt` | Python dependencies |
| `alarm.wav` | Audio warning file |
| `dataset/` | Labelled training images |
| `cascades/` | Face and eye detection classifiers |
| `results/` | Model evaluation graphs |
| `screenshots/` | Application screenshots |
| `README.md` | Project documentation |

Only include files that exist in your actual repository.
OpenCV also provides built-in Haar Cascade files, so a separate
`cascades` folder is optional.

---

## 💻 Installation

### Step 1: Install Prerequisites

Install the following software:

- Python 3.10 (64-bit)
- Visual Studio Code
- Git
- A working webcam

Download links:

- [Python](https://www.python.org/downloads/)
- [VS Code](https://code.visualstudio.com/)
- [Git](https://git-scm.com/downloads)

During Python installation, enable:

```text
Add Python to PATH
```

### Step 2: Clone the Repository

Replace `YOUR_USERNAME` with your GitHub username and update
the repository name if necessary.

```bash
git clone https://github.com/YOUR_USERNAME/Vehicle_Drowsiness_Detection.git
```

Move into the project folder:

```bash
cd Vehicle_Drowsiness_Detection
```

Alternatively, download the project ZIP file and extract it.

### Step 3: Open the Project in VS Code

```bash
code .
```

### Step 4: Create a Virtual Environment

Open the terminal in VS Code and run:

```powershell
py -3.10 -m venv .venv
```

### Step 5: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

After activation, the terminal should display:

```text
(.venv) C:\...\Vehicle_Drowsiness_Detection>
```

### Step 6: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 7: Install Dependencies

If `requirements.txt` is available:

```bash
pip install -r requirements.txt
```

Otherwise, install the required packages manually:

```bash
pip install streamlit opencv-python tensorflow numpy pygame matplotlib scikit-learn
```

### Step 8: Add the Trained Model

Place the trained model in the project root directory.

Example:

```text
Vehicle_Drowsiness_Detection/
├── app.py
├── drowsiness_model.keras
└── requirements.txt
```

Make sure the filename in `app.py` matches the actual saved
model filename.

Example:

```python
model = tf.keras.models.load_model(
    "drowsiness_model.keras",
    compile=False
)
```

If your model is named `drowsiness_model.h5`, use that filename
instead.

---

## 📦 Requirements

Create a file named `requirements.txt` and add the following
dependencies, keeping only the packages used by your code.

```txt
streamlit
opencv-python
tensorflow
numpy
pygame
matplotlib
scikit-learn
```

For reproducible installation, pin the versions that work with
your trained model and application after testing.

To export your working environment:

```bash
pip freeze > requirements.txt
```

### Hardware Requirements

| Component | Minimum Requirement |
|---|---|
| Processor | Intel Core i3 or equivalent |
| RAM | 4 GB |
| Storage | 2 GB free space, excluding dataset |
| Camera | Built-in or external webcam |
| Audio | Speaker or headphones |
| GPU | Not required for basic inference |

### Software Requirements

| Software | Recommended |
|---|---|
| Operating System | Windows 10 / 11 |
| Python | 3.10 |
| IDE | VS Code |
| GUI | Streamlit |
| Deep Learning | TensorFlow/Keras |

---

## ▶️ How to Run

### 1. Open the Terminal

Navigate to the project directory.

```powershell
cd "C:\path\to\Vehicle_Drowsiness_Detection"
```

### 2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### 4. Open the Application

Streamlit normally opens the application automatically.

If it does not open, use:

http://localhost:8501

### 5. Start Detection

- Allow camera access if requested.
- Start the webcam monitoring feature.
- Position your face in front of the camera.
- Keep your eyes open to check normal detection.
- Test prolonged eye closure while safely seated.
- Check the visual and audio warnings.
- Stop monitoring when finished.

Do not test the application while driving.

### 6. Stop the Application

Press:

```text
Ctrl + C
```

To deactivate the virtual environment:

```bash
deactivate
```

---

## 🖥️ Application Interface

The application can be organized into three main sections.

### Screen 1: Home Dashboard

- Project title.
- Project description.
- System features.
- Start monitoring button.
- Detection instructions.

### Screen 2: Live Drowsiness Monitoring

- Live camera feed.
- Face and eye bounding boxes.
- Eye-state prediction.
- Closed-eye counter.
- Current driver monitoring status.
- Start and stop controls.

### Screen 3: Alert Dashboard

- Drowsiness warning.
- Audible alarm.
- Alert status.
- Recommendation to stop safely and rest.
- Reset or stop monitoring control.

### Example Status Messages

| Condition | Display Message |
|---|---|
| Eyes open | 🟢 Eyes Open – Monitoring |
| Brief eye closure | 🟡 Eyes Closed – Checking |
| Prolonged eye closure | 🔴 Drowsiness Alert |
| Face not detected | ⚪ Face Not Detected |
| Camera stopped | ⚪ Monitoring Stopped |

### Screenshots

Add your actual application screenshots to the `screenshots`
folder and use the following Markdown:

```markdown
![Home Dashboard](screenshots/home.png)

![Eye Open Detection](screenshots/eye_open.png)

![Drowsiness Alert](screenshots/drowsiness_alert.png)
```

---

## 🔍 Drowsiness Detection Logic

The system uses consecutive closed-eye predictions to
differentiate normal blinking from prolonged eye closure.

### Example Algorithm

```text
START
  |
Load Trained CNN Model
  |
Open Webcam
  |
Capture Frame
  |
Detect Face and Eyes
  |
Are Eyes Detected?
  |                  |
 Yes                 No
  |                  |
Preprocess       Show Uncertain
  |                  |
Predict Eye State    |
  |                  |
Are Eyes Closed?     |
  |           |      |
 Yes          No     |
  |           |      |
Increment    Reset   |
Counter      Counter |
  |           |      |
Threshold     |      |
Reached?      |      |
  |      |    |      |
 Yes     No   |      |
  |      |    |      |
Alert    |    |      |
  |      |    |      |
  +------+----+------+
         |
    Next Frame
         |
        STOP
```

### Example Threshold

```python
closed_eye_counter = 0
threshold = 20
```

For every consecutive closed-eye prediction:

```python
closed_eye_counter += 1
```

When the eyes open:

```python
closed_eye_counter = 0
```

When the threshold is reached:

```python
if closed_eye_counter >= threshold:
    print("Drowsiness Alert!")
```

The threshold is a configurable example, not a validated
automotive safety threshold.

At 20 processed frames per second, 20 consecutive frames
represent approximately one second. Actual processing speed
varies, so elapsed-time-based detection is preferable for
consistent behaviour across different computers.

---

## 📈 Model Evaluation

The model can be evaluated using the following metrics.

### Accuracy

The proportion of correctly classified eye images.

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### Precision

The proportion of predicted positive samples that are actually
positive.

```text
Precision = TP / (TP + FP)
```

### Recall

The proportion of actual positive samples detected correctly.

```text
Recall = TP / (TP + FN)
```

### F1-Score

The harmonic mean of precision and recall.

```text
F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
```

### Confusion Matrix

Assuming closed eyes are the positive class:

| Actual / Predicted | Closed | Open |
|---|---|---|
| Closed | True Positive | False Negative |
| Open | False Positive | True Negative |

### Model Performance

Enter the actual results obtained from your testing process.

| Metric | Result |
|---|---|
| Test Accuracy | To be updated |
| Precision | To be updated |
| Recall | To be updated |
| F1-Score | To be updated |
| Inference Time | To be updated |
| Alert Delay | To be updated |

Also evaluate false alarms, missed prolonged closures and
performance under different lighting conditions.

Do not report training accuracy as test accuracy.

---

## 🛠️ Common Errors and Solutions

### Error 1: ModuleNotFoundError

Example:

```text
ModuleNotFoundError: No module named 'streamlit'
```

Solution:

```bash
pip install streamlit
```

For TensorFlow:

```bash
pip install tensorflow
```

Make sure the virtual environment is activated.

### Error 2: Streamlit Command Not Found

```bash
python -m streamlit run app.py
```

### Error 3: Keras InputLayer batch_shape Error

Example:

```text
TypeError: Error when deserializing class 'InputLayer'
Unrecognized keyword arguments: ['batch_shape']
```

This can occur when the model was saved using a newer Keras
version but loaded using an older TensorFlow/Keras environment.

Recommended solution:

1. Check the TensorFlow and Keras versions used during training.
2. Use compatible versions in the application environment.
3. Load the model in the original compatible environment.
4. Re-export it in a format supported by the target environment,
   or retrain it using the target environment.

Check installed versions:

```bash
python -m pip show tensorflow keras
```

For example, if the model was saved with a compatible Keras 3
environment, use a TensorFlow version that supports Keras 3
and your Python version.

Do not assume that `compile=False` alone fixes model
deserialization incompatibilities.

### Error 4: Model File Not Found

```text
FileNotFoundError: Model file not found
```

Solution:

- Check the model filename.
- Check the model's folder location.
- Verify the file extension.
- Run the application from the correct directory.

Example:

```python
from pathlib import Path

model_path = Path(__file__).resolve().parent / "drowsiness_model.keras"
```

### Error 5: Input Shape Mismatch

Example:

```text
Expected shape (None, 64, 64, 3)
```

Ensure that the input is resized correctly:

```python
eye = cv2.resize(eye, (64, 64))
eye = eye.astype("float32") / 255.0
eye = np.expand_dims(eye, axis=0)
```

Use the same preprocessing and colour format as the training
pipeline.

### Error 6: Webcam Not Opening

Possible reasons:

- Camera permission is disabled.
- Another application is using the camera.
- Incorrect camera index.
- Camera driver issue.

Try:

```python
cap = cv2.VideoCapture(0)
```

Or:

```python
cap = cv2.VideoCapture(1)
```

Check Windows camera permissions and close other camera apps.

### Error 7: Alarm Not Playing

- Verify that the audio file exists.
- Check the file path.
- Check system volume.
- Install the audio library if used.

```bash
pip install pygame
```

### Error 8: PowerShell Execution Policy

If virtual environment activation is blocked, use Command
Prompt instead:

```cmd
.venv\Scripts\activate.bat
```

### Error 9: Face or Eyes Not Detected

- Improve lighting.
- Position the camera at face level.
- Remove obstructions.
- Check the Haar Cascade paths.
- Adjust detection parameters carefully.

### Error 10: Wrong Eye-State Prediction

- Verify the class-index mapping used during training.
- Check whether RGB or BGR input is expected.
- Check normalization.
- Confirm the input dimensions.
- Evaluate the model on unseen images.

---

## 🌟 Advantages

- Low-cost implementation.
- Uses a standard webcam.
- Real-time eye-state monitoring.
- Easy-to-use graphical interface.
- Combines computer vision and deep learning.
- Can run locally without an internet connection after setup.
- Suitable for academic demonstrations.
- Can be extended with additional monitoring features.

---

## ⚠️ Limitations

- Poor lighting can reduce detection accuracy.
- Sunglasses and eye obstructions can affect predictions.
- Head movement may interfere with eye detection.
- Normal blinking can produce false alerts if thresholds are
  poorly configured.
- A closed-eye classifier cannot directly establish whether
  someone is asleep or medically impaired.
- Camera processing speed depends on hardware.
- The system is not validated or certified for automotive use.

---

## 🚘 Applications

- Academic computer vision projects.
- Driver monitoring research.
- Fleet safety technology prototypes.
- Road safety awareness demonstrations.
- Deep learning and CNN experiments.
- Human-computer interaction research.
- Automotive AI concept development.

---

## 🔮 Future Enhancements

### 1. Eye Aspect Ratio (EAR)

Use facial landmarks to measure eye openness and complement
CNN predictions.

### 2. Yawn Detection

Detect prolonged mouth opening and combine it with eye
closure information.

### 3. Head Pose Estimation

Identify head nodding and downward head movement.

### 4. PERCLOS Monitoring

Estimate the proportion of time the eyes are substantially
closed within a rolling observation window.

### 5. Mobile Notifications

Provide optional alerts to a paired device in a future
prototype.

### 6. GPS Integration

Explore location-aware safety notifications with appropriate
consent and privacy protections.

### 7. Driver Monitoring Dashboard

Display monitoring duration, alert frequency and session
statistics.

### 8. Model Optimization

- TensorFlow Lite.
- Quantization.
- ONNX conversion.
- Lightweight CNN architectures.
- Edge device deployment.

### 9. Multi-Condition Detection

Improve performance under:

- Low-light conditions.
- Different camera angles.
- Glasses.
- Facial movements.
- Different skin tones and facial characteristics.

### 10. Automotive Integration

Explore integration with automotive platforms only after
appropriate safety engineering, testing and validation.

---

## 🔐 Privacy Considerations

- Process camera frames locally where possible.
- Avoid storing facial images unnecessarily.
- Obtain consent before recording users.
- Do not upload personal recordings to public repositories.
- Use properly licensed datasets.
- Avoid collecting unnecessary personal information.

---

## 📁 Git Ignore Configuration

Create a `.gitignore` file:

```gitignore
.venv/
venv/
__pycache__/
*.pyc
.env
.vscode/
.idea/
.DS_Store

dataset/
*.zip
*.log
```

If the trained model exceeds GitHub's regular file size limit,
use Git LFS or provide a separate model download link.

Do not ignore the trained model if it is small enough and you
intend to include it in the repository.

---

## 🚀 Uploading the Project to GitHub

Create a new repository on GitHub named:

```text
Vehicle-Driver-Drowsiness-Detection
```

Suggested repository description:

```text
AI-powered real-time driver drowsiness detection system
using CNN, OpenCV, TensorFlow and Streamlit with webcam
monitoring and audio alerts.
```

Run the following commands from your project directory:

```bash
git init
git add .
git commit -m "Add vehicle drowsiness detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Vehicle-Driver-Drowsiness-Detection.git
git push -u origin main
```

Replace the repository URL with your actual GitHub URL.

### Suggested GitHub Topics

```text
python
deep-learning
machine-learning
computer-vision
opencv
tensorflow
keras
streamlit
cnn
drowsiness-detection
driver-monitoring
real-time-detection
road-safety
```

---

## 🏁 Conclusion

The Vehicle Driver Drowsiness Detection System demonstrates
the integration of computer vision, deep learning and
real-time video processing to identify prolonged eye closure.

By combining OpenCV-based detection with CNN-based eye-state
classification and a Streamlit interface, the project
provides an accessible prototype for driver monitoring.

The project highlights the potential of AI in road safety
research while providing a foundation for future improvements
such as yawning detection, head pose estimation and
multi-modal driver monitoring.

Further testing and validation are necessary before any
real-world automotive deployment.

---

## 👩‍💻 Author

**Tanushree S M**

3rd Year – Integrated M.Sc. Data Science

Thiagarajar College of Engineering, Madurai.

### Connect With Me

- [GitHub](https://github.com/TanushreeSM03)
- [LinkedIn](https://linkedin.com/in/tanushree-sm-220007321)

---

## ⭐ Support

If you find this project useful, consider giving this
repository a star on GitHub.

---

## 🙏 Acknowledgements

- TensorFlow and Keras
- OpenCV
- Streamlit
- NumPy
- Kaggle dataset contributors
- Open-source computer vision and deep learning communities

---

**Built with Python, Deep Learning and Computer Vision.**
