import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np

# --- NEW IMPORTS FOR GRAD-CAM ---
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# ==========================================
# 1. MODEL ARCHITECTURE & LOADING
# ==========================================
class BrainTumorCNN(nn.Module):
    def __init__(self):
        super(BrainTumorCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 28 * 28, 128)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(128, 4)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return x


@st.cache_resource
def load_models():
    cnn = torch.load('custom_cnn_complete.pth.zip', weights_only=False, map_location=torch.device('cpu'))
    cnn.eval()

    dense = torch.load('densenet121_complete.pth.zip', weights_only=False, map_location=torch.device('cpu'))
    dense.eval()
    return cnn, dense


cnn_model, densenet_model = load_models()

# ==========================================
# 2. TRANSFORMATIONS & CLASS NAMES
# ==========================================
viz_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# ==========================================
# 3. STREAMLIT USER INTERFACE
# ==========================================
st.title("🧠 Brain Tumor MRI Classifier")
st.write("Upload an MRI scan to test the models and see what they focus on.")

st.sidebar.header("Settings")
model_choice = st.sidebar.radio("Select a Model:", ("Custom CNN", "DenseNet121"))

active_model = cnn_model if model_choice == "Custom CNN" else densenet_model

uploaded_file = st.file_uploader("Upload an MRI Image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Load Image
    image = Image.open(uploaded_file).convert('RGB')

    st.write("Analyzing...")

    # 2. Preprocess
    input_tensor = viz_transform(image).unsqueeze(0)

    # 3. Make Prediction (No Gradients)
    with torch.no_grad():
        output = active_model(input_tensor)
        probabilities = F.softmax(output[0], dim=0)
        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_idx].item()

    # 4. Display Results
    st.success(f"**Prediction:** {CLASS_NAMES[predicted_idx]}")
    st.info(f"**Confidence:** {confidence * 100:.2f}%")

    # ==========================================
    # 5. GRAD-CAM VISUALIZATION
    # ==========================================
    st.write("### 🔍 AI Focus Map (Grad-CAM)")
    st.write("The red/yellow areas show where the AI looked to make its decision.")

    try:
        # A. Select the correct target layer based on the model
        if model_choice == "Custom CNN":
            target_layers = [active_model.conv3]
        else:
            # PyTorch DenseNet's last convolutional block
            target_layers = [active_model.features[-1]]

        # B. Initialize Grad-CAM (Requires gradients, so we are outside torch.no_grad)
        cam = GradCAM(model=active_model, target_layers=target_layers)

        # C. Generate the heatmap (targets=None defaults to the highest scoring class)
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)
        grayscale_cam = grayscale_cam[0, :]  # Get the first item in the batch

        # D. Overlay the heatmap on the original image
        # The original image needs to be resized to 224x224 and converted to float32 between 0 and 1
        rgb_img = np.float32(image.resize((224, 224))) / 255.0
        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        # E. Display side-by-side
        col1, col2 = st.columns(2)
        with col1:
            st.image(image.resize((224, 224)), caption="Original MRI", use_container_width=True)
        with col2:
            st.image(cam_image, caption="Grad-CAM Heatmap", use_container_width=True)

    except Exception as e:
        st.error(f"Could not generate Grad-CAM: {e}")