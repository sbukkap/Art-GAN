# 🎨 ArtGAN Restoration

ArtGAN Restoration is a deep learning project that focuses on **restoring damaged artwork** (cracks, scratches, faded regions) using **Generative Adversarial Networks (GANs)** with **edge-aware guidance** to preserve structural and artistic details.

## 🧠 Problem
Traditional image restoration techniques often over-smooth artwork and fail to preserve fine edges and textures. This project aims to restore damaged art while maintaining **structural integrity and stylistic consistency**.

## 🏗️ Approach
- Built a **Wasserstein GAN (WGAN)** for stable training and realistic restorations  
- Integrated **Canny Edge Detection** as conditional input to guide structural reconstruction  
- Trained the model on synthetically degraded artwork with clean images as ground truth  

## ⚙️ Tech Stack
- Python, PyTorch  
- OpenCV (edge detection & preprocessing)  
- NumPy, Matplotlib  
- GPU-accelerated training (CUDA)

## 📊 Evaluation
- **PSNR** and **SSIM** for quantitative quality assessment  
- Visual inspection for edge sharpness, texture realism, and artifact reduction  

## 🚀 Results
- Improved edge preservation compared to baseline GAN models  
- Reduced over-smoothing in restored regions  
- Produced visually coherent restorations across multiple art styles  

## 🌱 Future Work
- Add perceptual (VGG) loss for enhanced texture realism  
- Explore diffusion-based restoration models  
- Extend to high-resolution artwork restoration

## 👤 Author
**Shreekar Bukkapattanam**
