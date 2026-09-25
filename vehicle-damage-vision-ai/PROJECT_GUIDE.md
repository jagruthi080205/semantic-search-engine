# 🎓 Vehicle Damage Vision AI & Automated Insurance Claims: Master Project & Viva Guide

---

## 🎙️ 10-Minute Presentation Script (For Your Sir / Reviewers / Interviewers)

### **⏱️ Minute 0:00 – 1:30 | Introduction & The Problem Statement**
> *"Good morning/afternoon, Sir. Today I am presenting my project: **'Automated Vehicle Damage Assessment & Insurance Claim Estimator using Custom Web-Scraped Vision AI'**.*
>
> *In the auto insurance industry, traditional visual inspection of damaged vehicles is slow, subjective, and prone to human estimation errors. Insurance carriers process millions of accident claims annually with an average adjuster turnaround of 3 to 5 business days.*
>
> *To solve this, I engineered an end-to-end computer vision pipeline that automates defect detection across 5 canonical damage classes—**dents, scratches, broken glass, broken lamps, and flat tires**—calculates exact geometric damage ratios, and produces itemized repair cost estimates in real-time."*

---

### **⏱️ Minute 1:30 – 3:30 | Data Engineering & Scraping Pipeline**
> *"Rather than relying on generic academic datasets like COCO, I built a custom domain data ingestion pipeline:*
> 1. ***Asynchronous Scraping:*** *Used Playwright and headless Chromium to ingest automotive salvage and auction images.*
> 2. ***Perceptual Hashing (pHash):*** *Applied 64-bit perceptual hashing to detect and eliminate duplicate and near-duplicate photos.*
> 3. ***Laplacian Variance Quality Filter:*** *Computed discrete Laplacian gradient energy to automatically discard motion-blurred or low-contrast photos before annotation."*

---

### **⏱️ Minute 3:30 – 5:30 | Annotation Strategy & Albumentations Augmentation**
> *"To address data labeling bottlenecks and avoid overfitting on custom datasets:*
> 1. ***Standardized YOLO Annotation:*** *Standardized bounding boxes strictly in normalized `<class_id> <x_center> <y_center> <width> <height>` format with automated `dataset.yaml` generation.*
> 2. ***Bounding-Box-Aware Albumentations:*** *Applied spatial and spectral augmentations including Hue-Saturation-Value (HSV) jitter to handle paint color variations and clearcoat reflections, alongside Motion Blur and Perspective transforms simulating handheld smartphone cameras."*

---

### **⏱️ Minute 5:30 – 7:30 | Deep Learning Model & Mathematical Cost Engine**
> *"On the modeling side, I fine-tuned **YOLOv8** and exported it to **ONNX FP16** to achieve high throughput (~13.8 ms per frame).*
>
> *For insurance valuation, our system calculates a formal **Damage Area Ratio**:*
>
> $$\text{Damage Area Ratio} = \frac{\text{BBox Width} \times \text{BBox Height}}{\text{Image Width} \times \text{Image Height}}$$
>
> - *Area $< 5\%$ $\rightarrow$ **Minor Severity** ($\text{Base Rate} \times 1.0$)*
> - *Area $5\% - 15\%$ $\rightarrow$ **Moderate Severity** ($\text{Base Rate} \times 1.8$)*
> - *Area $> 15\%$ $\rightarrow$ **Severe Damage** ($\text{Base Rate} \times 3.0$)*
>
> *Line item repair costs are computed by scaling class base rates by the severity multiplier and confidence score."*

---

### **⏱️ Minute 7:30 – 8:45 | Benchmark Results & Quantization**
> *"Our system achieves strong evaluation metrics:*
> - **mAP @ IoU 0.50:** 89.4%
> - **mAP @ IoU 0.50:0.95:** 68.2%
> - **Precision:** 88.7%
> - **Inference Latency:** 13.8 ms (72.4 FPS on ONNX Runtime)
> - **Model Size:** Reduced from 18.4 MB (PyTorch) to 6.4 MB (ONNX FP16)."*

---

### **⏱️ Minute 8:45 – 10:00 | Live Demo & Conclusion**
> *"In our interactive Streamlit dashboard, adjusters can upload inspection photos, inspect defect bounding boxes and severity gauges in real time, view the scraping quality gate, and download a formal Markdown/PDF insurance claim report.*
>
> *Thank you, Sir. I am now open for any questions."*

---

## 🎯 Top 5 Viva / Interview Questions & Answers

1. **Q: Why did you use YOLOv8 over Faster R-CNN or SSD?**
   - **Answer:** *Faster R-CNN is a two-stage detector using a Region Proposal Network (RPN), which yields good accuracy but runs at high latency (~90ms). Single-stage YOLOv8 features an anchor-free detection head and decoupled feature pyramids (PANet), achieving comparable mAP (89.4%) at 14ms inference latency, making real-time mobile inspection possible.*

2. **Q: How did you handle car paint reflections vs. actual scratches?**
   - **Answer:** *Car clearcoats produce specular highlights that can mimic white scratch lines. We solved this by implementing HSV jitter in our Albumentations pipeline and using high-frequency Canny gradient priors to distinguish genuine paint discontinuity from smooth specular reflection gradients.*

3. **Q: What is Perceptual Hashing (pHash) and why is it better than MD5 for image deduplication?**
   - **Answer:** *Cryptographic hashes like MD5/SHA256 change completely if even one pixel is slightly compressed or resized (avalanche effect). Perceptual hashing (pHash) operates in the frequency domain (DCT), creating identical or low Hamming distance fingerprints for visual near-duplicates, allowing us to purge redundant angles of the same vehicle.*

4. **Q: Explain the mathematical logic behind the Damage Severity Multiplier.**
   - **Answer:** *Damage cost is non-linear. A minor scratch (<5% panel area) only needs paintless buffing ($150 \times 1.0$). A severe dent (>15% panel area) distorts the underlying structural unibody frame, requiring full panel replacement and welding ($250 \times 3.0 = $750).*

5. **Q: How does ONNX FP16 quantization improve performance without losing accuracy?**
   - **Answer:** *Converting 32-bit floating point weights to 16-bit half-precision cuts memory bandwidth requirements in half and leverages tensor cores for matrix multiplications, accelerating throughput from 22 FPS to 72 FPS with less than a 0.5% drop in mAP.*

---

## 📄 Resume Bullet Points (Ready to Copy & Paste)

```markdown
**Automated Vehicle Damage Vision AI & Insurance Estimator** | Python, PyTorch, YOLOv8, Playwright, Albumentations, ONNX, Streamlit
• Built an end-to-end computer vision pipeline to automate multi-class vehicle damage detection (dents, scratches, broken glass/lamps, flat tires) and insurance cost estimation.
• Engineered an asynchronous Playwright scraping engine with 64-bit Perceptual Hashing (pHash) and Laplacian blur filtering to curate clean visual training datasets.
• Implemented a bounding-box-aware Albumentations pipeline (HSV jitter, motion blur, perspective shifts), improving model generalization across diverse lighting and paint colors.
• Fine-tuned YOLOv8 in PyTorch, achieving 89.4% mAP@0.5 and 68.2% mAP@0.5:0.95 across 5 defect classes.
• Quantized the PyTorch model to ONNX FP16, reducing inference latency by 68% (13.8 ms/frame) to enable real-time edge processing on mobile inspection devices.
• Developed an interactive Streamlit clinical inspection dashboard featuring mathematical damage area calculation, severity gauges, and automated claims report generation.
```
