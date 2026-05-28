# 🧠 Brain Tumor AI

An AI-powered Brain Tumor Segmentation and Visualization System built using **PyTorch**, **FastAPI**, and **React + Vite**.

This project performs:

* Brain MRI segmentation
* Tumor detection
* Tumor class identification
* Confidence estimation
* Tumor volume calculation
* Interactive MRI slice visualization

---

# 🚀 Features

✅ Upload MRI ZIP files

✅ Automatic tumor segmentation

✅ Multi-class tumor prediction

✅ Live MRI slice viewer

✅ Interactive slider navigation

✅ Tumor overlay visualization

✅ FastAPI backend

✅ React frontend with modern UI

✅ PyTorch deep learning model

---

# 🧠 Tumor Classes

| Class | Description     |
| ----- | --------------- |
| 1     | Necrotic Core   |
| 2     | Edema           |
| 3     | Enhancing Tumor |
| 4     | Active Tumor    |

---

# 🛠️ Tech Stack

## Backend

* Python
* FastAPI
* PyTorch
* NumPy
* Matplotlib
* NiBabel

## Frontend

* React
* Vite
* TailwindCSS

---

# 📂 Project Structure

```bash
brain-bot/
│
├── frontend/          # React Frontend
├── src/               # AI + Backend Logic
├── README.md
├── requirements.txt
└── .gitignore
```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/thewizon/Medical-chatbot.git
cd brain-tumor-ai
```

---

## 2️⃣ Create Virtual Environment

### Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

---

## 3️⃣ Install Backend Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run Backend

```bash
uvicorn src.api.app:app --reload
```

Backend runs on:

```bash
http://127.0.0.1:8000
```

---

# ▶️ Run Frontend

Go to frontend folder:

```bash
cd frontend
```

Install packages:

```bash
npm install
```

Run frontend:

```bash
npm run dev
```

Frontend runs on:

```bash
http://localhost:5173
```

---

# 🧪 How to Use

1. Start backend
2. Start frontend
3. Upload MRI ZIP file
4. Click **Run AI Inference**
5. View:

   * Tumor detection
   * Tumor classes
   * Confidence
   * Tumor volume
   * Live MRI slice segmentation

---

# 📸 Screenshot

<img width="1276" height="956" alt="image" src="https://github.com/user-attachments/assets/873a57ab-35ec-4616-95bd-cb8e3d75a065" />



---

# 📊 Model Features

* Multi-class segmentation
* Softmax confidence estimation
* Slice-by-slice visualization
* Tumor overlay generation
* MRI preprocessing pipeline

---

# 🔥 Future Improvements

* 3D tumor rendering
* DICOM support
* PDF report generation
* Cloud deployment
* Authentication system
* Doctor dashboard
* Real-time inference optimization

---

# ⚠️ Disclaimer

This project is for educational and research purposes only.
It is NOT intended for clinical or medical diagnosis.

