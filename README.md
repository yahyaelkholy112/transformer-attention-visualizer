# 🧠 Transformer Attention Visualizer

An interactive web application for visualizing **BERT Self-Attention** across different layers and attention heads.

This project was built to provide a practical understanding of how **Transformer attention mechanisms** work by extracting and visualizing attention weights from a pre-trained BERT model using Hugging Face Transformers.

---

# 🚀 Features

* Interactive Streamlit interface
* Load a pre-trained **BERT Base Uncased** model
* Tokenize user input
* Extract Self-Attention weights
* Select any Transformer layer
* Select any Attention Head
* Interactive Plotly Heatmap
* Token visualization
* Responsive layout
* Hover information for attention values

---

# 📸 Demo

> Add screenshots of the application here after uploading the project to GitHub.

Example:

* Home Screen
* Attention Heatmap
* Token Visualization

---

# ⚙️ How It Works

The application follows the complete Transformer attention pipeline:

```
Input Sentence
      ↓
Tokenizer
      ↓
Input IDs
      ↓
Pre-trained BERT
      ↓
Attention Weights
      ↓
Select Layer
      ↓
Select Head
      ↓
Attention Matrix
      ↓
Interactive Heatmap
```

---

# 📂 Project Structure

```
transformer-attention-visualizer/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── __init__.py
│   └── attention.py
│
└── visualization/
    ├── __init__.py
    └── heatmap.py
```

---

# 🛠 Installation

Clone the repository:

```bash
git clone <repository-url>
cd transformer-attention-visualizer
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

Enter a sentence, choose the Transformer layer and attention head, then visualize the attention distribution.

---

# 💻 Technologies Used

* Python
* Streamlit
* Hugging Face Transformers
* PyTorch
* Plotly

---

# 📚 What I Learned

Through this project I gained practical experience with:

* Transformer architecture
* Self-Attention
* Hugging Face Transformers
* BERT attention extraction
* Attention visualization
* Interactive dashboards using Streamlit
* Plotly heatmaps

---

# 🔮 Future Improvements

* Support additional Transformer models (RoBERTa, DistilBERT, DeBERTa)
* Compare attention across multiple layers
* Visualize multiple attention heads simultaneously
* Add downloadable attention visualizations

---

# 👨‍💻 Author

**Yahya Elkholy**

AI Engineer | Data Scientist | Generative AI | NLP
