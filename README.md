# 👗 Fashion Image Similarity — VGG16 + KNN Recommendation System

---

## 📌 Project Overview

This project builds a **visual similarity-based fashion recommendation system**. Given a fashion product image, the system finds the 5 most visually similar products from a catalog of 10,000 items.

The pipeline combines **Transfer Learning** (VGG16 pretrained on ImageNet) for feature extraction with **K-Nearest Neighbors** for similarity search — no training required, purely unsupervised.

**Data Source:** [Kaggle — Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)

---

## 🔄 Pipeline

```
Product Image
     ↓
VGG16 (frozen, include_top=False)
     ↓
GlobalAveragePooling2D
     ↓
512-dimensional embedding vector
     ↓
K-Nearest Neighbors (k=6)
     ↓
5 most similar products
```

---

## 🗂️ Dataset

**44,419 fashion products** across multiple categories. Two CSV files:

| File | Content |
| --- | --- |
| `images.csv` | Filename and product URL |
| `styles.csv` | Product metadata |

**Product metadata includes:**

| Column | Description |
| --- | --- |
| `gender` | Men / Women / Boys / Girls |
| `masterCategory` | Apparel, Footwear, Accessories... |
| `subCategory` | Topwear, Bottomwear, Watches... |
| `articleType` | Shirts, Jeans, T-shirts... |
| `baseColour` | Primary color |
| `season` | Summer, Winter, Fall... |

> **Note:** 10,000 products are randomly sampled for this analysis (random_state=30) to reduce computational cost.

---

## 🧠 Methodology

### 1. Feature Extraction — VGG16

VGG16 is loaded without its top classification layers (`include_top=False`) and its weights are frozen (`trainable=False`). This means the model uses its ImageNet-pretrained weights as a fixed feature extractor — no fine-tuning is performed.

```
Input: 224×224×3
→ Conv blocks (64 → 128 → 256 → 512 filters)
→ Final feature map: 7×7×512
→ GlobalAveragePooling2D
→ Output: 512-dimensional embedding
```

Each product is now represented as a **512-dimensional vector** capturing visual features like color, texture, and shape.

### 2. Dimensionality Reduction — PCA

PCA reduces the 512-dimensional embeddings to 2 dimensions for **visualization only**. The scatter plot colored by `masterCategory` shows how similar product categories cluster together in embedding space.

### 3. Similarity Search — KNN

Two KNN models are compared:

| Model | Input | Speed | Accuracy |
| --- | --- | --- | --- |
| KNN on PCA (2D) | 2-dimensional PCA vectors | Fast | Lower |
| KNN on full embeddings (512D) | 512-dimensional VGG16 vectors | Slower | Higher |

For each query product, the 5 nearest neighbors are retrieved using **Euclidean distance**.

---

## 📊 Results

| Step | Output |
| --- | --- |
| Dataset after filtering | 44,419 products |
| Sample used | 10,000 products |
| Embedding dimension | 512 |
| Recommendations per product | 5 |
| Total recommendations generated | 50,000 |

> **Note on evaluation:** In the absence of real user interaction data, recommendation ratings were simulated randomly to demonstrate the evaluation framework. The simulated success rate (~24.78%) does not reflect the true visual similarity quality of the model. Real-world evaluation would require actual user feedback or click-through data.

---

## 🛠️ Technical Details

| Detail | Description |
| --- | --- |
| **Framework** | TensorFlow / Keras |
| **Backbone** | VGG16 (ImageNet pretrained, frozen) |
| **Feature extraction** | GlobalAveragePooling2D → 512-dim vector |
| **Dimensionality reduction** | PCA (2 components, for visualization) |
| **Similarity search** | KNeighborsClassifier (k=6, Euclidean) |
| **Image preprocessing** | Resize to 224×224, normalize to [0,1] |
| **Batch processing** | ImageDataGenerator (batch_size=32) |

---

## 🗂️ Repository Structure

```
📁 Fashion-Image-Similarity-VGG16-KNN
├── fashion-image-similarity-vgg16-knn-recommend.ipynb
└── README.md
```

> **Dataset:** Download from [Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) and add to `/kaggle/input/fashion-product-images-dataset/`

---

## 💡 Key Concepts

**Transfer Learning:** Using a model pretrained on a large dataset (ImageNet) as a feature extractor for a different task — without retraining. Effective when labeled data is scarce.

**Embedding:** A compact numerical representation of an image. Similar images produce similar embedding vectors — enabling distance-based similarity search.

**GlobalAveragePooling2D:** Converts a 3D feature map (H×W×C) into a 1D vector by averaging each channel. More compact than Flatten and less prone to overfitting.

**K-Nearest Neighbors:** A non-parametric algorithm that finds the k closest points in feature space. No training required — similarity is computed at query time.