# 🍕 Delivery Time Prediction with Entity Embeddings

A PyTorch-based neural network that predicts food delivery times using entity embeddings for restaurants and areas. This project demonstrates how to use embeddings to capture relationships between categorical features in machine learning.

## 🎯 Project Overview

This project builds a delivery time prediction model that learns meaningful representations of:
- **Restaurants** (10 different restaurants)
- **Areas** (5 different delivery areas) 
- **Distance** (continuous feature)

The model uses entity embeddings to convert categorical IDs into dense vector representations that capture relationships between different restaurants and areas.

## 🧠 Model Architecture

```
Input: Restaurant ID + Area ID + Distance
  ↓
Embedding Layers: Convert IDs to 4D vectors
  ↓
Concatenation: Combine all features
  ↓
Neural Network: 2-layer MLP (9 → 16 → 1)
  ↓
Output: Predicted delivery time
```

## 📊 Key Features

- **Entity Embeddings**: Learn meaningful representations for restaurants and areas
- **Synthetic Data Generation**: Creates realistic training data with known patterns
- **Visualization**: Plot embeddings to understand learned relationships
- **Testing Framework**: Easy way to test predictions on new combinations

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch matplotlib scikit-learn numpy
```

### Run the Model
```bash
python EntityEmbedding.py
```

### Expected Output
- Training progress (loss reduction from ~243 to ~0.6)
- Learned embeddings for restaurants and areas
- Test predictions for new combinations
- Visualization plots showing embedding relationships

## 📈 Results

The model successfully learns to predict delivery times with:
- **99.7% loss reduction** during training
- **Meaningful embeddings** that capture restaurant/area characteristics
- **Generalization ability** to predict times for unseen combinations

## 🔍 What You'll Learn

1. **Entity Embeddings**: How to convert categorical data into dense vectors
2. **Neural Network Design**: Building MLPs with embedding layers
3. **Data Generation**: Creating synthetic datasets for ML experiments
4. **Visualization**: Understanding learned representations through plots
5. **Model Evaluation**: Testing predictions on new data

## 📁 Project Structure

```
├── EntityEmbedding.py    # Main model implementation
├── README.md            # This file
├── requirements.txt     # Dependencies
└── .gitignore          # Git ignore rules
```

## 🎨 Visualization

The project includes two types of visualizations:
1. **2D Scatter Plots**: Show first two dimensions of embeddings
2. **t-SNE Plots**: Reduce 4D embeddings to 2D for better visualization

## 🔧 Customization

You can easily modify:
- Number of restaurants/areas (`num_restaurants`, `num_areas`)
- Embedding dimensions (`emb_dim`)
- Network architecture (hidden layers, activation functions)
- Training parameters (learning rate, epochs)

## 📚 Educational Value

This project is perfect for learning:
- PyTorch fundamentals
- Embedding layers in neural networks
- Categorical feature engineering
- Model visualization techniques
- Synthetic data generation

## 🤝 Contributing

Feel free to fork this project and experiment with:
- Different embedding dimensions
- More complex network architectures
- Real-world datasets
- Additional features (weather, time of day, etc.)

## 📄 License

This project is open source and available under the MIT License.

---

**Happy Learning! 🎓**
