# Deep Learning Final Project - 6610545324

# Deep Learning Final Project Report:  
## Popularity-Conditional Reddit Comment Generation

**6610545324 Teerapat Trepopsakulsin**

---

# 1. Background & Motivation

Reddit is one of the most active online communities in the world, where content visibility is driven entirely by user upvotes. A comment that resonates with the community rises to the top, while others go unnoticed. This creates an interesting question: what makes a comment popular?

The r/Thailand subreddit is a unique space where Thai and international users discuss local news, culture, travel, and daily life, often mixing English and Thai perspectives. Understanding and generating comments that fit this community's tone and preferences is a culturally specific and linguistically interesting challenge.

---

# 2. Why Deep Learning

- **Capturing semantic meaning:** Deep learning models, especially Transformer-based architectures, can better understand the underlying meaning and context of words and phrases.

- **Handling sequential data:** Comments are sequences of words, and deep learning models like RNNs (LSTMs/GRUs) and Transformers are specifically designed to process such data, understanding dependencies over long distances in text.

- **Generating coherent and diverse text:** Generative deep learning models excel at producing human-like text that is grammatically correct, semantically relevant, and diverse, which is crucial for creating popular and sentiment-specific comments. Other approaches, like rule-based systems, would be brittle and lack the ability to adapt to new linguistic patterns.

## Tradeoffs

### Pros
- High accuracy in complex pattern recognition
- Ability to learn from large datasets
- Adaptability to different linguistic styles
- Generation of creative outputs

### Cons
- Requires large datasets
- Computationally expensive to train
- Interpretability can be challenging (black-box nature)
- Potential for bias amplification from training data

---

# 3. Deep Learning Architecture

I use a hybrid approach to generate Reddit comments conditionally on sentiment and popularity by using a custom CNN classifier to predict these attributes, which then serve as conditioning signals for a fine-tuned GPT-2 generative model to produce contextually relevant text.

---

## Sentiment & Popularity Classification (Discriminator)

This component is responsible for predicting the sentiment and popularity of a given comment. I use a custom-built `CNNClassifier` for this multi-label classification task.

The model takes numericalized comment text (based on a custom vocabulary) as input and predicts two labels:

- sentiment (positive/negative)
- is_popular (popular/not popular)

This classifier plays a crucial role in controlling the generation process by providing the conditioning signals. Additionally, it can be used to evaluate the generated text's adherence to the desired sentiment and popularity conditions.

### Architecture Details (PyTorch)

### 1. Input Embeddings
The input comment text is first tokenized using a custom vocabulary and then converted into numerical representations by an `nn.Embedding` layer. This layer learns vector representations for each word in the vocabulary.

### 2. Convolutional Layers
The embedded text passes through multiple `nn.Conv2d` layers, each with different filter sizes (e.g., 3, 4, 5). These convolutional filters extract various n-gram features from the text. Each filter operates on the full embedding dimension.

### 3. Max Pooling
After convolution, `F.max_pool1d` is applied over the sequence length for each filter, capturing the most important feature detected by that filter. This results in a fixed-size representation regardless of input length.

### 4. Concatenation and Dropout
The outputs from the max-pooling layers (one for each filter size) are concatenated into a single feature vector. A `nn.Dropout` layer is applied to prevent overfitting.

- **Nodes:** The input to the classification heads is a concatenated feature vector, whose size depends on the number of filters and filter sizes used.

- **Weights & Biases:** Learned parameters within the embedding layer, convolutional filters, and linear classification heads.

- **Connections:** The embedding layer maps tokens to vectors. Convolutional layers connect filters to local n-grams. Pooling layers reduce dimensionality. Linear layers are fully connected.

- **Activation Functions:** ReLU is used after the convolutional layers. No explicit activation function is typically applied at the output of the final linear layers for logits since Cross-Entropy Loss handles this implicitly.

### 5. Classification Outputs
Two separate `nn.Linear` layers are added on top of the concatenated feature vector for multi-label classification. Each linear layer has an output dimension corresponding to the number of classes for that specific task:

- 2 for sentiment
- 2 for popularity

![discriminator_architecture_diagram](.\asset\discriminator_architecture_diagram.png)
---

## Generative Model (Generator)

The custom deep learning model for text generation is based on a decoder-only Transformer architecture (GPT-2), fine-tuned on the Reddit comment dataset.

The model is designed to take as input a desired sentiment (e.g., `positive`, `negative`) and a popularity signal (`popular`, `not popular`), and generate a comment.

### Architecture Details (PyTorch/Transformers)

### 1. Input Embeddings
Comments are converted into numerical representations. I use pre-trained word embeddings from the `transformers` library to capture semantic meaning.

### 2. Decoder
The decoder is the core of the generative model. I use a fine-tuned GPT-2, which is a decoder-only Transformer architecture.

It generates comments word by word, leveraging attention mechanisms and feed-forward networks, and learning parameters like weights and biases to produce coherent and contextually relevant text.

- **Nodes:** Determined by vocabulary size (embeddings), hidden layer dimensions, and output logits.

- **Weights & Biases:** Learned parameters within attention layers, feed-forward networks, and linear layers.

- **Connections:** Full connectivity within feed-forward layers, attention mechanisms connecting input tokens to each other.

- **Activation Functions:** GELU or ReLU in feed-forward networks, Softmax for output probabilities.

### 3. Conditional Layers
Additional special tokens (`<positive>`, `<negative>`, `<popular>`, `<not popular>`) are injected into the input prompt, allowing the GPT-2 model to condition its generation on these attributes.

---

# 4. PyTorch Code Explanation

## Data Processing

- **Data Cleaning:**  
  The process starts by loading comments, removing null entries, and cleaning the text (URLs, Reddit mentions, punctuation, extra spaces, and lowercasing) to create `cleaned_body`.

- **Feature Engineering:**  
  Comments are then labeled for sentiment using a pre-trained DistilBERT model and for popularity based on a score quantile.

- **Data Imbalance Handling:**  
  To ensure fair representation, both `is_popular` and `sentiment` classes are balanced using oversampling (sampling with replacement) to match the count of their respective majority classes.

- **Dataset Preparation:**  
  A custom `ConditionalCommentDataset` tokenizes the balanced data, adding special tokens (`<positive>`, `<negative>`, `<popular>`, `<not popular>`) to the prompts.

  This prepared data is then used in `DataLoaders` for batch processing during training. The dataset is also split into train/validation/test datasets.

---

## Model Construction

### Classification Model: `CNNClassifier (torch.nn.Module)`

- **Build Vocabulary for Custom Classifier:**  
  This step creates a numerical mapping for each unique word in the cleaned comments, which is essential to convert text into a format suitable for the custom CNN classifier.

- **Classification Dataset:**  
  This custom PyTorch dataset prepares the numericalized comments along with their sentiment and popularity labels for efficient batch processing and training of the classifier.

- **Classifier Model Setup:**  
  Here, the custom CNN classifier model architecture is defined with specific layers and hyperparameters, then initialized and moved to the appropriate computing device for training.

### Generative Model: `GPT2LMHeadModel`

The generative model is built using `GPT2LMHeadModel` from the `transformers` library, which is a `torch.nn.Module` in PyTorch.

- **Model Setup (GPT-2):**  
  This step involves loading the pre-trained GPT-2 model and its tokenizer, then resizing the model's token embeddings to incorporate the custom sentiment and popularity tokens, enabling conditional text generation.

- **GPT-2 Model Fine-tuning:**  
  This section outlines the process of training the GPT-2 model using a custom training loop with an optimizer and learning rate scheduler, while also evaluating its performance on a validation set to track progress and prevent overfitting.

---

## Training

Training loops were implemented for both models.

For the classifier:
- Iterating through data
- Performing forward and backward passes
- Calculating loss (e.g., Cross-Entropy Loss for multi-class classification per head)
- Updating model weights using an optimizer


For GPT-2:
- Iterating over batches of the prepared dataset
- Performing forward pass to calculate the loss (Cross-Entropy Loss for next-token prediction)
- Performing backward pass to compute gradients
- Using an AdamW optimizer with a linear learning rate scheduler to update model weights and minimize the loss over epochs


---

## Evaluation

Each model's performance is evaluated using appropriate metrics mentioned in the following section.

---

# 5. Training Method & Dataset

## Training Method
Supervised learning.

I trained:
- a CNN Classifier for classification
- a fine-tuned pre-trained GPT-2 language model for generation

Both models were trained on the dataset while conditioning output on sentiment and popularity labels.

## Dataset
**Reddit r/Thailand Subreddit Dataset**  
`bwandowando/reddit-rthailand-subreddit-dataset-2026` from Kaggle.

---

# 6. Model Evaluation

- **Loss from Training:**  
  Training and validation loss curves were tracked and visualized for both the discriminator and the generator model.
    - Disciminator
![discriminator_train_loss](.\asset\discriminator_train_loss.png)
    - Generator
![generator_train_loss](.\asset\generator_train_loss.png)

## Evaluation Metrics

### Discriminator
- Accuracy
- Precision
- Recall
- F1-score

These metrics were evaluated for both:
- sentiment prediction

![discriminator_eval_sentiment](.\asset\discriminator_eval_sentiment.png)

- popularity prediction

![discriminator_eval_popular](.\asset\discriminator_eval_popular.png)

### Generator
The CNN classifier was used to evaluate the performance of the generator model.

The metrics are similar to the classification metrics:
- Accuracy
- Precision
- Recall
- F1-score

These metrics were evaluated for both:
- sentiment prediction

![generator_eval_sentiment](.\asset\generator_eval_sentiment.png)

- popularity prediction

![generator_eval_popular](.\asset\generator_eval_popular.png)
---

# 7. Reference Articles & Related Work

## Transformers
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017).  
*Attention Is All You Need.*  
Advances in Neural Information Processing Systems, 30.

## GPT-2
Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019).  
*Language Models are Unsupervised Multitask Learners.*  
OpenAI Blog, 1(8).

## Sentiment Analysis
Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019).  
*DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.*  
arXiv preprint arXiv:1910.01108.

## Conditional Text Generation
Keskar, N. S., McCann, B., Bradbury, S., Xiong, C., & Socher, R. (2019).  
*CTRL: A Conditional Transformer Language Model for Controllable Generation.*  
arXiv preprint arXiv:1909.05858.

---

# 8. Group Contribution

**Teerapat Trepopsakulsin 6610545324: 100%**
