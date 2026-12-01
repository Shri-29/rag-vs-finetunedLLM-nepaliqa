# Nepali Curriculum Question Answering: RAG vs Fine-Tuned LLM

## Overview

This project presents a comparative experimental study of different Large Language Model (LLM) approaches for **Nepali secondary curriculum question answering**.

The study investigates whether adapting a pretrained language model through parameter-efficient fine-tuning or providing relevant textbook information through Retrieval-Augmented Generation (RAG) leads to better answer quality in a specialized, low-resource language domain.

The experiments are built around **Qwen2.5-3B-Instruct** and compare the following configurations:

1. **Base LLM (Zero-Shot):** The pretrained model generates answers without curriculum-specific fine-tuning or retrieved context.
2. **Fine-Tuned LLM:** The base model is adapted to Nepali curriculum question answering using Quantized Low-Rank Adaptation (QLoRA).
3. **Retrieval-Augmented Generation (RAG):** The base model generates answers using relevant textbook context retrieved through a semantic search pipeline.


The primary objective is to evaluate the effectiveness of these approaches in generating accurate and contextually appropriate answers to Nepali secondary curriculum questions.

## Research Objectives

- Evaluate the zero-shot performance of Qwen2.5-3B-Instruct on Nepali curriculum questions.
- Investigate the effectiveness of QLoRA-based fine-tuning for domain-specific Nepali question answering.
- Develop a Retrieval-Augmented Generation pipeline using textbook content.
- Compare fine-tuning and retrieval-based approaches using automatic evaluation metrics.

## Methodology

### 1. Base LLM (Zero-Shot)

Qwen2.5-3B-Instruct is used as the baseline model. It answers Nepali curriculum questions without additional domain-specific training or retrieved textbook context.

### 2. Fine-Tuned LLM (QLoRA)

The pretrained Qwen2.5-3B-Instruct model is adapted using Quantized Low-Rank Adaptation (QLoRA).

The fine-tuning process aims to improve the model's ability to understand Nepali curriculum questions and generate answers that align with the content and style of the target educational domain.

### 3. Retrieval-Augmented Generation (RAG)

The RAG pipeline retrieves relevant textbook content and provides it as contextual information to the language model during answer generation.

The implementation uses:

- **Embedding Model:** multilingual-e5-large
- **Vector Search:** FAISS
- **Generation Model:** Qwen2.5-3B-Instruct

The retrieved textbook chunks are supplied to the base model to support context-aware answer generation.


## Evaluation

The evaluated configurations are compared using the following automatic evaluation metrics:

| Metric | Purpose |
|---|---|
| ROUGE | Measures lexical overlap between generated and reference answers. |
| METEOR | Evaluates similarity between generated and reference answers using word-level matching. |
| BERTScore | Measures semantic similarity using contextual embeddings. |

The evaluation focuses on both lexical similarity and semantic similarity between generated answers and reference responses.

## Experimental Results and Findings

The experiments completed so far indicate that QLoRA-based fine-tuning provides the strongest performance among the evaluated configurations.

### Key Findings

- **Fine-Tuned LLM:** Achieved the highest scores on ROUGE, METEOR, and BERTScore among the evaluated configurations.
- **Base LLM:** Achieved a BERTScore of 0.6420, outperforming the current RAG configuration on this metric.
- **RAG:** Did not outperform either the Base LLM or the Fine-Tuned LLM on the evaluated metrics.

### Interpretation

The results suggest that adapting the model directly to the Nepali curriculum question-answering task through QLoRA has a greater positive effect on answer quality than retrieval alone in the current experimental setup.

The comparatively lower RAG performance may be associated with limitations in retrieval quality, including the suitability of chunking and embedding representations for Nepali curriculum content. The interaction between retrieved context and the generation behavior of the unmodified base model may also influence the results.

Potential improvements include:

- Domain-adapted embedding models.
- Improved document chunking strategies.
- Retrieval re-ranking.
- Better alignment between retrieved context and answer generation.

The combined Fine-Tuned + RAG evaluation is necessary before determining whether retrieval provides additional benefits when paired with a domain-adapted generator.


## RAG Implementation

The RAG implementation and notebook are available here:

[View Nepali RAG Notebook](https://nbviewer.org/github/Shri-29/rag-vs-finetunedLLM-nepaliqa/blob/main/rag/Nepali_RAG.ipynb)



## Conclusion

This project demonstrates the feasibility of adapting a multilingual language model to a specialized Nepali educational domain using parameter-efficient fine-tuning.

The results obtained so far indicate that QLoRA-based fine-tuning substantially improves answer quality compared with the zero-shot baseline and the current RAG configuration.


## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Qwen2.5-3B-Instruct
- QLoRA
- Sentence Transformers
- multilingual-e5-large
- FAISS
- NumPy
- Pandas
- ROUGE
- METEOR
- BERTScore

 ## Contributors
  
## Contributors

- [Shristi Pokhrel](https://github.com/Shri-29)
- [Shruti Maharjan](https://github.com/shruti-1007)
- [Swarnima Khadka](https://github.com/Swarnima-Khadka1)
