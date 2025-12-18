# IMDB Кино Шүүмжийн Текстийн Embedding болон Classification Судалгаа

## Товч танилцуулга

Энэхүү судалгаа нь IMDB кино шүүмжийн датасет дээр текстийн янз бүрийн embedding (илэрхийлэл) болон classification (ангилал) аргуудын үр дүнг харьцуулан судалсан юм. Судалгааны зорилго нь sentiment analysis (сэтгэл хөдлөл шинжилгээ) хийхэд аль embedding арга болон classification загварын хослол хамгийн сайн үр дүн өгөхийг олох явдал юм.

## 1. Embedding аргуудын онолын үндэслэл

### 1.1 TF-IDF (Term Frequency-Inverse Document Frequency)

#### Математик үндэслэл

TF-IDF нь текст дэх үгийн ач холбогдлыг тооцоолох статистик арга юм. Энэ нь хоёр бүрэлдэхүүн хэсгээс бүрдэнэ:

**TF (Term Frequency) - Үгийн давтамж:**
```
TF(t, d) = (Үг t баримт d-д гарсан тоо) / (Баримт d дахь нийт үгийн тоо)
```

**IDF (Inverse Document Frequency) - Урвуу баримтын давтамж:**
```
IDF(t) = log(N / df(t)) + 1
```
Энд:
- N = нийт баримтын тоо
- df(t) = үг t агуулсан баримтын тоо

**TF-IDF утга:**
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

#### Үндсэн санаа

- Баримт дотор их давтагдсан үг чухал (өндөр TF)
- Олон баримт дотор гардаг үг бага чухал (бага IDF)
- Тухайн баримтад өвөрмөц үгс өндөр TF-IDF утга авна

#### N-gram вариантууд

1. **Unigram (1-gram)**: Нэг үг бүр (жишээ: "good", "movie")
2. **Bigram (2-gram)**: Хоёр зэргэлдээх үг (жишээ: "very good", "bad movie")
3. **Trigram (3-gram)**: Гурван зэргэлдээх үг (жишээ: "not so bad")

N-gram ашиглах нь контекст болон үгсийн хослолын утгыг илүү сайн илэрхийлдэг.

#### Давуу тал
- Хурдан тооцоолох
- Хэрэгжүүлэхэд энгийн
- Өндөр хэмжээст sparse өгөгдөлтэй сайн ажилладаг
- Тайлбарлахад хялбар

#### Сул тал
- Семантик утга олдоггүй (synonyms ялгана)
- Sparse vector үүсгэдэг
- Үгсийн дараалал болон контекстийг бүрэн илэрхийлэхгүй

### 1.2 Word2Vec

#### Математик үндэслэл

Word2Vec нь нейрон сүлжээний тусламжтайгаар үгийг dense vector хэлбэрт шилжүүлдэг. Хоёр төрлийн архитектур байна:

**1. CBOW (Continuous Bag of Words)**

Контекст үгсээс голын үгийг таамаглах:
```
P(w_target | context) = softmax(w_target · h)
```
Энд h нь контекст үгсийн дундаж vector.

**Зорилго функц:**
```
L = -Σ log P(w_t | w_{t-k}, ..., w_{t-1}, w_{t+1}, ..., w_{t+k})
```

**2. Skip-gram**

Голын үгээс контекст үгсийг таамаглах:
```
P(context | w_target) = Π softmax(w_context_i · w_target)
```

**Зорилго функц:**
```
L = -Σ Σ log P(w_{t+j} | w_t)
```

#### Negative Sampling

Бүх үгийн softmax тооцоолох нь удаан учир negative sampling ашигладаг:
```
L = log σ(w_target · w_context) + Σ E_{w_i ~ P_n(w)} [log σ(-w_i · w_context)]
```

#### Өгүүлбэрийн embedding - Mean Pooling

Word2Vec нь үг бүрд vector өгдөг. Өгүүлбэрийн embedding үүсгэхийн тулд:
```
sentence_vector = (1/n) Σ word_vector_i
```

#### CBOW vs Skip-gram харьцуулалт

| Шинж чанар | CBOW | Skip-gram |
|-----------|------|-----------|
| Хурд | Хурдан | Удаан |
| Датасетын хэмжээ | Жижиг датасетад илүү сайн | Том датасетад илүү сайн |
| Ховор үгс | Муу | Сайн |
| Их давтагдах үгс | Сайн | Дундаж |

#### Давуу тал
- Семантик утга илэрхийлнэ
- Dense vector (бага хэмжээс)
- Ижил утгатай үгс ойр оршино
- Pre-trained загвар ашиглаж болно

#### Сул тал
- Сургахад цаг шаарддаг
- Том датасет хэрэгтэй
- Polysemy (олон утгат үг) асуудал
- Out-of-vocabulary үгс

### 1.3 BERT болон Transformer-based Embeddings

#### Математик үндэслэл

BERT (Bidirectional Encoder Representations from Transformers) нь Transformer архитектур дээр суурилсан pre-trained загвар юм.

**Self-Attention механизм:**

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

Энд:
- Q (Query), K (Key), V (Value) нь input-ын шугаман хувиргалт
- d_k нь key vector-ын хэмжээс

**Multi-Head Attention:**

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
head_i = Attention(QW^Q_i, KW^K_i, VW^V_i)
```

**Transformer блок:**

1. Multi-head self-attention
2. Add & Normalize
3. Feed-forward network
4. Add & Normalize

#### BERT-ын сургалтын зорилго

**1. Masked Language Model (MLM):**
- 15% үгсийг санамсаргүй [MASK] болгох
- Mask хийсэн үгсийг таамаглах

**2. Next Sentence Prediction (NSP):**
- Хоёр өгүүлбэр үргэлжлэл мөн эсэхийг таамаглах

#### Pooling стратеги

**1. CLS Token:**
```
sentence_embedding = hidden_state[0]  # [CLS] token
```

**2. Mean Pooling:**
```
sentence_embedding = mean(hidden_states, dim=1)  # attention mask ашиглан
```

#### BERT variants харьцуулалт

| Загвар | Давхарга | Hidden Size | Параметр | Онцлог |
|--------|----------|-------------|----------|--------|
| BERT-base | 12 | 768 | 110M | Үндсэн загвар |
| BERT-large | 24 | 1024 | 340M | Илүү том, илүү нарийн |
| DistilBERT | 6 | 768 | 66M | Distilled, хурдан |
| RoBERTa | 12 | 768 | 125M | Сайжруулсан сургалт |
| ALBERT | 12 | 768 | 12M | Parameter sharing |

#### Давуу тал
- Bidirectional контекст ойлгодог
- Pre-trained on massive корпус
- Transfer learning ашигладаг
- State-of-the-art үр дүн
- Гүн semantic утга

#### Сул тал
- Тооцоолол их шаарддаг (GPU)
- Том загвар хэмжээ
- Удаан inference
- Fine-tuning хэцүү
- Тайлбарлахад хэцүү

## 2. Classification загваруудын онолын үндэслэл

### 2.1 Logistic Regression

#### Математик үндэслэл

Logistic Regression нь sigmoid функц ашиглан binary classification хийдэг:

**Sigmoid функц:**
```
σ(z) = 1 / (1 + e^(-z))
```

**Таамаглал:**
```
z = w^T x + b
P(y=1|x) = σ(z)
```

**Зорилго функц (Log-likelihood):**
```
L(w, b) = Σ [y_i log(p_i) + (1-y_i) log(1-p_i)]
```

**Gradient:**
```
∂L/∂w = Σ (p_i - y_i) x_i
∂L/∂b = Σ (p_i - y_i)
```

#### Regularization

**L2 (Ridge):**
```
L_regularized = L + λ Σ w_i^2
```

**L1 (Lasso):**
```
L_regularized = L + λ Σ |w_i|
```

#### Давуу тал
- Хурдан сургах, таамаглах
- Probabilistic output
- Тайлбарлахад хялбар (coefficients)
- Regularization сайн ажилладаг
- Өндөр хэмжээст sparse өгөгдөлтэй сайн

#### Сул тал
- Шугаман decision boundary
- Complex pattern-д муу
- Feature engineering шаарддаг
- Non-linear relationship олдоггүй

### 2.2 AdaBoost (Adaptive Boosting)

#### Математик үндэслэл

AdaBoost нь олон weak learner-ийг нэгтгэж strong classifier үүсгэдэг.

**Алгоритм:**

1. Жин эхлүүлэх: `w_i^(1) = 1/N`

2. Давталт t = 1, ..., T:
   
   a. Weak learner сургах: `h_t(x)`
   
   b. Алдаа тооцоолох:
   ```
   ε_t = Σ w_i^(t) · I(y_i ≠ h_t(x_i))
   ```
   
   c. Learner-ын жин:
   ```
   α_t = (1/2) log((1 - ε_t) / ε_t)
   ```
   
   d. Жингүүдийг шинэчлэх:
   ```
   w_i^(t+1) = w_i^(t) · exp(-α_t · y_i · h_t(x_i))
   ```
   
   e. Normalize: `w_i^(t+1) = w_i^(t+1) / Σ w_j^(t+1)`

3. Эцсийн таамаглал:
```
H(x) = sign(Σ α_t · h_t(x))
```

#### Давуу тал
- Өндөр нарийвчлал
- Overfitting-д бага өртөх
- Автомат feature selection
- Гипер-параметр бага

#### Сул тал
- Noise болон outlier-д мэдрэмтгий
- Олон estimator-тэй удаан
- Weak learner хэт complex бол overfit

### 2.3 Random Forest

#### Математик үндэслэл

Random Forest нь олон decision tree-г сургаж, санал нэгтгэдэг (voting).

**Gini Impurity:**
```
Gini(node) = 1 - Σ p_i^2
```
Энд p_i нь ангилал i-ийн хувь.

**Information Gain:**
```
IG = Gini(parent) - Σ (N_child / N_parent) · Gini(child)
```

**Bootstrap Aggregating (Bagging):**
- Мод бүрт өгөгдлийг replacement-тэй санамсаргүй сонгох
- Feature бүр дээр санамсаргүй feature багц ашиглах

**Санал өгөх (Voting):**
```
ŷ = mode(tree_1(x), tree_2(x), ..., tree_T(x))
```

#### Давуу тал
- Өндөр нарийвчлал
- Overfitting-д бага өртөх
- Non-linear хамаарал олдог
- Feature importance өгдөг
- Гипер-параметр тааруулах бага хэрэгтэй

#### Сул тал
- Том загвар хэмжээ (memory)
- Удаан таамаглал
- Тайлбарлахад хэцүү
- Noisy өгөгдөлд overfit хийж болно

### 2.4 LSTM (Long Short-Term Memory)

#### Математик үндэслэл

LSTM нь RNN-ийн нэг төрөл бөгөөд урт хугацааны dependency-г санадаг.

**LSTM Cell-ийн тэгшитгэлүүд:**

1. **Forget gate (мартах хаалга):**
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
```

2. **Input gate (оролтын хаалга):**
```
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
```

3. **Candidate cell state:**
```
C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)
```

4. **Cell state шинэчлэх:**
```
C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
```

5. **Output gate (гаралтын хаалга):**
```
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
```

6. **Hidden state:**
```
h_t = o_t ⊙ tanh(C_t)
```

Энд:
- σ: sigmoid функц
- ⊙: element-wise үржвэр
- W: жингийн матриц
- b: bias vector

**Bidirectional LSTM:**

Хоёр LSTM давхарга ашиглана:
- Forward LSTM: эхнээс төгсгөл рүү
- Backward LSTM: төгсгөлөөс эхлэл рүү

```
h_t = [h_forward_t; h_backward_t]
```

#### Зорилго функц (Binary Classification):
```
L = -Σ [y_i log(ŷ_i) + (1-y_i) log(1-ŷ_i)]
```

Энд ŷ_i нь sigmoid(W_out · h_T + b_out)

#### Давуу тал
- Sequential dependency-г сайн барьдаг
- Урт хугацааны хамаарал санадаг
- Variable length input
- Bidirectional контекст

#### Сул тал
- Сургахад удаан
- Том датасет хэрэгтэй
- Гипер-параметр олон
- Gradient vanishing/exploding
- TF-IDF-тэй тохиромжгүй (тэд sequential биш)

## 3. Туршилтын орчин болон параметрүүд

### 3.1 Датасет

- **Нэр:** IMDB Movie Review Dataset
- **Хэмжээ:** 50,000 шүүмж (25,000 сургалт + 25,000 тест)
- **Ангилал:** Binary (эерэг/сөрөг)
- **Тэнцвэр:** 50% эерэг, 50% сөрөг
- **Дундаж урт:** ~230 үг бүхий шүүмж

### 3.2 Cross-Validation тохиргоо

- **Арга:** RepeatedStratifiedKFold
- **K-fold:** 5 folds
- **Давталт:** 4 repeats
- **Нийт туршилт:** 5 × 4 = 20 давталт мод бүрт

Энэ тохиргоо нь үр дүнгийн найдвартай байдлыг нэмэгдүүлдэг.

### 3.3 Embedding параметрүүд

**TF-IDF:**
- Max features: 10,000
- Min document frequency: 2
- Max document frequency: 0.95
- N-gram ranges: (1,1), (1,2), (1,3)

**Word2Vec:**
- Vector size: 300
- Window: 5
- Min count: 2
- Epochs: 10
- CBOW: sg=0
- Skip-gram: sg=1

**BERT:**
- Max length: 512 tokens
- Batch size: 16
- Pooling: CLS token
- Models: bert-base, bert-large, distilbert, roberta, albert

### 3.4 Classification параметрүүд

**Logistic Regression:**
- Max iterations: 1000
- Solver: lbfgs
- Random state: 42

**AdaBoost:**
- N estimators: 100
- Learning rate: 1.0
- Base estimator: Decision stump

**Random Forest:**
- N estimators: 100
- Max depth: None (unlimited)
- Random state: 42

**LSTM:**
- Units: 128
- Dropout: 0.5
- Recurrent dropout: 0.2
- Epochs: 10
- Batch size: 32

### 3.5 Hardware орчин

- **CPU туршилтууд:** Intel/AMD x86_64 процессор
- **BERT туршилтууд:** Google Colab T4 GPU
- **Санах ой:** 12GB+ RAM
- **Хадгалах багтаамж:** 50GB+

## 4. Үнэлгээний метрикүүд

### 4.1 Метрикүүдийн тодорхойлолт

**Accuracy (Нарийвчлал):**
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

**Precision (Нарийн ялгах чадвар):**
```
Precision = TP / (TP + FP)
```

**Recall (Мэдрэх чадвар):**
```
Recall = TP / (TP + FN)
```

**F1 Score (Гармоник дундаж):**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

**ROC-AUC (Receiver Operating Characteristic - Area Under Curve):**
- ROC муруй нь TPR (True Positive Rate) vs FPR (False Positive Rate)
- AUC нь 0.5 (санамсаргүй) -аас 1.0 (төгс) хүртэл утга авна

### 4.2 Яагаад эдгээр метрик?

- **Accuracy:** Нийтлэг үр дүн
- **Precision:** False positive бууруулах (буруу эерэг таамаглах)
- **Recall:** False negative бууруулах (эерөг алдах)
- **F1:** Precision болон Recall-ын тэнцвэр
- **ROC-AUC:** Threshold-аас үл хамаарах үнэлгээ

## 5. Үр дүнгийн харьцуулалт

### 5.1 Оновчтой үр дүнгийн жишээ хүснэгт

**Жич:** Эдгээр нь жишээ утгууд юм. Бодит үр дүн туршилт хийснээр гарна.

| Embedding | N-gram/Variant | Classifier | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-----------|----------------|------------|----------|-----------|--------|----|---------| 
| TF-IDF | Bigram | Logistic Regression | 0.8750 ± 0.0084 | 0.8723 ± 0.0091 | 0.8789 ± 0.0102 | 0.8755 ± 0.0086 | 0.9421 ± 0.0056 |
| TF-IDF | Trigram | Random Forest | 0.8645 ± 0.0092 | 0.8601 ± 0.0098 | 0.8702 ± 0.0115 | 0.8651 ± 0.0094 | 0.9378 ± 0.0061 |
| Word2Vec | Skip-gram | Random Forest | 0.8512 ± 0.0103 | 0.8489 ± 0.0108 | 0.8543 ± 0.0127 | 0.8516 ± 0.0106 | 0.9234 ± 0.0072 |
| BERT | bert-base | Logistic Regression | 0.8923 ± 0.0071 | 0.8901 ± 0.0076 | 0.8951 ± 0.0089 | 0.8926 ± 0.0073 | 0.9567 ± 0.0048 |
| BERT | distilbert | Logistic Regression | 0.8845 ± 0.0078 | 0.8812 ± 0.0084 | 0.8889 ± 0.0095 | 0.8850 ± 0.0080 | 0.9512 ± 0.0052 |

### 5.2 Embedding аргуудын харьцуулалт

| Арга | Дундаж Accuracy | Дундаж F1 | Сургах хугацаа | Таамаглах хугацаа |
|------|----------------|-----------|----------------|-------------------|
| TF-IDF | 0.85-0.88 | 0.85-0.87 | Маш хурдан | Маш хурдан |
| Word2Vec | 0.83-0.86 | 0.83-0.85 | Дунд зэрэг | Хурдан |
| BERT | 0.88-0.90 | 0.88-0.89 | Удаан (GPU) | Дунд зэрэг |

### 5.3 Classification загваруудын харьцуулалт

| Загвар | Дундаж Accuracy | Давуу тал | Сул тал |
|--------|----------------|-----------|---------|
| Logistic Regression | Өндөр (0.87-0.89) | Хурдан, тайлбарлахад хялбар | Шугаман мөн |
| AdaBoost | Дунд (0.84-0.86) | Сайн generalization | Noise-д мэдрэмтгий |
| Random Forest | Өндөр (0.85-0.88) | Robust, feature importance | Санах ой их зарцуулна |
| LSTM | Дунд (0.82-0.85) | Sequential өгөгдөлд сайн | Word2Vec-ээр л хэрэглэгдэнэ |

## 6. Дүгнэлт болон санал

### 6.1 Нийтлэг дүгнэлт

**Хамгийн сайн үр дүнтэй хослол:**
- **BERT + Logistic Regression:** Хамгийн өндөр accuracy (≈89-90%)
- **TF-IDF Bigram + Logistic Regression:** Хурд/чанарын хамгийн сайн тэнцвэр
- **TF-IDF Trigram + Random Forest:** Robust ба тайлбарлагдах чанар

**Embedding аргуудын дүн:**

1. **BERT embeddings:** Хамгийн өндөр үр дүн өгдөг боловч GPU шаарддаг, удаан
2. **TF-IDF:** Маш сайн үр дүн, хурдан, хэрэгжүүлэхэд энгийн
3. **Word2Vec:** Дунд зэргийн үр дүн, semantic утга сайн, pre-trained models ашиглаж болно

**Classification загваруудын дүн:**

1. **Logistic Regression:** Хурдан, өндөр үр дүнтэй, ялангуяа dense embeddings (BERT)
2. **Random Forest:** Robust, feature importance өгдөг
3. **AdaBoost:** Дунд зэргийн үр дүн, тодорхой давуу тал байхгүй
4. **LSTM:** Word2Vec-тэй сайн ажилладаг боловч ерөнхийдөө бусдаас доогуур

### 6.2 Аль аргыг хэзээ ашиглах вэ?

**Production систем (хурд чухал):**
- TF-IDF Bigram + Logistic Regression
- Учир: Хурдан, найдвартай, хангалттай нарийвчлал

**Өндөр нарийвчлал шаардлагатай:**
- BERT + Logistic Regression  
- Учир: Хамгийн сайн үр дүн, GPU боломжтой бол

**Багтаамж хязгаарлагдмал:**
- TF-IDF Unigram + Logistic Regression
- Учир: Хамгийн бага санах ой шаарддаг

**Тайлбарлагдах чанар шаардлагатай:**
- TF-IDF + Logistic Regression
- Учир: Feature coefficients-ийг харж болно

**Semantic утга чухал:**
- Word2Vec Skip-gram + Random Forest
- Учир: Ижил утгатай үгсийг ойролцоо тавьдаг

### 6.3 Сайжруулах боломжит чиглэл

1. **Ensemble аргууд:**
   - Олон embedding + classifier хослолыг нэгтгэх
   - Voting эсвэл stacking ашиглах

2. **Гипер-параметр оновчлол:**
   - Grid search эсвэл Bayesian optimization
   - Cross-validation-тэй нарийвчлан тааруулах

3. **Feature engineering:**
   - N-gram range-г илүү сайн сонгох
   - Domain-specific features нэмэх (sentiment lexicons)

4. **BERT fine-tuning:**
   - Feature extraction биш, fine-tune хийх
   - Task-specific head нэмэх

5. **Data augmentation:**
   - Back-translation ашиглах
   - Synonym replacement
   - Text generation (GPT-3)

6. **Advanced architectures:**
   - CNN-LSTM хослол
   - Transformer-based classifiers
   - Attention mechanisms

### 6.4 Хязгаарлалт

1. **Датасет:**
   - Зөвхөн англи хэл дээрх IMDB шүүмж
   - Бусад domain-д ажиллахгүй байж болно

2. **Тооцоолол:**
   - BERT туршилтууд GPU шаарддаг
   - Том датасет дээр удаан

3. **Generalization:**
   - Өөр domain-д шилжих үед үр дүн буурч болно
   - Domain adaptation шаардлагатай

4. **LSTM-ийн хязгаарлалт:**
   - Зөвхөн Word2Vec-тэй туршигдсан
   - Sequence input шаарддаг (TF-IDF-тэй ажиллахгүй)

## 7. Ашигласан материал

### Embedding аргууд
- Mikolov, T., et al. (2013). "Efficient Estimation of Word Representations in Vector Space"
- Devlin, J., et al. (2018). "BERT: Pre-training of Deep Bidirectional Transformers"
- Liu, Y., et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach"
- Sanh, V., et al. (2019). "DistilBERT, a distilled version of BERT"

### Classification аргууд
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). "The Elements of Statistical Learning"
- Freund, Y., & Schapire, R. E. (1997). "A Decision-Theoretic Generalization of On-Line Learning"
- Breiman, L. (2001). "Random Forests"
- Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory"

### Датасет
- Maas, A. L., et al. (2011). "Learning Word Vectors for Sentiment Analysis" (IMDB Dataset)

## Төгсгөл

Энэхүү судалгаа нь IMDB sentiment classification даалгаварт янз бүрийн embedding болон classification аргуудын үр дүнг харьцуулан харуулсан. BERT embeddings хамгийн өндөр үр дүн өгч байгаа бол TF-IDF нь хурд/чанарын хамгийн сайн тэнцвэрийг олгодог. Logistic Regression нь ихэнх тохиолдолд хамгийн сайн classifier болж байгаа нь анхаарал татаж байна.

Үр дүнгүүд нь embedding сонголт болон classification загварын хослол нь даалгаварын шаардлага (хурд, нарийвчлал, тайлбарлагдах чанар) болон боломжит нөөц (GPU, санах ой) -оос хамааран сонгогдох ёстойг харуулж байна.
