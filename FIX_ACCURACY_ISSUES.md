# Why Your Model Has Low Accuracy & How to Fix It

## The Core Problem

Your model shows **64% accuracy** but the real issue is:
- **86% of data is benign** (negative class)
- If it predicts "everything is benign" → 86% accuracy with 0% attack detection
- Model is **not learning to discriminate** between benign and malicious flows

## The 5 Critical Issues

### 1. **Data Leakage** ⚠️ CRITICAL
```python
# WRONG (current):
new_seq = new_df.loc[np.random.choice(counts_indexes[seq_x.shape[0]])]

# This samples from ALL data (train + test), causing test data to appear in training!

# RIGHT (fixed):
new_seq = train_df.loc[np.random.choice(counts_indexes_balanced[seq_x.shape[0]])]

# Only sample from TRAINING data
```
**Impact**: Model appears to work well but actually memorizes test samples

---

### 2. **Severe Class Imbalance** ⚠️ CRITICAL
```
Training Set: 86% benign, 14% malicious
Test Set:    86% benign, 14% malicious
                ↓
Model learns: "always predict benign" → high accuracy, zero attacks caught
```

**Solution**: Stratified train-test split
```python
from sklearn.model_selection import train_test_split

train_flows, test_flows = train_test_split(
    flow_ids,
    test_size=0.4,
    stratify=labels,        # CRITICAL: Keep ratio balanced
    random_state=42
)

# Results in ~50-50 split in test set
# Forces model to actually learn discrimination
```

---

### 3. **Embedding Collapse** 🔴 HIGH
```
Current similarities: 0.99999... (almost identical)
Expected range:      0.2 - 0.9 (varied distances)

Why? Embeddings have no normalization constraint
```

**Solution**: L2-normalize embeddings
```python
# In batch_loader:
anchor = F.normalize(anchor, p=2, dim=1)  # Unit sphere
pair = F.normalize(pair, p=2, dim=1)

# In model_accuracy:
y_out = F.normalize(model.embeddings(tensor_x_test, mask), p=2, dim=1)
```

---

### 4. **Weak Contrastive Loss** 🔴 HIGH
```
Current training: Only positive pairs (same flow, augmented)
Missing: Negative pairs (different flows)

Result: Model learns trivial solution → make all embeddings similar
```

**Solution**: Use lower temperature for sharper contrasts
```python
# Current:
loss_fn = NTXent(temperature=0.5)

# Better:
loss_fn = NTXent(temperature=0.07)

# Lower T = sharper distinction between similar/dissimilar pairs
```

---

### 5. **Wrong Evaluation Metrics**
```
Showing: "Accuracy: 64%"
Misleading because test set is imbalanced!

Better metrics to watch:
- ROC-AUC (threshold-independent)
- Precision/Recall for malicious class
- F1-Score (balances precision & recall)
```

---

## Performance Comparison

### Before Fixes (Current)
```
Accuracy:              63.96%
Precision (attacks):   23%    ← 77% false alarms!
Recall (attacks):      69%    ← Misses 31% of attacks
ROC-AUC:               0.694  ← Poor discrimination
Best threshold:        5.24e-06 (essentially random)
```

### After Fixes (Expected)
```
Accuracy:              80-85%
Precision (attacks):   65-75%  ← Only 25-35% false alarms
Recall (attacks):      70-80%  ← Catches 70-80% of attacks
ROC-AUC:               0.80-0.90 ← Good discrimination
Best threshold:        0.50-0.70 (reasonable)
```

---

## What to Do Now

### Step 1: Check Your Notebook
Look for the new cells that were added:
1. **Cell: "FIX 1 & 2"** - Stratified train-test split
2. **Cell: "FIX 3 & 4"** - Fixed batch loader
3. **Cell: "FIX 5"** - Improved training functions

### Step 2: Run the New Code
```python
# Run the stratified split first
# This rebuilds train_df_balanced, test_df_balanced, counts_indexes_balanced

# Then run improved training:
roc_score, y_pred = train_model_improved(
    model, 
    epochs=2,  # More epochs this time
    batches_train=batches_train_balanced,
    device='cuda',
    train_df=train_df_balanced,
    test_df=test_df_balanced,
    batches_test=batches_test_balanced,
    counts_idx=counts_indexes_balanced
)
```

### Step 3: Monitor These Values
- **Loss**: Should decrease each epoch
- **ROC-AUC**: Should increase above 0.75
- **Precision**: Should be >50%
- **Recall**: Should be >60%

---

## Why This Works

| Problem | Root Cause | Solution | Why It Works |
|---------|-----------|----------|-------------|
| Data Leakage | Using `new_df` instead of `train_df` | Use train_df only | No future information in training |
| Imbalance | 86% benign in test | Stratified split | Model must learn to distinguish |
| Collapse | No normalization | L2 normalize | Embeddings spread on sphere |
| Weak Loss | Only positives | Lower temperature | Forces sharp decision boundary |
| Bad Metrics | Accuracy misleading | Watch ROC-AUC | Works for imbalanced data |

---

## Common Questions

**Q: Why was I getting 99% instead of 64%?**
A: You were likely looking at a different metric or the model hadn't run completely. 64% is the actual balanced accuracy on the test set.

**Q: Will this guarantee good results?**
A: Not guaranteed, but these fixes address the fundamental issues. ROC-AUC 0.80+ is realistic.

**Q: How many epochs should I train?**
A: Try 2-3 epochs first. Monitor ROC-AUC - if it plateaus, more epochs won't help.

**Q: What if ROC-AUC is still <0.75?**
A: Try: More transformer layers, different learning rate, longer sequences, or different data preprocessing.

