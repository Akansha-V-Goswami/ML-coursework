# EHR encoder-decoder

An LSTM encoder-decoder that predicts a patient outcome (disease or no disease) from a sequence of visits, using synthetic electronic health record (EHR) data.

An encoder-decoder suits this problem because the input and output have different lengths: each patient has a different number of visits with several lab values each, and the model has to turn that whole history into one outcome.

## Approach

- **Data:** synthetic. 300 patients with 4 to 10 visits each and 6 features per visit. Shorter histories are zero-padded, about 20% of values are missing, later visits count more toward the outcome, the risk signal is nonlinear and noisy, and about 20% of patients are positive.
- **Model:** an LSTM encoder reads the visit sequence and passes its final state to an LSTM decoder, which takes one step and outputs a single prediction through a small feed-forward head.
- **Training:** 20 epochs with Adam and a binary cross-entropy loss that up-weights the positive class to offset the imbalance.
- **Evaluation:** an 80/20 stratified split, scored with AUROC, accuracy, precision, recall, and F1, plus ROC, precision-recall, and confusion matrix plots.

The synthetic datasets and the initial model code were generated with ChatGPT as part of the assignment; the experiment design and the interpretation below are mine.

## Results

I ran the model on two synthetic datasets. The first was small and clean. Because its scores looked suspiciously high, I had a second, larger dataset generated with missing values and more noise, closer to how messy real EHR data can be. `ehr_seq2seq.py` is the code for the second run.

| | First dataset (clean) | Second dataset (noisy, missing values) |
| --- | --- | --- |
| Test patients | 20 | 60 |
| AUROC | 0.979 | 0.939 |
| Accuracy | 0.950 | 0.850 |
| Precision | not recorded | 0.571 |
| Recall | not recorded | 1.000 |
| F1 score | not recorded | 0.727 |

| First dataset | Second dataset |
| --- | --- |
| ![ROC curve, first dataset](figures/model1_roc.png) | ![ROC curve, second dataset](figures/model2_roc.png) |
| ![Confusion matrix, first dataset](figures/model1_confusion_matrix.png) | ![Confusion matrix, second dataset](figures/model2_confusion_matrix.png) |

## Interpretation

On the clean data the model did very well, and the loss fell with every epoch. That performance was suspicious, since generated data is likely far more consistent than real EHR data, especially over time.

With the same architecture on the harder dataset, performance dropped. Recall stayed perfect, but precision fell to 0.57: the model caught every positive patient and also flagged 9 of the 48 negative patients. The missing values likely made it hard to predict from incomplete information, and the model learned to predict positive when in doubt.

That is a clear trade-off between recall and precision. Whether it is acceptable depends on the outcome. For a serious diagnosis such as cancer, that many false positives would not be acceptable. For something less severe, where follow-up tests are available, it may be fine given how good the recall is.

The strong performance is also not surprising for this kind of data, where the outcome is closely tied to the lab values, as with a vitamin deficiency or a virus. For a problem without that direct relationship, such as predicting gene expression from DNA sequence, the model would still have its typical shortcomings.

## Run it

No data files are needed.

```
python ehr_seq2seq.py
```

Results can differ slightly from the table depending on the PyTorch version.
