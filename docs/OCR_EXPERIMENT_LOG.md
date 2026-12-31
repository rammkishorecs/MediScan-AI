# MediScan AI – OCR Experiment Log

## 1. Objective

Evaluate preprocessing configurations and pretrained OCR models for handwritten prescription-line recognition.

## 2. Test Sample

- Image dimensions: 683 × 72 pixels
- Reference text: T. oxetol 300
- Reference verification: Unverified
- Evaluation scope: One handwritten-line sample

## 3. Initial OCR Comparison

| Engine | Prediction | CER | WER |
|---|---|---:|---:|
| TrOCR Previous | the overall process | 1.0000 | 1.0000 |
| TrOCR Updated | the overall process | 1.0000 | 1.0000 |
| PaddleOCR | O do to1 T. 17 300 | 0.8462 | 1.3333 |

## 4. Experiments

### Experiment 1 – Generation Configuration

- Model: microsoft/trocr-base-handwritten
- Maximum new tokens: 64
- Result: No change in prediction.

### Experiment 2 – Aspect-Ratio Preservation

- Standard prediction: the overall process
- Aspect-preserved prediction: 0 0
- Result: No improvement.

### Experiment 3 – Padding Variation

| Padding | Prediction |
|---|---|
| 16 px | 0 0 |
| 8 px | 0 0 |
| 0 px | 0 0 |

Result: No prediction change.

### Experiment 4 – Contrast Enhancement

| Variant | Prediction |
|---|---|
| Original | the overall process |
| CLAHE | Third general 1 October 1951 |
| Otsu | " T.Overnight |

Result: None matched the reference.

## 5. Preliminary Conclusion

The tested preprocessing modifications did not recover the reference text.

Changing image geometry and contrast affected the model's output but did not produce a correct recognition result.

The experiment is preliminary because it uses only one sample with unverified ground truth.

## 6. Research Limitations

- Single handwritten sample.
- Ground truth not independently verified.
- No statistically meaningful dataset-level comparison.
- General handwriting recognition models may not generalise to medical prescription handwriting.

## 7. Next Research Direction

- Build a permissioned and anonymised prescription dataset.
- Independently verify ground-truth annotations.
- Investigate prescription-specific handwriting recognition.
- Improve uncertainty detection and human verification.
- Evaluate medicine-name and strength recognition separately.

## 8. Safety

No medication details should be accepted into a medication checklist without independent professional verification.