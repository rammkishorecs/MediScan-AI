# Mendeley Dataset V2 – Research Suitability Assessment

## 1. Purpose

This document evaluates whether the Mendeley Version 2 medical prescription dataset is suitable for handwritten OCR training, OCR evaluation and prescription document understanding within MediScan AI.

## 2. Dataset Information

- **Dataset:** Image-to-Text Bilingual Dataset from Medical Prescriptions
- **Version:** 2
- **Source:** Mendeley Data
- **DOI:** 10.17632/tg2hm7n2bs.2
- **Licence:** CC BY 4.0
- **Images:** 1,000
- **Annotation records:** 1,001
- **Languages:** English and Bangla

## 3. Dataset Integrity Results

| Validation | Result |
|---|---:|
| Extracted images | 1,000 |
| Readable images | 1,000 |
| Annotation records | 1,001 |
| Unique annotated image stems | 997 |
| Unannotated images | 3 |
| Repeated annotation groups | 4 |
| Unmatched annotation records | 0 |
| Exact filename matches | 357 |
| Filename corrections | 644 |

### Repeated annotation groups

| Image | Classification |
|---|---|
| 0063.jpg | Partial duplicate |
| 0185.jpg | Conflicting annotations |
| 0676.jpeg | Conflicting annotations |
| 0856.jpeg | Exact duplicate |

The original dataset files remain unchanged. All annotation records are preserved in the separate audit index.

## 4. English Annotation Analysis

The 993 non-repeated annotation records were analysed.

| Metric | Result |
|---|---:|
| Minimum words per description | 2 |
| Maximum words per description | 239 |
| Average words per description | 75.26 |

The inspected examples contain medicine names, strengths, usage instructions and narrative descriptions.

Some descriptions also contain general medical disclaimers.

These observations suggest that the English descriptions may represent prescription summaries rather than exact, word-for-word transcriptions of the handwritten images.

This correspondence has not yet been independently established.

## 5. OCR Ground-Truth Suitability

The dataset cannot currently be treated as a verified handwritten OCR ground-truth dataset.

Reasons:

1. Exact correspondence between image text and English descriptions has not been established.
2. Duplicate and conflicting annotations exist.
3. The annotations may contain summarised or interpreted prescription information.
4. Some descriptions contain narrative content that may not appear in the source image.
5. Independent transcription verification has not been completed.

Consequently, these descriptions must not be used as verified references for Character Error Rate (CER), Word Error Rate (WER), or medicine-name recognition accuracy.

## 6. Potential Research Applications

| Research application | Assessment |
|---|---|
| Supervised handwritten OCR training | Not established |
| Reliable CER/WER evaluation | Not suitable without verification |
| Prescription document understanding | Potentially useful |
| Medicine and instruction extraction | Potentially useful after image-label validation |
| Document-level image-to-text research | Potentially useful as a weak-label experiment |

## 7. Revised MediScan AI Research Strategy

### Component A – Handwritten Prescription Recognition

Use independently verified handwritten line-level transcriptions.

Compare:
- Microsoft TrOCR handwritten model.
- PaddleOCR baseline.

Evaluate using:
- Character Error Rate.
- Word Error Rate.
- Medicine-name accuracy.
- Strength recognition accuracy.
- Field completeness.
- Uncertainty and abstention rate.

### Component B – Prescription Document Understanding

Investigate the Mendeley dataset as a possible source of weak document-level labels.

Before using it:
- Verify image-description correspondence.
- Identify narrative text that does not appear in the image.
- Preserve conflicting annotations.
- Separate English and Bangla experiments.
- Never treat weak labels as verified OCR ground truth.

### Component C – Uncertainty and Professional Verification

The application must:
- Flag unreadable or ambiguous fields.
- Require authorised healthcare professional verification.
- Avoid guessing medicine names, strengths or instructions.
- Generate medication checklists only from verified information.

## 8. Limitations

- Annotation accuracy has not been independently established.
- Dataset provenance and transcription procedures require further investigation.
- The README contains an inconsistency between its abstract (600 images) and overview (1,000 images).
- The current research audit does not establish clinical validity.
- No medical or prescribing decisions should be made using unverified model output.

## 9. Conclusion

The Mendeley Version 2 dataset is a potentially useful supporting resource for MediScan AI, particularly for exploring prescription document understanding.

However, it should not be treated as verified OCR ground truth without further image-label validation.

The primary handwritten recognition experiments should use independently verified transcriptions, while the Mendeley dataset remains a separate weak-label research resource.

**Research principle:** Recognition, interpretation and professional verification must remain separate stages.