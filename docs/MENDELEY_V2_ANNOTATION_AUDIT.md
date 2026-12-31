# Mendeley Dataset V2 – Annotation Audit

## 1. Dataset Information

- **Dataset:** Image-to-Text Bilingual Dataset from Medical Prescriptions
- **Version:** 2
- **Source:** Mendeley Data
- **DOI:** 10.17632/tg2hm7n2bs.2
- **Licence:** CC BY 4.0
- **Purpose:** Research and educational use in medical prescription OCR.

## 2. Dataset Integrity Findings

| Validation item | Result |
|---|---:|
| Extracted images | 1,000 |
| Readable images | 1,000 |
| Annotation records | 1,001 |
| Unique annotated image stems | 997 |
| Images without annotations | 3 |
| Repeated annotation stems | 4 |
| Exact filename matches | 357 |
| Filename/extension corrections required | 644 |
| Unmatched annotation records | 0 |

## 3. Repeated Annotation Investigation

### Image 0063.jpg
- Two annotation records exist.
- English and Bangla descriptions are substantially similar.
- Differences mainly concern punctuation and spacing.
- Decision: Preserve both records and flag as a near-duplicate.

### Image 0185.jpg
- Two annotation records exist.
- The English descriptions contain substantially different medicine lists.
- Visual handwriting is difficult to read confidently.
- Decision: Preserve both records and flag for manual annotation verification.

### Image 0676.jpeg
- Two annotation records exist.
- The English descriptions contain substantially different medicine lists.
- Visual handwriting is difficult to read confidently.
- Decision: Preserve both records and flag for manual annotation verification.

### Image 0856.jpeg
- Two annotation records exist.
- English and Bangla descriptions are identical.
- Decision: Preserve both original records and flag as an exact duplicate.

## 4. Unannotated Images

The following images have no corresponding annotation records:

- 0186.jpg
- 0674.jpeg
- 0747.jpeg

These images should be excluded from supervised OCR evaluation until suitable ground-truth annotations are independently prepared.

## 5. Data Integrity and Handling Decisions

1. The original CSV and image files must remain unchanged.
2. Duplicate annotation records must not be silently deleted.
3. Conflicting descriptions must not be merged or selected without reliable verification.
4. Filename corrections must be recorded separately from original filenames.
5. Unannotated images must not be included in supervised evaluation.
6. All annotation corrections require documented verification.
7. Patient-identifying information must not be exposed in project outputs.

## 6. Research Limitations

- The dataset contains bilingual Bangla and English descriptions.
- Its README has an inconsistency: the abstract mentions 600 images, while the dataset overview and Version 2 archive contain 1,000 images.
- The dataset's annotations may contain duplicate or conflicting records.
- Visual inspection alone did not resolve the conflicting records.
- Dataset transcription quality has not yet been independently validated.
- These findings do not establish clinical OCR accuracy.

## 7. Next Actions

1. Build a separate validated annotation index.
2. Preserve all original annotation records and their source row numbers.
3. Flag conflicts and duplicates for manual review.
4. Separate English and Bangla transcription evaluation.
5. Establish a reliable verified subset before model training or evaluation.

## 8. Conclusion

The Mendeley Version 2 dataset is a potentially useful research resource for MediScan AI. Its image integrity is good based on the initial checks, but annotation inconsistencies require careful handling before supervised training and meaningful OCR evaluation.
