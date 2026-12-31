# Dataset Card – Mendeley Prescription Dataset

## 1. Source

Title: Image-to-Text Bilingual Dataset from Medical Prescriptions

Repository: Mendeley Data

Version: 2

DOI: 10.17632/tg2hm7n2bs.2

URL: https://data.mendeley.com/datasets/tg2hm7n2bs/2

Published: 19 January 2026

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)

## 2. Contributors

Diya Roy Badhon, Md. Arafat Islam, Umme Aiman Zim,
Yamin Hossain, Md. Milon-Ibna-Shoyab Rangon,
Saiful Islam, Tanjim Taharat Aurpa.

## 3. Dataset Description

The dataset contains handwritten medical prescription images
with English and Bangla text annotations.

Collection location: Gazipur, Bangladesh.

The dataset description states that patient names and other
identifying features were blacked out.

## 4. Local Integrity Audit

Extracted images: 1000
Readable images: 1000
Annotation records: 1001
Unique annotated image stems: 997
Images without annotations: 3

Images without annotations:
- 0186.jpg
- 0674.jpeg
- 0747.jpeg

Repeated annotation stems:
- 0063
- 0185
- 0676
- 0856

Filename mapping:
- 357 exact filename matches
- 644 filename or extension corrections
- 0 unmatched annotation records

## 5. Documentation Discrepancies

The supplied README contains an abstract referring to 600 images,
but its overview refers to 1000 images.

The official Mendeley Version 2 record confirms 1000 images.
Version 1 contained 600 images.

The README refers to annotations.csv, while the downloaded
archive contains Prescriptions_Dataset.csv.

## 6. Research Limitations

- Annotation quality requires further validation.
- Repeated annotation records must be investigated.
- Three images have no annotation records.
- English and Bangla transcriptions must be evaluated separately.
- This dataset is not a clinically validated prescription dataset.
- OCR performance on this dataset does not establish clinical safety.

## 7. Data Handling

- Original dataset files must remain unchanged.
- Do not commit dataset images or annotations to GitHub.
- Preserve source attribution when publishing research results.
- Inspect images for residual personal information before use.
- Do not use unverified OCR output to generate medication instructions.

## 8. Citation

Badhon, D. R., Islam, M. A., Zim, U. A., Hossain, Y.,
Rangon, M. M. I. S., Islam, S., & Aurpa, T. T. (2026).
Image-to-Text Bilingual Dataset from Medical Prescriptions.
Mendeley Data, Version 2.
https://doi.org/10.17632/tg2hm7n2bs.2