# Phase 1 Data-Quality Report

- **Inspected directory:** `C:\Users\Admin\Documents\GitHub\hospital_ai\writable\_drive_dl`
- **Case folders found:** 100
- **Total PDFs:** 606 (Readable: 508, Zero-byte: 98, Invalid header: 0)
- **PDF Text vs OCR:** Selectable-text: 18, OCR-required/scanned: 490, Unknown/error: 0
- **Duplicate PDF hash groups:** 0 (Extra duplicate files: 0)
- **PNG files:** 97
- **Metadata / Truth JSONs:** meta=92, classification=70, admission_done=74, bill_truth=73
- **Valid positive bill amounts:** 73 (Missing/zero: 0)
- **Explicit billing-mode labels (`package` vs `open`):** 0
- **External evaluation cases checked:** 0 (Verified ID overlap: 0)

## Identified Issues & Gaps

- Found 98 zero-byte PDF files requiring re-download or exclusion.
- Found 16 zero-byte JSON files requiring exclusion.
- Bill truth JSON files do not contain explicit package vs open_billing labels; label alignment from verified ECOIN admission records or rate-card reconciliation is required.
- External 115-case evaluation dataset not yet loaded; overlap check pending.
