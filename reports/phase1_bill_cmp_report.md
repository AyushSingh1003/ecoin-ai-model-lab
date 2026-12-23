# Phase 1 Data-Quality Report

- **Inspected directory:** `C:\Users\Admin\Documents\GitHub\hospital_ai\writable\_drive_bill_cmp`
- **Case folders found:** 0
- **Total PDFs:** 23 (Readable: 23, Zero-byte: 0, Invalid header: 0)
- **PDF Text vs OCR:** Selectable-text: 1, OCR-required/scanned: 22, Unknown/error: 0
- **Duplicate PDF hash groups:** 0 (Extra duplicate files: 0)
- **PNG files:** 0
- **Metadata / Truth JSONs:** meta=0, classification=0, admission_done=0, bill_truth=23
- **Valid positive bill amounts:** 23 (Missing/zero: 0)
- **Explicit billing-mode labels (`package` vs `open`):** 0
- **External evaluation cases checked:** 0 (Verified ID overlap: 0)

## Identified Issues & Gaps

- Bill truth JSON files do not contain explicit package vs open_billing labels; label alignment from verified ECOIN admission records or rate-card reconciliation is required.
- External 115-case evaluation dataset not yet loaded; overlap check pending.
