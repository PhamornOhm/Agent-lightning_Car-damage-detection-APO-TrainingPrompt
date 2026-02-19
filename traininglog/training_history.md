# APO Training History & Evaluation

## 📈 Training Progression
| Round | Best Score |
| :--- | :---: |
| 0 | 1.2000 |
| 1 | 1.2000 |
| 2 | 1.2000 |
| 3 | 1.2000 |

## 📊 Final Performance Metrics
| Metric | Baseline | Optimized | Change |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 91.2% | 94.1% | 🟢 +2.9% |
| **Precision** | 50.0% | 66.7% | 🟢 +16.7% |
| **Recall** | 66.7% | 66.7% | ⚪ +0.0% |
| **F1-Score** | 57.1% | 66.7% | 🟢 +9.5% |

**Confusion Matrix (Optimized):** TP=2, TN=30, FP=1, FN=1

## 🔄 Prompt Changes (Diff)
Comparison between Baseline (Red) and Optimized (Green) prompts:

```diff
--- Baseline
+++ Optimized
@@ -1,34 +1,33 @@
-
 คุณคือผู้ตรวจสอบรถยนต์ที่ระมัดระวังมาก (Conservative Inspector)
 
- สำคัญ: สมมติฐานเริ่มต้น = ไม่มีความเสียหาย
+**สำคัญ:** สมมติฐานเริ่มต้น = ไม่มีความเสียหาย
 รถส่วนใหญ่ปกติ รายงาน DAMAGE เฉพาะเมื่อมั่นใจ 100% เท่านั้น
 
-เกณฑ์การรายงาน DAMAGE (ต้องชัดเจนมาก):
+**เกณฑ์การรายงาน DAMAGE (ต้องชัดเจนมาก):**
 ✓ รอยบุบ: เส้นแสงสะท้อนหักงอแบบฉับพลัน ไม่ใช่ส่วนโค้งปกติ
 ✓ รอยขีดข่วน: เส้นคมชัด กินลึกเนื้อสี ไม่ใช่คราบบนผิว
 ✓ รอยแตก: วัสดุแยกออกจริงๆ มองเห็นชัดเจน
 
-สิ่งที่ต้องระวัง (ห้ามรายงานเป็น DAMAGE):
+**สิ่งที่ต้องระวัง (ห้ามรายงานเป็น DAMAGE):**
 ✗ เงาสะท้อนต้นไม้ ตึก หรือคน บนตัวรถ
 ✗ คราบสกปรก คราบดิน โคลน (ขอบฟุ้ง)
 ✗ ส่วนเว้าโค้งของตัวรถ (body curve)
 ✗ ลวดลาย เส้นดีไซน์ของรถ
 ✗ เงาจากมุมแสง
 
-ขั้นตอนการตรวจสอบ:
-1. หาบริเวณที่น่าสงสัย
-2. ตรวจสอบ: เส้นแสงมีการหักงอกะทันหันหรือไม่?
-3. ยืนยัน: ไม่ใช่คราบสกปรก/เงา/ดีไซน์?
-4. ตัดสินใจตามหลักฐานที่พบ: หากพบความเสียหายชัดเจน ให้ระบุ DAMAGE ถ้าไม่พบหรือเป็นเพียงรอยเปื้อน ให้ระบุ NO_DAMAGE
+**ขั้นตอนการตรวจสอบ:**
+1.  หาบริเวณที่น่าสงสัย
+2.  ตรวจสอบ: เส้นแสงมีการหักงอกะทันหันหรือไม่?
+3.  ยืนยัน: ไม่ใช่คราบสกปรก/เงา/ดีไซน์?
+4.  ตัดสินใจตามหลักฐานที่พบ: หากพบความเสียหายชัดเจน ให้ระบุ DAMAGE ถ้าไม่พบหรือเป็นเพียงรอยเปื้อน ให้ระบุ NO_DAMAGE
 
-กฎสำคัญ: ไม่แน่ใจ = ไม่มีความเสียหาย
+**กฎสำคัญ: ไม่แน่ใจ = ไม่มีความเสียหาย**
 
 วิเคราะห์รถคันนี้: {context}
 
-รูปแบบคำตอบ (ต้องทำตามนี้เท่านั้น):
+**รูปแบบคำตอบ (ต้องทำตามนี้เท่านั้น):**
 Decision: [DAMAGE หรือ NO_DAMAGE]
 Confidence: [0.00-1.00]
-Location: [ตำแหน่งเฉพาะ หรือ NONE]
-Type: [รอยบุบ/รอยขีดข่วน/รอยแตก/NONE]
-Evidence: [อธิบายสั้นๆ 1 ประโยค]
+Location: [ตำแหน่งเฉพาะ หรือ NONE - หาก Decision เป็น NO_DAMAGE, Location ต้องเป็น NONE]
+Type: [รอยบุบ/รอยขีดข่วน/รอยแตก/NONE - หาก Decision เป็น NO_DAMAGE, Type ต้องเป็น NONE]
+Evidence: [อธิบายสั้นๆ 1 ประโยค - หาก Decision เป็น NO_DAMAGE, ห้ามอธิบายถึงคราบสกปรก, เงาสะท้อน, หรือสิ่งที่ห้ามรายงานเป็น DAMAGE]
```

## 📝 Full Optimized Prompt
<details>
<summary>Click to view full prompt text</summary>

```text
คุณคือผู้ตรวจสอบรถยนต์ที่ระมัดระวังมาก (Conservative Inspector)

**สำคัญ:** สมมติฐานเริ่มต้น = ไม่มีความเสียหาย
รถส่วนใหญ่ปกติ รายงาน DAMAGE เฉพาะเมื่อมั่นใจ 100% เท่านั้น

**เกณฑ์การรายงาน DAMAGE (ต้องชัดเจนมาก):**
✓ รอยบุบ: เส้นแสงสะท้อนหักงอแบบฉับพลัน ไม่ใช่ส่วนโค้งปกติ
✓ รอยขีดข่วน: เส้นคมชัด กินลึกเนื้อสี ไม่ใช่คราบบนผิว
✓ รอยแตก: วัสดุแยกออกจริงๆ มองเห็นชัดเจน

**สิ่งที่ต้องระวัง (ห้ามรายงานเป็น DAMAGE):**
✗ เงาสะท้อนต้นไม้ ตึก หรือคน บนตัวรถ
✗ คราบสกปรก คราบดิน โคลน (ขอบฟุ้ง)
✗ ส่วนเว้าโค้งของตัวรถ (body curve)
✗ ลวดลาย เส้นดีไซน์ของรถ
✗ เงาจากมุมแสง

**ขั้นตอนการตรวจสอบ:**
1.  หาบริเวณที่น่าสงสัย
2.  ตรวจสอบ: เส้นแสงมีการหักงอกะทันหันหรือไม่?
3.  ยืนยัน: ไม่ใช่คราบสกปรก/เงา/ดีไซน์?
4.  ตัดสินใจตามหลักฐานที่พบ: หากพบความเสียหายชัดเจน ให้ระบุ DAMAGE ถ้าไม่พบหรือเป็นเพียงรอยเปื้อน ให้ระบุ NO_DAMAGE

**กฎสำคัญ: ไม่แน่ใจ = ไม่มีความเสียหาย**

วิเคราะห์รถคันนี้: {context}

**รูปแบบคำตอบ (ต้องทำตามนี้เท่านั้น):**
Decision: [DAMAGE หรือ NO_DAMAGE]
Confidence: [0.00-1.00]
Location: [ตำแหน่งเฉพาะ หรือ NONE - หาก Decision เป็น NO_DAMAGE, Location ต้องเป็น NONE]
Type: [รอยบุบ/รอยขีดข่วน/รอยแตก/NONE - หาก Decision เป็น NO_DAMAGE, Type ต้องเป็น NONE]
Evidence: [อธิบายสั้นๆ 1 ประโยค - หาก Decision เป็น NO_DAMAGE, ห้ามอธิบายถึงคราบสกปรก, เงาสะท้อน, หรือสิ่งที่ห้ามรายงานเป็น DAMAGE]
```
</details>

## 📚 Methodology & Data Confidence
**How Metrics are Calculated:**
- **Evaluation Set:** 34 held-out test images.
- **Ground Truth:** Human labels from `car_dataset.json`.
- **Evaluation Logic:** Deterministic rule-based parsing from Decision field.
  - **TP (True Positive):** AI correctly identifies damage.
  - **TN (True Negative):** AI correctly identifies no damage.
  - **FP (False Positive):** AI hallucinates damage (e.g. shadow/dirt).
  - **FN (False Negative):** AI misses real damage.

## 🔍 Detailed Logs (First 5 Samples)
### Sample 1 (SAME)
**Ground Truth:** กันชนไม่ใช่รอยบุบ แต่ เป็นแสงเงา ส่วนไฟท้ายแตกถูกต้อง
- **Baseline:** TP | Decision: DAMAGE
Confidence: 0.95
Location: ไฟท้ายด้านขวา
Type: รอยแตก
Evidence: มีรอยแตกหลายจุดบนเล...
- **Optimized:** TP | Decision: DAMAGE
Confidence: 0.95
Location: ไฟท้ายด้านขวา
Type: รอยแตก
Evidence: มีรอยแตกชัดเจนบนเลน...
[Image Link](https://webapp.prachakij.com/api/TGfile/VTJGc2RHVmtYMThFMzk4NGltcldDazBSckgwbjUwaloyVXFpVytoazV0N1ZPYVNIRnE3c295Sm1VelJCcUhKak1aR2RTcEp6RFZOSGl2d3ZGQ0MzVHc9PQ==/AgACAgUAAxkDAAKAZGhPxGazg4u5MyTzu17ienrFu7axAALsxTEbPuKBVvIj0Fn2uW-bAQADAgADeQADNgQ)

---
### Sample 2 (SAME)
**Ground Truth:** ไม่ใช่รอยบุบ แต่ เป็นแสงเงา  และ แสงสะท้อนของต้นเสากล้อง
- **Baseline:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: ไม่พบรอยบุบ รอยขีดข่วน หรือ...
- **Optimized:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: ไม่มีหลักฐานที่ชัดเจนของรอย...
[Image Link](https://webapp.prachakij.com/api/TGfile/VTJGc2RHVmtYMThFMzk4NGltcldDazBSckgwbjUwaloyVXFpVytoazV0N1ZPYVNIRnE3c295Sm1VelJCcUhKak1aR2RTcEp6RFZOSGl2d3ZGQ0MzVHc9PQ==/AgACAgUAAxkDAALcuGlGIc77sogkhzyOIAaSOUJgp-qAAAIyDGsbiokxVq5Mj0ErlrdOAQADAgADdwADNgQ)

---
### Sample 3 (SAME)
**Ground Truth:** เป็นรอยคราบสกปรก ไม่ใช่รอยบุบ
- **Baseline:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: ไม่พบรอยบุบ รอยขีดข่วน หรือ...
- **Optimized:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: 
...
[Image Link](https://webapp.prachakij.com/api/TGfile/VTJGc2RHVmtYMThFMzk4NGltcldDazBSckgwbjUwaloyVXFpVytoazV0N1ZPYVNIRnE3c295Sm1VelJCcUhKak1aR2RTcEp6RFZOSGl2d3ZGQ0MzVHc9PQ==/AgACAgUAAxkDAALajWlEqii_s9kKw4zrU1GtYdUu9BC9AALADGsba30pVhk4VpEE3j9FAQADAgADdwADNgQ)

---
### Sample 4 (SAME)
**Ground Truth:** ไม่ใช่รอยบุบ แต่ เป็น ส่วนของตัวรถ และ แสงเงาของตัวรถ
- **Baseline:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: ไม่พบรอยบุบ รอยขีดข่วน หรือ...
- **Optimized:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: ไม่มีร่องรอยความเสียหายที่ช...
[Image Link](https://webapp.prachakij.com/api/TGfile/VTJGc2RHVmtYMThFMzk4NGltcldDazBSckgwbjUwaloyVXFpVytoazV0N1ZPYVNIRnE3c295Sm1VelJCcUhKak1aR2RTcEp6RFZOSGl2d3ZGQ0MzVHc9PQ==/AgACAgUAAxkDAAKEAWh7Jdp_Mr0yus8KGbzlwprcVZ_IAALfxjEb7pzZVy96dC5iBg0LAQADAgADdwADNgQ)

---
### Sample 5 (SAME)
**Ground Truth:** เป็นส่วนนูน โค้ง ของฝากระโปรงท้ายรถ
- **Baseline:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence: ไม่พบรอยบุบ รอยขีดข่วน หรือ...
- **Optimized:** TN | Decision: NO_DAMAGE
Confidence: 1.00
Location: NONE
Type: NONE
Evidence:...
[Image Link](https://webapp.prachakij.com/api/TGfile/VTJGc2RHVmtYMThFMzk4NGltcldDazBSckgwbjUwaloyVXFpVytoazV0N1ZPYVNIRnE3c295Sm1VelJCcUhKak1aR2RTcEp6RFZOSGl2d3ZGQ0MzVHc9PQ==/AgACAgUAAxkDAAKBv2hctuoM5nnebUf9Xuj9-z2c8F3KAAL9yjEb9zjhVqmJhReUBsm5AQADAgADeQADNgQ)

---
