# WealthWell — Portfolio Risk Intelligence (MVP ตาม Spec v3.1)

*Know Your Portfolio Risk Before You Trade.* — เครื่องมือแสดงความเสี่ยงของพอร์ต และจำลองว่าแผนเพิ่มหุ้นหนึ่งครั้งเปลี่ยนความเสี่ยงรวมอย่างไร **ไม่ใช่คำแนะนำการลงทุน**

## เริ่มใช้งาน

```bash
pip install -r requirements.txt
python -m pytest -q                       # unit tests (ใช้ข้อมูลจำลองเท่านั้น)
streamlit run app.py                      # UI — ค่าเริ่มต้น data.mode = synthetic
python run_model.py                       # สรุปผลทาง command line
```

**ข้อมูลจริง (บนเครื่องทีม / Colab เท่านั้น):** เปิด `notebooks/colab_run.ipynb` ใน Colab แล้ว mount Drive
หรือรันเอง:

```bash
python run_model.py --mode csv --prices /content/drive/MyDrive/Trinity/SET100.csv \
    --sector-map /content/drive/MyDrive/Trinity/sector_map.csv
python -m src.backtest --mode csv         # backtest เต็มรูปแบบ → results/
```

ถ้าไฟล์ราคาเป็น `.xlsx` ให้ชี้ `--prices` ไปที่ไฟล์ `.xlsx` ระบบจะอ่านชีต `EOD` (แก้ได้ที่ `data.prices_sheet`; ชีต `*_Wide` ไม่ได้ใช้)
ตั้งค่าผ่าน environment ได้เช่นกัน: `WEALTHWELL_MODE`, `WEALTHWELL_PRICES_PATH`, `WEALTHWELL_SECTOR_MAP`

## กฎการใช้ข้อมูล (spec §3.8)

- ใช้ภายในทีมเท่านั้น repo ต้องเป็น **private** · `data/raw/` และ `results/` อยู่ใน `.gitignore`
- **เว็บ/แอปที่คนนอก (รวมถึงกรรมการ) เข้าถึงได้ ต้องใช้ `data.mode: synthetic`** ซึ่งจะแสดงแถบ "ข้อมูลจำลองสำหรับเดโม" ทุกหน้า ห้าม deploy สาธารณะด้วย `csv`
- ห้ามอัปโหลดไฟล์ CSV ดิบให้ AI · ตัวเลข Backtest จะขึ้นสไลด์ได้หรือไม่ ต้องถามพี่ๆ ก่อน
- `sector_map.csv` ไม่ใช่ข้อมูลลับ: คัดลอกไปไว้ที่ `data/sector_map.csv` ได้ (ใช้ทั้งโหมด csv และ synthetic — โหมด synthetic จะสร้างราคาจำลองให้หุ้นตามรายชื่อและกลุ่มในไฟล์นี้ ถ้าไม่มีไฟล์จะใช้สัญลักษณ์สมมติ เช่น BNK1)

## ข้อจำกัดของข้อมูล (ต้องแจ้งผู้ใช้)

- ข้อมูลราว 2 ปี (2024-12-02 ถึง 2026-11-30) — จำนวนวันจริงต่อหุ้นนับจากข้อมูลใน `quality_report` ไม่ได้ใส่ค่าตายตัว
- `adjClose` **ไม่ปรับปันผลเงินสด** วัน XD ราคาตกเท่าปันผล ทำให้ความผันผวนสูงเกินจริงเล็กน้อย และคำนวณ total return รวมปันผลไม่ได้ (corporate action อื่น เช่น ปันผลเป็นหุ้น/เพิ่มทุน adjClose จัดการแล้ว: DOHOME, EA, GLOBAL, SAWAD)
- **Survivorship bias:** ใช้รายชื่อ SET100 ชุดปัจจุบันย้อนหลังทั้ง 2 ปี ผล Backtest อาจดูดีกว่าความจริง
- ดัชนีเป็น **ดัชนีจำลอง SET100 (ถ่วงน้ำหนักมูลค่าตลาด) ไม่ใช่ดัชนีทางการ**
- กลุ่มอุตสาหกรรม **จัดโดยทีม** ตามปัจจัยความเสี่ยง ไม่ใช่หมวดทางการของ SET
- วันที่ไม่มีการเทรด (API ส่งราคา/ปริมาณ = 0) ถูกกรองด้วย `totalVolume > 0` ก่อนคำนวณ และตัดผลตอบแทนวันแรกหลังหยุดเกิน 5 วันทำการ
- หน่วย `dividendYield`, `volumeTurnover` เป็นเปอร์เซ็นต์ตรงๆ (6.2 = 6.2%) — ตอนนี้ไม่ได้ใช้ ถ้าใช้ต้องหาร 100

## โครงสร้าง

```
config.yaml            ค่าทุกตัว (คอลัมน์, เกณฑ์, window, bootstrap, backtest, synthetic)
src/data.py            จุดเดียวที่แตะแหล่งข้อมูล: load_prices, clean_prices, to_wide, log_returns,
                       build_market_index, quality_report  (เพิ่ม source="api" ได้ในฟังก์ชันเดียว)
src/synthetic.py       generate_synthetic_prices (factor model + ช่วงตลาดตก + หุ้นพักเทรด + หุ้นประวัติสั้น)
src/sector.py          sector map, ผลตอบแทนกลุ่ม (leave-one-out), correlation ในกลุ่ม/ข้ามกลุ่ม, 15×15
src/risk.py            concentration, Ledoit-Wolf covariance, MCR/CCR, downside corr, stress test
src/clustering.py      hierarchical clustering เทียบ sector, hidden concentration, ARI stability
src/simulate.py        analyze_portfolio, simulate_trade (before/after)
src/uncertainty.py     block bootstrap, confidence / impact labels
src/rules.py           R1–R5
src/backtest.py        walk-forward backtest → results/
src/engine.py          WealthWellEngine: โหลดข้อมูลครั้งเดียว + analyze/simulate + to_json (สำหรับต่อเว็บ)
src/charts.py          plotly figures ใช้ซ้ำได้
src/wording.py         ข้อความบังคับ + ตรวจคำต้องห้าม
src/audit.py           audit record (hash ของ input ไม่เก็บพอร์ต)
app.py                 Streamlit 4 หน้า
src/ui.py              ธีม การ์ด ป้ายสถานะ คำศัพท์ (CSS)
.streamlit/config.toml ธีมสีของ Streamlit
run_model.py           CLI / Colab
tests/                 59 tests
```

## ต่อยอดเป็นเว็บ

ใช้ `WealthWellEngine` เป็นแกน (โหลดข้อมูลครั้งเดียวตอนเริ่ม server) แล้วส่งผลผ่าน `to_json` เช่น FastAPI:

```python
from fastapi import FastAPI
from src.engine import WealthWellEngine
eng = WealthWellEngine()            # data.mode: synthetic สำหรับเว็บที่คนนอกเข้าได้
app = FastAPI()

@app.post("/simulate")
def simulate(req: dict):
    sim, rule = eng.simulate(req["holdings"], req["trade"], req["budget"])
    return {"rule": rule.to_dict(), "sim": eng.to_json(sim)}
```

ข้อความที่แสดงผู้ใช้ต้องผ่าน `src.wording.find_forbidden` (ห้าม ซื้อ/ขาย/ควร/แนะนำ/เหมาะสม/ปลอดภัย) และทุกหน้าต้องมี `DISCLAIMER`

## ผลการตรวจสอบ / สิ่งที่ต่างจากสเปก (อ่านก่อนใช้)

1. **Coverage ของช่วง 90% จะต่ำกว่า 90% มากโดยโครงสร้าง** — ช่วง bootstrap ในสเปกวัดความไม่แน่นอนของ *ค่าประมาณ σ* แต่ค่าจริงคือความผันผวน 20 วัน ซึ่งแกว่งเองราว ±27% เมื่อลองกับข้อมูลจำลอง Coverage ตามสเปกได้ราว 35–45% ขณะที่ช่วงที่รวมความแกว่งนี้ได้ราว 84–89% ระบบจึงรายงาน `coverage_predictive_diagnostic` คู่กันไว้ (ไม่ได้แทนตัวชี้วัดตามสเปก) ทีมต้องตัดสินใจว่าจะใช้ช่วงแบบไหนใน UI
2. **window 120:** ตามกฎ §3.7 (≥250 วัน = เต็มรูปแบบ) หุ้นทุกตัวใน window 120 มีได้ไม่เกิน 120 วัน → ความมั่นใจไม่เกิน "กลาง" เสมอ ทำตามตัวอักษรของสเปก
3. **MRDIYT:** สเปก §3.4 คาดว่าเหลือ ~17 วัน แต่ README ของไฟล์ระบุว่าเริ่ม 2025-11-05 ซึ่งน่าจะได้ราว 250+ วัน โค้ดนับจริงจากข้อมูล (ไม่ฮาร์ดโค้ด)
4. **คำต้องห้าม vs ข้อความบังคับ:** Disclaimer ที่สเปกบังคับมีคำว่า "แนะนำ" (ไม่ใช่คำแนะนำการลงทุน) จึงอนุญาตเฉพาะวลีนี้ · ชื่อหน้า "ตรวจก่อนซื้อ" และตัวเลือก "ขายส่วนอื่นเพื่อซื้อ" ในสเปกขัดกับกฎคำต้องห้าม จึงใช้ "จำลองแผนก่อนส่งคำสั่ง" และ "นำเงินจากหุ้นอื่นในพอร์ต" แทน · note ใน sector_map เขียนโดยทีม ระบบไม่ได้ตรวจคำ
5. **Impact label** ใช้ |Δσ%| (การลดความเสี่ยงมากก็นับเป็นผลกระทบสูง) และแสดงทิศทางแยก
6. **ดัชนี/ผลตอบแทนกลุ่ม** รวมผลตอบแทนแบบ simple ถ่วง marketCap(t−1) แล้วแปลงกลับเป็น log return
7. ใช้ **matplotlib** สร้าง PNG ของ backtest (plotly ต้องใช้ kaleido + Chrome) — เป็น library เดียวที่เพิ่มจากรายการในสเปก
8. ชื่อโฟลเดอร์โปรเจกต์ใช้ `wealthwell/` แทน `signalsense/` ในสเปก §8
9. ไฟล์ `sector_map` ที่ทีมมีอาจไม่มีคอลัมน์ `confidence`, `note` (สเปก §3.6 ต้องการ) — ระบบยอมให้ขาดได้และรายงานในหน้า About
