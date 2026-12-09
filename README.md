# 期末專案資料說明（Adult Income ＆ Hotel Booking Demand）

這個資料夾放的是**已經前處理好、可以直接丟進模型**的資料。兩個資料集都已經：

- 清洗完畢（缺失值、異常值、重複列、洩漏欄位都處理過）
- 切好訓練集 / 測試集（80% / 20%，依目標變數分層抽樣，`random_state = 42`）
- 類別欄位轉成 pandas 的 `category` 型別

**建模時不需要再做 one-hot、標準化，也不要重新切分**，直接讀檔就能用。

前處理的完整過程和每個判斷的理由，請看：

- `preprocess_adult.ipynb`
- `preprocess_hotel.ipynb`

兩份 notebook 最後都有一張「處理紀錄（Decision Log）」。

---

## 1. 檔案清單

放在 `data/processed/` 底下：

| 檔案 | 內容 | 筆數 × 欄數 |
|---|---|---|
| `adult_train.pkl` / `adult_train.csv` | Adult 訓練集 | 39,073 × 13 |
| `adult_test.pkl` / `adult_test.csv` | Adult 測試集 | 9,769 × 13 |
| `hotel_train.pkl` / `hotel_train.csv` | Hotel 訓練集 | 69,780 × 27 |
| `hotel_test.pkl` / `hotel_test.csv` | Hotel 測試集 | 17,446 × 27 |
| `hotel_meta.json` | Hotel 的欄位清單：目標欄位、類別欄位、疑似洩漏欄位 | — |

欄數都包含目標欄位：Adult 是 12 個特徵加 `target`，Hotel 是 26 個特徵加 `is_canceled`。

### `.pkl` 和 `.csv` 的差別

- **`.pkl`（建模請用這個）**：會把欄位型別一起存下來，讀回來類別欄位就已經是 `category`。
- **`.csv`（只是方便用 Excel 打開看）**：純文字，不會記住型別。讀回來類別欄位會變成字串，而像 Hotel 的 `agent`（旅行社代碼 `9`、`240`）會被當成**數字**，模型就會誤以為它有大小關係。

> ⚠️ 這批 `.pkl` 是用 pandas 3.x 產生的。如果你的 pandas 版本不同、讀不進來，請改用第 2.3 節的 csv 讀法。

---

## 2. 使用方式

### 2.1 讀取資料

```python
import json
import pandas as pd

DATA_DIR = "data/processed"

def load_data(name, exclude_leakage=False):
    """
    name: "adult" 或 "hotel"
    exclude_leakage: 只對 hotel 有效。True → 把「疑似洩漏」的欄位排除在特徵之外
    回傳 X_train, y_train, X_test, y_test
    """
    train = pd.read_pickle(f"{DATA_DIR}/{name}_train.pkl")
    test = pd.read_pickle(f"{DATA_DIR}/{name}_test.pkl")

    target = "target" if name == "adult" else "is_canceled"
    drop = [target]

    if name == "hotel" and exclude_leakage:
        with open(f"{DATA_DIR}/hotel_meta.json", encoding="utf-8") as f:
            drop += json.load(f)["suspected_leakage"]

    features = [c for c in train.columns if c not in drop]
    return train[features], train[target], test[features], test[target]


X_train, y_train, X_test, y_test = load_data("adult")
# X_train, y_train, X_test, y_test = load_data("hotel", exclude_leakage=True)
```

### 2.2 丟進模型

```python
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

# XGBoost：一定要加 enable_categorical=True，它才會把 category 欄位當類別處理
xgb_clf = xgb.XGBClassifier(tree_method="hist", enable_categorical=True, random_state=42)
xgb_clf.fit(X_train, y_train)
print("XGBoost AUC:", roc_auc_score(y_test, xgb_clf.predict_proba(X_test)[:, 1]))

# EBM：會自動讀 category 型別，當成名目變數
ebm = ExplainableBoostingClassifier(random_state=42)
ebm.fit(X_train, y_train)
print("EBM AUC:", roc_auc_score(y_test, ebm.predict_proba(X_test)[:, 1]))
```

### 2.3 如果 `.pkl` 讀不進來：改用 csv

```python
CAT_COLS = {
    "adult": ["workclass", "marital_status", "occupation", "relationship",
              "race", "sex", "native_country"],
    "hotel": ["hotel", "meal", "country", "market_segment", "distribution_channel",
              "reserved_room_type", "deposit_type", "agent", "customer_type"],
}

def load_csv(name):
    cats = CAT_COLS[name]
    # dtype=str：先把類別欄位一律當文字讀，避免 agent 這種代碼被讀成數字
    train = pd.read_csv(f"{DATA_DIR}/{name}_train.csv", dtype={c: str for c in cats})
    test = pd.read_csv(f"{DATA_DIR}/{name}_test.csv", dtype={c: str for c in cats})
    for c in cats:
        train[c] = train[c].astype("category")
        # 測試集要用「訓練集的類別清單」，兩邊的類別編號才會一致
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)
    return train, test
```

### 2.4 使用上的約定

1. **不要重新切分 train / test**：兩個模型、所有組員都用同一份切分，結果才能互相比較。
2. **調參數只用訓練集**（例如在 `X_train` 上做 cross-validation），測試集只留給最後評估。
3. **不需要 one-hot、不需要標準化**：XGBoost 和 EBM 都是樹模型。保留原始單位，解釋圖的 x 軸才看得懂（例如 `age` 就是歲數）。
4. **評估指標建議看 AUC、F1**，不要只看 accuracy。Adult 正類約 24%，Hotel 正類約 27.5%，accuracy 會被多數類拉高。

---

## 3. 共通的處理規則（兩個資料集都適用）

| 規則 | 說明 |
|---|---|
| 缺失值 → `"Missing"` | 類別欄位的缺失沒有刪掉，也沒有用眾數補，而是當成一個獨立類別，因為缺失本身帶有資訊 |
| 稀有類別 → `"Other"` | 在**訓練集**中佔比 < 0.5% 的類別，合併成 `"Other"`。**例外**：如果某欄只有一個稀有類別，合併沒有意義（等於只是改名），所以保留原名 |
| 測試集的新類別 | 測試集若出現訓練集沒有的類別，也會被歸到 `"Other"` |
| 類別順序 | `category` 的類別清單依字母排序，**不代表大小關係** |

---

## 4. Adult Income

### 4.1 資料背景

- **來源**：OpenML `adult`（data_id = 1590），即 UCI Adult / Census Income 資料集
- **原始出處**：Barry Becker 從 1994 年美國人口普查資料庫擷取，篩選條件是年齡 > 16、收入 > 100、權重 > 1、每週工時 > 0
- **規模**：原始 48,842 筆
- **預測目標**：年收入是否超過 5 萬美元

### 4.2 欄位定義

| 欄位 | 型別 | 定義 | 值 / 單位 |
|---|---|---|---|
| `target` | 0/1 | **目標變數**：年收入是否 > 50K 美元 | 1 = >50K（約 24%），0 = ≤50K |
| `age` | 整數 | 年齡 | 歲。90 是上限值，90 歲以上都記為 90 |
| `workclass` | 類別 | 雇用類型 | 見下方說明 |
| `education_num` | 整數 | 教育程度（已編好順序的數字） | 1–16，見下方對照表 |
| `marital_status` | 類別 | 婚姻狀態 | 見下方說明 |
| `occupation` | 類別 | 職業類別 | Tech-support、Craft-repair（技術修繕）、Other-service、Sales、Exec-managerial（主管管理）、Prof-specialty（專業人員）、Handlers-cleaners（搬運清潔）、Machine-op-inspct（機械操作檢驗）、Adm-clerical（行政文書）、Farming-fishing、Transport-moving（運輸）、Priv-house-serv（家庭幫傭）、Protective-serv（保全警消）、Armed-Forces（軍人）、`Missing` |
| `relationship` | 類別 | 此人在家戶中的角色 | Husband、Wife、Own-child（子女）、Other-relative（其他親屬）、Not-in-family（非家庭成員）、Unmarried（官方文件沒有詳細定義） |
| `race` | 類別 | 種族 | White、Black、Asian-Pac-Islander、Amer-Indian-Eskimo、Other |
| `sex` | 類別 | 性別 | Male、Female |
| `capital_gain` | 整數 | 當年度資本利得 | 美元。約 92% 是 0；99999 是上限值 |
| `capital_loss` | 整數 | 當年度資本損失 | 美元。約 95% 是 0 |
| `hours_per_week` | 整數 | 每週工作時數 | 小時。99 是上限值 |
| `native_country` | 類別 | 出生國家 | United-States、Mexico、Philippines、`Missing`、`Other` |

**`workclass` 的值**

| 值 | 意思 |
|---|---|
| Private | 私人企業 |
| Self-emp-not-inc | 自雇，事業沒有登記為公司 |
| Self-emp-inc | 自雇，事業有登記為公司 |
| Federal-gov | 聯邦政府 |
| State-gov | 州政府 |
| Local-gov | 地方政府 |
| `Missing` | 原始資料缺失 |
| `Other` | 由 Without-pay（無薪工作）和 Never-worked（從未工作）合併而來 |

**`marital_status` 的值**

| 值 | 意思 |
|---|---|
| Married-civ-spouse | 已婚，配偶為一般平民 |
| Married-AF-spouse | 已婚，配偶為軍人（Armed Forces） |
| Married-spouse-absent | 已婚，但配偶不同住 |
| Separated | 分居 |
| Divorced | 離婚 |
| Widowed | 喪偶 |
| Never-married | 未婚 |

**`education_num` 對照表**

| 值 | 學歷 | 值 | 學歷 |
|---|---|---|---|
| 1 | Preschool（學前） | 9 | HS-grad（高中畢業） |
| 2 | 1st–4th 年級 | 10 | Some-college（讀過大學但未畢業） |
| 3 | 5th–6th 年級 | 11 | Assoc-voc（副學士，職業類） |
| 4 | 7th–8th 年級 | 12 | Assoc-acdm（副學士，學術類） |
| 5 | 9th 年級 | 13 | Bachelors（學士） |
| 6 | 10th 年級 | 14 | Masters（碩士） |
| 7 | 11th 年級 | 15 | Prof-school（專業學院，如法學院、醫學院） |
| 8 | 12th 年級（未畢業） | 16 | Doctorate（博士） |

### 4.3 前處理重點

| 處理 | 說明 |
|---|---|
| 刪除 `education` | 跟 `education_num` 一對一重複，只保留有順序的數字版本 |
| 刪除 `fnlwgt` | 普查的抽樣權重（這筆樣本代表多少人），不是個人特徵 |
| 缺失值 | `workclass`、`occupation`（約 5.7%）、`native_country`（1.8%）→ `"Missing"`。缺失者的高收入比例只有約 9%，明顯偏低 |
| 重複列 52 筆 | 保留：普查資料沒有個人 ID，可能是不同的人剛好所有欄位都一樣 |
| 上限值 | `capital_gain` = 99999、`hours_per_week` = 99、`age` = 90 保留不處理 |
| 欄位名稱 | 原始名稱的 `-` 改成 `_`（`education-num` → `education_num`） |

### 4.4 注意事項

- **`race` 的 `Other` 是原始資料就有的類別**，不是稀有類別合併出來的，解讀時不要跟其他欄位的 `Other` 混淆。
- `race`、`sex` 是敏感屬性，目前保留在特徵裡，可以拿來做公平性的討論。

---

## 5. Hotel Booking Demand

### 5.1 資料背景

- **來源**：Kaggle `jessemostipak/hotel-booking-demand`
- **原始論文**：Antonio, de Almeida & Nunes（2019），*Data in Brief*
- **資料內容**：葡萄牙兩間飯店的訂房紀錄，一間城市飯店、一間度假飯店，入住日期從 2015/07/01 到 2017/08/31，已入住和已取消的訂單都在內
- **規模**：原始 119,390 筆；去除重複和不合理紀錄後剩 87,226 筆
- **觀察時間點**：論文作者把每筆資料的時間點設在入住前一天
- **預測目標**：這筆訂房會不會被取消
- **預測情境**：假設我們在**訂房成立的當下**做預測，所以只能使用訂房當下就知道的資訊

### 5.2 欄位定義

欄位定義參考原始論文的變數表（Table 1）。

#### 目標變數

| 欄位 | 型別 | 定義 |
|---|---|---|
| `is_canceled` | 0/1 | **目標變數**：1 = 訂房被取消（約 27.5%），0 = 未取消 |

#### 飯店與時間

| 欄位 | 型別 | 定義 |
|---|---|---|
| `hotel` | 類別 | City Hotel（城市飯店）、Resort Hotel（度假飯店） |
| `lead_time` | 整數 | 訂房日到預計入住日相隔的天數 |
| `arrival_month` | 整數 | 預計入住月份，1–12。**前處理新增**，由原始的月份文字轉換而來 |
| `arrival_weekday` | 整數 | 預計入住日是星期幾，0 = 週一 … 6 = 週日。**前處理新增**，由原始的年、月、日算出 |
| `stays_in_weekend_nights` | 整數 | 住宿（或預訂）晚數中，週末（週六、週日）的晚數 |
| `stays_in_week_nights` | 整數 | 住宿（或預訂）晚數中，平日（週一到週五）的晚數 |

#### 人數與需求

| 欄位 | 型別 | 定義 |
|---|---|---|
| `adults` | 整數 | 大人人數 |
| `children` | 整數 | 小孩人數（付費和不付費的小孩加總） |
| `babies` | 整數 | 嬰兒人數 |
| `meal` | 類別 | 餐食方案：BB = 含早餐；HB = 半膳（早餐加一餐）；FB = 全膳（三餐）；SC = 不含餐 |
| `required_car_parking_spaces` | 整數 | 需要的停車位數 ⚠️ 疑似洩漏 |
| `total_of_special_requests` | 整數 | 特殊需求的數量（例如雙床、高樓層） |

#### 客人背景

| 欄位 | 型別 | 定義 |
|---|---|---|
| `country` | 類別 | 客人國籍，ISO 三碼（PRT = 葡萄牙，GBR = 英國…）⚠️ 疑似洩漏 |
| `customer_type` | 類別 | Transient = 一般散客；Transient-Party = 散客，但跟其他散客訂單有關聯；Group = 團體；Contract = 有合約的客戶 |
| `is_repeated_guest` | 0/1 | 是否為回頭客（下訂前系統裡已有此客人的檔案） |
| `previous_cancellations` | 整數 | 同一位客人以前取消過的訂單數 |
| `previous_bookings_not_canceled` | 整數 | 同一位客人以前沒取消的訂單數 |

`country` 保留了訓練集佔比 ≥ 0.5% 的 20 個國家碼：AUT、BEL、BRA、CHE、CHN、CN、DEU、ESP、FRA、GBR、IRL、ITA、NLD、NOR、POL、PRT、ROU、RUS、SWE、USA。另外兩個類別是 `Missing`（原始缺失）和 `Other`（其餘國家）。`CN` 是原始資料裡就有的非標準代碼，不是 ISO 三碼，含義不明。

#### 訂房管道

| 欄位 | 型別 | 定義 |
|---|---|---|
| `market_segment` | 類別 | 市場區隔：Online TA（線上旅行社）、Offline TA/TO（實體旅行社 / 旅遊業者）、Groups、Direct、Corporate、Complementary（招待）、`Other`（由 Aviation 和原始的 Undefined 合併） |
| `distribution_channel` | 類別 | 銷售通路：TA/TO、Direct、Corporate、`Other`（由 GDS 和原始的 Undefined 合併） |
| `agent` | 類別 | 經手的旅行社代碼（已匿名化，數字只是名字，沒有大小意義）。保留了 16 個常見代碼；`No_agent` = 沒透過旅行社；`Other` = 其餘旅行社 |
| `has_company` | 0/1 | 是否為公司下訂或付款。**前處理新增**，由原始的 `company` 欄位轉換：原欄位 94% 缺失、有 353 種代碼，所以只保留「有沒有」 |

`market_segment` 側重「客人是哪一類」，`distribution_channel` 側重「訂單從哪條通路進來」，兩欄高度相關。

#### 房型、付款、金額

| 欄位 | 型別 | 定義 |
|---|---|---|
| `reserved_room_type` | 類別 | 預訂的房型代碼 A–H、L（已匿名化） |
| `deposit_type` | 類別 | 押金類型，見下方說明 |
| `booking_changes` | 整數 | 從下訂到入住或取消之間，訂單被修改的次數（人數、日期、晚數、房型、餐食）⚠️ 疑似洩漏 |
| `days_in_waiting_list` | 整數 | 訂單在候補名單上等了幾天才被確認 ⚠️ 疑似洩漏 |
| `adr` | 浮點數 | Average Daily Rate，平均每晚房價：住宿相關交易總額除以住宿晚數（依美國飯店住宿協會的會計標準） |

**`deposit_type` 的值**

| 值 | 意思 |
|---|---|
| No Deposit | 沒有付押金 |
| Non Refund | 已付金額 ≥ 住宿總價 |
| Refundable | 有付款，但金額低於住宿總價 |

### 5.3 資料洩漏（Data Leakage）

**確定洩漏，已刪除：**

| 欄位 | 原因 |
|---|---|
| `reservation_status` | 最終狀態（Canceled / Check-Out / No-Show），跟目標變數一一對應 |
| `reservation_status_date` | 取消日或退房日，訂房當下不存在 |
| `assigned_room_type` | 入住時才分配的房型；房型被換過的訂單取消率只有約 5% |

**疑似洩漏，保留在檔案中，記錄在 `hotel_meta.json` 的 `suspected_leakage`：**

| 欄位 | 現象 |
|---|---|
| `required_car_parking_spaces` | 有停車需求的 7,416 筆訂房，取消數是 0，可能是到店時才登記 |
| `booking_changes` | 累計到入住或取消為止的修改次數，不是訂房當下的值 |
| `days_in_waiting_list` | 同上，是累計值 |
| `country` | 國籍常在 check-in 時才更正，取消的訂單容易停在預設值 PRT（PRT 取消率 56.6%，其他國家 23.6%） |

建模時可以用 `load_data("hotel", exclude_leakage=True)` 排除這些欄位。建議兩種版本都跑，比較拿掉後 AUC 掉多少，這本身就是可解釋性的討論素材。

### 5.4 前處理重點

| 處理 | 說明 |
|---|---|
| 刪除完全重複列 | 共 31,994 筆（26.8%），多半是團體訂房拆成一模一樣的多筆紀錄。保留的話，同一團會同時出現在 train 和 test，測試分數會偏高。**代價**：取消率從 37% 變成 27.5% |
| 刪除不合理紀錄 | 去重後共 170 筆：總人數 = 0、`adr` < 0、`adr` = 5400（明顯輸入錯誤）、嬰兒數 9–10 |
| 保留的特殊值 | `adr` = 0（可能是招待房）、住 0 晚（可能是日間使用房） |
| 缺失值 | `children` 4 筆補 0；`agent` 缺失 → `No_agent`（代表沒透過旅行社，不是真的缺）；`country` 缺失 → `Missing` |
| `meal` 的 Undefined | 依資料說明，跟 SC 意思相同，併入 SC |
| 日期欄位 | 刪除 `arrival_date_year`（只有 2015–2017，且頭尾不是完整年度，無法推廣）、`arrival_date_week_number`、`arrival_date_day_of_month`；月份轉成 1–12；新增星期幾 |

### 5.5 注意事項

- 目前是**隨機切分**。這份資料有時間順序，比較貼近實務的做法是用前面的日期訓練、後面的日期測試，隨機切分的分數可能偏樂觀。
- `hotel` 欄位把兩間飯店混在一起。兩間的取消率不同（城市飯店較高），解釋時可以分開看。

---

## 6. 參考資料

- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
- Becker, B., & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
- OpenML adult（data_id = 1590）：https://www.openml.org/search?type=data&id=1590
- Kaggle Hotel booking demand：https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
