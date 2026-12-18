# 新手導覽

## 用途

第一次開 GUI 時的互動導覽：指出介面上的元件，部分步驟要使用者實際操作，完成後自動進到下一步。可以跳過，也可以隨時重看。

## 檔案

頁面裡的 `TOUR_KEY`、`TOUR`、`tourAuto()`，以及 `#tourBox`、`#tourSpot` 兩個元素和標題列的「導覽」按鈕。

## 怎麼運作

- `TOUR` 是步驟陣列，每步的欄位：
  - `sel`：要指的元素，可以是函式，依畫面挑可見的元素。
  - `title`、`body`：標題和說明。
  - `todo`、`done()`：要使用者做的事和完成條件。有 `todo` 的步驟會等條件成立才前進，「下一步」也能直接跳過。
  - `start()`/`end()`：進入和離開這一步時掛上或拿掉事件監聽。
- 跳過或完成會在 localStorage 的 `tsgui-tour` 留下紀錄，之後不再自動出現。
- 網址參數 `?tour=1` 強制顯示，`?tour=0` 不顯示；「導覽」按鈕重播。
- 手機版面有自己的對應：例如屬性面板在手機上是「屬性」按鈕。

## 改動時要一起改的地方

- **新增功能要不要加導覽步驟**：使用者看得到的新功能（新分頁、新按鈕、新的節點參數）至少要在相關步驟的說明裡提到。
- **新增或刪除步驟**：瀏覽器測試裡的步驟數要跟著改，包括 `test_tour_waits_for_the_user_and_moves_on` 的範圍和 `test_tour_on_phone` 的迴圈次數。
- **改元件 id**：步驟的 `sel` 指向那些 id。

## 測試

`tests/test_gui_browser.py`：`test_tour_starts_once_and_can_be_skipped`、`test_tour_waits_for_the_user_and_moves_on`、`test_tour_on_phone`。其他瀏覽器測試會先設定 localStorage 跳過導覽，除非傳 `tour=True`。
