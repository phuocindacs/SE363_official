// Cảnh báo v2 trong lúc live: từ cấm (3 mức độ lộ), câu hỏi chưa trả lời, người xem tụt, hình, nhịp nói.
// Nạp trước app.js; $, S, esc, tc, api, toast, seek nằm ở app.js và chỉ được gọi khi đã có dữ liệu.
"use strict";

const ALERT_KIND = { cau_hoi: "Câu hỏi", xem_tut: "Người xem giảm", hinh_tinh: "Hình đứng yên", thieu_sang: "Thiếu sáng", nhip: "Nhắc nhịp" };
const ALERT_LEVEL = { 1: "Lộ hẳn", 2: "Tiếng lóng", 3: "Nói vòng" };
const VERDICTS = [["dung", "Đúng"], ["bao_nham", "Báo nhầm"]];
const FINED = ["bi_phat", "TikTok đã phạt"]; // từ đó về sau câu này thành mức 1, chỉ với shop này
const ALERTS = new Map();

const isBanned = (a) => a.kind === "tu_cam";
const alertLevel = (a) => (isBanned(a) ? (a.evidence || {}).level || 1 : 0);

function alertHtml(a) {
  const ev = a.evidence || {}, level = alertLevel(a), done = a.state === "xong";
  const say = isBanned(a) ? ev.text : ev.answer ? `${ev.text || ""} → ${ev.answer}` : ev.text;
  const state = done ? "đã xong" : a.state === "nghi_ngo" ? "cần nghe lại" : "";
  const buttons = (isBanned(a) ? [...VERDICTS, FINED] : VERDICTS).map(([v, name]) =>
    `<button type="button" data-verdict="${v}" aria-pressed="${a.verdict === v}">${name}</button>`).join("");
  return `<p class="al-head"><span class="al-tag">${esc(level ? ALERT_LEVEL[level] : ALERT_KIND[a.kind] || a.kind)}</span>
      <button type="button" class="src" data-seek="${Number(a.t)}" title="Nghe lại đoạn này">${tc(a.t)}</button>
      ${state ? `<span class="al-state">${state}</span>` : ""}</p>
    <p class="al-title">${esc(a.title)}</p>
    ${say ? `<p class="al-say">“${esc(say)}”</p>` : ""}
    ${a.suggest && !done ? `<p class="al-do">${esc(a.suggest)}</p>` : ""}
    ${ev.risk ? `<p class="note">${esc(ev.risk.replace(/^[^:]+: /, ""))}</p>` : ""}
    <div class="al-acts" role="group" aria-label="Đánh giá cảnh báo">${buttons}</div>`;
}

function renderAlerts() {
  const rows = [...ALERTS.values()].filter((a) => a.state !== "huy").sort((a, b) => b.t - a.t || (a.alert_id < b.alert_id ? -1 : 1));
  const box = $("#alerts"), seen = new Set(rows.map((a) => a.alert_id));
  for (const el of [...box.children]) if (!seen.has(el.dataset.id)) el.remove();
  let prev = null;
  for (const a of rows) {
    let el = [...box.children].find((x) => x.dataset.id === a.alert_id);
    if (!el) { el = document.createElement("li"); el.dataset.id = a.alert_id; }
    el.className = "alert" + (a.state === "xong" ? " done" : "");
    el.dataset.level = alertLevel(a) || (a.severity >= 3 ? 1 : 2);
    const html = alertHtml(a);
    if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
    const at = prev ? prev.nextElementSibling : box.firstElementChild;
    if (at !== el) prev ? prev.after(el) : box.prepend(el);
    prev = el;
  }
  // số trên tab: việc còn phải xem; câu nói vòng để dành cho báo cáo sau buổi, không giục người đang live
  const open = rows.filter((a) => a.state !== "xong" && alertLevel(a) !== 3 && !a.verdict).length;
  $("#a-count-badge").textContent = open || "";
  $("#a-note").textContent = rows.length
    ? "Mức chỉ cho biết câu nói lộ đến đâu, không đoán TikTok có phạt hay không."
    : "Chưa có cảnh báo. Công cụ có thể bỏ sót, nên đây không phải lời xác nhận buổi live không vi phạm.";
}

// v2 tắt thì không có tab này: một tab trống dễ bị hiểu là "không có lỗi nào"
function showAlertsTab(on) { $("#tab-alerts").hidden = !on; }

function resetAlerts() { ALERTS.clear(); showAlertsTab(false); $("#alerts").innerHTML = ""; $("#a-count-badge").textContent = ""; }

/** `full`: rows là toàn bộ cảnh báo của phòng (snapshot), không chỉ dòng mới đổi. */
function setAlerts(rows, full) {
  if (!rows) return;
  if (full) ALERTS.clear();
  for (const a of rows) {
    const isNew = !ALERTS.has(a.alert_id);
    ALERTS.set(a.alert_id, a);
    if (isNew && !full && alertLevel(a) === 1 && a.state !== "huy") toast(`${a.title}. ${a.suggest || ""}`, "error");
  }
  if (rows.length) showAlertsTab(true);
  renderAlerts();
}

document.querySelector("#alerts").addEventListener("click", async (e) => {
  const src = e.target.closest("[data-seek]");
  if (src) { seek(Number(src.dataset.seek)); return; }
  const btn = e.target.closest("[data-verdict]");
  if (!btn) return;
  const id = btn.closest("[data-id]").dataset.id, room = S.room;
  const verdict = btn.getAttribute("aria-pressed") === "true" ? "" : btn.dataset.verdict;
  try { await api("/api/alerts/feedback", { method: "POST", body: { stream_id: room, alert_id: id, verdict } }); }
  catch (ex) { toast("Chưa lưu được đánh giá: " + ex.message, "error"); return; }
  if (S.room !== room || !ALERTS.has(id)) return;
  ALERTS.set(id, { ...ALERTS.get(id), verdict: verdict || null });
  renderAlerts();
  if (verdict === "bi_phat") toast("Đã ghi. Lần sau shop này nói câu đó sẽ được báo ngay ở mức Lộ hẳn.");
});
