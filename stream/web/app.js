// LiveClip: trang xem buổi live. Một snapshot khi mở phòng, sau đó Server-Sent Events từ /api/rooms/<id>/stream.
// Chỉ phần nào đổi mới được vẽ lại, nên trang không nháy khi buổi live đang chạy.
"use strict";

const $ = (s) => document.querySelector(s);
const PHASE_NAME = { BAN: "Giới thiệu, công dụng", GIA_CHOT: "Giá, chốt đơn", KHAC: "Khác" };
const LEVEL = { dat: "Đạt", tam: "Tạm", khong: "Chưa đạt" };

const S = {
  room: null, session: null, video: { kind: "none" }, es: null,
  lines: new Map(), products: [], stats: { per_min: [] }, health: null,
  sel: new Map(), follow: true, lastT: 0, nComments: 0, hadError: false,
};

// ---------- tiện ích ----------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function tc(t) {
  t = Math.max(0, Math.floor(t || 0));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : String(m)) + ":" + String(s).padStart(2, "0");
}
const vnd = (n) => (n == null ? "" : Number(n).toLocaleString("vi-VN") + "đ");
const dec1 = (x) => x.toFixed(1).replace(".", ",");
const phaseOf = (l) => l.phase_final || l.phase || "";

function toast(msg, kind = "info") {
  const el = document.createElement("div");
  el.className = "toast"; el.dataset.kind = kind; el.textContent = msg;
  $("#toasts").append(el);
  setTimeout(() => el.remove(), kind === "error" ? 7000 : 4000);
}
let bannerTimer = null;
function setBanner(msg, kind = "warn", ms = 0) {
  const b = $("#banner");
  clearTimeout(bannerTimer);
  b.hidden = !msg; b.dataset.kind = kind; b.textContent = msg || "";
  if (msg && ms) bannerTimer = setTimeout(() => { b.hidden = true; }, ms);
}

// Mọi lời gọi API đi qua đây: lỗi mạng và lỗi máy chủ thành câu tiếng Việt, chưa đăng nhập thì về trang nhập mã.
async function api(url, opt = {}) {
  let r;
  try {
    r = await fetch(url, { method: opt.method || "GET", headers: opt.body ? { "Content-Type": "application/json" } : undefined,
      body: opt.body ? JSON.stringify(opt.body) : undefined });
  } catch { throw new Error("Không kết nối được máy chủ. Kiểm tra mạng rồi thử lại."); }
  if (r.status === 401) {
    location.href = "/login?next=" + encodeURIComponent(location.pathname + location.search);
    throw new Error("Cần đăng nhập");
  }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : r.status === 422 ? "Thông tin nhập chưa hợp lệ." : `Lỗi ${r.status}`);
  return d;
}

function roomParts(r) {
  const m = r.stream_id.match(/^tt_(.+?)_(\d{8})_(\d{4})/);
  const name = m ? m[1] : r.stream_id;
  const when = m ? `${m[2].slice(6, 8)}/${m[2].slice(4, 6)} ${m[3].slice(0, 2)}:${m[3].slice(2)}` : "";
  const src = r.source === "live" ? "live" : r.source === "upload" ? `video tải lên ×${r.speed}`
    : r.source === "local" ? `video có sẵn ×${r.speed}` : `phát lại ×${r.speed}`;
  return { name, when, src, st: r.status === "running" ? "đang chạy" : "đã xong" };
}
const roomLabel = (r) => { const p = roomParts(r); return `${p.name}, ${p.when} (${p.src}, ${p.st})`; };

function nowT() {
  const s = S.session;
  if (!s) return 0;
  if (s.status !== "running") {
    // phòng đã xong: dùng độ dài của chính phòng nếu hợp lý, để đồng hồ không nhảy lùi về câu cuối
    const e = s.ended_at && s.started_at ? (S.video.offset || 0) + (s.ended_at - s.started_at) * (s.speed || 1) : 0;
    return e > S.lastT && e < S.lastT + 180 ? e : S.lastT;
  }
  return (S.video.offset || 0) + Math.max(0, (Date.now() / 1000 - s.started_at) * (s.speed || 1));
}
const seekable = () => S.video.kind === "file" || (S.video.kind === "hls" && !S.video.live);
function playheadT() {
  const v = $("#video");
  if (seekable() && v.readyState > 0) return v.currentTime;
  return nowT();
}

// ---------- danh sách phòng ----------
function setEmpty(on) { document.body.classList.toggle("empty", on); }

async function loadRooms(prefer) {
  let rooms;
  try { rooms = await api("/api/rooms"); } catch (ex) { toast(ex.message, "error"); return; }
  const sel = $("#room");
  sel.innerHTML = rooms.map((r) => `<option value="${esc(r.stream_id)}">${esc(roomLabel(r))}</option>`).join("")
    || `<option value="">Chưa có buổi live nào</option>`;
  if (!rooms.length) { setEmpty(true); return; }
  const want = prefer || new URLSearchParams(location.search).get("room");
  // mặc định: phòng đang chạy; không có thì phòng đã xong có nhiều món nhất (đáng xem nhất)
  const best = rooms.find((r) => r.status === "running")
    || [...rooms].sort((a, b) => (b.n_products || 0) - (a.n_products || 0))[0];
  const pick = rooms.find((r) => r.stream_id === want) || best;
  sel.value = pick.stream_id;
  await openRoom(pick.stream_id);
}
$("#room").addEventListener("change", (e) => {
  if (!e.target.value) return;
  history.replaceState(null, "", "?room=" + encodeURIComponent(e.target.value));
  openRoom(e.target.value);
});

async function applySnapshot(snap, fresh) {
  S.session = snap.session; S.video = snap.video;
  setTally(); updateTitle();
  addLines(snap.sentences, false);
  setProducts(snap.products);
  if (fresh) addComments(snap.comments, false);
  setStats(snap.stats); setHealth(snap.health);
}

async function openRoom(sid) {
  if (S.es) S.es.close();
  clearInterval(S.watch);
  Object.assign(S, { cmtSeq: 0, room: sid, lines: new Map(), products: [], sel: new Map(), follow: true, nComments: 0, lastT: 0, hadError: false });
  $("#lines").innerHTML = ""; $("#products").innerHTML = ""; $("#comments").innerHTML = "";
  setBanner("");
  let snap;
  try { snap = await api(`/api/rooms/${encodeURIComponent(sid)}/snapshot`); }
  catch (ex) { toast("Không mở được buổi live này: " + ex.message, "error"); return; }
  setEmpty(false);
  await applySnapshot(snap, true);
  setupVideo();
  connect(sid);
  maybeFirstVisitHint();
}

function connect(sid) {
  const es = new EventSource(`/api/rooms/${encodeURIComponent(sid)}/stream`);
  S.es = es;
  const ok = (fn) => (e) => { S.lastEvent = Date.now(); if (S.hadError && !$("#banner").hidden) setBanner(""); fn(JSON.parse(e.data)); };
  es.addEventListener("sentences", ok((d) => addLines(d, true)));
  es.addEventListener("products", ok((d) => setProducts(d)));
  es.addEventListener("comments", ok((d) => addComments(d, true)));
  es.addEventListener("stats", ok(setStats));
  es.addEventListener("health", ok(setHealth));
  es.addEventListener("session", ok(onSession));
  watchStream(sid);
  es.onopen = async () => {
    if (!S.hadError) return;
    // vừa nối lại sau khi mất kết nối: lấy lại snapshot để không thiếu câu, món, clip trong lúc mất mạng
    try { await applySnapshot(await api(`/api/rooms/${encodeURIComponent(sid)}/snapshot`), false); } catch { /* lần sau */ }
    S.hadError = false; setBanner("Đã kết nối lại.", "ok", 2500);
  };
  es.onerror = (e) => {
    S.hadError = true;
    setBanner(e && e.data ? "Máy chủ đang bận, dữ liệu mới có thể chậm vài giây." : "Mất kết nối với máy chủ, đang thử lại. Dữ liệu cũ vẫn xem được.", "warn");
  };
}

function onSession(d) {
  S.session = d; setTally();
  if (d.status !== "running") $("#clock").textContent = tc(nowT());
  setProducts(S.products); updateNowSelling();
  const opt = [...$("#room").options].find((o) => o.value === S.room);
  if (opt && d.status !== "running") opt.textContent = opt.textContent.replace("đang chạy", "đã xong");
}

// Some proxies (Cloudflare quick tunnel) answer the event stream with 200 and never deliver a byte.
// The server sends stats every few seconds, so a silent stream means: read the snapshot instead.
const STREAM_SILENT_MS = 12000, POLL_EVERY_MS = 4000;
function watchStream(sid) {
  clearInterval(S.watch);
  S.lastEvent = Date.now();
  let busy = false;
  S.watch = setInterval(async () => {
    if (busy || S.room !== sid || Date.now() - S.lastEvent < STREAM_SILENT_MS) return;
    busy = true;
    try {
      const snap = await api(`/api/rooms/${encodeURIComponent(sid)}/snapshot`);
      if (S.room !== sid) return;
      const changed = snap.session.status !== S.session.status;
      await applySnapshot(snap, false);
      addComments(snap.comments, true);
      if (changed) onSession(snap.session);
    } catch { /* next round */ } finally { busy = false; }
  }, POLL_EVERY_MS);
}

function updateTitle() {
  const r = { stream_id: S.room, ...S.session };
  const p = roomParts(r);
  $("#title").textContent = `Buổi live của ${p.name}${p.when ? ", " + p.when : ""}`;
  document.title = `${p.name} | LiveClip`;
}
function setTally() {
  const s = S.session, el = $("#tally");
  const running = s.status === "running";
  el.dataset.state = running ? (s.source === "live" ? "live" : "replay") : "off";
  const what = { upload: "Video tải lên", local: "Video có sẵn" }[s.source] || "Phát lại";
  $("#tally-text").textContent = running ? (s.source === "live" ? "Đang live" : `${what} ×${s.speed}`) : "Đã kết thúc";
}

// ---------- video ----------
let hls = null;
function setupVideo() {
  const v = $("#video");
  if (hls) { hls.destroy(); hls = null; }
  v.removeAttribute("src"); v.load();
  const info = S.video;
  $("#no-video").hidden = info.kind !== "none";
  if (info.kind === "hls") {
    if (window.Hls && Hls.isSupported()) {
      hls = new Hls({ lowLatencyMode: true, liveSyncDurationCount: 2 });
      hls.loadSource(info.url); hls.attachMedia(v);
      // phòng vừa mở chưa có đoạn nào: thử lại thay vì bỏ cuộc
      hls.on(Hls.Events.ERROR, (_, d) => {
        if (d.fatal && S.video === info) setTimeout(() => { if (hls && S.video === info) { hls.loadSource(info.url); v.play().catch(() => {}); } }, 3000);
      });
      hls.on(Hls.Events.MANIFEST_PARSED, () => v.play().catch(() => {}));
    } else { v.src = info.url; }
    if (info.live) v.play().catch(() => {});
  } else if (info.kind === "file") {
    v.src = info.url;
    v.addEventListener("loadedmetadata", syncReplay, { once: true });
  }
}
function syncReplay() {
  const v = $("#video"), s = S.session;
  if (S.video.kind !== "file" || !s || s.status !== "running" || !v.duration) return;
  if (Date.now() - (S.userSeekAt || 0) < 180000) return; // the viewer moved the playhead: leave it alone for a while
  const target = Math.min(nowT(), v.duration - 1);
  v.playbackRate = Math.min(16, s.speed || 1);
  if (Math.abs(v.currentTime - target) > 3 * (s.speed || 1)) v.currentTime = target;
  if (v.paused) v.play().catch(() => {});
}
setInterval(syncReplay, 10000);
// ---------- always-visible video bar ----------
const mmss = (t) => { t = Math.max(0, Math.floor(t || 0)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
function vbarUpdate() {
  const v = $("#video");
  $("#vb-play").classList.toggle("playing", !v.paused);
  $("#vb-mute").classList.toggle("on", !v.muted);
  $("#vb-time").textContent = `${mmss(v.currentTime)} / ${mmss(v.duration)}`;
  const sk = $("#vb-seek");
  sk.disabled = !(seekable() && v.duration);
  if (!S.dragSeek && v.duration) sk.value = String(Math.round((v.currentTime / v.duration) * 1000));
}
function vbarInit() {
  const v = $("#video");
  ["play", "pause", "timeupdate", "volumechange", "loadedmetadata", "durationchange"].forEach((e) => v.addEventListener(e, vbarUpdate));
  const seek = (d) => { S.userSeekAt = Date.now(); v.currentTime = Math.max(0, Math.min((v.duration || Infinity) - 0.1, v.currentTime + d)); };
  const toggle = () => { if (v.paused) v.play().catch(() => {}); else v.pause(); };
  $("#vb-play").addEventListener("click", toggle);
  $("#vb-back").addEventListener("click", () => seek(-10));
  $("#vb-fwd").addEventListener("click", () => seek(10));
  $("#vb-mute").addEventListener("click", () => { soundOn = true; v.muted = !v.muted; });
  $("#vb-fs").addEventListener("click", () => {
    const box = $(".theater");
    if (document.fullscreenElement) document.exitFullscreen(); else if (box.requestFullscreen) box.requestFullscreen();
  });
  v.addEventListener("click", toggle);
  const sk = $("#vb-seek");
  sk.addEventListener("input", () => {
    if (!v.duration) return;
    S.dragSeek = true; S.userSeekAt = Date.now();
    v.currentTime = (Number(sk.value) / 1000) * v.duration;
    $("#vb-time").textContent = `${mmss(v.currentTime)} / ${mmss(v.duration)}`;
  });
  sk.addEventListener("change", () => { S.dragSeek = false; });
  vbarUpdate();
}
vbarInit();

// Trình duyệt chỉ cho tự phát khi tắt tiếng. Lần bấm hoặc gõ phím đầu tiên bật tiếng.
let soundOn = false;
function unmute() {
  soundOn = true;
  const vid = $("#video"); vid.muted = false;
  if (vid.paused && vid.currentSrc) vid.play().catch(() => {});
}
["pointerdown", "keydown"].forEach((ev) => document.addEventListener(ev, function first(e) {
  // a first tap on the video bar is the user's own sound choice, so do not unmute under it
  if (e.target && e.target.closest && e.target.closest("#vbar")) return;
  unmute(); ["pointerdown", "keydown"].forEach((x) => document.removeEventListener(x, first));
}));
$("#video").addEventListener("loadedmetadata", () => {
  $("#video").muted = !soundOn;
  const amb = $(".ambient"); if (amb) amb.style.background = "#1b1f27";
});
["timeupdate", "seeked", "play", "pause"].forEach((ev) => $("#video").addEventListener(ev, () => scheduleHeat()));

function seek(t) {
  const v = $("#video");
  if (seekable()) { S.userSeekAt = Date.now(); v.currentTime = Math.max(0, t - 1); v.play().catch(() => {}); }
  scrollToLine(t);
}
function scrollToLine(t) {
  const line = [...S.lines.values()].find((r) => r.data.start <= t + 0.01 && t < (r.data.end || r.data.start) + 0.01)
    || [...S.lines.values()].filter((r) => r.data.start >= t).sort((a, b) => a.data.start - b.data.start)[0];
  if (!line) return;
  selectTab("lines");
  line.el.scrollIntoView({ block: "center", behavior: "smooth" });
  line.el.classList.add("hit"); setTimeout(() => line.el.classList.remove("hit"), 2000);
}

// ---------- cột phải: lời host, comment, hệ thống ----------
function selectTab(name) {
  for (const n of ["lines", "comments", "health"]) {
    $("#tab-" + n).setAttribute("aria-selected", String(n === name));
    $("#pane-" + n).hidden = n !== name;
  }
}
for (const n of ["lines", "comments", "health"]) $("#tab-" + n).addEventListener("click", () => selectTab(n));

function lineHtml(l) {
  const ph = phaseOf(l);
  return `<span class="tc">${tc(l.start)}</span><span class="bar-ph" title="${esc(PHASE_NAME[ph] || "Chưa có nhãn")}"></span>`
    + `<span class="tx">${esc(l.text)}${l.product ? `<span class="pc">${esc(l.product)}</span>` : ""}</span>`;
}
function addLines(rows, live) {
  const box = $("#lines");
  for (const l of rows) {
    const rec = S.lines.get(l.utt_id);
    if (rec) {
      rec.data = l; rec.el.dataset.ph = phaseOf(l); rec.el.classList.toggle("pending", !phaseOf(l));
      rec.el.innerHTML = lineHtml(l);
      continue;
    }
    const el = document.createElement("li");
    el.className = "line" + (live ? " new" : "") + (phaseOf(l) ? "" : " pending");
    el.dataset.ph = phaseOf(l); el.dataset.start = l.start; el.innerHTML = lineHtml(l);
    el.addEventListener("click", () => seek(l.start));
    let after = box.lastElementChild;
    while (after && Number(after.dataset.start) > l.start) after = after.previousElementSibling;
    after ? after.after(el) : box.prepend(el);
    S.lines.set(l.utt_id, { data: l, el });
    S.lastT = Math.max(S.lastT, l.end || 0);
  }
  while (box.children.length > 500) { const f = box.firstElementChild; S.lines.delete([...S.lines].find(([, r]) => r.el === f)?.[0]); f.remove(); }
  if (S.follow) box.scrollTop = box.scrollHeight;
  updateNowSelling(); scheduleHeat(); renderHot();
}
$("#lines").addEventListener("scroll", (e) => {
  const b = e.target; S.follow = b.scrollHeight - b.scrollTop - b.clientHeight < 60;
  $("#follow").hidden = S.follow;
});
$("#follow").addEventListener("click", () => { const b = $("#lines"); b.scrollTop = b.scrollHeight; });

function addComments(rows, live) {
  const box = $("#comments");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  for (const c of rows) {
    if (c.seq != null) { // polling re-reads old comments: show each one once
      if (c.seq <= S.cmtSeq) continue;
      S.cmtSeq = c.seq;
    }
    const li = document.createElement("li");
    if (live) li.className = "fresh";
    li.innerHTML = `<time>${tc(c.t)}</time><span>${esc(c.text)}</span>`;
    box.append(li);
  }
  while (box.children.length > 120) box.firstElementChild.remove();
  S.nComments += rows.length;
  $("#c-count").textContent = S.nComments ? `${S.nComments} comment, mới nhất ở dưới` : "Chưa có comment";
  $("#c-count-badge").textContent = S.nComments || "";
  if (atBottom || !live) box.scrollTop = box.scrollHeight;
}

function setStats(st) {
  S.stats = st;
  $("#k-viewers").textContent = st.viewers_now != null ? Number(st.viewers_now).toLocaleString("vi-VN") : "–";
  const pm = st.per_min || [];
  const last = pm.length > 1 ? pm[pm.length - 2] : pm[pm.length - 1];
  $("#k-cpm").textContent = last ? last.comments : "–";
  scheduleHeat(); renderHot(); setProducts(S.products);
}
function setHealth(h) {
  S.health = h;
  if (h.last_t) S.lastT = Math.max(S.lastT, h.last_t);
  const usd = (h.llm || []).reduce((a, x) => a + (x.usd || 0), 0);
  $("#k-cost").textContent = usd ? usd.toFixed(2).replace(".", ",") + " USD" : "0 USD";
  const job = Object.fromEntries((h.llm || []).map((x) => [x.job, x]));
  const errs = (h.llm || []).reduce((a, x) => a + (x.errors || 0), 0);
  const items = [
    ["Độ trễ từ lúc host nói đến khi có nhãn", h.phase_lag_p50 != null ? `${Math.round(h.phase_lag_p50)} giây` : "chưa có"],
    ["Câu đã có nhãn", `${h.with_phase || 0}/${h.sentences || 0}`],
    ["Lượt tách món", `${job.segment?.calls || 0}`],
    ["Lượt điền thẻ món", `${job.card?.calls || 0}`],
    ["Lượt chấm clip", `${job.clip_judge?.calls || 0}`],
    ["Lỗi gọi LLM", `${errs}`],
    ["Clip đã cắt", `${h.export?.done || 0}/${h.export?.total || 0}${h.export?.failed ? `, ${h.export.failed} lỗi` : ""}`],
  ];
  const ft = S.session?.features; // chỉ phòng mở từ form có công tắc mới có
  if (ft) items.push(["Tính năng thêm", [ft.catalog && `tên theo danh mục @${ft.shop_list}`, ft.itemize && "món phụ, combo, quà tặng"]
    .filter(Boolean).join("; ") || "không bật"]);
  $("#health").innerHTML = items.map(([k, v]) => `<li><span>${k}</span><b>${esc(v)}</b></li>`).join("");
  if (S.session && h.last_t && S.session.status !== "running") $("#clock").textContent = tc(nowT());
}
setInterval(() => { if (S.session && S.session.status === "running") $("#clock").textContent = tc(nowT()); scheduleHeat(); }, 1000);

// ---------- dữ liệu hành vi: độ nóng theo phút ----------
// Độ nóng mỗi phút = 0,6 × comment (chia cho phút nhiều comment nhất) + 0,4 × người xem (chuẩn hoá min-max trong phòng).
// Chuẩn hoá trong từng buổi live nên chỉ so sánh các phút của cùng một buổi, không so giữa các buổi. Đây là mức
// tương tác, không phải đơn hàng: hệ thống không có số đơn.
function heatSeries() {
  const pm = S.stats.per_min || [];
  if (!pm.length) return [];
  const mc = Math.max(1, ...pm.map((m) => m.comments || 0));
  const vs = pm.map((m) => m.viewers_avg || 0), vmin = Math.min(...vs), vmax = Math.max(...vs);
  return pm.map((m, i) => ({
    t: m.window_start, c: m.comments || 0, v: m.viewers_avg || 0, prev: i ? vs[i - 1] : null,
    heat: 0.6 * (m.comments || 0) / mc + 0.4 * (vmax > vmin ? ((m.viewers_avg || 0) - vmin) / (vmax - vmin) : 0.5),
  }));
}
function hotMoments(series) {
  if (series.length < 3) return [];
  const peaks = series.filter((p, i) => p.heat >= 0.55 && p.heat >= (series[i - 1]?.heat ?? 0) && p.heat >= (series[i + 1]?.heat ?? 0))
    .sort((a, b) => b.heat - a.heat);
  const out = [];
  for (const p of peaks) if (out.every((q) => Math.abs(q.t - p.t) >= 180)) out.push(p);
  return out.slice(0, 3);
}
const sentenceAt = (t0, t1) => {
  const rows = [...S.lines.values()].map((r) => r.data).filter((l) => l.start >= t0 && l.start < t1);
  return rows.find((l) => phaseOf(l) === "GIA_CHOT") || rows[0] || null;
};
const productAt = (t) => S.products.find((p) => p.opened_t != null && t >= p.opened_t && (p.closed_t == null || t < p.closed_t));
function whyHot(p, series) {
  const avg = series.reduce((a, x) => a + x.c, 0) / series.length || 1;
  const bits = [`${p.c} comment/phút (×${dec1(p.c / avg)} so với trung bình)`];
  if (p.prev && Math.abs(p.v - p.prev) / p.prev >= 0.05) bits.push(`người xem ${p.v > p.prev ? "tăng" : "giảm"} ${Math.round(Math.abs(p.v - p.prev) / p.prev * 100)}% so với phút trước`);
  return bits.join(", ");
}
function renderHot() {
  const series = heatSeries(), hot = hotMoments(series);
  $("#hot").hidden = hot.length === 0;
  $("#hot-list").innerHTML = hot.map((p, i) => {
    const say = sentenceAt(p.t, p.t + 60), prod = productAt(p.t + 30);
    return `<li><button class="hot-item" data-hot="${p.t}"><span class="hot-rank">${i + 1}</span>
      <span class="hot-t">${tc(p.t)}${prod ? ` · ${esc(prod.name || prod.seg_name || prod.product)}` : ""}</span>
      <span class="hot-why">${esc(whyHot(p, series))}</span>
      ${say ? `<span class="hot-say">“${esc(say.text)}”</span>` : ""}</button></li>`;
  }).join("");
}
$("#hot-list").addEventListener("click", (e) => {
  const b = e.target.closest("[data-hot]");
  if (b) seek(Number(b.dataset.hot));
});
// phản ứng của người xem khi bán một món: comment/phút trong khoảng bán món đó so với trung bình cả buổi
function productLift(p, series) {
  if (p.opened_t == null || series.length < 3) return null;
  const end = p.closed_t != null ? p.closed_t : Math.max(S.lastT, p.opened_t);
  let mins = 0, cm = 0;
  for (const b of series) {
    const o = Math.min(end, b.t + 60) - Math.max(p.opened_t, b.t);
    if (o > 0) { mins += o / 60; cm += b.c * (o / 60); }
  }
  const avg = series.reduce((a, x) => a + x.c, 0) / series.length;
  if (mins < 1.5 || avg <= 0 || series.reduce((a, x) => a + x.c, 0) < 8) return null;
  return (cm / mins) / avg;
}

// ---------- thanh tua có biểu đồ độ nóng (canvas) ----------
let heatQueued = false;
function scheduleHeat() { if (!heatQueued) { heatQueued = true; requestAnimationFrame(drawHeat); } }
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const PROD_COLORS = ["#3b6fd8", "#8a4fd0", "#d0457c", "#2b9bb0", "#6a8f1f", "#b7612a", "#4d5bce", "#a63fa0"];
function totalT() {
  const lines = [...S.lines.values()].map((r) => r.data);
  const pm = S.stats.per_min || [];
  return Math.max(60, nowT(), S.lastT, ...lines.map((l) => l.end || 0), ...pm.map((m) => m.window_start + 60), ...S.products.map((p) => p.closed_t || 0));
}
function drawHeat() {
  heatQueued = false;
  const cv = $("#heat"), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = cv.clientHeight;
  if (!W) return;
  if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const T = totalT(), x = (t) => W * Math.min(1, t / T);
  const ph = Math.min(T, playheadT());
  const series = heatSeries();
  const base = 58;
  // nền thanh
  g.fillStyle = css("--surface"); g.beginPath(); g.roundRect(0, 0, W, base + 2, 8); g.fill();
  if (series.length) {
    const pts = series.map((p) => [x(p.t + 30), base - (base - 6) * p.heat]);
    pts.unshift([0, pts[0][1]]); pts.push([W, pts[pts.length - 1][1]]);
    const path = () => {
      g.beginPath(); g.moveTo(0, base);
      g.lineTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) {
        const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], mx = (x0 + x1) / 2;
        g.bezierCurveTo(mx, y0, mx, y1, x1, y1);
      }
      g.lineTo(W, base); g.closePath();
    };
    const fillAlpha = (a, clipTo) => {
      g.save(); g.beginPath(); g.rect(clipTo[0], 0, clipTo[1] - clipTo[0], H); g.clip();
      path(); g.globalAlpha = a; g.fillStyle = css("--heat"); g.fill(); g.restore();
    };
    fillAlpha(0.28, [x(ph), W]);   // phần chưa xem tới
    fillAlpha(0.62, [0, x(ph)]);   // phần đã xem, đậm hơn như YouTube
    hotMoments(series).forEach((p, i) => {
      const px = x(p.t + 30), py = base - (base - 6) * p.heat;
      g.beginPath(); g.arc(px, py, 8, 0, Math.PI * 2); g.fillStyle = css("--heat"); g.fill();
      g.fillStyle = "#fff"; g.font = "bold 10px " + css("--font"); g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(String(i + 1), px, py + 0.5);
    });
  } else {
    g.fillStyle = css("--ink-3"); g.font = "12px " + css("--font"); g.textAlign = "left"; g.textBaseline = "middle";
    g.fillText("Chưa có số comment và người xem để vẽ độ nóng", 12, base / 2);
  }
  // dải pha lời host
  const col = { BAN: css("--ban"), GIA_CHOT: css("--gia"), KHAC: css("--khac") };
  for (const l of [...S.lines.values()].map((r) => r.data)) {
    const p = phaseOf(l); if (!p) continue;
    g.fillStyle = col[p] || css("--line");
    g.fillRect(x(l.start), 64, Math.max(1, x(l.end) - x(l.start)), 6);
  }
  // các chương = món
  const codes = [...new Set(S.products.map((p) => p.product))].sort();
  g.textAlign = "left"; g.textBaseline = "middle"; g.font = "600 11px " + css("--font");
  for (const p of S.products) {
    if (p.opened_t == null) continue;
    const a = x(p.opened_t), b = x(p.closed_t != null ? p.closed_t : Math.max(S.lastT, p.opened_t + 5));
    const i = codes.indexOf(p.product);
    g.fillStyle = PROD_COLORS[(i < 0 ? 0 : i) % PROD_COLORS.length];
    g.beginPath(); g.roundRect(a + 1, 76, Math.max(3, b - a - 2), 16, 4); g.fill();
    if (b - a > 44) { g.fillStyle = "#fff"; g.fillText(p.product, a + 7, 84.5); }
  }
  // đầu phát
  const live = S.session && S.session.status === "running" && !seekable();
  g.fillStyle = live ? css("--red") : css("--ink");
  g.fillRect(x(ph) - 1, 0, 2, H);
  g.beginPath(); g.arc(x(ph), base, 5, 0, Math.PI * 2); g.fillStyle = css("--red"); g.fill();
  cv.setAttribute("aria-label", `Biểu đồ độ nóng, ${series.length} phút, đầu phát ở ${tc(ph)} trên ${tc(T)}`);
}
window.addEventListener("resize", scheduleHeat);

const heatCv = $("#heat"), tip = $("#heat-tip");
function heatAt(ev) {
  const r = heatCv.getBoundingClientRect(), T = totalT();
  const px = Math.max(0, Math.min(r.width, ev.clientX - r.left));
  return { t: T * px / r.width, px, w: r.width };
}
heatCv.addEventListener("pointermove", (ev) => {
  const { t, px, w } = heatAt(ev), series = heatSeries();
  const bin = series.find((b) => t >= b.t && t < b.t + 60);
  const l = [...S.lines.values()].map((r) => r.data).find((s) => s.start <= t && t < (s.end || s.start) + 0.5);
  const prod = productAt(t);
  const rows = [`<b>${tc(t)}</b>${prod ? ` · ${esc(prod.name || prod.seg_name || prod.product)}` : ""}`];
  if (bin) rows.push(`${bin.c} comment/phút, ${Math.round(bin.v)} người xem, độ nóng ${Math.round(bin.heat * 100)}%`);
  if (l && phaseOf(l)) rows.push(`<span class="q">${esc(PHASE_NAME[phaseOf(l)])}: “${esc(l.text.slice(0, 90))}”</span>`);
  tip.innerHTML = rows.join("<br>"); tip.hidden = false;
  tip.style.left = Math.max(0, Math.min(w - 250, px - 125)) + "px";
});
heatCv.addEventListener("pointerleave", () => { tip.hidden = true; });
heatCv.addEventListener("click", (ev) => seek(heatAt(ev).t));
heatCv.tabIndex = 0;
heatCv.addEventListener("keydown", (ev) => {
  if (!seekable() || !["ArrowLeft", "ArrowRight"].includes(ev.key)) return;
  const v = $("#video"); v.currentTime = Math.max(0, v.currentTime + (ev.key === "ArrowLeft" ? -10 : 10)); ev.preventDefault();
});

// ---------- món và clip ----------
function productState(p) {
  if (p.status === "open") return "Đang bán";
  if (p.version > 1) return `Cập nhật lần ${p.version} (host quay lại món)`;
  return p.name ? "Đã có thẻ" : "Đang làm thẻ";
}
function shownClips(p) {
  const good = p.clips.filter((c) => c.status === "dat" || c.status === "tam");
  return good.length ? good : p.clips.slice(0, 1);
}
const clipKey = (c) => `${c.clip_id}|${c.version}`;
function stripHtml(p, clips, sel) {
  return `<ol class="strip" aria-label="Clip của ${esc(p.product)}">${clips.map((c, i) => {
    const k = clipKey(c), pt = c.points, name = LEVEL[c.status] || c.status;
    return `<li><button class="tile${k === sel ? " on" : ""}" data-sel="${esc(p.product)}" data-key="${esc(k)}"
        aria-pressed="${k === sel}" aria-label="Clip ${tc(c.start)}, ${esc(name)}${pt ? `, hạng ${i + 1}, ${pt.tong} điểm` : ""}">
        ${c.thumb ? `<img loading="lazy" src="${esc(c.thumb)}" alt="">` : `<span class="tile-wait">${c.export_error ? "Lỗi xuất" : "Đang cắt"}</span>`}
        <span class="tile-lvl lvl-${esc(c.status)}">${esc(name)}${pt ? ` ${pt.tong}` : ""}</span>
        ${pt ? `<span class="tile-rank">Hạng ${i + 1}</span>` : ""}
        <span class="tile-time">${tc(c.end - c.start)}</span></button></li>`;
  }).join("")}</ol>`;
}
// clip_j5: điểm trên 100, bốn mục cộng lại (highlight/cham_clip.py, points). Bản khác không có c.points.
function pointsHtml(pt) {
  if (!pt) return "";
  return `<ul class="pts" aria-label="Điểm từng mục">${pt.muc.map((m) => `<li><span>${esc(m.ten)}</span>
      <meter min="0" max="${m.toi_da}" value="${m.diem}"></meter><b>${m.diem}/${m.toi_da}</b><span class="pts-vi">${esc(m.vi)}</span></li>`).join("")}</ul>
    <p class="note">${pt.thieu ? `Để lên mức Đạt: ${esc(pt.thieu)}.` : "Đạt: từ 60 điểm và có ít nhất 2 lý do để mua."}${pt.gia ? " Clip có báo giá." : ""}</p>`;
}
function detailHtml(c, rank, total) {
  if (!c) return "";
  const flags = (c.flags || []).filter(Boolean);
  return `<div class="detail">
      <div class="player">${c.url
        ? `<button class="play" data-play="${esc(c.url)}" aria-label="Phát clip">${c.thumb ? `<img src="${esc(c.thumb)}" alt="">` : ""}<span class="play-icon" aria-hidden="true"></span></button>`
        : `<span class="tile-wait">${c.export_error ? "Cắt clip lỗi" : "Clip đang được cắt"}</span>`}</div>
      <div class="d-info">
        <p class="d-head"><b class="lvl-${esc(c.status)}">${LEVEL[c.status] || esc(c.status)}${c.points ? `, ${c.points.tong}/100 điểm` : ""}</b>${c.points ? ` hạng ${rank} trong ${total} clip của món,` : ""}
          từ ${tc(c.start)} đến ${tc(c.end)} trong buổi live, dài ${Math.round(c.end - c.start)} giây${c.try_on ? ` <span class="d-try">có cảnh thử món</span>` : ""}</p>
        ${pointsHtml(c.points)}
        ${c.why ? `<p class="d-why">${esc(c.why)}</p>` : ""}
        ${flags.length ? `<p class="d-flags">Lưu ý kỹ thuật: ${esc(flags.join(", "))}</p>` : ""}
        <div class="d-actions">
          <button class="keep" data-choice="keep" data-clip="${esc(c.clip_id)}" data-ver="${c.version}" aria-pressed="${c.shop_choice === "keep"}">Giữ clip</button>
          <button class="drop" data-choice="drop" data-clip="${esc(c.clip_id)}" data-ver="${c.version}" aria-pressed="${c.shop_choice === "drop"}">Bỏ clip</button>
          ${c.url ? `<a href="${esc(c.url)}" download>Tải về</a><a href="${esc(c.url)}" target="_blank" rel="noopener">Mở link</a>` : ""}
        </div>
      </div></div>`;
}
// Mỗi công dụng kèm câu host nói ra nó (llm/claim_source.py). Không thấy câu nào thì gắn "nghe lại": khoảng một nửa
// là ý đúng nhưng chữ nhận dạng giọng nói bị méo, nên nhãn này nhắc người dùng nghe lại, không kết luận là bịa.
function claimItems(p) {
  const src = Array.isArray(p.claim_sources) ? p.claim_sources : [];
  if (src.length) return src.filter((c) => c && c.claim);
  return (Array.isArray(p.claims) ? p.claims : []).filter(Boolean).map((c) => ({ claim: c }));
}
function claimHtml(c) {
  if (c.ok === false)
    return `<li class="unheard" title="Không thấy câu nào của host nói ý này: có thể do chữ nhận dạng giọng nói bị méo. Nghe lại trước khi đăng.">${esc(c.claim)} <span class="flag">nghe lại</span></li>`;
  const src = c.t != null ? ` <button class="src" data-seek="${c.t}" title="Host nói: “${esc(c.text || "")}”">${tc(c.t)}</button>` : "";
  return `<li>${esc(c.claim)}${src}</li>`;
}
function priceHtml(p) {
  if (!p.sale_price) {
    return p.price_hint
      ? `<span class="no-price" title="Host chưa chốt một con số: đây là lời host nói về giá">Giá: ${esc(p.price_hint)}</span>`
      : `<span class="no-price">Host chưa báo giá chắc</span>`;
  }
  const old = p.list_price && p.list_price > p.sale_price ? ` <s>${vnd(p.list_price)}</s>` : "";
  let src = "";
  if (p.sale_quote_ok === true && p.sale_quote_t != null)
    src = ` <button class="src" data-seek="${p.sale_quote_t}" title="Host nói: “${esc(p.sale_quote || "")}”">${tc(p.sale_quote_t)}</button>`;
  else if (p.sale_quote_ok === false)
    src = ` <span class="flag" title="Không thấy câu báo giá này trong lời host: có thể do chữ nhận dạng giọng nói bị méo, hoặc giá chưa chắc. Nghe lại trước khi đăng.">nghe lại</span>`;
  return `<span class="price">${vnd(p.sale_price)}</span>${old}${src}`;
}
// các mức giá host đã nói (thẻ v7: prices {gia, loai, cau}), chỉ liệt kê khi có thêm thông tin ngoài giá bán
function pricesHtml(p) {
  const list = (Array.isArray(p.prices) ? p.prices : []).filter((x) => x && x.gia);
  const seen = new Set(), rows = list.filter((x) => { const k = x.gia + "|" + x.loai; if (seen.has(k)) return false; seen.add(k); return true; });
  if (rows.length < 2) return "";
  return `<details class="prices"><summary>Các mức giá host đã nói (${rows.length})</summary><ul>${rows.map((x) =>
    `<li><b>${vnd(x.gia)}</b><span>${esc(x.loai || "")}${x.cau ? `: “${esc(x.cau)}”` : ""}</span></li>`).join("")}</ul></details>`;
}
// Những thứ khác host bán trong đoạn của món (llm/khai_mon.py, công tắc itemize). Món riêng hiện thẳng vì có
// thể đã bị gộp vào món này; biến thể, combo, quà tặng thì xếp gọn.
const ITEM_KIND = { bien_the: "biến thể", combo: "combo", qua_tang: "quà tặng" };
function alsoHtml(p) {
  const list = (Array.isArray(p.items) ? p.items : []).filter((x) => x && x.ten && x.loai !== "mon_chinh");
  const row = (x) => `<li>${esc(x.ten)}${ITEM_KIND[x.loai] ? ` <span class="kind">${ITEM_KIND[x.loai]}</span>` : ""}${
    x.t != null ? ` <button class="src" data-seek="${x.t}" title="Host nói: “${esc(x.trich || "")}”">${tc(x.t)}</button>` : ""}${
    x.trich_ok === false ? ` <span class="flag" title="Không thấy câu này trong lời host. Nghe lại trước khi dùng.">nghe lại</span>` : ""}</li>`;
  const own = list.filter((x) => x.loai === "mon_rieng"), rest = list.filter((x) => x.loai !== "mon_rieng");
  return (own.length ? `<div class="also"><p title="Máy có thể đã gộp món này vào món ở trên, nên nó có thể chưa có thẻ và clip riêng.">Đoạn này host còn bán:</p><ul>${own.map(row).join("")}</ul></div>` : "")
    + (rest.length ? `<details class="also-more"><summary>Biến thể, combo, quà tặng (${rest.length})</summary><ul>${rest.map(row).join("")}</ul></details>` : "");
}
// Tên món theo danh mục của shop (llm/danh_muc.py, công tắc catalog): tên nào là của danh mục, tên nào theo
// lời host, và nút để shop sửa. Máy không chắc thì chỉ gợi ý, không tự đổi tên.
function catalogHtml(p) {
  const c = p.catalog || {}, pin = c.pinned || {}, choice = p.name_choice || "";
  const btn = (kind, name, text) => `<button class="pick" data-name-choice="${kind}" data-product="${esc(p.product)}" data-name="${esc(name)}">${esc(text)}</button>`;
  const host = c.host_name ? ` Host nói: “${esc(c.host_name)}”.` : "";
  if (choice === "pick") return `<p class="from-list">Tên bạn chọn theo danh mục của shop.${host} ${btn("", "", "Bỏ chọn")}</p>`;
  if (choice === "host") return `<p class="from-list">Tên theo lời host, bạn đã bỏ tên theo danh mục. ${btn("", "", "Lấy lại tên danh mục")}</p>`;
  const why = c.reason ? ` title="Máy chọn vì host nói: “${esc(c.reason)}”"` : "";
  const near = c.title ? [] : (Array.isArray(c.suggest) ? c.suggest : []);
  return (c.title ? `<p class="from-list"${why}>Tên theo danh mục của shop.${host} ${btn("host", "", "Không phải món này")}</p>` : "")
    + (near.length ? `<p class="from-list">Trong danh mục của shop, có thể là: ${near.map((t) => btn("pick", t, t)).join(" ")}</p>` : "")
    + (pin.title && !pin.same && !near.includes(pin.title) ? `<p class="from-list">Lúc đó TikTok đang ghim: ${btn("pick", pin.title, pin.title)}</p>`
      : pin.same ? `<p class="from-list">Lúc đó TikTok cũng ghim món này.</p>` : "");
}
function productHtml(p, series) {
  const name = p.name || p.seg_name || p.product;
  const clips = shownClips(p);
  let sel = S.sel.get(p.product);
  if (!clips.some((c) => clipKey(c) === sel)) sel = clips[0] ? clipKey(clips[0]) : null;
  S.sel.set(p.product, sel);
  const claims = claimItems(p).slice(0, 4);
  const seg = Array.isArray(p.segments) ? p.segments : [];
  const facts = [
    p.brand && esc(p.brand),
    p.opened_t != null && `bán từ ${tc(p.opened_t)}${seg.length > 1 ? `, quay lại ${seg.length - 1} lần` : ""}`,
    p.viewers_avg && `${Math.round(p.viewers_avg)} người xem lúc bán`,
  ].filter(Boolean);
  const lift = productLift(p, series);
  const badges = lift != null && Math.abs(lift - 1) >= 0.15
    ? `<p class="badges"><span class="badge${lift >= 1.3 ? " hotb" : ""}" title="Số comment mỗi phút khi bán món này so với trung bình cả buổi live. Đo mức tương tác của người xem, không phải đơn hàng.">Tương tác ×${dec1(lift)} so với trung bình</span></p>` : "";
  return `<header class="p-head">
      <span class="p-code">${esc(p.product)}</span>
      <h3 class="p-name">${esc(name)}</h3>
      <span class="p-state">${esc(productState(p))}</span>
    </header>
    ${catalogHtml(p)}
    <p class="p-line">${priceHtml(p)} <span class="facts">${facts.join(", ")}</span></p>
    ${badges}
    ${claims.length ? `<ul class="uses">${claims.map(claimHtml).join("")}</ul>` : ""}
    ${pricesHtml(p)}
    ${alsoHtml(p)}
    ${p.status !== "open" && clips.length ? stripHtml(p, clips, sel) + detailHtml(clips.find((c) => clipKey(c) === sel), clips.findIndex((c) => clipKey(c) === sel) + 1, clips.length) : ""}`;
}
function setProducts(list) {
  S.products = list;
  const box = $("#products"), series = heatSeries();
  const seen = new Set();
  let prev = null;
  for (const p of list) {
    seen.add(p.product);
    let el = box.querySelector(`[data-product="${CSS.escape(p.product)}"]`);
    if (!el) { el = document.createElement("li"); el.className = "product"; el.dataset.product = p.product; }
    const html = productHtml(p, series);
    const busy = [...el.querySelectorAll("video")].some((v) => !v.paused);
    if (el.dataset.html !== html && !busy) { el.innerHTML = html; el.dataset.html = html; }
    el.classList.toggle("open", p.status === "open");
    if (prev ? prev.nextElementSibling !== el : box.firstElementChild !== el) prev ? prev.after(el) : box.prepend(el);
    prev = el;
  }
  for (const el of [...box.children]) if (!seen.has(el.dataset.product)) el.remove();
  $("#shelf-hint").hidden = list.length > 0;
  $("#report").hidden = list.length === 0;
  $("#prod-count").textContent = list.length ? `(${list.length})` : "";
  $("#rep-csv").href = `/api/rooms/${encodeURIComponent(S.room)}/report.csv`;
  $("#rep-html").href = `/api/rooms/${encodeURIComponent(S.room)}/report.html`;
  $("#k-products").textContent = list.length || "–";
  updateNowSelling(); scheduleHeat(); renderHot();
}
$("#products").addEventListener("click", async (e) => {
  const src = e.target.closest("[data-seek]");
  if (src) { seek(Number(src.dataset.seek)); return; }
  const tile = e.target.closest("[data-sel]");
  if (tile) {
    S.sel.set(tile.dataset.sel, tile.dataset.key);
    tile.closest(".product").dataset.html = ""; // vẽ lại riêng món này
    setProducts(S.products);
    return;
  }
  const play = e.target.closest("[data-play]");
  if (play) {
    const v = document.createElement("video");
    v.src = play.dataset.play; v.controls = true; v.autoplay = true; v.playsInline = true; v.preload = "metadata";
    play.replaceWith(v);
    return;
  }
  const pick = e.target.closest("[data-name-choice]");
  if (pick) {
    try {
      await api("/api/cards/name", { method: "POST", body: { stream_id: S.room, product: pick.dataset.product,
        choice: pick.dataset.nameChoice, name: pick.dataset.name } });
    } catch (ex) { toast("Chưa đổi được tên: " + ex.message, "error"); return; }
    toast(pick.dataset.nameChoice === "pick" ? "Đã lấy tên này cho món." : pick.dataset.nameChoice === "host" ? "Đã quay về tên theo lời host." : "Đã bỏ lựa chọn.");
    return; // trang vẽ lại khi máy chủ gửi danh sách món mới (một hai giây)
  }
  const btn = e.target.closest("[data-choice]");
  if (btn) {
    const on = btn.getAttribute("aria-pressed") !== "true";
    try {
      await api("/api/clips/choice", { method: "POST", body: { stream_id: S.room, clip_id: btn.dataset.clip,
        version: Number(btn.dataset.ver), choice: on ? btn.dataset.choice : "" } });
    } catch (ex) { toast("Chưa lưu được lựa chọn: " + ex.message, "error"); return; }
    btn.parentElement.querySelectorAll("[data-choice]").forEach((b) => b.setAttribute("aria-pressed", "false"));
    btn.setAttribute("aria-pressed", String(on));
    if (on) toast(btn.dataset.choice === "keep" ? "Đã giữ clip này." : "Đã bỏ clip này.");
  }
});
function updateNowSelling() {
  const open = S.products.filter((p) => p.status === "open");
  const p = S.session && S.session.status === "running" ? open[open.length - 1] : null;
  $("#now-selling").hidden = !p;
  if (p) $("#ns-name").textContent = `${p.product}, ${p.name || p.seg_name || ""}`;
}

// ---------- mở phòng ----------
const JOB_STATE = { starting: "đang khởi động", downloading: "đang tải video về", running: "đang chạy",
  stopping: "đang dừng", stopped: "đã dừng", done: "đã xong", failed: "lỗi" };
const dlg = $("#opener");
let jobTimer = null, waitJob = null;

function showErr(msg) { const e = $("#op-error"); e.textContent = msg || ""; e.hidden = !msg; }
function pickTab(name) {
  document.querySelectorAll(".op-tabs [data-tab]").forEach((x) => x.setAttribute("aria-selected", String(x.dataset.tab === name)));
  document.querySelectorAll(".op-pane").forEach((p) => { p.hidden = p.dataset.pane !== name; });
  showErr("");
}
function openDialog(tab) {
  pickTab(tab || "local"); dlg.showModal(); loadVideos(); loadExtras(); refreshJobs();
  clearInterval(jobTimer); jobTimer = setInterval(refreshJobs, 2000);
}
$("#open-btn").addEventListener("click", () => openDialog("local"));
dlg.addEventListener("close", () => { clearInterval(jobTimer); jobTimer = null; });
document.querySelectorAll(".op-tabs [data-tab]").forEach((b) => b.addEventListener("click", () => pickTab(b.dataset.tab)));
$("#help-btn").addEventListener("click", () => $("#help").showModal());
$("#w-live").addEventListener("click", () => openDialog("live"));
$("#w-upload").addEventListener("click", () => openDialog("upload"));
$("#w-demo").addEventListener("click", runDemo);

async function loadVideos() {
  try {
    const list = await api("/api/manager/videos");
    const where = { raw: "phiên đã quay", raw_chain: "phiên quay liên tục", uploads: "video tải lên", live: "live đã theo dõi" };
    $("#local-list").innerHTML = list.map((v) => `<option value="${esc(v.key)}" data-channel="${esc(v.channel)}">${esc(v.name)} (${where[v.where] || v.where}, ${String(v.size_gb).replace(".", ",")} GB${v.has_comments ? ", có comment" : ""})</option>`).join("")
      || `<option value="">Chưa có video nào trên máy chủ. Dùng "Tải video lên".</option>`;
    syncExtras($("#f-local"));
  } catch (ex) { showErr(ex.message); }
}
// Tính năng thêm, chọn cho từng phòng lúc mở (stream/features.py). Máy chủ chỉ gửi những công tắc được khai trong
// LIVECLIP_WEB_FEATURES; không có cái nào thì khung này ẩn và phòng chạy theo docker/.env như trước.
const EXTRA = { list: [], shops: [] };
async function loadExtras() {
  try { const d = await api("/api/features"); EXTRA.list = d.features; EXTRA.shops = d.lists; } catch { EXTRA.list = []; }
  document.querySelectorAll(".op-pane").forEach((form) => { drawExtras(form); syncExtras(form); });
}
function drawExtras(form) {
  const box = form.querySelector(".extras"), on = new Map([...box.querySelectorAll(".extra")].map((el) => [el.dataset.id, el.dataset.want]));
  const from = box.querySelector(".from select")?.value || "";
  box.hidden = !EXTRA.list.length;
  box.innerHTML = `<legend>Tính năng thêm</legend>` + EXTRA.list.map((x) => {
    const id = `${form.id}-${x.id}`;
    return `<div class="extra" data-id="${esc(x.id)}" data-want="${on.get(x.id) ?? (x.on ? 1 : 0)}">
      <label class="check"><input type="checkbox" aria-describedby="${id}-about ${id}-why"> ${esc(x.name)} <span class="cost">${esc(x.cost)}</span></label>
      <p class="note" id="${id}-about">${esc(x.about)}</p>
      <p class="note why" id="${id}-why" hidden></p>
      ${x.id === "catalog" ? `<label class="from" hidden>Lấy danh mục của shop
        <select>${EXTRA.shops.map((s) => `<option value="${esc(s.channel)}"${s.channel === from ? " selected" : ""}>@${esc(s.channel)} (${s.n} món)</option>`).join("")}</select></label>` : ""}
    </div>`;
  }).join("") + `<p class="note">Chọn lúc mở phòng, phòng đang chạy thì không đổi được.</p>`;
}
// kênh của phòng sắp mở: null = chưa biết (link chưa nhập xong), "" = video không thuộc kênh nào
function roomChannel(form) {
  if (form.id === "f-live") {
    const v = form.link.value.trim(), m = v.match(/@([A-Za-z0-9._]+)/);
    return m ? m[1] : /^[A-Za-z0-9._]+$/.test(v) ? v : null;
  }
  return form.id === "f-local" ? form.key.selectedOptions[0]?.dataset.channel || "" : "";
}
// Danh mục chỉ bật được khi có danh mục để dùng: kênh đã biết thì lấy của kênh đó, video lạ thì người mở chọn shop.
function syncExtras(form) {
  for (const el of form.querySelectorAll(".extra")) {
    let why = "", off = false, ask = false;
    if (el.dataset.id === "catalog") {
      const ch = roomChannel(form), own = ch && EXTRA.shops.find((s) => s.channel.toLowerCase() === ch.toLowerCase());
      if (!EXTRA.shops.length) { off = true; why = "Chưa nạp danh mục của shop nào."; }
      else if (ch === null) { off = true; why = "Nhập kênh để biết kênh đó có danh mục chưa."; }
      else if (own) why = `Dùng danh mục của @${own.channel}, ${own.n} món.`;
      else if (ch) { off = true; why = `Kênh @${ch} chưa có danh mục.`; }
      else ask = true;
    }
    const tick = el.querySelector("input"), line = el.querySelector(".why"), from = el.querySelector(".from");
    tick.disabled = off; tick.checked = !off && el.dataset.want === "1";
    el.classList.toggle("off", off);
    line.textContent = why; line.hidden = !why;
    if (from) from.hidden = !(ask && tick.checked);
  }
}
document.querySelectorAll(".op-pane").forEach((form) => {
  form.addEventListener("change", (e) => {
    const el = e.target.closest(".extra");
    if (el && e.target.type === "checkbox") el.dataset.want = e.target.checked ? "1" : "0";
    syncExtras(form);
  });
});
$("#f-live").link.addEventListener("input", () => syncExtras($("#f-live")));
// phần gửi kèm khi mở phòng; không có công tắc nào thì không gửi gì
function extrasOf(form) {
  const els = [...form.querySelectorAll(".extra")];
  if (!els.length) return {};
  const from = form.querySelector(".extra .from:not([hidden]) select");
  return { features: Object.fromEntries(els.map((el) => [el.dataset.id, el.querySelector("input").checked])), shop_list: from ? from.value : "" };
}

async function runDemo() {
  try {
    const list = await api("/api/manager/videos");
    if (!list.length) { toast("Máy chủ chưa có video mẫu. Hãy tải một video lên.", "error"); openDialog("upload"); return; }
    const v = list.find((x) => x.has_comments) || list[0];
    openDialog("local");
    await started(await api("/api/manager/local", { method: "POST", body: { key: v.key, speed: 5, with_events: true, start: 0, end: 15 * 60 } }));
  } catch (ex) { showErr(ex.message); }
}

function busy(form, on) { form.querySelector(".primary").disabled = on; }
// khoá nút mở phòng khi phòng đang khởi động, để bấm đúp không mở hai lần
function lockOpen(on) { document.querySelectorAll("#opener .primary").forEach((b) => { b.disabled = on; }); }
async function started(job) { waitJob = job.id; lockOpen(true); await refreshJobs(); }

$("#f-live").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = e.target; showErr(""); busy(f, true);
  try { await started(await api("/api/manager/live", { method: "POST", body: { link: f.link.value, minutes: Number(f.minutes.value), ...extrasOf(f) } })); }
  catch (ex) { showErr(ex.message); busy(f, false); }
});
$("#f-local").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = e.target; showErr(""); busy(f, true);
  try {
    await started(await api("/api/manager/local", { method: "POST", body: { key: f.key.value, speed: Number(f.speed.value), with_events: f.events.checked,
      start: Number(f.from.value || 0) * 60, end: f.to.value ? Number(f.to.value) * 60 : null, ...extrasOf(f) } }));
  } catch (ex) { showErr(ex.message); busy(f, false); }
});
$("#f-upload").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = e.target; showErr("");
  const file = f.file.files[0], url = f.url.value.trim(), speed = Number(f.speed.value);
  if (!file && !url) { showErr("Chọn một file video hoặc dán link video."); return; }
  busy(f, true);
  try {
    if (url && !file) { await started(await api("/api/manager/url", { method: "POST", body: { url, speed, ...extrasOf(f) } })); return; }
    const prog = $("#up-prog"); prog.hidden = false; prog.value = 0;
    const ex = extrasOf(f), ids = Object.keys(ex.features || {}).filter((k) => ex.features[k]).join(",");
    const extra = ex.features ? `&feats=${ids || "-"}&shop_list=${encodeURIComponent(ex.shop_list)}` : "";
    const job = await new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("PUT", `/api/manager/upload?name=${encodeURIComponent(file.name)}&speed=${speed}${extra}`);
      x.upload.onprogress = (ev) => { if (ev.lengthComputable) prog.value = ev.loaded / ev.total; };
      x.onload = () => (x.status < 300 ? resolve(JSON.parse(x.responseText)) : reject(new Error(JSON.parse(x.responseText || "{}").detail || `Lỗi ${x.status}`)));
      x.onerror = () => reject(new Error("Tải lên bị ngắt, thử lại."));
      x.send(file);
    });
    prog.hidden = true; await started(job);
  } catch (ex) { showErr(ex.message); busy(f, false); $("#up-prog").hidden = true; }
});

async function refreshJobs() {
  let jobs;
  try { jobs = await api("/api/manager/jobs"); } catch { return; }
  const box = $("#jobs");
  box.innerHTML = jobs.length ? jobs.map((j) => {
    const what = j.kind === "live" ? `Live @${esc(j.label)}` : esc(j.label);
    const msg = j.message || (j.status === "starting" && j.kind === "live" ? "đang kiểm tra kênh có live không" : "");
    const act = ["starting", "downloading", "running"].includes(j.status);
    return `<li class="job"><span><b>${what}</b></span>
      <span class="st ${esc(j.status)}">${JOB_STATE[j.status] || esc(j.status)}${msg ? `: ${esc(msg)}` : ""}</span>
      <span class="acts">${j.sid ? `<button data-go="${esc(j.sid)}">Xem phòng</button>` : ""}
        ${act ? `<button data-stop="${esc(j.id)}">Dừng</button>` : ""}</span></li>`;
  }).join("") : `<li class="note">Chưa mở phòng nào.</li>`;
  const w = jobs.find((j) => j.id === waitJob);
  if (!w || !["starting", "downloading"].includes(w.status)) lockOpen(false);
  if (w && w.status === "failed") { showErr(w.message || "Không mở được phòng. Thử lại hoặc chọn nguồn khác."); waitJob = null; }
  if (w && w.sid) {
    try {
      const rooms = await api("/api/rooms");
      if (rooms.some((r) => r.stream_id === w.sid)) { waitJob = null; dlg.close(); goRoom(w.sid); }
    } catch { /* lần sau */ }
  }
}
$("#jobs").addEventListener("click", async (e) => {
  const go = e.target.closest("[data-go]"), st = e.target.closest("[data-stop]");
  if (go) { dlg.close(); goRoom(go.dataset.go); }
  if (st) {
    try { await api(`/api/manager/jobs/${encodeURIComponent(st.dataset.stop)}/stop`, { method: "POST" }); } catch (ex) { toast(ex.message, "error"); }
    refreshJobs();
  }
});
async function goRoom(sid) {
  history.replaceState(null, "", "?room=" + encodeURIComponent(sid));
  await loadRooms(sid);
}

// lần đầu vào: một dòng nhắc xem hướng dẫn, đóng rồi thì không hiện lại
function maybeFirstVisitHint() {
  let seen = false;
  try { seen = localStorage.getItem("lc_help_seen") === "1"; } catch { /* chế độ riêng tư */ }
  if (seen) return;
  try { localStorage.setItem("lc_help_seen", "1"); } catch { /* bỏ qua */ }
  toast("Lần đầu dùng? Bấm dấu ? ở góc trên để xem hướng dẫn 1 phút.");
}

loadRooms();
