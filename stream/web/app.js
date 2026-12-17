// LiveClip room page: one snapshot on load, then Server-Sent Events from /api/rooms/<id>/stream.
// Only changed parts of the page are touched, so nothing reloads or flickers while the live runs.
"use strict";

const $ = (s) => document.querySelector(s);
const PHASE_NAME = { BAN: "Giới thiệu, công dụng", GIA_CHOT: "Giá, chốt đơn", KHAC: "Khác" };
const LEVEL = { dat: "Đạt", tam: "Tạm", khong: "Chưa đạt" };

const S = {
  room: null, session: null, video: { kind: "none" }, es: null,
  lines: new Map(), products: [], stats: { per_min: [] }, health: null,
  sel: new Map(), playing: new Set(), follow: true, lastT: 0,
};

// ---------- helpers ----------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function tc(t) {
  t = Math.max(0, Math.floor(t || 0));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : String(m)) + ":" + String(s).padStart(2, "0");
}
const vnd = (n) => (n == null ? "" : Number(n).toLocaleString("vi-VN") + "đ");
const phaseOf = (l) => l.phase_final || l.phase || "";
function roomLabel(r) {
  const m = r.stream_id.match(/^tt_(.+?)_(\d{8})_(\d{4})/);
  const name = m ? m[1] : r.stream_id;
  const when = m ? `${m[2].slice(6, 8)}/${m[2].slice(4, 6)} ${m[3].slice(0, 2)}:${m[3].slice(2)}` : "";
  const src = r.source === "live" ? "live" : r.source === "upload" ? `video tải lên ×${r.speed}`
    : r.source === "local" ? `video có sẵn ×${r.speed}` : `phát lại ×${r.speed}`;
  const st = r.status === "running" ? "đang chạy" : "đã xong";
  return `${name}, ${when} (${src}, ${st})`;
}
function nowT() {
  const s = S.session;
  if (!s) return 0;
  if (s.status !== "running") {
    // 9/12: an ended room showed the last sentence's time (14:40 for a 15-minute live: the last words come before
    // the end), so the clock jumped back when the room ended. Use the room's own length when it looks sane.
    const e = s.ended_at && s.started_at ? (S.video.offset || 0) + (s.ended_at - s.started_at) * (s.speed || 1) : 0;
    return e > S.lastT && e < S.lastT + 180 ? e : S.lastT;
  }
  return (S.video.offset || 0) + Math.max(0, (Date.now() / 1000 - s.started_at) * (s.speed || 1));
}

// ---------- rooms ----------
async function loadRooms() {
  const rooms = await (await fetch("/api/rooms")).json();
  const sel = $("#room");
  sel.innerHTML = rooms.map((r) => `<option value="${esc(r.stream_id)}">${esc(roomLabel(r))}</option>`).join("")
    || `<option value="">Chưa có phòng nào. Bắt đầu một buổi live hoặc phát lại.</option>`;
  const want = new URLSearchParams(location.search).get("room");
  const pick = rooms.find((r) => r.stream_id === want) || rooms[0];
  if (pick) { sel.value = pick.stream_id; openRoom(pick.stream_id); }
}
$("#room").addEventListener("change", (e) => {
  history.replaceState(null, "", "?room=" + encodeURIComponent(e.target.value));
  openRoom(e.target.value);
});

async function openRoom(sid) {
  if (S.es) S.es.close();
  Object.assign(S, { room: sid, lines: new Map(), products: [], sel: new Map(), playing: new Set(), follow: true, nComments: 0 });
  $("#lines").innerHTML = ""; $("#products").innerHTML = ""; $("#comments").innerHTML = "";
  const snap = await (await fetch(`/api/rooms/${encodeURIComponent(sid)}/snapshot`)).json();
  S.session = snap.session; S.video = snap.video;
  setTally();
  addLines(snap.sentences, false);
  setProducts(snap.products);
  addComments(snap.comments, false);
  setStats(snap.stats); setHealth(snap.health);
  setupVideo();
  S.es = new EventSource(`/api/rooms/${encodeURIComponent(sid)}/stream`);
  S.es.addEventListener("sentences", (e) => addLines(JSON.parse(e.data), true));
  S.es.addEventListener("products", (e) => setProducts(JSON.parse(e.data)));
  S.es.addEventListener("comments", (e) => addComments(JSON.parse(e.data), true));
  S.es.addEventListener("stats", (e) => setStats(JSON.parse(e.data)));
  S.es.addEventListener("health", (e) => setHealth(JSON.parse(e.data)));
  // room ended (or restarted) while the page is open: stop the clock at the last sentence, update the badge
  S.es.addEventListener("session", (e) => {
    S.session = JSON.parse(e.data);
    setTally();
    if (S.session.status !== "running") $("#clock").textContent = tc(nowT());
    setProducts(S.products);
    updateNowSelling();
    const opt = [...$("#room").options].find((o) => o.value === S.room);
    if (opt && S.session.status !== "running") opt.textContent = opt.textContent.replace("đang chạy", "đã xong");
  });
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
      // a room that just started has no segment yet: keep retrying instead of giving up
      hls.on(Hls.Events.ERROR, (_, d) => {
        if (d.fatal && S.video === info) setTimeout(() => { if (hls && S.video === info) { hls.loadSource(info.url); v.play().catch(() => {}); } }, 3000);
      });
      hls.on(Hls.Events.MANIFEST_PARSED, () => v.play().catch(() => {}));
    } else { v.src = info.url; }
    v.controls = true;
    if (info.live) v.play().catch(() => {});
  } else if (info.kind === "file") {
    v.src = info.url; v.controls = true;
    v.addEventListener("loadedmetadata", syncReplay, { once: true });
  }
}
function syncReplay() {
  const v = $("#video"), s = S.session;
  if (S.video.kind !== "file" || !s || s.status !== "running" || !v.duration) return;
  const target = Math.min(nowT(), v.duration - 1);
  v.playbackRate = Math.min(16, s.speed || 1);
  if (Math.abs(v.currentTime - target) > 3 * (s.speed || 1)) v.currentTime = target;
  if (v.paused) v.play().catch(() => {});
}
setInterval(syncReplay, 10000);

// Browsers only autoplay muted video. The first click or key press anywhere on the page turns the sound on;
// after that the video's own controls set the volume.
let soundOn = false;
function unmute() {
  soundOn = true;
  const vid = $("#video"); vid.muted = false;
  if (vid.paused && vid.currentSrc) vid.play().catch(() => {});
}
["pointerdown", "keydown"].forEach((ev) => document.addEventListener(ev, unmute, { once: true }));
$("#video").addEventListener("loadedmetadata", () => { $("#video").muted = !soundOn; });

// ---------- host lines ----------
function lineHtml(l) {
  const ph = phaseOf(l);
  return `<span class="tc">${tc(l.start)}</span><span class="bar-ph" title="${esc(PHASE_NAME[ph] || "Chưa có pha")}"></span>`
    + `<span class="tx">${esc(l.text)}${l.product ? `<span class="pc">${esc(l.product)}</span>` : ""}</span>`;
}
function addLines(rows, live) {
  const box = $("#lines");
  for (const l of rows) {
    let rec = S.lines.get(l.utt_id);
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
  updateNowSelling(); scheduleRibbon();
}
$("#lines").addEventListener("scroll", (e) => {
  const b = e.target; S.follow = b.scrollHeight - b.scrollTop - b.clientHeight < 60;
  $("#follow").hidden = S.follow;
});
$("#follow").addEventListener("click", () => { const b = $("#lines"); b.scrollTop = b.scrollHeight; });
function seek(t) {
  const v = $("#video");
  if (S.video.kind === "file" || (S.video.kind === "hls" && !S.video.live)) { v.currentTime = Math.max(0, t - 1); v.play().catch(() => {}); }
}

// ---------- products and clips ----------
// Each product: name, price, uses, then its clips as a strip of vertical (9:16) thumbnails like a TikTok profile
// grid. Clicking a thumbnail selects it; the selected clip's player and reasons show under the strip.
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
  return `<ol class="strip" aria-label="Clip của ${esc(p.product)}">${clips.map((c) => {
    const k = clipKey(c);
    return `<li><button class="tile${k === sel ? " on" : ""}" data-sel="${esc(p.product)}" data-key="${esc(k)}"
        aria-pressed="${k === sel}" aria-label="Clip ${tc(c.start)}, ${LEVEL[c.status] || ""}">
        ${c.thumb ? `<img loading="lazy" src="${esc(c.thumb)}" alt="">` : `<span class="tile-wait">${c.export_error ? "Lỗi xuất" : "Đang xuất"}</span>`}
        <span class="tile-lvl lvl-${esc(c.status)}">${LEVEL[c.status] || esc(c.status)}</span>
        <span class="tile-time">${tc(c.start)}</span></button></li>`;
  }).join("")}</ol>`;
}
function detailHtml(c) {
  if (!c) return "";
  const flags = (c.flags || []).filter(Boolean);
  return `<div class="detail">
      <div class="player">${c.url
        ? `<button class="play" data-play="${esc(c.url)}" aria-label="Phát clip">${c.thumb ? `<img src="${esc(c.thumb)}" alt="">` : ""}<span class="play-icon" aria-hidden="true"></span></button>`
        : `<span class="tile-wait">${c.export_error ? "Xuất clip lỗi" : "Clip đang được cắt"}</span>`}</div>
      <div class="d-info">
        <p class="d-head"><b class="lvl-${esc(c.status)}">${LEVEL[c.status] || esc(c.status)}</b>
          ${tc(c.start)} đến ${tc(c.end)} trong buổi live, dài ${Math.round(c.end - c.start)} giây</p>
        ${c.why ? `<p class="d-why">${esc(c.why)}</p>` : ""}
        ${flags.length ? `<p class="d-flags">Lưu ý kỹ thuật: ${esc(flags.join(", "))}</p>` : ""}
        <div class="d-actions">
          <button class="keep" data-choice="keep" data-clip="${esc(c.clip_id)}" data-ver="${c.version}" aria-pressed="${c.shop_choice === "keep"}">Giữ clip</button>
          <button class="drop" data-choice="drop" data-clip="${esc(c.clip_id)}" data-ver="${c.version}" aria-pressed="${c.shop_choice === "drop"}">Bỏ clip</button>
          ${c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">Mở link</a><a href="${esc(c.url)}" download>Tải về</a>` : ""}
        </div>
      </div></div>`;
}
// 2/12: each use comes with the host sentence that says it (llm/claim_source.py, in J3). A use with no such
// sentence is flagged "nghe lại": about half are true uses behind garbled speech-to-text, so it asks the shop to
// listen, it does not say the use was made up.
function claimItems(p) {
  const src = Array.isArray(p.claim_sources) ? p.claim_sources : [];
  if (src.length) return src.filter((c) => c && c.claim);
  return (Array.isArray(p.claims) ? p.claims : []).filter(Boolean).map((c) => ({ claim: c }));
}
function claimHtml(c) {
  if (c.ok === false)
    return `<li class="unheard" title="Không thấy câu nào của host nói ý này: có thể do chữ nhận dạng giọng nói bị méo. Nghe lại trước khi đăng.">${esc(c.claim)} <span class="flag">nghe lại</span></li>`;
  const src = c.t != null
    ? ` <button class="src" data-seek="${c.t}" title="Host nói: “${esc(c.text || "")}”">${tc(c.t)}</button>` : "";
  return `<li>${esc(c.claim)}${src}</li>`;
}
// 8/12: the price comes with the host sentence it was taken from (card v7 `sale_quote`, checked in J3 against the
// host's words: harness layer 2). Found: a time button that seeks there. Not found: the price stays, flagged "nghe lại"
// (a missed match is more often paraphrase or garbled speech-to-text than an invented price). No firm price: show what
// the host said about it (`price_hint`, e.g. "khoảng 300–399k") instead of only "no price".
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
function productHtml(p) {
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
  return `<header class="p-head">
      <span class="p-code">${esc(p.product)}</span>
      <h3 class="p-name">${esc(name)}</h3>
      <span class="p-state">${esc(productState(p))}</span>
    </header>
    <p class="p-line">${priceHtml(p)}
      <span class="facts">${facts.join(", ")}</span></p>
    ${claims.length ? `<ul class="uses">${claims.map(claimHtml).join("")}</ul>` : ""}
    ${p.status !== "open" && clips.length ? stripHtml(p, clips, sel) + detailHtml(clips.find((c) => clipKey(c) === sel)) : ""}`;
}
function setProducts(list) {
  S.products = list;
  const box = $("#products");
  const seen = new Set();
  let prev = null;
  for (const p of list) {
    seen.add(p.product);
    let el = box.querySelector(`[data-product="${CSS.escape(p.product)}"]`);
    if (!el) { el = document.createElement("li"); el.className = "product"; el.dataset.product = p.product; }
    const html = productHtml(p);
    const busy = [...el.querySelectorAll("video")].some((v) => !v.paused);
    if (el.dataset.html !== html && !busy) { el.innerHTML = html; el.dataset.html = html; }
    el.classList.toggle("open", p.status === "open");
    if (prev ? prev.nextElementSibling !== el : box.firstElementChild !== el) prev ? prev.after(el) : box.prepend(el);
    prev = el;
  }
  for (const el of [...box.children]) if (!seen.has(el.dataset.product)) el.remove();
  $("#shelf-hint").hidden = list.length > 0;
  $("#report").hidden = list.length === 0;
  $("#rep-csv").href = `/api/rooms/${encodeURIComponent(S.room)}/report.csv`;
  $("#rep-html").href = `/api/rooms/${encodeURIComponent(S.room)}/report.html`;
  $("#k-products").textContent = list.length || "–";
  updateNowSelling(); scheduleRibbon();
}
$("#products").addEventListener("click", async (e) => {
  const src = e.target.closest("[data-seek]");
  if (src) {
    const t = Number(src.dataset.seek);
    seek(t);
    const line = [...S.lines.values()].find((r) => r.data.start <= t + 0.01 && t < (r.data.end || r.data.start) + 0.01);
    if (line) { line.el.scrollIntoView({ block: "center", behavior: "smooth" }); line.el.classList.add("hit"); setTimeout(() => line.el.classList.remove("hit"), 2000); }
    return;
  }
  const tile = e.target.closest("[data-sel]");
  if (tile) {
    S.sel.set(tile.dataset.sel, tile.dataset.key);
    const el = tile.closest(".product");
    el.dataset.html = ""; // force re-render of this product only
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
  const btn = e.target.closest("[data-choice]");
  if (btn) {
    const on = btn.getAttribute("aria-pressed") !== "true";
    await fetch("/api/clips/choice", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stream_id: S.room, clip_id: btn.dataset.clip, version: Number(btn.dataset.ver), choice: on ? btn.dataset.choice : "" }) });
    btn.parentElement.querySelectorAll("[data-choice]").forEach((b) => b.setAttribute("aria-pressed", "false"));
    btn.setAttribute("aria-pressed", String(on));
  }
});
function updateNowSelling() {
  const open = S.products.filter((p) => p.status === "open");
  const p = S.session && S.session.status === "running" ? open[open.length - 1] : null;
  $("#now-selling").hidden = !p;
  if (p) $("#ns-name").textContent = `${p.product}, ${p.name || p.seg_name || ""}`;
}

// ---------- comments, stats, health ----------
// Chat order: oldest at the top, newest at the bottom, the list follows the newest unless the viewer scrolled up.
function addComments(rows, live) {
  const box = $("#comments");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  for (const c of rows) {
    const li = document.createElement("li");
    if (live) li.className = "fresh";
    li.innerHTML = `<time>${tc(c.t)}</time><span>${esc(c.text)}</span>`;
    box.append(li);
  }
  while (box.children.length > 120) box.firstElementChild.remove();
  S.nComments = (S.nComments || 0) + rows.length;
  $("#c-count").textContent = S.nComments ? `${S.nComments} comment` : "Chưa có comment";
  if (atBottom || !live) box.scrollTop = box.scrollHeight;
}
function setStats(st) {
  S.stats = st;
  $("#k-viewers").textContent = st.viewers_now != null ? Number(st.viewers_now).toLocaleString("vi-VN") : "–";
  const pm = st.per_min || [];
  const last = pm.length > 1 ? pm[pm.length - 2] : pm[pm.length - 1];
  $("#k-cpm").textContent = last ? last.comments : "–";
  scheduleRibbon();
}
function setHealth(h) {
  S.health = h;
  if (h.last_t) S.lastT = Math.max(S.lastT, h.last_t);
  const usd = (h.llm || []).reduce((a, x) => a + (x.usd || 0), 0);
  $("#k-cost").textContent = usd ? usd.toFixed(2).replace(".", ",") + " USD" : "0 USD";
  const job = Object.fromEntries((h.llm || []).map((x) => [x.job, x]));
  const items = [
    ["Lời host đến pha", h.phase_lag_p50 != null ? `${Math.round(h.phase_lag_p50)} giây (trung vị)` : "chưa có"],
    ["Câu có pha", `${h.with_phase || 0}/${h.sentences || 0}`],
    ["Tách món", `${job.segment?.calls || 0} lượt gọi LLM`],
    ["Thẻ món", `${job.card?.calls || 0} lượt`],
    ["Chấm clip", `${job.clip_judge?.calls || 0} lượt`],
    ["Clip đã xuất", `${h.export?.done || 0}/${h.export?.total || 0}${h.export?.failed ? `, ${h.export.failed} lỗi` : ""}`],
  ];
  $("#health").innerHTML = items.map(([k, v]) => `<li>${k} <b>${esc(v)}</b></li>`).join("");
  if (S.session && h.last_t && S.session.status !== "running") $("#clock").textContent = tc(nowT());
}
setInterval(() => { if (S.session && S.session.status === "running") $("#clock").textContent = tc(nowT()); scheduleRibbon(); }, 1000);

// ---------- timeline ribbon (canvas): phase per sentence, product runs, viewers and comments per minute ----------
let ribbonQueued = false;
function scheduleRibbon() { if (!ribbonQueued) { ribbonQueued = true; requestAnimationFrame(drawRibbon); } }
function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
const PROD_COLORS = ["#3b6fd8", "#8a4fd0", "#d0457c", "#2b9bb0", "#6a8f1f", "#b7612a", "#4d5bce", "#a63fa0"];
function drawRibbon() {
  ribbonQueued = false;
  const cv = $("#ribbon"), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const lines = [...S.lines.values()].map((r) => r.data);
  const T = Math.max(60, nowT(), S.lastT, ...lines.map((l) => l.end || 0));
  const L = 70, R = W - 8, x = (t) => L + (R - L) * (t / T);
  g.font = "11px " + cssVar("--font"); g.fillStyle = cssVar("--ink-2"); g.textBaseline = "middle";
  g.fillText("Pha", 0, 12); g.fillText("Món", 0, 34); g.fillText("Người xem", 0, 66);
  const col = { BAN: cssVar("--ban"), GIA_CHOT: cssVar("--gia"), KHAC: cssVar("--khac") };
  for (const l of lines) {
    const ph = phaseOf(l); if (!ph) continue;
    g.fillStyle = col[ph] || cssVar("--rule");
    g.fillRect(x(l.start), 4, Math.max(1, x(l.end) - x(l.start)), 16);
  }
  const codes = [...new Set(S.products.map((p) => p.product))].sort();
  let run = null;
  const flush = () => {
    if (!run) return;
    const i = codes.indexOf(run.p);
    g.fillStyle = PROD_COLORS[(i < 0 ? 0 : i) % PROD_COLORS.length];
    const w = Math.max(1, x(run.b) - x(run.a));
    g.fillRect(x(run.a), 26, w, 16);
    if (w > 26) { g.fillStyle = "#fff"; g.fillText(run.p, x(run.a) + 4, 34); }
  };
  for (const l of lines) {
    if (run && l.product === run.p && l.start - run.b < 30) { run.b = l.end; continue; }
    flush(); run = l.product ? { p: l.product, a: l.start, b: l.end } : null;
  }
  flush();
  const pm = S.stats.per_min || [];
  const vmax = Math.max(1, ...pm.map((m) => m.viewers_avg || 0)), cmax = Math.max(1, ...pm.map((m) => m.comments || 0));
  const top = 50, h = 38;
  g.fillStyle = cssVar("--rule");
  for (const m of pm) { const bh = h * (m.comments / cmax) * 0.6; g.fillRect(x(m.window_start), top + h - bh, Math.max(1, x(m.window_start + 60) - x(m.window_start) - 1), bh); }
  g.strokeStyle = cssVar("--ink"); g.lineWidth = 1.5; g.beginPath();
  pm.forEach((m, i) => { const px = x(m.window_start + 30), py = top + h - h * ((m.viewers_avg || 0) / vmax); i ? g.lineTo(px, py) : g.moveTo(px, py); });
  g.stroke();
  const now = nowT();
  if (S.session && S.session.status === "running") {
    g.strokeStyle = cssVar("--onair"); g.lineWidth = 2; g.beginPath(); g.moveTo(x(now), 0); g.lineTo(x(now), H); g.stroke();
  }
  g.fillStyle = cssVar("--ink-2"); g.textAlign = "right"; g.fillText(tc(T), R, H - 4); g.textAlign = "left"; g.fillText("0:00", L, H - 4);
}
window.addEventListener("resize", scheduleRibbon);

// ---------- open a room: TikTok live link, a video on this machine, or an uploaded video ----------
const JOB_STATE = { starting: "đang khởi động", downloading: "đang tải video về", running: "đang chạy",
  stopping: "đang dừng", stopped: "đã dừng", done: "đã xong", failed: "lỗi" };
const dlg = $("#opener");
let jobTimer = null, waitJob = null;

function showErr(msg) { const e = $("#op-error"); e.textContent = msg || ""; e.hidden = !msg; }
$("#open-btn").addEventListener("click", () => {
  showErr(""); dlg.showModal(); loadVideos(); refreshJobs();
  clearInterval(jobTimer); jobTimer = setInterval(refreshJobs, 2000);
});
dlg.addEventListener("close", () => { clearInterval(jobTimer); jobTimer = null; });
document.querySelectorAll(".op-tabs [data-tab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".op-tabs [data-tab]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
  document.querySelectorAll(".op-pane").forEach((p) => { p.hidden = p.dataset.pane !== b.dataset.tab; });
  showErr("");
}));

async function loadVideos() {
  const list = await (await fetch("/api/manager/videos")).json();
  const where = { raw: "phiên đã quay", raw_chain: "phiên quay liên tục", uploads: "video tải lên", live: "live đã theo dõi" };
  $("#local-list").innerHTML = list.map((v) => `<option value="${esc(v.key)}">${esc(v.name)} (${where[v.where] || v.where},
    ${String(v.size_gb).replace(".", ",")} GB${v.has_comments ? ", có comment" : ""})</option>`).join("")
    || `<option value="">Chưa có video nào trên máy</option>`;
}

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || `Lỗi ${r.status}`);
  return d;
}
function busy(form, on) { form.querySelector(".primary").disabled = on; }
// Keep the open buttons locked while a room is starting, so a double click cannot open the same room twice.
function lockOpen(on) { document.querySelectorAll("#opener .primary").forEach((b) => { b.disabled = on; }); }
async function started(job) { waitJob = job.id; lockOpen(true); await refreshJobs(); }

$("#f-live").minutes.addEventListener("change", (e) => { $("#until-note").hidden = e.target.value !== "0"; });
$("#f-live").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = e.target; showErr(""); busy(f, true);
  try { await started(await post("/api/manager/live", { link: f.link.value, minutes: Number(f.minutes.value) })); }
  catch (ex) { showErr(ex.message); busy(f, false); }
});
$("#f-local").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = e.target; showErr(""); busy(f, true);
  try {
    await started(await post("/api/manager/local", { key: f.key.value, speed: Number(f.speed.value), with_events: f.events.checked,
      start: Number(f.from.value || 0) * 60, end: f.to.value ? Number(f.to.value) * 60 : null }));
  } catch (ex) { showErr(ex.message); busy(f, false); }
});
$("#f-upload").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = e.target; showErr("");
  const file = f.file.files[0], url = f.url.value.trim(), speed = Number(f.speed.value);
  if (!file && !url) { showErr("Chọn một file video hoặc dán link video."); return; }
  busy(f, true);
  try {
    if (url && !file) { await started(await post("/api/manager/url", { url, speed })); return; }
    const prog = $("#up-prog"); prog.hidden = false; prog.value = 0;
    const job = await new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("PUT", `/api/manager/upload?name=${encodeURIComponent(file.name)}&speed=${speed}`);
      x.upload.onprogress = (ev) => { if (ev.lengthComputable) prog.value = ev.loaded / ev.total; };
      x.onload = () => (x.status < 300 ? resolve(JSON.parse(x.responseText)) : reject(new Error(JSON.parse(x.responseText || "{}").detail || `Lỗi ${x.status}`)));
      x.onerror = () => reject(new Error("Tải lên bị ngắt"));
      x.send(file);
    });
    prog.hidden = true; await started(job);
  } catch (ex) { showErr(ex.message); busy(f, false); }
});

async function refreshJobs() {
  const jobs = await (await fetch("/api/manager/jobs")).json();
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
  if (w && w.status === "failed") { showErr(w.message || "Không mở được phòng, xem log."); waitJob = null; }
  if (w && w.sid) {
    const rooms = await (await fetch("/api/rooms")).json();
    if (rooms.some((r) => r.stream_id === w.sid)) { waitJob = null; dlg.close(); goRoom(w.sid); }
  }
}
$("#jobs").addEventListener("click", async (e) => {
  const go = e.target.closest("[data-go]"), st = e.target.closest("[data-stop]");
  if (go) { dlg.close(); goRoom(go.dataset.go); }
  if (st) { await fetch(`/api/manager/jobs/${encodeURIComponent(st.dataset.stop)}/stop`, { method: "POST" }); refreshJobs(); }
});
async function goRoom(sid) {
  history.replaceState(null, "", "?room=" + encodeURIComponent(sid));
  await loadRooms();
}

loadRooms();
