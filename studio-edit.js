/* 右ドック：AI連携（赤入れピン・Context Pack・パッチ試着）・セマンティック調整・差分保存 */
"use strict";

el("editor").innerHTML = `
  <div class="dock-tabs" role="tablist">
    <button class="dock-tab active" data-tab="ai" id="tab-ai" role="tab" aria-selected="true" aria-controls="pane-ai">AI連携 <span id="notes-badge" class="badge open">0</span></button>
    <button class="dock-tab" data-tab="adjust" id="tab-adjust" role="tab" aria-selected="false" aria-controls="pane-adjust">クイック調整</button>
    <button class="dock-tab" data-tab="diff" id="tab-diff" role="tab" aria-selected="false" aria-controls="pane-diff">差分・詳細</button>
  </div>

  <div class="dock-body">
    <!-- Tab 1: AI連携 -->
    <section id="pane-ai" role="tabpanel" aria-labelledby="tab-ai">
      <div class="card">
        <h3>
          <span>AI コンテキスト連携</span>
          <span class="muted" id="ctx-pos">f0</span>
        </h3>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button id="copy-context" class="primary" style="flex:1">📋 AIへコピー</button>
          <button id="copy-all-notes" class="compact" title="未解決の赤入れピンをまとめて AI コンテキスト出力">📚 全ピン一括</button>
          <button id="export-context" class="compact" title=".studio/context/latest.md と PNG を書き出す">📄 出力</button>
        </div>
        <small class="muted" id="export-hint" style="display:block;margin-top:6px">
          現在位置・In/Out区間・ショット・カメラ値・赤入れメモ・PNG を構造化して AI へ渡します。
        </small>
      </div>

      <div class="card">
        <h3>
          <span>📌 赤入れメモ</span>
          <span style="display:inline-flex;gap:4px">
            <button id="prev-note" class="compact" title="前のメモへジャンプ">◀ 前メモ</button>
            <button id="next-note" class="compact" title="次のメモへジャンプ">次メモ ▶</button>
            <button id="toggle-all-notes" class="compact" title="未解決メモを試着対象として全選択/解除">全選択</button>
            <button id="pick-point" class="compact" title="プレビュー画面上の気になる場所をクリック">📍 3D座標</button>
          </span>
        </h3>
        <div style="display:flex;gap:6px;margin-bottom:6px">
          <input id="note-text" type="text" aria-label="赤入れメモ内容" placeholder="例: 頭頂が少し切れてる / ここでウインク" style="flex:1" />
          <button id="add-note" class="primary compact">追加</button>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;margin-bottom:6px">
          <span id="note-point-label" class="muted">座標未指定（Shift+クリックでも指定可）</span>
          <button id="clear-point" class="compact hidden">座標解除</button>
        </div>
        <div id="notes-list"></div>
      </div>

      <div class="card">
        <h3>
          <span>🧪 AI パッチ試着（自動 A 固定）</span>
        </h3>
        <input id="prop-title" type="text" aria-label="試着タイトル" placeholder="試着タイトル（例: 頭頂マージン調整）" style="width:100%;margin-bottom:6px" />
        <textarea id="prop-patch" aria-label="AI パッチ JSON" placeholder='[{"op":"replace","path":"/cameras/ad_shot_002/fov","value":44}]' style="min-height:76px"></textarea>
        <div style="display:flex;gap:6px;margin-top:6px">
          <button id="try-proposal" class="primary" style="flex:1">B に試着（A自動固定）</button>
        </div>
      </div>

      <div class="card">
        <h3>
          <span>🌡️ 時間軸 QA ヒートマップ</span>
          <span style="display:inline-flex;gap:4px;align-items:center">
            <span id="pref-status" class="pref-badge" hidden></span>
            <button id="run-qa-heatmap" class="primary compact">🌡️ 時間軸QA診断</button>
          </span>
        </h3>
        <div id="qa-summary" class="muted" style="font-size:11px;margin-bottom:4px">タイムライン上の長尺・見切れ・露出・フリッカーを診断します。</div>
        <div id="qa-issues-list"></div>
      </div>

      <div class="card">
        <h3>
          <span>🎲 マルチテイクトレイ</span>
          <button id="generate-takes-btn" class="primary compact">🎲 3案テイク生成</button>
        </h3>
        <div id="takes-status" class="muted" style="font-size:11px;margin-bottom:4px">レイヤー別に選んで B に試着できます。</div>
        <div id="takes-list"></div>
      </div>
    </section>

    <!-- Tab 2: クイック調整 -->
    <section id="pane-adjust" role="tabpanel" aria-labelledby="tab-adjust" hidden>
      <div class="card">
        <h3>
          <span>現在ショット・カメラ自動調整</span>
          <span style="display:inline-flex;gap:6px;align-items:center">
            <button id="fit-face-btn" class="compact" title="顔が画面内に収まるようカメラを自動試着">🎯 顔ベスト収め</button>
            <label style="font-size:11px;font-weight:400"><input id="follow-shot" type="checkbox" checked /> 追従</label>
          </span>
        </h3>
        <div id="quick-camera"></div>
      </div>

      <div class="card">
        <h3>
          <span>📦 配置ドラッグ（小道具・ライト）</span>
          <span class="muted" style="font-size:11px">XZ / Alt:高さ / R・Shift:回転</span>
        </h3>
        <div id="quick-layout" style="display:flex;flex-direction:column;gap:6px">
          <div style="display:flex;gap:6px;align-items:center">
            <select id="layout-target-select" style="flex:1;font-size:12px">
              <option value="">（画面クリックまたは一覧から選択）</option>
            </select>
            <button id="layout-refresh-btn" class="compact" title="配置対象一覧を再読込">🔄</button>
          </div>
          <div id="layout-target-readout" class="muted" style="font-size:11px">上部バーの「📦 配置ドラッグ」をONにして画面上をドラッグ</div>
        </div>
      </div>

      <div class="card">
        <h3>
          <span>✨ ルック試着（A/B比較）</span>
          <span class="muted" style="font-size:11px">クリックでBへ試着</span>
        </h3>
        <div id="look-presets" class="look-chips"></div>
      </div>

      <div class="card">
        <h3><span>表情ウェイト</span></h3>
        <div id="quick-expr"></div>
      </div>

      <div class="card">
        <h3>
          <span>😊 顔オート＆表情スタンプ</span>
          <span class="muted" style="font-size:11px">In/Out または ±15f</span>
        </h3>
        <button id="face-auto-btn" class="primary compact" style="width:100%;margin-bottom:6px">✨ 顔自動適用 (リップ/瞬き/視線)</button>
        <label style="display:flex;align-items:center;gap:6px;font-size:11px;margin-bottom:6px">
          <span class="muted">強度</span>
          <input id="face-stamp-intensity" type="range" min="0.2" max="1.5" step="0.05" value="1.0" style="flex:1" />
          <span id="face-stamp-intensity-val" class="muted" style="min-width:30px;text-align:right">1.00</span>
        </label>
        <div id="face-presets" class="look-chips"></div>
      </div>

      <div class="card">
        <h3>
          <span>💃 ダンスクリップ編集</span>
          <span class="muted" style="font-size:11px">区間・速度・反転</span>
        </h3>
        <div id="quick-clips"></div>
      </div>

      <div class="card">
        <h3>
          <span>🎨 演出パレット（特効・ダンス・テンプレ）</span>
        </h3>
        <div class="palette-sub">⚡ ビート同期特効（In/Out または現在ショット）</div>
        <div id="fx-presets" class="look-chips"></div>
        <div class="palette-sub" style="display:flex;align-items:center;justify-content:space-between">
          <span>💃 ダンスフレーズ候補</span>
          <button id="refresh-dance-candidates" class="compact">🔄 更新</button>
        </div>
        <div id="dance-candidates" class="look-chips"></div>
        <div id="dance-qa-status" class="muted" style="font-size:11px;margin-top:4px"></div>
        <div class="palette-sub">📋 音楽時間（bar:beat）区間テンプレート</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button id="tpl-export-btn" class="compact">📋 区間テンプレ抽出</button>
          <button id="tpl-apply-btn" class="compact" disabled>📌 現在位置へ適用</button>
        </div>
        <div id="tpl-status" class="muted" style="font-size:11px;margin-top:4px">未抽出</div>
      </div>

      <div class="card">
        <h3>
          <span>🎬 Auto-Director v2 ドラフト試着</span>
          <span class="muted" style="font-size:11px">ロック済み保護</span>
        </h3>
        <div id="director-locks" style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px"></div>
        <div style="display:flex;gap:6px;align-items:center;margin-bottom:6px">
          <label style="font-size:11px;display:inline-flex;align-items:center;gap:4px">
            Seed <input id="director-seed" type="number" value="0" min="0" max="9999" style="width:56px" />
          </label>
          <label style="font-size:11px;display:inline-flex;align-items:center;gap:4px">
            最短秒 <input id="director-min-sec" type="number" value="1.2" min="0.4" max="10" step="0.2" style="width:56px" />
          </label>
          <button id="run-director" class="primary compact" style="margin-left:auto">🎬 自動演出試着</button>
        </div>
        <div style="display:flex;gap:6px;align-items:center;margin-bottom:6px">
          <button id="run-wizard" class="compact" style="width:100%">🪄 フル演出ドラフト試着 (顔+特効+カメラ)</button>
        </div>
        <small class="muted">楽曲・テンポからカット割りを別プロセスで自動生成し、A固定付きで B へ試着します。</small>
      </div>

      <div class="card">
        <h3>
          <span>詳細フィールド編集</span>
          <button id="current-camera" class="compact">現在ショット</button>
        </h3>
        <label style="display:block;margin-bottom:6px">
          <span class="muted" style="display:block;font-size:11px;margin-bottom:4px">編集対象</span>
          <select id="edit-target" style="width:100%"></select>
        </label>
        <section id="fields"></section>
      </div>
    </section>

    <!-- Tab 3: 差分・詳細 -->
    <section id="pane-diff" role="tabpanel" aria-labelledby="tab-diff" hidden>
      <div class="card">
        <h3>
          <span>🎬 MP4 / Shorts 本番書き出し</span>
          <span class="muted" style="font-size:11px">別プロセス実行</span>
        </h3>
        <div style="display:flex;gap:6px;align-items:center;margin-bottom:6px;flex-wrap:wrap">
          <select id="export-profile" aria-label="書き出しプロファイル" style="flex:1;min-width:110px">
            <option value="">台本設定 (16:9)</option>
          </select>
          <button id="start-export" class="primary compact">▶ 書き出し</button>
          <button id="start-aov-export" class="compact" title="Depth/Normal/Albedo/ID/2D Motion Vector 連番を書き出す">🎨 AOV 書き出し</button>
          <button id="cancel-export" class="compact" hidden>■ 中止</button>
        </div>
        <label style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:#afc1d8;margin-bottom:6px">
          <input id="export-audit" type="checkbox" checked /> 完了後に master-check 自動監査
        </label>
        <div id="export-status" class="muted" style="font-size:11px">待機中</div>
      </div>

      <div class="card">
        <h3><span>保存する差分（RFC6902）</span></h3>
        <pre id="diff">[]</pre>
      </div>
      <div class="card">
        <h3><span>JSON Pointer 差分を直接適用</span></h3>
        <textarea id="patch" aria-label="JSON差分">[]</textarea>
        <div style="display:flex;gap:6px;margin-top:6px">
          <button id="apply-patch" class="compact">差分を適用</button>
          <button id="reload-source" class="compact">外部台本を再読み込み</button>
        </div>
      </div>
    </section>
  </div>

  <div class="dock-footer">
    <button id="undo" class="compact">戻す</button>
    <button id="redo" class="compact">進める</button>
    <button id="save" class="primary" style="margin-left:auto">台本に保存</button>
    <output id="dirty" class="muted" style="font-size:11px"></output>
  </div>
`;

let documentState = null,
  editBusy = false,
  editorEpoch = 0,
  activeTab = "ai",
  patchFlushTimer = null,
  sliderDragCount = 0,
  deferredQuickRefresh = false;
const pendingPatchGroups = new Map();
const selectedProposalNotes = new Set();
const lockedDirectorShots = new Set();
let lookPresetsCache = null;
let orbitDrag = null;
let wheelCam = null,
  wheelTimer = null;
let camPreviewInFlight = false,
  camPreviewQueued = null,
  camPreviewSeq = 0;

function cancelCameraPreview() {
  camPreviewQueued = null;
  camPreviewSeq += 1;
  window.studioApi.endLivePreview?.();
}

function requestCameraPreview(payload) {
  if (!meta || !payload || payload.gen !== meta.generation) return;
  camPreviewQueued = payload;
  if (!camPreviewInFlight) void drainCameraPreview();
}

async function drainCameraPreview() {
  if (camPreviewInFlight) return;
  camPreviewInFlight = true;
  try {
    while (camPreviewQueued) {
      const item = camPreviewQueued;
      camPreviewQueued = null;
      if (!meta || item.gen !== meta.generation) break;
      if (window.studioApi.getWanted() !== item.frame) break;
      const seq = camPreviewSeq;
      const body = {
        generation: item.gen,
        frame: item.frame,
        camera: item.camera,
      };
      if (item.eye !== undefined) body.eye = item.eye;
      if (item.target !== undefined) body.target = item.target;
      if (item.fov !== undefined) body.fov = item.fov;
      try {
        const resp = await fetch("/api/camera/preview", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Studio-Token": meta.token,
          },
          body: JSON.stringify(body),
        });
        if (!resp.ok) {
          if (resp.status === 409) break;
          continue;
        }
        const buf = await resp.arrayBuffer();
        if (seq !== camPreviewSeq || !meta || item.gen !== meta.generation) continue;
        if (window.studioApi.getWanted() !== item.frame) continue;
        const w = Number(resp.headers.get("X-Studio-Width") || 0);
        const h = Number(resp.headers.get("X-Studio-Height") || 0);
        const ms = Number(resp.headers.get("X-Studio-Ms") || NaN);
        window.studioApi.paintPreviewBytes?.(buf, w, h, ms);
      } catch {
        // Ignore transient preview errors during rapid drag
      }
    }
  } finally {
    camPreviewInFlight = false;
  }
}

function commitCameraOps(groupKey, ops) {
  if (!ops || !ops.length) return;
  if (patchFlushTimer) {
    clearTimeout(patchFlushTimer);
    patchFlushTimer = null;
  }
  pendingPatchGroups.delete(groupKey);
  cancelCameraPreview();
  if (editBusy) {
    pendingPatchGroups.set(groupKey, ops);
  } else {
    void mutate("/api/edit", { patch: ops });
  }
}

const escapePointer = (text) =>
  String(text).replaceAll("~", "~0").replaceAll("/", "~1");
function path(parts) {
  return "/" + parts.map(escapePointer).join("/");
}
function parseValue(text) {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function setTab(name) {
  activeTab = name;
  for (const btn of document.querySelectorAll(".dock-tab")) {
    const selected = btn.dataset.tab === name;
    btn.classList.toggle("active", selected);
    btn.setAttribute("aria-selected", selected ? "true" : "false");
  }
  el("pane-ai").hidden = name !== "ai";
  el("pane-adjust").hidden = name !== "adjust";
  el("pane-diff").hidden = name !== "diff";
  if (name === "adjust" && documentState && meta) {
    renderQuickCamera();
    renderQuickExpressions();
  }
}
for (const btn of document.querySelectorAll(".dock-tab")) {
  btn.onclick = () => setTab(btn.dataset.tab);
}

function targetOptions(doc) {
  const out = [];
  for (const name of Object.keys(doc.cameras || {}))
    out.push(["camera:" + name, "カメラ · " + name]);
  out.push(["light", "平行光"]);
  (doc.lights || []).forEach((value, i) =>
    out.push(["light:" + i, "ライト · " + value.id]),
  );
  for (const [name, node] of Object.entries(doc.nodes || {}))
    if (node.model) out.push(["expression:" + name, "表情 · " + name]);
  (doc.shots || []).forEach((value, i) =>
    out.push(["shot:" + i, "ショット時刻 · " + value.camera + " #" + i]),
  );
  (doc.timeline?.tracks || []).forEach((value, i) =>
    out.push(["track:" + i, "イベント · " + value.target]),
  );
  for (const name of Object.keys(doc.profiles || {}))
    out.push(["profile:" + name, "余白 · " + name]);
  return out;
}

function flushPendingPatches() {
  if (editBusy || !pendingPatchGroups.size) return;
  const merged = [];
  for (const ops of pendingPatchGroups.values()) merged.push(...ops);
  pendingPatchGroups.clear();
  void mutate("/api/edit", { patch: merged });
}

function schedulePatch(groupKey, patchOps) {
  pendingPatchGroups.set(groupKey, patchOps);
  if (patchFlushTimer) clearTimeout(patchFlushTimer);
  patchFlushTimer = setTimeout(() => {
    patchFlushTimer = null;
    flushPendingPatches();
  }, 90);
}

function attachSliderDragGuard(rng) {
  let active = false;
  const begin = () => {
    if (!active) {
      active = true;
      sliderDragCount += 1;
    }
  };
  const end = () => {
    if (active) {
      active = false;
      sliderDragCount = Math.max(0, sliderDragCount - 1);
      if (sliderDragCount === 0 && deferredQuickRefresh) {
        deferredQuickRefresh = false;
        renderQuickCamera();
        renderQuickExpressions();
      }
    }
  };
  rng.addEventListener("pointerdown", begin);
  rng.addEventListener("pointerup", end);
  rng.addEventListener("pointercancel", end);
  rng.addEventListener("change", end);
  rng.addEventListener("blur", end);
}

function isRailMotion(cam) {
  const m = cam?.motion;
  if (!m || typeof m !== "object") return false;
  return m.type === "catmullRom" || m.type === "bezier";
}

function resolvedWorldTarget(camName, cam) {
  const perFrame = window.studioApi.getFrameCameraTarget?.(camName);
  if (Array.isArray(perFrame) && perFrame.length === 3) return perFrame;
  const evaluated = meta?.cameraTargets?.[camName];
  if (Array.isArray(evaluated) && evaluated.length === 3) return evaluated;
  if (!cam?.targetNode && Array.isArray(cam?.target) && cam.target.length === 3) {
    return cam.target;
  }
  return [0, 1.0, 0];
}

function renderQuickCamera() {
  const wrap = el("quick-camera");
  if (!documentState || !meta) {
    wrap.textContent = "読込中…";
    return;
  }
  const doc = documentState.document;
  const camName = activeShot(wanted).camera;
  const cam = doc.cameras?.[camName];
  if (!cam) {
    wrap.textContent = "アクティブカメラなし";
    return;
  }
  wrap.replaceChildren();
  const title = document.createElement("div");
  title.className = "muted";
  title.style.cssText = "font-size:11px;margin-bottom:6px";
  title.textContent =
    `対象カメラ: ${camName}` +
    (cam.targetNode ? ` (追従: ${cam.targetNode})` : "") +
    (cam.motion && !isRailMotion(cam) ? ` · ${cam.motion.type}` : "");
  wrap.append(title);

  const addSlider = (label, min, max, step, val, unit, onInput, onCommit) => {
    const row = document.createElement("div");
    row.className = "slider-row";
    const lbl = document.createElement("span");
    lbl.textContent = label;
    const rng = document.createElement("input");
    rng.type = "range";
    rng.setAttribute("aria-label", label);
    rng.min = String(min);
    rng.max = String(max);
    rng.step = String(step);
    rng.value = String(val);
    attachSliderDragGuard(rng);
    const out = document.createElement("output");
    out.textContent = Number(val).toFixed(step < 0.1 ? 2 : 1) + unit;
    rng.oninput = () => {
      const v = parseFloat(rng.value);
      out.textContent = v.toFixed(step < 0.1 ? 2 : 1) + unit;
      onInput(v);
    };
    if (onCommit) {
      rng.onchange = () => {
        const v = parseFloat(rng.value);
        out.textContent = v.toFixed(step < 0.1 ? 2 : 1) + unit;
        onCommit(v);
      };
    }
    row.append(lbl, rng, out);
    wrap.append(row);
  };

  // FOV slider (protect keyed FOV from accidental overwrite)
  const fovKeyed = cam.fov !== undefined && typeof cam.fov !== "number";
  if (fovKeyed) {
    const fovNote = document.createElement("small");
    fovNote.className = "muted";
    fovNote.style.cssText = "display:block;margin-bottom:6px";
    fovNote.textContent = "FOV はキーフレーム設定中のため、詳細編集から変更してください。";
    wrap.append(fovNote);
  } else {
    const curFov = typeof cam.fov === "number" ? cam.fov : 45;
    const fovOps = (v) => [
      { op: cam.fov !== undefined ? "replace" : "add", path: path(["cameras", camName, "fov"]), value: v },
    ];
    addSlider(
      "FOV",
      18,
      75,
      0.5,
      curFov,
      "°",
      (v) => {
        requestCameraPreview({ gen: meta.generation, frame: wanted, camera: camName, fov: v });
        if (sliderDragCount === 0) schedulePatch(`cam:${camName}:fov`, fovOps(v));
      },
      (v) => commitCameraOps(`cam:${camName}:fov`, fovOps(v)),
    );
  }

  // Polar controls when eye is a numeric 3-vector and motion is not a spline rail (catmullRom/bezier)
  const railBlocked = isRailMotion(cam);
  if (!railBlocked && Array.isArray(cam.eye) && cam.eye.length === 3) {
    const worldTgt = resolvedWorldTarget(camName, cam);
    const hasTargetNode = Boolean(cam.targetNode);
    const rawTgt = Array.isArray(cam.target) && cam.target.length === 3 ? cam.target : [0, 0, 0];
    let dx = cam.eye[0] - worldTgt[0],
      dy = cam.eye[1] - worldTgt[1],
      dz = cam.eye[2] - worldTgt[2];
    const dist0 = Math.max(0.3, Math.hypot(dx, dy, dz));
    const yaw0 = (Math.atan2(dx, dz) * 180) / Math.PI;
    const elev0 = (Math.asin(Math.max(-0.98, Math.min(0.98, dy / dist0))) * 180) / Math.PI;

    let st = { dist: dist0, yaw: yaw0, elev: elev0, ty: rawTgt[1], tyChanged: false };
    const computePolar = () => {
      const yr = (st.yaw * Math.PI) / 180;
      const er = (st.elev * Math.PI) / 180;
      const horiz = st.dist * Math.cos(er);
      const baseY = worldTgt[1] + (st.ty - rawTgt[1]);
      const nx = +(worldTgt[0] + horiz * Math.sin(yr)).toFixed(4);
      const ny = +(baseY + st.dist * Math.sin(er)).toFixed(4);
      const nz = +(worldTgt[2] + horiz * Math.cos(yr)).toFixed(4);
      const eye = [nx, ny, nz];
      const ops = [{ op: "replace", path: path(["cameras", camName, "eye"]), value: eye }];
      let target;
      if (st.tyChanged && Array.isArray(cam.target) && cam.target.length === 3) {
        target = [rawTgt[0], +st.ty.toFixed(4), rawTgt[2]];
        ops.push({ op: "replace", path: path(["cameras", camName, "target"]), value: target });
      }
      return { eye, target, ops };
    };
    const previewPolar = () => {
      const { eye, target, ops } = computePolar();
      requestCameraPreview({
        gen: meta.generation,
        frame: wanted,
        camera: camName,
        eye,
        ...(target !== undefined ? { target } : {}),
      });
      if (sliderDragCount === 0) schedulePatch(`cam:${camName}:polar`, ops);
    };
    const commitPolar = () => {
      const { ops } = computePolar();
      commitCameraOps(`cam:${camName}:polar`, ops);
    };

    addSlider("距離 (寄り/引き)", 0.6, 8.0, 0.05, dist0, "m", (v) => { st.dist = v; previewPolar(); }, (v) => { st.dist = v; commitPolar(); });
    addSlider("水平角 (Yaw)", -180, 180, 1, yaw0, "°", (v) => { st.yaw = v; previewPolar(); }, (v) => { st.yaw = v; commitPolar(); });
    addSlider("見上げ/見下ろし", -35, 45, 0.5, elev0, "°", (v) => { st.elev = v; previewPolar(); }, (v) => { st.elev = v; commitPolar(); });
    if (Array.isArray(cam.target) && cam.target.length === 3) {
      addSlider(
        hasTargetNode ? "注視点オフセット Y" : "注視点高さ Y",
        hasTargetNode ? -0.8 : 0.2,
        hasTargetNode ? 0.8 : 2.0,
        0.02,
        rawTgt[1],
        "m",
        (v) => { st.ty = v; st.tyChanged = true; previewPolar(); },
        (v) => { st.ty = v; st.tyChanged = true; commitPolar(); },
      );
    }
  } else {
    const note = document.createElement("small");
    note.className = "muted";
    note.textContent = "スプライン軌道カメラです。FOV 調整または AI へ指示してください。";
    wrap.append(note);
  }
}

function evalExprAt(spec, frame) {
  if (typeof spec === "number") return spec;
  const keys = spec?.keys;
  if (!Array.isArray(keys) || !keys.length) return 0;
  const sorted = [...keys]
    .filter((k) => k && typeof k.frame === "number" && typeof k.value === "number")
    .sort((a, b) => a.frame - b.frame);
  if (!sorted.length) return 0;
  const interp = String(spec?.interpolation || "LINEAR").toUpperCase();
  if (frame <= sorted[0].frame) return sorted[0].value;
  if (frame >= sorted[sorted.length - 1].frame) return sorted[sorted.length - 1].value;
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i], b = sorted[i + 1];
    if (a.frame <= frame && frame <= b.frame) {
      if (interp === "STEP") return frame === b.frame ? b.value : a.value;
      const span = b.frame - a.frame;
      const t = span ? (frame - a.frame) / span : 0;
      return a.value * (1 - t) + b.value * t;
    }
  }
  return 0;
}

function renderQuickExpressions() {
  const wrap = el("quick-expr");
  if (!documentState || !meta) return;
  const doc = documentState.document;
  wrap.replaceChildren();
  const modelNodes = Object.entries(doc.nodes || {}).filter(([, n]) => n.model);
  if (!modelNodes.length) {
    wrap.textContent = "モデルノードなし";
    return;
  }
  const [nodeName, node] = modelNodes[0];
  const exprs = node.expressions || {};
  const names = Object.keys(exprs);
  if (!names.length) {
    const small = document.createElement("small");
    small.className = "muted";
    small.textContent = `${nodeName} に表情キーがありません（詳細編集から追加可能）`;
    wrap.append(small);
    return;
  }
  for (const ename of names.slice(0, 10)) {
    const spec = exprs[ename];
    const curVal = evalExprAt(spec, wanted);
    const row = document.createElement("div");
    row.className = "slider-row";
    const lbl = document.createElement("span");
    lbl.textContent = ename;
    lbl.title = typeof spec === "number" ? "固定ウェイト" : "キーフレーム補間（現在フレームにキー打設）";
    const rng = document.createElement("input");
    rng.type = "range";
    rng.setAttribute("aria-label", `表情 ${ename}`);
    rng.min = "0";
    rng.max = "1";
    rng.step = "0.02";
    rng.value = String(curVal);
    attachSliderDragGuard(rng);
    const out = document.createElement("output");
    out.textContent = curVal.toFixed(2);
    rng.oninput = () => {
      const v = +parseFloat(rng.value).toFixed(3);
      out.textContent = v.toFixed(2);
      if (typeof spec === "number") {
        schedulePatch(`expr:${nodeName}:${ename}`, [
          { op: "replace", path: path(["nodes", nodeName, "expressions", ename]), value: v },
        ]);
      } else if (spec && Array.isArray(spec.keys)) {
        const nextKeys = spec.keys.filter((k) => k.frame !== wanted);
        nextKeys.push({ frame: wanted, value: v });
        nextKeys.sort((a, b) => a.frame - b.frame);
        schedulePatch(`expr:${nodeName}:${ename}`, [
          {
            op: "replace",
            path: path(["nodes", nodeName, "expressions", ename]),
            value: { interpolation: spec.interpolation || "LINEAR", keys: nextKeys },
          },
        ]);
      }
    };
    row.append(lbl, rng, out);
    wrap.append(row);
  }
}

function fields() {
  if (!documentState) return;
  const doc = documentState.document,
    selected = el("edit-target").value,
    at = selected.indexOf(":"),
    type = at < 0 ? selected : selected.slice(0, at),
    name = selected.slice(at + 1),
    target = el("fields");
  target.replaceChildren();
  function field(label, parts, value, fallback) {
    const exists = value !== undefined,
      current = exists ? value : fallback;
    const row = document.createElement("label");
    row.style.cssText = "display:block;margin:8px 0";
    const title = document.createElement("span");
    title.textContent = label;
    title.style.cssText = "display:block;margin-bottom:4px;color:#afc1d8;font-size:11px";
    row.append(title);
    const input = document.createElement(
      typeof current === "object" && !Array.isArray(current) ? "textarea" : "input",
    );
    input.value = JSON.stringify(current);
    input.setAttribute("aria-label", label);
    input.style.width = "100%";
    input.onchange = async () => {
      const val = parseValue(input.value);
      const operation =
        parts[0] === "light" && !doc.light
          ? { op: "add", path: "/light", value: { [parts[1]]: val } }
          : { op: exists ? "replace" : "add", path: path(parts), value: val };
      await mutate("/api/edit", { patch: [operation] });
    };
    row.append(input);
    target.append(row);
  }
  if (type === "camera") {
    const camera = doc.cameras[name];
    for (const [key, label, fallback] of [
      ["eye", "カメラ位置 [x,y,z]", [0, 1, 3]],
      ["target", "注視点 [x,y,z]", [0, 1, 0]],
      ["fov", "FOV（度）", 45],
      ["motion", "軌道キー（JSON）", null],
    ]) {
      if (key === "target" && camera.targetNode && camera.target === undefined) continue;
      if (key === "motion" && camera.motion === undefined) continue;
      field(label, ["cameras", name, key], camera[key], fallback);
    }
  } else if (type === "light") {
    const value = name === "light" || at < 0 ? doc.light || {} : doc.lights[+name],
      base = at < 0 ? ["light"] : ["lights", +name];
    const defaults = {
      direction: [0.3, 0.8, 1],
      color: [1, 1, 1],
      ambient: 0.35,
      diffuse: 0.7,
      intensity: 1,
      innerConeAngle: 10,
      outerConeAngle: 30,
    };
    const keys =
      at < 0
        ? ["direction", "color", "ambient", "diffuse"]
        : [
            "position",
            "target",
            "color",
            "intensity",
            ...(value.type === "spot" ? ["innerConeAngle", "outerConeAngle"] : []),
          ];
    for (const key of keys)
      if (value[key] !== undefined || key in defaults)
        field(key, [...base, key], value[key], defaults[key]);
  } else if (type === "expression") {
    const value = doc.nodes[name].expressions;
    if (value)
      for (const [key, weight] of Object.entries(value))
        field(key + " ウェイト／キー", ["nodes", name, "expressions", key], weight, 0);
    else
      field("表情ウェイト（JSON）", ["nodes", name, "expressions"], undefined, { happy: 0 });
  } else if (type === "shot") {
    field("開始（フレーム、例 120 ／拍、例 2:1）", ["shots", +name, "start"], doc.shots[+name].start, 0);
  } else if (type === "profile") {
    const value = doc.profiles[name];
    field("被写体枠 [左,上,右,下]", ["profiles", name, "subjectArea"], value.subjectArea, [0.08, 0.06, 0.92, 0.85]);
    field("字幕枠 [左,上,右,下]", ["profiles", name, "textArea"], value.textArea, [0.05, 0.79, 0.95, 0.95]);
    field("字幕位置 [x,y]", ["profiles", name, "textPosition"], value.textPosition, [0.5, 0.88]);
  } else if (type === "track") {
    const value = doc.timeline.tracks[+name];
    const isCamera =
      /^\/(cameras|light|lights)\//.test(value.target) ||
      /^\/nodes\/[^/]+\/expressions\//.test(value.target);
    if (isCamera)
      field("イベントの時刻・値", ["timeline", "tracks", +name, "keys"], value.keys, []);
    else
      (value.keys || []).forEach((key, i) =>
        field("キー " + i + " の時刻", ["timeline", "tracks", +name, "keys", i, "t"], key.t, 0),
      );
  }
}

function renderNotesList(notes) {
  const list = el("notes-list");
  const openIds = new Set(notes.filter((n) => (n.status || "open") === "open").map((n) => n.id));
  for (const id of [...selectedProposalNotes]) {
    if (!openIds.has(id)) selectedProposalNotes.delete(id);
  }
  const openCount = notes.filter((n) => (n.status || "open") !== "resolved").length;
  el("notes-badge").textContent = String(openCount);
  list.replaceChildren();
  if (!notes.length) {
    const empty = document.createElement("small");
    empty.className = "muted";
    empty.textContent = "まだ赤入れメモがありません。気になるフレームで M を押して追加してください。";
    list.append(empty);
    return;
  }
  const knownStatuses = { open: "未解決", proposed: "提案中", resolved: "解決済" };
  notes.forEach((n, idx) => {
    const safeStatus = Object.prototype.hasOwnProperty.call(knownStatuses, n.status)
      ? n.status
      : "open";
    const statusLabel = knownStatuses[safeStatus];
    const item = document.createElement("div");
    item.className = "pin-item" + (safeStatus === "resolved" ? " resolved" : "");
    item.setAttribute("role", "group");
    item.setAttribute("aria-label", `赤入れメモ #${idx + 1}`);

    const pos =
      n.endFrame !== null && n.endFrame !== undefined
        ? `f${n.frame}..f${n.endFrame}`
        : `f${n.frame}`;
    const pt = n.point ? ` · 📍(${n.point[0].toFixed(2)},${n.point[1].toFixed(2)})` : "";
    const hitLbl = n.hit?.node ? ` · ${n.hit.node}${n.hit.material ? "/" + n.hit.material : ""}` : "";

    const head = document.createElement("div");
    head.className = "pin-head";
    const metaSpan = document.createElement("span");
    metaSpan.textContent = `#${idx + 1} · ${pos} · ${n.shot || ""}${pt}${hitLbl}`;
    const badge = document.createElement("span");
    badge.className = `badge ${safeStatus}`;
    badge.textContent = statusLabel;
    head.append(metaSpan, badge);

    const body = document.createElement("p");
    body.className = "pin-text";
    body.textContent = n.text || "";

    const actions = document.createElement("div");
    actions.className = "pin-actions";

    if (safeStatus === "open") {
      const linkLbl = document.createElement("label");
      linkLbl.style.cssText = "display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#afc1d8;margin-right:4px";
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = selectedProposalNotes.has(n.id);
      chk.setAttribute("aria-label", `メモ #${idx + 1} を試着提案に紐づける`);
      chk.onchange = () => {
        if (chk.checked) selectedProposalNotes.add(n.id);
        else selectedProposalNotes.delete(n.id);
      };
      linkLbl.append(chk, document.createTextNode("試着対象"));
      actions.append(linkLbl);
    }

    const jumpToNote = () => {
      if (n.endFrame !== null && n.endFrame !== undefined && n.endFrame > n.frame) {
        window.studioApi.setRange(n.frame, n.endFrame, true);
      } else {
        window.studioApi.setRange(null, null, false);
      }
      window.studioApi.seek(n.frame);
    };

    const jumpBtn = document.createElement("button");
    jumpBtn.className = "compact";
    jumpBtn.textContent = "移動";
    jumpBtn.setAttribute("aria-label", `メモ #${idx + 1} のフレームへ移動`);
    jumpBtn.onclick = jumpToNote;

    const copyBtn = document.createElement("button");
    copyBtn.className = "compact act-copy";
    copyBtn.textContent = "📋 AIへコピー";
    copyBtn.onclick = () => void fetchContext({ note: n.id, copy: true, exportFile: true });

    const resBtn = document.createElement("button");
    resBtn.className = "compact act-resolve";
    resBtn.textContent = safeStatus === "resolved" ? "再オープン" : "✓ 解決";
    resBtn.onclick = async () => {
      const nextStatus = safeStatus === "resolved" ? "open" : "resolved";
      await window.studioApi.post("/api/notes", { action: "update", id: n.id, status: nextStatus });
      await window.studioApi.refreshNotes();
    };

    const delBtn = document.createElement("button");
    delBtn.className = "compact act-del";
    delBtn.textContent = "削除";
    delBtn.onclick = async () => {
      await window.studioApi.post("/api/notes", { action: "delete", id: n.id });
      await window.studioApi.refreshNotes();
    };

    actions.append(jumpBtn, copyBtn, resBtn, delBtn);
    item.append(head, body, actions);

    item.onclick = (e) => {
      if (e.target.closest("button,input,label")) return;
      jumpToNote();
    };
    list.append(item);
  });
}

async function fetchContext({ note = null, copy = true, exportFile = true } = {}) {
  if (!meta) return;
  const r = window.studioApi.getRange();
  const hasRange = !note && r.inFrame !== null && r.outFrame !== null && r.outFrame > r.inFrame;
  try {
    let data;
    if (exportFile) {
      data = await window.studioApi.post("/api/context/export", {
        frame: window.studioApi.getWanted(),
        in: hasRange ? r.inFrame : null,
        out: hasRange ? r.outFrame : null,
        note: note || null,
      });
    } else {
      const params = new URLSearchParams();
      params.set("frame", String(window.studioApi.getWanted()));
      if (hasRange) {
        params.set("in", String(r.inFrame));
        params.set("out", String(r.outFrame));
      }
      if (note) params.set("note", note);
      const resp = await fetch("/api/context?" + params.toString());
      data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "コンテキスト取得に失敗しました");
    }
    if (copy && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(data.markdown);
    }
    const exp = data.exportPaths?.markdown;
    el("export-hint").textContent = exp
      ? `出力先: ${exp}（画像 ${data.exportPaths.images.length} 枚）`
      : "コンテキストをコピーしました";
    window.studioApi.showToast(
      copy
        ? "AI コンテキストをコピー＆latest.md へ出力しました"
        : "latest.md とプレビュー PNG を出力しました",
    );
  } catch (err) {
    el("error").textContent = err.message;
  }
}

async function refreshEditor() {
  if (!meta) return;
  const token = ++editorEpoch,
    response = await fetch("/api/document"),
    state = await response.json();
  if (token !== editorEpoch || state.generation !== meta?.generation) return;
  documentState = state;
  wheelCam = null;
  const selected = el("edit-target").value;
  el("edit-target").replaceChildren(
    ...targetOptions(state.document).map(([id, text]) => new Option(text, id)),
  );
  if (el("follow-shot").checked && meta) {
    const camKey = "camera:" + activeShot(wanted).camera;
    if ([...el("edit-target").options].some((o) => o.value === camKey))
      el("edit-target").value = camKey;
  } else if ([...el("edit-target").options].some((o) => o.value === selected)) {
    el("edit-target").value = selected;
  }
  el("diff").textContent = JSON.stringify(state.patch, null, 2);
  el("dirty").textContent = state.dirty ? "未保存" : "保存済み";
  el("undo").disabled = !state.undo;
  el("redo").disabled = !state.redo;
  el("save").disabled = !state.dirty;
  if (sliderDragCount > 0) {
    deferredQuickRefresh = true;
  } else {
    renderQuickCamera();
    renderQuickExpressions();
  }
  renderLookPresets();
  renderQuickClips();
  renderDirectorLocks();
  renderExportPanel();
  void refreshPhase567Panels();
  fields();
}

function renderQuickClips() {
  const wrap = el("quick-clips");
  if (!wrap || !meta) return;
  wrap.replaceChildren();
  const clipGroups = Array.isArray(meta.clips) ? meta.clips : [];
  if (!clipGroups.length) {
    const empty = document.createElement("small");
    empty.className = "muted";
    empty.textContent = "ダンスクリップが見つかりません";
    wrap.append(empty);
    return;
  }
  for (const grp of clipGroups) {
    if (!grp.editable) {
      const ro = document.createElement("small");
      ro.className = "muted";
      ro.style.display = "block";
      ro.textContent = `🔒 ${grp.node}: 外部振付ファイル (${grp.externalChoreo}) 参照中（原本保護のため読み取り専用）`;
      wrap.append(ro);
      continue;
    }
    if (!grp.items?.length) continue;
    const hdr = document.createElement("div");
    hdr.className = "muted";
    hdr.style.cssText = "font-size:11px;margin-bottom:4px";
    hdr.textContent = `対象ノード: ${grp.node}`;
    wrap.append(hdr);
    for (const c of grp.items) {
      const box = document.createElement("div");
      box.style.cssText =
        "border:1px solid #223043;border-radius:6px;padding:6px;margin-bottom:6px;background:#0f1622;font-size:11px";
      const top = document.createElement("div");
      top.style.cssText = "display:flex;justify-content:space-between;margin-bottom:4px;color:#d6eef8";
      const nm = document.createElement("strong");
      nm.textContent = `#${c.index} · ${c.label}`;
      const spanTxt = document.createElement("span");
      spanTxt.className = "muted";
      spanTxt.textContent = `f${c.start}..f${c.end}`;
      top.append(nm, spanTxt);
      box.append(top);

      const timingRow = document.createElement("div");
      timingRow.style.cssText = "display:flex;gap:6px;align-items:center;margin-bottom:4px;flex-wrap:wrap";
      const mkNum = (label, field, val) => {
        const l = document.createElement("label");
        l.style.cssText = "display:inline-flex;align-items:center;gap:3px";
        l.append(document.createTextNode(label));
        const inp = document.createElement("input");
        inp.type = "number";
        inp.value = String(val);
        inp.min = "0";
        inp.max = String(meta.frames);
        inp.style.width = "54px";
        inp.setAttribute("aria-label", `クリップ #${c.index} ${label}`);
        inp.onchange = () => {
          const v = Math.round(Number(inp.value));
          if (!Number.isFinite(v)) return;
          schedulePatch(`clip:${grp.node}:${c.index}:${field}`, [
            { op: "replace", path: path(["nodes", grp.node, "clips", c.index, field]), value: v },
          ]);
        };
        l.append(inp);
        return l;
      };
      timingRow.append(mkNum("開始", "start", c.start), mkNum("終了", "end", c.end));

      const spdLbl = document.createElement("label");
      spdLbl.style.cssText = "display:inline-flex;align-items:center;gap:3px";
      spdLbl.append(document.createTextNode("速度"));
      const spdInp = document.createElement("input");
      spdInp.type = "number";
      spdInp.min = "0.2";
      spdInp.max = "3.0";
      spdInp.step = "0.05";
      spdInp.value = String(c.speed ?? 1.0);
      spdInp.style.width = "52px";
      spdInp.setAttribute("aria-label", `クリップ #${c.index} 再生速度`);
      spdInp.onchange = () => {
        const v = Number(spdInp.value);
        if (!Number.isFinite(v) || v <= 0) return;
        const opKind = documentState?.document?.nodes?.[grp.node]?.clips?.[c.index]?.speed !== undefined ? "replace" : "add";
        schedulePatch(`clip:${grp.node}:${c.index}:speed`, [
          { op: opKind, path: path(["nodes", grp.node, "clips", c.index, "speed"]), value: +v.toFixed(3) },
        ]);
      };
      spdLbl.append(spdInp);
      timingRow.append(spdLbl);

      const mkChk = (label, field, checked) => {
        const l = document.createElement("label");
        l.style.cssText = "display:inline-flex;align-items:center;gap:3px";
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = Boolean(checked);
        chk.setAttribute("aria-label", `クリップ #${c.index} ${label}`);
        chk.onchange = () => {
          const opKind = documentState?.document?.nodes?.[grp.node]?.clips?.[c.index]?.[field] !== undefined ? "replace" : "add";
          schedulePatch(`clip:${grp.node}:${c.index}:${field}`, [
            { op: opKind, path: path(["nodes", grp.node, "clips", c.index, field]), value: Boolean(chk.checked) },
          ]);
        };
        l.append(chk, document.createTextNode(label));
        return l;
      };
      timingRow.append(mkChk("ループ", "loop", c.loop));
      if (c.supportsMirror) timingRow.append(mkChk("反転", "mirror", c.mirror));
      box.append(timingRow);
      wrap.append(box);
    }
  }
}

function shotLockKey(shot) {
  return `${shot.start}:${shot.camera}`;
}

function renderDirectorLocks() {
  const wrap = el("director-locks");
  if (!wrap || !meta) return;
  const shots = meta.shots || [];
  const validKeys = new Set(shots.map(shotLockKey));
  for (const key of [...lockedDirectorShots]) {
    if (!validKeys.has(key)) lockedDirectorShots.delete(key);
  }
  wrap.replaceChildren();
  shots.forEach((s, idx) => {
    const k = shotLockKey(s);
    const lbl = document.createElement("label");
    lbl.style.cssText =
      "display:inline-flex;align-items:center;gap:4px;font-size:11px;padding:2px 6px;border-radius:6px;border:1px solid #26364c;background:#111a28;color:#c9dceb";
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = lockedDirectorShots.has(k);
    chk.setAttribute("aria-label", `ショット #${idx} (${s.camera}) をロック`);
    chk.onchange = () => {
      if (chk.checked) lockedDirectorShots.add(k);
      else lockedDirectorShots.delete(k);
    };
    lbl.append(chk, document.createTextNode(`🔒 #${idx} ${s.camera}`));
    wrap.append(lbl);
  });
}

el("run-director").onclick = async () => {
  if (!meta) return;
  const btn = el("run-director");
  btn.disabled = true;
  window.studioApi.showToast("Auto-Director v2 で自動演出ドラフトを生成中…");
  try {
    const seed = parseInt(el("director-seed").value || "0", 10) || 0;
    const minShotSec = parseFloat(el("director-min-sec").value || "1.2") || 1.2;
    const shots = meta.shots || [];
    const lockedShots = shots
      .map((s, idx) => (lockedDirectorShots.has(shotLockKey(s)) ? idx : -1))
      .filter((idx) => idx >= 0);
    const ok = await mutate("/api/director/draft", {
      lockedShots,
      seed,
      minShotSec,
    });
    if (ok) {
      window.studioApi.showToast(
        "🎬 Auto-Director ドラフトを B に試着しました（ワイプ/A長押しで比較・Enter採用・Esc差し戻し）",
      );
    }
  } finally {
    btn.disabled = false;
  }
};

el("run-wizard").onclick = async () => {
  if (!meta) return;
  const btn = el("run-wizard");
  btn.disabled = true;
  window.studioApi.showToast("🪄 フル演出ドラフト（顔+特効+カメラ）を生成中…");
  try {
    const seed = parseInt(el("director-seed").value || "0", 10) || 0;
    const shots = meta.shots || [];
    const lockedShots = shots
      .map((s, idx) => (lockedDirectorShots.has(shotLockKey(s)) ? idx : -1))
      .filter((idx) => idx >= 0);
    const ok = await mutate("/api/wizard/draft", {
      lockedShots,
      seed,
      style: "idol",
      enableFace: true,
      enableFx: true,
    });
    if (ok) {
      window.studioApi.showToast(
        "🪄 フル演出ドラフトを B に試着しました（ワイプ/A長押しで比較・Enter採用・Esc差し戻し）",
      );
    }
  } finally {
    btn.disabled = false;
  }
};

function renderExportPanel() {
  const sel = el("export-profile");
  const statusWrap = el("export-status");
  const startBtn = el("start-export");
  const cancelBtn = el("cancel-export");
  if (!sel || !statusWrap || !meta) return;
  const prevVal = sel.value;
  sel.replaceChildren(
    new Option("台本設定", ""),
    ...(meta.profiles || []).map((name) => new Option(name, name)),
  );
  if ([...sel.options].some((o) => o.value === prevVal)) sel.value = prevVal;
  else if (meta.profile && [...sel.options].some((o) => o.value === meta.profile)) sel.value = meta.profile;

  const jobs = Array.isArray(meta.exports) ? meta.exports : [];
  const latest = jobs[0] || null;
  const active = latest && (latest.status === "running" || latest.status === "auditing");
  startBtn.disabled = Boolean(active);
  cancelBtn.hidden = !active;
  cancelBtn.dataset.jobId = active ? latest.id : "";

  statusWrap.replaceChildren();
  if (!latest) {
    statusWrap.textContent = "待機中（プレビューを止めずにバックグラウンドで書き出します）";
    return;
  }
  const head = document.createElement("div");
  const labels = {
    running: "レンダリング中",
    auditing: "master-check 監査中",
    done: "完了",
    failed: "失敗",
    cancelled: "中止",
  };
  const pct = typeof latest.percent === "number" ? latest.percent : 0;
  const eta =
    active && typeof latest.etaSeconds === "number"
      ? ` · 残り約 ${Math.max(0, Math.round(latest.etaSeconds))}秒`
      : "";
  head.textContent = `[${labels[latest.status] || latest.status}] ${pct.toFixed(1)}%${eta}` +
    (latest.profile ? ` (${latest.profile})` : "");
  statusWrap.append(head);

  const barWrap = document.createElement("div");
  barWrap.className = "export-bar-wrap";
  const barFill = document.createElement("div");
  barFill.className = "export-bar-fill";
  barFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  barWrap.append(barFill);
  statusWrap.append(barWrap);

  if (latest.outPath) {
    const p = document.createElement("div");
    p.style.wordBreak = "break-all";
    p.textContent = `出力: ${latest.outPath}`;
    statusWrap.append(p);
  }
  if (latest.audit) {
    const a = document.createElement("div");
    a.style.marginTop = "4px";
    a.style.color = latest.audit.ok ? "#34d399" : "#f5b963";
    a.textContent = latest.audit.ok
      ? `✓ master-check 合格 (${latest.audit.passCount} 項目パス)`
      : `⚠ master-check 指摘 ${latest.audit.failCount} 件 (${(latest.audit.failedChecks || []).join(", ")})`;
    statusWrap.append(a);
  }
  if (latest.error) {
    const errEl = document.createElement("div");
    errEl.style.color = "#fb7185";
    errEl.textContent = `エラー: ${latest.error}`;
    statusWrap.append(errEl);
  }
}

el("start-export").onclick = async () => {
  if (!meta) return;
  try {
    const res = await window.studioApi.post("/api/export", {
      profile: el("export-profile").value || null,
      runMasterCheck: Boolean(el("export-audit").checked),
    });
    if (res?.job) {
      window.studioApi.showToast("バックグラウンドで MP4 書き出しを開始しました");
    }
  } catch (err) {
    el("error").textContent = err.message;
  }
};
el("cancel-export").onclick = async () => {
  const jid = el("cancel-export").dataset.jobId;
  if (!jid || !meta) return;
  try {
    const resp = await fetch(`/api/export/${encodeURIComponent(jid)}`, {
      method: "DELETE",
      headers: { "X-Studio-Token": meta.token },
    });
    if (!resp.ok) throw new Error(await resp.text());
    window.studioApi.showToast("書き出しを中止しました");
  } catch (err) {
    el("error").textContent = err.message;
  }
};

async function renderLookPresets() {
  const wrap = el("look-presets");
  if (!wrap) return;
  if (!lookPresetsCache) {
    try {
      const resp = await fetch("/api/looks");
      if (resp.ok) {
        const data = await resp.json();
        lookPresetsCache = Array.isArray(data.looks) ? data.looks : [];
      }
    } catch {
      return;
    }
  }
  wrap.replaceChildren();
  for (const item of lookPresetsCache || []) {
    const btn = document.createElement("button");
    btn.className = "look-chip";
    btn.textContent = item.label || item.name;
    btn.title = item.description || item.name;
    btn.onclick = async () => {
      const ok = await mutate("/api/look/try", { name: item.name });
      if (ok) {
        window.studioApi.showToast(
          `ルック「${item.label || item.name}」を試着中（ワイプ/A長押しで比較・Enter採用・Esc差し戻し）`,
        );
      }
    };
    wrap.append(btn);
  }
}

async function triggerFitFace() {
  if (!meta) return;
  const ok = await mutate("/api/camera/fit-face", { frame: window.studioApi.getWanted() });
  if (ok) {
    window.studioApi.showToast("🎯 顔ベスト収めをBに試着しました（ワイプ/A長押しで比較・Enter採用・Esc差し戻し）");
  }
}
el("fit-face-btn").onclick = () => void triggerFitFace();
if (el("hud-fit-face")) {
  el("hud-fit-face").onclick = (e) => {
    e.stopPropagation();
    void triggerFitFace();
  };
}

// Viewport direct drag (Orbit) & wheel (Dolly) around evaluated world target
function getActiveOrbitCamera() {
  if (!documentState || !meta) return null;
  const camName = activeShot(wanted).camera;
  const cam = documentState.document.cameras?.[camName];
  if (
    !cam ||
    isRailMotion(cam) ||
    !Array.isArray(cam.eye) ||
    cam.eye.length !== 3
  ) {
    return { camName, blocked: true };
  }
  const tgt = resolvedWorldTarget(camName, cam);
  const dx = cam.eye[0] - tgt[0],
    dy = cam.eye[1] - tgt[1],
    dz = cam.eye[2] - tgt[2];
  const dist = Math.max(0.3, Math.hypot(dx, dy, dz));
  const yaw = (Math.atan2(dx, dz) * 180) / Math.PI;
  const elev = (Math.asin(Math.max(-0.98, Math.min(0.98, dy / dist))) * 180) / Math.PI;
  return { camName, blocked: false, tgt, dist, yaw, elev, gen: meta.generation };
}

function computeOrbitPose(info, dist, yaw, elev) {
  const clampedDist = Math.max(0.6, Math.min(12.0, dist));
  const clampedElev = Math.max(-35, Math.min(45, elev));
  const yr = (yaw * Math.PI) / 180;
  const er = (clampedElev * Math.PI) / 180;
  const horiz = clampedDist * Math.cos(er);
  const nx = +(info.tgt[0] + horiz * Math.sin(yr)).toFixed(4);
  const ny = +(info.tgt[1] + clampedDist * Math.sin(er)).toFixed(4);
  const nz = +(info.tgt[2] + horiz * Math.cos(yr)).toFixed(4);
  return { eye: [nx, ny, nz], dist: clampedDist, yaw, elev: clampedElev };
}

const vpB = el("viewportB");
if (vpB) {
  vpB.addEventListener("pointerdown", (e) => {
    if (!el("orbit-drag")?.checked) return;
    if (el("layout-drag")?.checked) return;
    if (window.studioApi.isWipeMode?.()) return;
    if (e.button !== 0 || e.shiftKey) return;
    if (window.studioApi.isPickPointMode?.()) return;
    if (e.target.closest("#wipe-bar, button, input, select")) return;
    let info = getActiveOrbitCamera();
    if (!info) return;
    if (info.blocked) {
      window.studioApi.showToast("スプライン軌道カメラのため画面ドラッグは無効です");
      return;
    }
    if (wheelCam && wheelCam.camName === info.camName && wheelCam.gen === info.gen) {
      info = { ...info, dist: wheelCam.dist };
      if (wheelTimer) {
        clearTimeout(wheelTimer);
        wheelTimer = null;
      }
      wheelCam = null;
    }
    e.preventDefault();
    orbitDrag = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
      lastEye: null,
      info,
      dist: info.dist,
      yaw: info.yaw,
      elev: info.elev,
    };
    sliderDragCount += 1;
    vpB.classList.add("orbit-dragging");
    vpB.setPointerCapture(e.pointerId);
  });
  vpB.addEventListener("pointermove", (e) => {
    if (!orbitDrag || e.pointerId !== orbitDrag.pointerId) return;
    const dx = e.clientX - orbitDrag.startX;
    const dy = e.clientY - orbitDrag.startY;
    if (!orbitDrag.moved && Math.hypot(dx, dy) < 4) return;
    orbitDrag.moved = true;
    const nextYaw = orbitDrag.yaw - dx * 0.35;
    const nextElev = orbitDrag.elev + dy * 0.25;
    const pose = computeOrbitPose(orbitDrag.info, orbitDrag.dist, nextYaw, nextElev);
    orbitDrag.lastEye = pose.eye;
    requestCameraPreview({
      gen: orbitDrag.info.gen,
      frame: wanted,
      camera: orbitDrag.info.camName,
      eye: pose.eye,
    });
    window.studioApi.showToast(
      `カメラ ${orbitDrag.info.camName}: Yaw ${pose.yaw.toFixed(1)}° / 仰角 ${pose.elev.toFixed(1)}°`,
    );
  });
  const endOrbitDrag = (e) => {
    if (!orbitDrag || (e && e.pointerId !== orbitDrag.pointerId)) return;
    const finished = orbitDrag;
    orbitDrag = null;
    sliderDragCount = Math.max(0, sliderDragCount - 1);
    vpB.classList.remove("orbit-dragging");
    if (finished.moved && finished.lastEye) {
      commitCameraOps(`cam:${finished.info.camName}:polar`, [
        { op: "replace", path: path(["cameras", finished.info.camName, "eye"]), value: finished.lastEye },
      ]);
    }
    if (sliderDragCount === 0 && deferredQuickRefresh) {
      deferredQuickRefresh = false;
      renderQuickCamera();
      renderQuickExpressions();
    }
  };
  vpB.addEventListener("pointerup", endOrbitDrag);
  vpB.addEventListener("pointercancel", endOrbitDrag);

  vpB.addEventListener(
    "wheel",
    (e) => {
      if (!el("orbit-drag")?.checked) return;
      if (el("layout-drag")?.checked) return;
      if (e.target.closest("button, input, select")) return;
      const curCam = meta ? activeShot(wanted).camera : null;
      const info =
        wheelCam && wheelCam.camName === curCam && wheelCam.gen === meta?.generation
          ? wheelCam
          : getActiveOrbitCamera();
      if (!info) return;
      if (info.blocked) {
        window.studioApi.showToast("スプライン軌道カメラのためホイール寄り引きは無効です");
        return;
      }
      e.preventDefault();
      if (!e.deltaY) return;
      const clampedDelta = Math.max(-120, Math.min(120, e.deltaY));
      const factor = Math.pow(1.0012, clampedDelta);
      const nextDist = info.dist * factor;
      const pose = computeOrbitPose(info, nextDist, info.yaw, info.elev);
      wheelCam = { ...info, frame: wanted, dist: pose.dist, lastEye: pose.eye };
      requestCameraPreview({
        gen: info.gen,
        frame: wanted,
        camera: info.camName,
        eye: pose.eye,
      });
      if (wheelTimer) clearTimeout(wheelTimer);
      wheelTimer = setTimeout(() => {
        wheelTimer = null;
        const pending = wheelCam;
        wheelCam = null;
        if (pending && pending.lastEye && meta && pending.gen === meta.generation) {
          commitCameraOps(`cam:${pending.camName}:polar`, [
            { op: "replace", path: path(["cameras", pending.camName, "eye"]), value: pending.lastEye },
          ]);
        }
      }, 200);
      window.studioApi.showToast(`カメラ ${info.camName}: 距離 ${pose.dist.toFixed(2)}m`);
    },
    { passive: false },
  );
}

async function mutate(endpoint, body) {
  if (editBusy) return false;
  cancelCameraPreview();
  editBusy = true;
  for (const input of el("fields").querySelectorAll("input,textarea"))
    input.disabled = true;
  let ok = false;
  try {
    const state = await post(endpoint, body);
    ok = true;
    if (state.savedPatch)
      window.studioApi.showToast("台本を保存しました");
    const response = await fetch("/api/meta");
    await accept(await response.json());
    await refreshEditor();
  } catch (error) {
    el("error").textContent = error.message;
    await refreshEditor();
  } finally {
    editBusy = false;
    if (pendingPatchGroups.size && !patchFlushTimer) {
      flushPendingPatches();
    }
  }
  return ok;
}

el("copy-context").onclick = () => void fetchContext({ copy: true, exportFile: true });
el("copy-all-notes").onclick = async () => {
  const openCount = window.studioApi
    .getNotes()
    .filter((n) => (n.status || "open") !== "resolved").length;
  await fetchContext({ note: null, copy: true, exportFile: true });
  window.studioApi.showToast(
    openCount
      ? `未解決ピン ${openCount} 件をまとめてコピー＆latest.md へ出力しました`
      : "現在フレームのコンテキストをコピー＆出力しました",
  );
};
el("export-context").onclick = () => void fetchContext({ copy: false, exportFile: true });
el("toggle-all-notes").onclick = () => {
  const openNotes = window.studioApi
    .getNotes()
    .filter((n) => (n.status || "open") === "open");
  if (!openNotes.length) {
    window.studioApi.showToast("選択できる未解決メモがありません");
    return;
  }
  const allSelected = openNotes.every((n) => selectedProposalNotes.has(n.id));
  if (allSelected) {
    selectedProposalNotes.clear();
  } else {
    for (const n of openNotes) selectedProposalNotes.add(n.id);
  }
  renderNotesList(window.studioApi.getNotes());
};

el("pick-point").onclick = () => {
  window.studioApi.setPickPointMode(true);
  window.studioApi.showToast("プレビュー画面上の気になる位置をクリックしてください");
};
el("clear-point").onclick = () => {
  window.studioApi.clearPendingPoint();
  el("note-point-label").textContent = "座標未指定（Shift+クリックでも指定可）";
  el("clear-point").classList.add("hidden");
};
window.addEventListener("studiopoint", ({ detail }) => {
  const pt = detail?.point ?? (Array.isArray(detail) ? detail : null);
  if (!pt) {
    el("note-point-label").textContent = "座標未指定（Shift+クリックでも指定可）";
    el("clear-point").classList.add("hidden");
    return;
  }
  const hit = detail?.hit;
  const frameTag = detail?.frame !== null && detail?.frame !== undefined ? `f${detail.frame} ` : "";
  const hitTxt = hit?.node ? ` · ${hit.node}${hit.material ? "/" + hit.material : ""}` : "";
  el("note-point-label").textContent = `選択座標: ${frameTag}(${pt[0].toFixed(2)}, ${pt[1].toFixed(2)})${hitTxt}`;
  el("clear-point").classList.remove("hidden");
  setTab("ai");
  el("note-text").focus();
});

function stepNote(dir) {
  const all = window.studioApi.getNotes();
  const open = all.filter((n) => n.status !== "resolved");
  const pool = open.length ? open : all;
  if (!pool.length) {
    window.studioApi.showToast("赤入れメモがまだありません");
    return;
  }
  const cur = window.studioApi.getWanted();
  let target = null;
  if (dir > 0) {
    target = pool.find((n) => n.frame > cur) || pool[0];
  } else {
    target = [...pool].reverse().find((n) => n.frame < cur) || pool[pool.length - 1];
  }
  if (target) {
    if (target.endFrame !== null && target.endFrame !== undefined && target.endFrame > target.frame) {
      window.studioApi.setRange(target.frame, target.endFrame, true);
    } else {
      window.studioApi.setRange(null, null, false);
    }
    window.studioApi.seek(target.frame);
  }
}
el("prev-note").onclick = () => stepNote(-1);
el("next-note").onclick = () => stepNote(1);

async function submitNote() {
  const text = el("note-text").value.trim();
  if (!text || !meta) return;
  const cur = window.studioApi.getWanted();
  const r = window.studioApi.getRange();
  const pt = window.studioApi.getPendingPoint();
  const ptFrame = window.studioApi.getPendingPointFrame?.();
  const hit = window.studioApi.getPendingHit?.();
  const inRange =
    r.inFrame !== null &&
    r.outFrame !== null &&
    r.outFrame > r.inFrame &&
    cur >= r.inFrame &&
    cur <= r.outFrame;
  const pointMatchesTarget =
    pt !== null &&
    (ptFrame === null ||
      ptFrame === undefined ||
      (inRange ? ptFrame >= r.inFrame && ptFrame <= r.outFrame : ptFrame === cur));
  const targetFrame = inRange ? r.inFrame : pt !== null && ptFrame !== null && ptFrame !== undefined ? ptFrame : cur;
  const payload = {
    action: "add",
    frame: targetFrame,
    endFrame: inRange ? r.outFrame : null,
    point: pointMatchesTarget || (!inRange && pt !== null) ? pt : null,
    hit: (pointMatchesTarget || (!inRange && pt !== null)) && hit?.node ? { node: hit.node, material: hit.material || "" } : null,
    text,
  };
  try {
    await window.studioApi.post("/api/notes", payload);
    el("note-text").value = "";
    el("clear-point").click();
    await window.studioApi.refreshNotes();
    window.studioApi.showToast("赤入れメモを追加しました");
  } catch (err) {
    el("error").textContent = err.message;
  }
}
el("add-note").onclick = () => void submitNote();
el("note-text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.isComposing) {
    e.preventDefault();
    void submitNote();
  }
});
el("quick-pin").onclick = () => {
  setTab("ai");
  el("note-text").focus();
};

el("try-proposal").onclick = async () => {
  try {
    const patch = JSON.parse(el("prop-patch").value);
    const title = el("prop-title").value.trim() || "AI 提案パッチ";
    const openIdSet = new Set(
      window.studioApi
        .getNotes()
        .filter((n) => (n.status || "open") === "open")
        .map((n) => n.id),
    );
    const linkedIds = [...selectedProposalNotes].filter((id) => openIdSet.has(id));
    const ok = await mutate("/api/proposal", {
      title,
      patch,
      noteIds: linkedIds,
      focusFrame: window.studioApi.getWanted(),
      autoPin: true,
    });
    if (ok) {
      selectedProposalNotes.clear();
      window.studioApi.showToast("B に試着しました（A長押しでA比較 / Enter採用 / Esc却下）");
    }
  } catch (err) {
    el("error").textContent = err.message;
  }
};

el("edit-target").onchange = fields;
el("current-camera").onclick = () => {
  if (!meta) return;
  el("edit-target").value = "camera:" + activeShot(wanted).camera;
  fields();
};
el("undo").onclick = () => void mutate("/api/edit", { action: "undo" });
el("redo").onclick = () => void mutate("/api/edit", { action: "redo" });
el("save").onclick = () => void mutate("/api/save", {});
el("reload-source").onclick = () => void mutate("/api/reload", {});
el("apply-patch").onclick = () => {
  try {
    void mutate("/api/edit", { patch: JSON.parse(el("patch").value) });
  } catch (error) {
    el("error").textContent = error.message;
  }
};

window.addEventListener("studiometa", () => void refreshEditor());
window.addEventListener("studiocheck", () => {
  if (documentState && activeTab === "adjust" && sliderDragCount === 0) {
    renderQuickCamera();
  }
});
window.addEventListener("studionotes", ({ detail }) => renderNotesList(detail || []));
window.addEventListener("studioframe", ({ detail }) => {
  if (wheelTimer && wheelCam && wheelCam.frame !== detail.frame) {
    clearTimeout(wheelTimer);
    wheelTimer = null;
    wheelCam = null;
  }
  const r = window.studioApi.getRange();
  el("ctx-pos").textContent =
    r.inFrame !== null && r.outFrame !== null && r.outFrame > r.inFrame
      ? `f${r.inFrame}..f${r.outFrame}`
      : `f${detail.frame}`;
  if (documentState && activeTab === "adjust") {
    if (el("follow-shot").checked && detail.shot) {
      const camKey = "camera:" + detail.shot.camera;
      if (
        el("edit-target").value !== camKey &&
        [...el("edit-target").options].some((o) => o.value === camKey)
      ) {
        el("edit-target").value = camKey;
        fields();
      }
    }
    if (sliderDragCount > 0) {
      deferredQuickRefresh = true;
    } else {
      renderQuickCamera();
      renderQuickExpressions();
    }
  }
});


// =============================================================================
// Phase 5 / 6 / 7 Studio UI Integration (Face, Palette, Co-Director QA & Takes)
// =============================================================================

let facePresetsCache = null;
let fxPresetsCache = null;
let danceCandidatesCache = null;
let lastSectionTemplate = null;
try {
  const savedTpl = localStorage.getItem("cpuRenderLastSectionTemplate");
  if (savedTpl) lastSectionTemplate = JSON.parse(savedTpl);
} catch {
  lastSectionTemplate = null;
}

function getActiveRangeOrWindow(halfSpan = 15) {
  const maxF = Math.max(0, (meta?.frames || 1) - 1);
  const r = window.studioApi.getRange();
  if (r.inFrame !== null && r.outFrame !== null && r.outFrame > r.inFrame) {
    return {
      startFrame: Math.max(0, Math.min(maxF, r.inFrame)),
      endFrame: Math.max(0, Math.min(maxF, r.outFrame)),
    };
  }
  const cur = Math.max(0, Math.min(maxF, window.studioApi.getWanted()));
  return {
    startFrame: Math.max(0, cur - halfSpan),
    endFrame: Math.min(maxF, cur + halfSpan),
  };
}

function getActiveRangeOrShot() {
  const maxF = Math.max(0, (meta?.frames || 1) - 1);
  const r = window.studioApi.getRange();
  if (r.inFrame !== null && r.outFrame !== null && r.outFrame > r.inFrame) {
    return {
      startFrame: Math.max(0, Math.min(maxF, r.inFrame)),
      endFrame: Math.max(0, Math.min(maxF, r.outFrame)),
    };
  }
  const cur = Math.max(0, Math.min(maxF, window.studioApi.getWanted()));
  const shots = Array.isArray(meta?.shots) ? meta.shots : [];
  let idx = 0;
  for (let i = 0; i < shots.length; i++) {
    if (shots[i].start <= cur) idx = i;
  }
  if (shots.length) {
    const startFrame = Math.max(0, Math.min(maxF, shots[idx].start));
    const nextStart = idx + 1 < shots.length ? shots[idx + 1].start : maxF + 1;
    const endFrame = Math.max(startFrame, Math.min(maxF, nextStart - 1));
    return { startFrame, endFrame };
  }
  return getActiveRangeOrWindow(24);
}

function firstModelNodeName() {
  const nodes = documentState?.document?.nodes;
  if (!nodes || typeof nodes !== "object") return null;
  for (const [key, val] of Object.entries(nodes)) {
    if (val && typeof val === "object" && "model" in val) return key;
  }
  return null;
}

function updateTemplateUi() {
  const btn = el("tpl-apply-btn");
  const status = el("tpl-status");
  if (!btn || !status) return;
  if (lastSectionTemplate && typeof lastSectionTemplate === "object") {
    btn.disabled = false;
    const label = lastSectionTemplate.label || lastSectionTemplate.name || "抽出済み";
    status.textContent = `保持中: ${label}（再生ヘッド位置へ適用可能）`;
  } else {
    btn.disabled = true;
    status.textContent = "未抽出（In/Out または現在ショットから抽出）";
  }
}

// --- Phase 5: Face Auto & Expression Stamp + AOV Export ---

async function renderFacePresets() {
  const wrap = el("face-presets");
  if (!wrap) return;
  if (!facePresetsCache) {
    try {
      const resp = await fetch("/api/face/presets");
      if (resp.ok) {
        const data = await resp.json();
        facePresetsCache = Array.isArray(data.presets) ? data.presets : [];
      }
    } catch {
      return;
    }
  }
  wrap.replaceChildren();
  for (const p of facePresetsCache || []) {
    const btn = document.createElement("button");
    btn.className = "look-chip";
    btn.textContent = p.label || p.id;
    btn.title = p.description || p.id;
    btn.onclick = async () => {
      if (!meta) return;
      const { startFrame, endFrame } = getActiveRangeOrWindow(15);
      const intensity = Number(el("face-stamp-intensity")?.value || 1.0);
      const node = firstModelNodeName();
      const body = { startFrame, endFrame, preset: p.id, intensity, fadeFrames: 4 };
      if (node) body.node = node;
      const ok = await mutate("/api/face/stamp", body);
      if (ok) {
        window.studioApi.showToast(
          `😊 表情「${p.label || p.id}」を f${startFrame}..f${endFrame} に試着（Enter採用・Esc差し戻し）`,
        );
      }
    };
    wrap.append(btn);
  }
}

if (el("face-stamp-intensity")) {
  el("face-stamp-intensity").oninput = (e) => {
    const v = Number(e.target.value || 1.0);
    if (el("face-stamp-intensity-val")) {
      el("face-stamp-intensity-val").textContent = v.toFixed(2);
    }
  };
}

if (el("face-auto-btn")) {
  el("face-auto-btn").onclick = async () => {
    if (!meta) return;
    const btn = el("face-auto-btn");
    btn.disabled = true;
    try {
      const node = firstModelNodeName();
      const body = { enableLip: true, enableBlink: true, enableLook: true, seed: 0 };
      if (node) body.node = node;
      const ok = await mutate("/api/face/auto", body);
      if (ok) {
        window.studioApi.showToast("✨ 顔自動適用（リップ・瞬き・視線）を B に試着しました");
      }
    } finally {
      btn.disabled = false;
    }
  };
}

if (el("start-aov-export")) {
  el("start-aov-export").onclick = async () => {
    if (!meta) return;
    const btn = el("start-aov-export");
    btn.disabled = true;
    try {
      const r = window.studioApi.getRange();
      const hasRange = r.inFrame !== null && r.outFrame !== null && r.outFrame > r.inFrame;
      const body = {
        frames: hasRange ? `${r.inFrame}:${r.outFrame + 1}` : null,
        profile: el("export-profile")?.value || null,
      };
      const res = await window.studioApi.post("/api/export/aov", body);
      if (res?.ok !== false) {
        window.studioApi.showToast("🎨 バックグラウンドで AOV 書き出しを開始しました");
      }
    } catch (err) {
      el("error").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  };
}

// --- Phase 6: FX Presets, Dance Phrase Swap, Section Templates ---

async function renderFxPresets() {
  const wrap = el("fx-presets");
  if (!wrap) return;
  if (!fxPresetsCache) {
    try {
      const resp = await fetch("/api/palette/fx");
      if (resp.ok) {
        const data = await resp.json();
        fxPresetsCache = Array.isArray(data.presets) ? data.presets : [];
      }
    } catch {
      return;
    }
  }
  wrap.replaceChildren();
  for (const fx of fxPresetsCache || []) {
    const btn = document.createElement("button");
    btn.className = "look-chip";
    btn.textContent = fx.label || fx.id;
    btn.title = fx.description || fx.id;
    btn.onclick = async () => {
      if (!meta) return;
      const { startFrame, endFrame } = getActiveRangeOrShot();
      const ok = await mutate("/api/palette/fx/drop", {
        presetId: fx.id,
        startFrame,
        endFrame,
        intensity: 1.0,
        snapToBeat: true,
      });
      if (ok) {
        window.studioApi.showToast(
          `⚡ 特効「${fx.label || fx.id}」を f${startFrame}..f${endFrame} に試着しました`,
        );
      }
    };
    wrap.append(btn);
  }
}

async function renderDanceCandidates(force = false) {
  const wrap = el("dance-candidates");
  if (!wrap || !meta) return;
  if (!danceCandidatesCache || force) {
    const { startFrame, endFrame } = getActiveRangeOrShot();
    try {
      const resp = await fetch(
        `/api/palette/dance?startFrame=${startFrame}&endFrame=${endFrame}&style=`,
      );
      if (resp.ok) {
        const data = await resp.json();
        danceCandidatesCache = Array.isArray(data.candidates) ? data.candidates : [];
      }
    } catch {
      return;
    }
  }
  wrap.replaceChildren();
  const list = (danceCandidatesCache || []).slice(0, 12);
  if (!list.length) {
    const empty = document.createElement("small");
    empty.className = "muted";
    empty.textContent = "ダンス候補がありません";
    wrap.append(empty);
    return;
  }
  for (const cand of list) {
    const btn = document.createElement("button");
    btn.className = "look-chip";
    btn.textContent = cand.label || cand.id;
    btn.title = `${cand.description || cand.id}${cand.energy ? ` (energy: ${cand.energy})` : ""}`;
    btn.onclick = async () => {
      if (!meta || editBusy) return;
      editBusy = true;
      try {
        const { startFrame, endFrame } = getActiveRangeOrShot();
        const node = firstModelNodeName();
        const body = { startFrame, endFrame, candidateId: cand.id, blendFrames: 8 };
        if (node) body.node = node;
        const res = await window.studioApi.post("/api/palette/dance/swap", body);
        const qa = res?.danceQa;
        const qaEl = el("dance-qa-status");
        let qaMsg = "";
        if (qa && typeof qa === "object") {
          const warnCount = Array.isArray(qa.warnings) ? qa.warnings.length : 0;
          qaMsg = qa.ok
            ? "✓ ダンスQA OK"
            : `⚠ ダンスQA警告 ${warnCount}件`;
          if (qaEl) {
            qaEl.style.color = qa.ok ? "#34d399" : "#f5b963";
            qaEl.textContent = `${qaMsg}（f${startFrame}..f${endFrame}）`;
          }
        }
        const metaResp = await fetch("/api/meta");
        await accept(await metaResp.json());
        await refreshEditor();
        window.studioApi.showToast(
          `💃 フレーズ「${cand.label || cand.id}」を試着${qaMsg ? ` · ${qaMsg}` : ""}`,
        );
      } catch (err) {
        el("error").textContent = err.message;
      } finally {
        editBusy = false;
      }
    };
    wrap.append(btn);
  }
}

if (el("refresh-dance-candidates")) {
  el("refresh-dance-candidates").onclick = () => void renderDanceCandidates(true);
}

if (el("tpl-export-btn")) {
  el("tpl-export-btn").onclick = async () => {
    if (!meta) return;
    const { startFrame, endFrame } = getActiveRangeOrShot();
    try {
      const res = await window.studioApi.post("/api/palette/template/export", {
        startFrame,
        endFrame,
        name: `section_f${startFrame}_${endFrame}`,
        label: `f${startFrame}..f${endFrame}`,
      });
      if (res?.template) {
        lastSectionTemplate = res.template;
        try {
          localStorage.setItem("cpuRenderLastSectionTemplate", JSON.stringify(res.template));
        } catch {
          // Ignore storage quota errors
        }
        updateTemplateUi();
        window.studioApi.showToast(`📋 f${startFrame}..f${endFrame} の区間テンプレートを抽出しました`);
      }
    } catch (err) {
      el("error").textContent = err.message;
    }
  };
}

if (el("tpl-apply-btn")) {
  el("tpl-apply-btn").onclick = async () => {
    if (!meta || !lastSectionTemplate) return;
    const targetStartFrame = window.studioApi.getWanted();
    const ok = await mutate("/api/palette/template/apply", {
      template: lastSectionTemplate,
      targetStartFrame,
    });
    if (ok) {
      window.studioApi.showToast(`📌 テンプレートを f${targetStartFrame} から試着しました`);
    }
  };
}

// --- Phase 7: Timeline QA Heatmap, Multi-Take Tray & Preference Calibration ---

function renderQaIssues(data) {
  const summaryEl = el("qa-summary");
  const listEl = el("qa-issues-list");
  if (!summaryEl || !listEl) return;
  listEl.replaceChildren();
  const issues = Array.isArray(data?.issues) ? data.issues : [];
  if (!issues.length) {
    summaryEl.style.color = "#34d399";
    summaryEl.textContent = "✓ 時間軸 QA 問題なし";
    return;
  }
  summaryEl.style.color = "#f5b963";
  summaryEl.textContent = `⚠ ${issues.length} 件の改善候補を検出（クリックで該当フレームへ移動）`;
  for (const issue of issues) {
    const item = document.createElement("div");
    item.className = "qa-issue-item";
    const head = document.createElement("div");
    head.className = "qa-issue-head";

    const left = document.createElement("span");
    left.style.cursor = "pointer";
    const sev = document.createElement("span");
    const sevNorm = String(issue.severity || "info").toLowerCase();
    sev.className = `qa-sev qa-sev-${sevNorm}`;
    sev.textContent = issue.severity || "info";
    const spanTxt = document.createElement("span");
    spanTxt.style.marginLeft = "6px";
    spanTxt.textContent = `f${issue.startFrame ?? 0}..f${issue.endFrame ?? issue.startFrame ?? 0} ${issue.kind || ""}`;
    left.append(sev, spanTxt);
    left.onclick = () => {
      if (typeof issue.startFrame === "number") {
        window.studioApi.seek(issue.startFrame);
      }
    };
    head.append(left);

    if (issue.fixable) {
      const fixBtn = document.createElement("button");
      fixBtn.className = "compact primary";
      fixBtn.textContent = "🔧 1クリック修正";
      fixBtn.onclick = async () => {
        const ok = await mutate("/api/qa/fix", { issueId: issue.id });
        if (ok) {
          window.studioApi.showToast(`🔧 QA修正（${issue.kind || issue.id}）を B に試着しました`);
        }
      };
      head.append(fixBtn);
    }

    const msg = document.createElement("div");
    msg.className = "muted";
    msg.textContent = issue.message || "";
    msg.style.cursor = "pointer";
    msg.onclick = () => {
      if (typeof issue.startFrame === "number") {
        window.studioApi.seek(issue.startFrame);
      }
    };
    item.append(head, msg);
    listEl.append(item);
  }
}

if (el("run-qa-heatmap")) {
  el("run-qa-heatmap").onclick = async () => {
    if (!meta) return;
    const btn = el("run-qa-heatmap");
    btn.disabled = true;
    try {
      const resp = await fetch("/api/qa/heatmap");
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      window.studioApi.setQaHeatmap?.(data);
      renderQaIssues(data);
      const count = Array.isArray(data.issues) ? data.issues.length : 0;
      window.studioApi.showToast(
        count ? `🌡️ 時間軸QA: ${count}件の指摘をタイムラインへ表示` : "🌡️ 時間軸QA: 問題なし",
      );
    } catch (err) {
      el("error").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  };
}

function renderTakesList(takes) {
  const listEl = el("takes-list");
  const statusEl = el("takes-status");
  if (!listEl) return;
  listEl.replaceChildren();
  const items = Array.isArray(takes) ? takes : [];
  if (!items.length) {
    if (statusEl) statusEl.textContent = "「🎲 3案テイク生成」で複数バリエーションを比較試着できます。";
    return;
  }
  if (statusEl) statusEl.textContent = `${items.length} 案のテイクを保持中（レイヤー選択で部分試着）`;

  const layerLabels = [
    ["camera", "カメラ"],
    ["look", "ルック"],
    ["fx", "特効"],
    ["shots", "カット割"],
  ];

  for (const take of items) {
    const card = document.createElement("div");
    card.className = "take-card";

    const head = document.createElement("div");
    head.className = "take-head";
    const title = document.createElement("strong");
    title.textContent = take.title || take.id;
    const score = document.createElement("span");
    score.className = "badge";
    const scoreVal = typeof take.score === "number" ? take.score.toFixed(2) : "—";
    score.textContent = `★ ${scoreVal}`;
    head.append(title, score);

    const layersWrap = document.createElement("div");
    layersWrap.className = "take-layers";
    const checkboxes = [];
    for (const [key, label] of layerLabels) {
      const lbl = document.createElement("label");
      lbl.style.display = "inline-flex";
      lbl.style.alignItems = "center";
      lbl.style.gap = "3px";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = key;
      cb.checked = true;
      checkboxes.push(cb);
      lbl.append(cb, document.createTextNode(label));
      layersWrap.append(lbl);
    }

    const actions = document.createElement("div");
    actions.style.display = "flex";
    actions.style.alignItems = "center";
    actions.style.justifyContent = "space-between";
    actions.style.gap = "6px";

    const advice = document.createElement("span");
    advice.className = "muted";
    advice.style.overflow = "hidden";
    advice.style.textOverflow = "ellipsis";
    advice.style.whiteSpace = "nowrap";
    advice.textContent = typeof take.advice === "string" ? take.advice : "";

    const tryBtn = document.createElement("button");
    tryBtn.className = "compact primary";
    tryBtn.textContent = "試着";
    tryBtn.onclick = async () => {
      if (!meta || editBusy) return;
      const layers = checkboxes.filter((c) => c.checked).map((c) => c.value);
      if (!layers.length) {
        window.studioApi.showToast("試着するレイヤーを1つ以上選択してください");
        return;
      }
      editBusy = true;
      try {
        const resp = await fetch(`/api/takes/${encodeURIComponent(take.id)}/try`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Studio-Token": meta.token,
          },
          body: JSON.stringify({ generation: meta.generation, layers }),
        });
        if (resp.status === 409) {
          const msg = await resp.text();
          window.studioApi.showToast("⚠ 台本が更新されたため再生成が必要です");
          el("error").textContent = msg;
          return;
        }
        if (!resp.ok) throw new Error(await resp.text());
        const metaResp = await fetch("/api/meta");
        await accept(await metaResp.json());
        await refreshEditor();
        window.studioApi.showToast(
          `🎲 「${take.title || take.id}」(${layers.join("/")}) を B に試着しました`,
        );
      } catch (err) {
        el("error").textContent = err.message;
      } finally {
        editBusy = false;
      }
    };
    actions.append(advice, tryBtn);

    card.append(head, layersWrap, actions);
    listEl.append(card);
  }
}

async function fetchTakesList() {
  if (!el("takes-list")) return;
  try {
    const resp = await fetch("/api/takes");
    if (!resp.ok) return;
    const data = await resp.json();
    renderTakesList(data.takes || []);
  } catch {
    // Ignore when backend route is not yet available
  }
}

if (el("generate-takes-btn")) {
  el("generate-takes-btn").onclick = async () => {
    if (!meta) return;
    const btn = el("generate-takes-btn");
    btn.disabled = true;
    try {
      window.studioApi.showToast("🎲 3案テイクを生成中…");
      const seed = Number(el("director-seed")?.value || 0);
      const res = await window.studioApi.post("/api/takes/generate", {
        count: 3,
        seed: Number.isFinite(seed) ? seed : 0,
        lockedShots: [...lockedDirectorShots],
      });
      renderTakesList(res?.takes || []);
      window.studioApi.showToast(`🎲 ${(res?.takes || []).length} 案のテイクを生成しました`);
    } catch (err) {
      el("error").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  };
}

async function renderPreferenceBadge() {
  const badge = el("pref-status");
  if (!badge) return;
  try {
    const resp = await fetch("/api/preferences");
    if (!resp.ok) return;
    const data = await resp.json();
    const pref = data?.preferences;
    if (!pref || !pref.count) {
      badge.hidden = true;
      return;
    }
    const rate = typeof pref.acceptRate === "number" ? `${Math.round(pref.acceptRate * 100)}%` : "";
    const topKind = Array.isArray(pref.preferredKinds) && pref.preferredKinds.length
      ? ` · ${pref.preferredKinds[0]}`
      : "";
    badge.textContent = `好み学習 ${pref.count}件${rate ? ` (${rate})` : ""}${topKind}`;
    badge.title = "decisions.jsonl から較正した Bradley-Terry 好み傾向";
    badge.hidden = false;
  } catch {
    badge.hidden = true;
  }
}

async function refreshPhase567Panels() {
  updateTemplateUi();
  await Promise.all([
    renderFacePresets(),
    renderFxPresets(),
    renderDanceCandidates(false),
    fetchTakesList(),
    renderPreferenceBadge(),
    refreshLayoutTargets(),
  ]);
}

// =========================================================================
// Phase C: Studio Layout Drag Mode (Node & Light Direct Drag Placement)
// =========================================================================
let layoutTargets = { nodes: [], lights: [] };
let layoutSelected = null; // { kind: "node", name } | { kind: "light", index, name }
let layoutDrag = null;
let layoutPreviewQueued = null;
let layoutPreviewInFlight = false;
let layoutPreviewSeq = 0;
let layoutKeyRDown = false;

window.addEventListener("keydown", (e) => {
  if (e.key === "r" || e.key === "R") layoutKeyRDown = true;
});
window.addEventListener("keyup", (e) => {
  if (e.key === "r" || e.key === "R") layoutKeyRDown = false;
});
window.addEventListener("blur", () => {
  layoutKeyRDown = false;
});

function cancelLayoutPreview() {
  layoutPreviewSeq += 1;
  layoutPreviewQueued = null;
  window.studioApi.endLivePreview?.();
}

function requestLayoutPreview(payload) {
  if (!meta || !payload || payload.gen !== meta.generation) return;
  layoutPreviewQueued = payload;
  if (!layoutPreviewInFlight) void drainLayoutPreview();
}

async function drainLayoutPreview() {
  if (layoutPreviewInFlight) return;
  layoutPreviewInFlight = true;
  try {
    while (layoutPreviewQueued) {
      const item = layoutPreviewQueued;
      layoutPreviewQueued = null;
      if (!meta || item.gen !== meta.generation) break;
      if (window.studioApi.getWanted() !== item.frame) break;
      const seq = layoutPreviewSeq;
      const body = { generation: item.gen, frame: item.frame };
      if (item.node !== undefined) body.node = item.node;
      if (item.light !== undefined) body.light = item.light;
      if (item.translation !== undefined) body.translation = item.translation;
      if (item.rotation !== undefined) body.rotation = item.rotation;
      if (item.position !== undefined) body.position = item.position;
      if (item.target !== undefined) body.target = item.target;
      try {
        const resp = await fetch("/api/node/preview", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Studio-Token": meta.token,
          },
          body: JSON.stringify(body),
        });
        if (!resp.ok) {
          if (resp.status === 409) break;
          continue;
        }
        const buf = await resp.arrayBuffer();
        if (seq !== layoutPreviewSeq || !meta || item.gen !== meta.generation) continue;
        if (window.studioApi.getWanted() !== item.frame) continue;
        const w = Number(resp.headers.get("X-Studio-Width") || 0);
        const h = Number(resp.headers.get("X-Studio-Height") || 0);
        const ms = Number(resp.headers.get("X-Studio-Ms") || NaN);
        window.studioApi.paintPreviewBytes?.(buf, w, h, ms);
      } catch {
        // Ignore transient preview errors during rapid drag
      }
    }
  } finally {
    layoutPreviewInFlight = false;
  }
}

function layoutTargetKey(sel) {
  if (!sel) return "";
  return sel.kind === "light" ? `light:${sel.index}` : `node:${sel.name}`;
}

function getSelectedLayoutEntry() {
  if (!layoutSelected) return null;
  if (layoutSelected.kind === "node") {
    return (layoutTargets.nodes || []).find((n) => n.name === layoutSelected.name) || null;
  }
  return (layoutTargets.lights || []).find((l) => l.index === layoutSelected.index) || null;
}

function updateLayoutReadout(overrideVec, modeLabel) {
  const box = el("layout-target-readout");
  if (!box) return;
  const entry = getSelectedLayoutEntry();
  if (!layoutSelected || !entry) {
    box.textContent = "上部バーの「📦 配置ドラッグ」をONにして画面上をクリック選択・ドラッグ";
    return;
  }
  const vec = overrideVec || (layoutSelected.kind === "node" ? entry.translation : entry.position) || [0, 0, 0];
  const label = layoutSelected.kind === "node" ? `ノード ${entry.name}` : `ライト ${entry.name}`;
  const suffix = modeLabel ? ` [${modeLabel}]` : "";
  box.textContent = `${label}${suffix}: X ${vec[0].toFixed(2)} / Y ${vec[1].toFixed(2)} / Z ${vec[2].toFixed(2)}`;
}

async function refreshLayoutTargets() {
  const select = el("layout-target-select");
  if (!select) return;
  try {
    const resp = await fetch("/api/layout/targets");
    if (!resp.ok) return;
    const data = await resp.json();
    layoutTargets = {
      nodes: Array.isArray(data.nodes) ? data.nodes : [],
      lights: Array.isArray(data.lights) ? data.lights : [],
    };
    const prevKey = layoutTargetKey(layoutSelected);
    select.innerHTML = '<option value="">（画面クリックまたは一覧から選択）</option>';
    for (const n of layoutTargets.nodes) {
      const opt = document.createElement("option");
      opt.value = `node:${n.name}`;
      opt.textContent = `📦 ${n.name} (${n.shape || n.kind})`;
      select.appendChild(opt);
    }
    for (const l of layoutTargets.lights) {
      const opt = document.createElement("option");
      opt.value = `light:${l.index}`;
      opt.textContent = `💡 ${l.name} (${l.type})`;
      select.appendChild(opt);
    }
    if (prevKey && [...select.options].some((o) => o.value === prevKey)) {
      select.value = prevKey;
    } else if (layoutTargets.nodes.length && !layoutSelected) {
      layoutSelected = { kind: "node", name: layoutTargets.nodes[0].name };
      select.value = layoutTargetKey(layoutSelected);
    } else if (prevKey) {
      layoutSelected = null;
    }
    updateLayoutReadout();
  } catch {
    // Ignore when backend route is unavailable
  }
}

function setLayoutMode(on) {
  const ld = el("layout-drag");
  const od = el("orbit-drag");
  const active = Boolean(on);
  if (ld) ld.checked = active;
  if (active) {
    if (od && od.checked) od.checked = false;
    window.studioApi.setWipeMode?.(false);
    if (vpB) {
      vpB.classList.remove("orbit-ready", "orbit-dragging");
      vpB.classList.add("layout-ready");
    }
    void refreshLayoutTargets();
  } else {
    cancelLayoutPreview();
    if (vpB) vpB.classList.remove("layout-ready", "layout-dragging");
  }
}

if (el("layout-drag")) {
  el("layout-drag").addEventListener("change", () => setLayoutMode(el("layout-drag").checked));
}
if (el("orbit-drag")) {
  el("orbit-drag").addEventListener("change", () => {
    if (el("orbit-drag").checked && el("layout-drag")?.checked) {
      setLayoutMode(false);
    }
  });
}
if (el("layout-target-select")) {
  el("layout-target-select").addEventListener("change", (e) => {
    const val = e.target.value;
    if (!val) {
      layoutSelected = null;
    } else if (val.startsWith("node:")) {
      layoutSelected = { kind: "node", name: val.slice(5) };
    } else if (val.startsWith("light:")) {
      const idx = Number(val.slice(6));
      const found = (layoutTargets.lights || []).find((l) => l.index === idx);
      layoutSelected = found ? { kind: "light", index: idx, name: found.name } : null;
    }
    updateLayoutReadout();
  });
}
if (el("layout-refresh-btn")) {
  el("layout-refresh-btn").onclick = () => void refreshLayoutTargets();
}

function getLayoutCameraBasis() {
  const info = getActiveOrbitCamera();
  if (!info || !Array.isArray(info.eye) || !Array.isArray(info.tgt)) {
    return { right: [1, 0, 0], forward: [0, 0, -1], dist: 3.5 };
  }
  const fx = info.tgt[0] - info.eye[0];
  const fz = info.tgt[2] - info.eye[2];
  const flen = Math.hypot(fx, fz);
  const forward = flen > 1e-5 ? [fx / flen, 0, fz / flen] : [0, 0, -1];
  // right = forward × up(0,1,0) = (-forward.z, 0, forward.x)
  const right = [-forward[2], 0, forward[0]];
  return { right, forward, dist: Math.max(1.0, Math.min(12.0, info.dist || 3.5)) };
}

function mulQuatY(angleRad, q) {
  const half = angleRad * 0.5;
  const sy = Math.sin(half);
  const cy = Math.cos(half);
  const [qx, qy, qz, qw] = q;
  // q_y = (0, sy, 0, cy); q_out = q_y * q
  const nx = cy * qx + sy * qz;
  const ny = cy * qy + sy * qw;
  const nz = cy * qz - sy * qx;
  const nw = cy * qw - sy * qy;
  const len = Math.hypot(nx, ny, nz, nw) || 1.0;
  return [
    +(nx / len).toFixed(5),
    +(ny / len).toFixed(5),
    +(nz / len).toFixed(5),
    +(nw / len).toFixed(5),
  ];
}

async function inspectAndSelectLayoutNode(clientX, clientY) {
  const cv = el("screen");
  if (!cv || !meta) return;
  const rect = cv.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const u = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  const v = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
  try {
    const resp = await fetch(`/api/inspect?frame=${wanted}&u=${u.toFixed(4)}&v=${v.toFixed(4)}`);
    if (!resp.ok) return;
    const data = await resp.json();
    const hitNode = data?.hit?.node;
    if (!hitNode) {
      window.studioApi.showToast("クリック位置に配置可能な3Dノードがありません");
      return;
    }
    await refreshLayoutTargets();
    const exists = (layoutTargets.nodes || []).some((n) => n.name === hitNode);
    if (!exists) return;
    layoutSelected = { kind: "node", name: hitNode };
    const sel = el("layout-target-select");
    if (sel) sel.value = `node:${hitNode}`;
    updateLayoutReadout();
    window.studioApi.showToast(`📦 選択: ${hitNode}`);
  } catch {
    // Ignore transient inspect errors
  }
}

if (vpB) {
  vpB.addEventListener("pointerdown", (e) => {
    if (!el("layout-drag")?.checked) return;
    if (window.studioApi.isWipeMode?.()) return;
    if (window.studioApi.isPickPointMode?.()) return;
    if (e.button !== 0) return;
    if (e.target.closest("#wipe-bar, button, input, select")) return;
    if (!meta) return;
    e.preventDefault();
    const entry = getSelectedLayoutEntry();
    const basis = getLayoutCameraBasis();
    layoutDrag = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
      gen: meta.generation,
      frame: wanted,
      selected: layoutSelected ? { ...layoutSelected } : null,
      origVec: entry
        ? [...(layoutSelected?.kind === "node" ? entry.translation : entry.position)]
        : null,
      origRot: entry && layoutSelected?.kind === "node" ? [...(entry.rotation || [0, 0, 0, 1])] : null,
      basis,
      mode: "xz",
      lastVec: null,
      lastRot: null,
    };
    sliderDragCount += 1;
    vpB.classList.add("layout-dragging");
    vpB.setPointerCapture(e.pointerId);
  });

  vpB.addEventListener("pointermove", (e) => {
    if (!layoutDrag || e.pointerId !== layoutDrag.pointerId) return;
    const dx = e.clientX - layoutDrag.startX;
    const dy = e.clientY - layoutDrag.startY;
    if (!layoutDrag.moved && Math.hypot(dx, dy) < 4) return;
    if (!layoutDrag.selected || !layoutDrag.origVec) return;
    layoutDrag.moved = true;

    const scale = layoutDrag.basis.dist * 0.0025;
    const isRotate = (layoutKeyRDown || e.shiftKey) && layoutDrag.selected.kind === "node";
    const isHeight = e.altKey && !isRotate;

    if (isRotate) {
      layoutDrag.mode = "rot";
      const angle = dx * 0.012;
      const nextRot = mulQuatY(angle, layoutDrag.origRot || [0, 0, 0, 1]);
      layoutDrag.lastRot = nextRot;
      layoutDrag.lastVec = null;
      requestLayoutPreview({
        gen: layoutDrag.gen,
        frame: layoutDrag.frame,
        node: layoutDrag.selected.name,
        rotation: nextRot,
      });
      const deg = ((angle * 180) / Math.PI).toFixed(1);
      updateLayoutReadout(layoutDrag.origVec, `Y回転 ${deg}°`);
      window.studioApi.showToast(`📦 ${layoutDrag.selected.name}: Y回転 ${deg}°`);
      return;
    }

    let nx = layoutDrag.origVec[0];
    let ny = layoutDrag.origVec[1];
    let nz = layoutDrag.origVec[2];
    if (isHeight) {
      layoutDrag.mode = "y";
      ny = +(layoutDrag.origVec[1] - dy * scale).toFixed(4);
    } else {
      layoutDrag.mode = "xz";
      const [rx, , rz] = layoutDrag.basis.right;
      const [fx, , fz] = layoutDrag.basis.forward;
      nx = +(layoutDrag.origVec[0] + dx * scale * rx - dy * scale * fx).toFixed(4);
      nz = +(layoutDrag.origVec[2] + dx * scale * rz - dy * scale * fz).toFixed(4);
    }
    const nextVec = [nx, ny, nz];
    layoutDrag.lastVec = nextVec;
    layoutDrag.lastRot = null;

    if (layoutDrag.selected.kind === "node") {
      requestLayoutPreview({
        gen: layoutDrag.gen,
        frame: layoutDrag.frame,
        node: layoutDrag.selected.name,
        translation: nextVec,
      });
    } else {
      requestLayoutPreview({
        gen: layoutDrag.gen,
        frame: layoutDrag.frame,
        light: layoutDrag.selected.index,
        position: nextVec,
      });
    }
    const label = isHeight ? "高さY" : "XZ移動";
    updateLayoutReadout(nextVec, label);
    window.studioApi.showToast(
      `${layoutDrag.selected.kind === "node" ? "📦" : "💡"} ${layoutDrag.selected.name} (${label}): [${nx.toFixed(2)}, ${ny.toFixed(2)}, ${nz.toFixed(2)}]`,
    );
  });

  const endLayoutDrag = (e) => {
    if (!layoutDrag || (e && e.pointerId !== layoutDrag.pointerId)) return;
    const finished = layoutDrag;
    layoutDrag = null;
    sliderDragCount = Math.max(0, sliderDragCount - 1);
    vpB.classList.remove("layout-dragging");

    if (!finished.moved && e && e.type === "pointerup") {
      void inspectAndSelectLayoutNode(e.clientX, e.clientY);
      return;
    }

    if (finished.moved && finished.selected) {
      cancelLayoutPreview();
      const doc = documentState?.document;
      const ops = [];
      if (finished.selected.kind === "node") {
        const nodeDoc = doc?.nodes?.[finished.selected.name];
        if (finished.lastRot) {
          const op = nodeDoc && "rotation" in nodeDoc ? "replace" : "add";
          ops.push({
            op,
            path: path(["nodes", finished.selected.name, "rotation"]),
            value: finished.lastRot,
          });
        } else if (finished.lastVec) {
          const op = nodeDoc && "translation" in nodeDoc ? "replace" : "add";
          ops.push({
            op,
            path: path(["nodes", finished.selected.name, "translation"]),
            value: finished.lastVec,
          });
        }
      } else if (finished.lastVec) {
        const lightDoc = doc?.lights?.[finished.selected.index];
        const op = lightDoc && "position" in lightDoc ? "replace" : "add";
        ops.push({
          op,
          path: path(["lights", String(finished.selected.index), "position"]),
          value: finished.lastVec,
        });
      }
      if (ops.length) {
        commitCameraOps(`layout:${layoutTargetKey(finished.selected)}`, ops);
      }
    }
  };
  vpB.addEventListener("pointerup", endLayoutDrag);
  vpB.addEventListener("pointercancel", endLayoutDrag);
}
