/* 撮影の5項目だけを編集し、保存前の差分と履歴を表示する。 */
"use strict";
el("editor").innerHTML =
  `<details open><summary>ライブ編集 · カメラ／ライト／表情／時刻／余白</summary>
<p class="muted">変更はBへ反映します。台本への書き込みは「台本に保存」で行います。</p>
<nav><label>対象 <select id="edit-target"></select></label><button id="current-camera">現在ショットのカメラ</button><button id="undo">戻す</button><button id="redo">進める</button><button id="save" class="primary">台本に保存</button><output id="dirty"></output></nav>
<div class="editing"><section id="fields"></section><section><strong>保存する差分</strong><pre id="diff">[]</pre></section></div>
<details><summary>JSON Pointerの差分を入力</summary><textarea id="patch" aria-label="JSON差分">[]</textarea><button id="apply-patch">差分を適用</button></details>
<p><button id="reload-source">外部台本を再読み込み（未保存の編集を破棄）</button></p></details>`;
let documentState = null,
  editBusy = false,
  editorEpoch = 0;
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
    title.style.cssText = "display:block;margin-bottom:5px;color:#afc1d8";
    row.append(title);
    const input = document.createElement(
      typeof current === "object" && !Array.isArray(current)
        ? "textarea"
        : "input",
    );
    input.value = JSON.stringify(current);
    input.setAttribute("aria-label", label);
    input.style.width = "100%";
    input.onchange = async () => {
      const value = parseValue(input.value);
      const operation =
        parts[0] === "light" && !doc.light
          ? { op: "add", path: "/light", value: { [parts[1]]: value } }
          : { op: exists ? "replace" : "add", path: path(parts), value };
      await mutate("/api/edit", {
        patch: [operation],
      });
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
      if (key === "target" && camera.targetNode && camera.target === undefined)
        continue;
      if (key === "motion" && camera.motion === undefined) continue;
      field(label, ["cameras", name, key], camera[key], fallback);
    }
    const hint = document.createElement("small");
    hint.textContent =
      "数値・ベクトル、既存の軌道キーを変更できます。ノード／ボーン追従先は台本の指定を使います。";
    target.append(hint);
  } else if (type === "light") {
    const value =
        name === "light" || at < 0 ? doc.light || {} : doc.lights[+name],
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
            ...(value.type === "spot"
              ? ["innerConeAngle", "outerConeAngle"]
              : []),
          ];
    for (const key of keys)
      if (value[key] !== undefined || key in defaults)
        field(key, [...base, key], value[key], defaults[key]);
  } else if (type === "expression") {
    const value = doc.nodes[name].expressions;
    if (value)
      for (const [key, weight] of Object.entries(value))
        field(
          key + " ウェイト／キー",
          ["nodes", name, "expressions", key],
          weight,
          0,
        );
    else
      field(
        "表情ウェイト（JSON、モデルの表情名を指定）",
        ["nodes", name, "expressions"],
        undefined,
        { happy: 0 },
      );
  } else if (type === "shot") {
    field(
      "開始（フレーム、例 120 ／拍、例 2:1）",
      ["shots", +name, "start"],
      doc.shots[+name].start,
      0,
    );
  } else if (type === "profile") {
    const value = doc.profiles[name];
    field(
      "被写体枠 [左,上,右,下]",
      ["profiles", name, "subjectArea"],
      value.subjectArea,
      [0.08, 0.06, 0.92, 0.85],
    );
    field(
      "字幕枠 [左,上,右,下]",
      ["profiles", name, "textArea"],
      value.textArea,
      [0.05, 0.79, 0.95, 0.95],
    );
    field(
      "字幕位置 [x,y]",
      ["profiles", name, "textPosition"],
      value.textPosition,
      [0.5, 0.88],
    );
  } else if (type === "track") {
    const value = doc.timeline.tracks[+name];
    const isCamera =
      /^\/(cameras|light|lights)\//.test(value.target) ||
      /^\/nodes\/[^/]+\/expressions\//.test(value.target);
    if (isCamera)
      field(
        "イベントの時刻・値（tはフレーム／秒／拍）",
        ["timeline", "tracks", +name, "keys"],
        value.keys,
        [],
      );
    else
      (value.keys || []).forEach((key, i) =>
        field(
          "キー " + i + " の時刻",
          ["timeline", "tracks", +name, "keys", i, "t"],
          key.t,
          0,
        ),
      );
  }
}
async function refreshEditor() {
  if (!meta) return;
  const token = ++editorEpoch,
    response = await fetch("/api/document"),
    state = await response.json();
  if (token !== editorEpoch || state.generation !== meta?.generation) return;
  documentState = state;
  const selected = el("edit-target").value;
  el("edit-target").replaceChildren(
    ...targetOptions(state.document).map(([id, text]) => new Option(text, id)),
  );
  if ([...el("edit-target").options].some((o) => o.value === selected))
    el("edit-target").value = selected;
  el("diff").textContent = JSON.stringify(state.patch, null, 2);
  el("dirty").textContent = state.dirty ? "未保存" : "保存済み";
  el("undo").disabled = !state.undo;
  el("redo").disabled = !state.redo;
  el("save").disabled = !state.dirty;
  fields();
}
async function mutate(endpoint, body) {
  if (editBusy) return;
  editBusy = true;
  for (const input of el("fields").querySelectorAll("input,textarea"))
    input.disabled = true;
  try {
    const state = await post(endpoint, body);
    if (state.savedPatch)
      el("error").textContent =
        "台本を保存しました。品質の最終確認には render → master-check を実行してください。";
    const response = await fetch("/api/meta");
    await accept(await response.json());
    await refreshEditor();
  } catch (error) {
    el("error").textContent = error.message;
    await refreshEditor();
  } finally {
    editBusy = false;
  }
}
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
