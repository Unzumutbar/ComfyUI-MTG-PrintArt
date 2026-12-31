import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const make = (tag, css, props = {}) => {
    const e = Object.assign(document.createElement(tag), props);
    e.style.cssText = css;
    return e;
};
const BUTTON = "background:#333;color:#ddd;border:1px solid #555;border-radius:4px;padding:3px 9px;cursor:pointer;font:12px sans-serif";

// The side panel of ComfyUI sets the width of a widget to its own, and the box in the node would shrink to a narrow strip.
const keepWidth = (widget) => Object.defineProperty(widget, "width", { get: () => undefined, set() {}, configurable: true });

async function post(path, body) {
    const r = await api.fetchApi(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const answer = await r.json();
    if (!r.ok) throw new Error(answer.error || r.statusText);
    return answer;
}

// --- Choose a version ---------------------------------------------------------------------------

function chooser(node) {
    const box = make("div", "width:100%;height:100%;overflow-y:auto;background:#1b1b1f;color:#ddd;font:13px sans-serif;border-radius:4px");
    const picture = (d, file) => api.apiURL(`/view?filename=${encodeURIComponent(file)}&type=output&subfolder=${encodeURIComponent("MTG_drafts/" + d.id)}`);

    async function refresh() {
        const drafts = await (await api.fetchApi("/mtg/drafts")).json();
        box.replaceChildren();
        if (!drafts.length) {
            box.append(make("div", "padding:14px;color:#999;line-height:1.5", { textContent:
                "The versions to choose from appear here. Set \"choose\" in SETTINGS to \"on\", then press Run. Works for single cards and card lists." }));
        }
        for (const d of drafts) {
            const head = make("div", "display:flex;align-items:center;gap:8px;padding:8px 8px 4px");
            head.append(make("b", "flex:1", { textContent: d.title }));
            const remove = make("button", BUTTON, { textContent: "remove", title: "Delete these drafts. Saved cards stay." });
            remove.onclick = async () => {
                if (!d.picked.length && !confirm(`Delete the drafts of ${d.title}? None of them was chosen yet.`)) return;
                try { await post("/mtg/remove_draft", { id: d.id }); } catch (e) { alert(e.message); }
                refresh();
            };
            head.append(remove);
            const row = make("div", "display:grid;grid-template-columns:repeat(4,1fr);gap:6px;padding:0 8px 10px;border-bottom:1px solid #333");
            d.files.forEach((file, i) => {
                const picked = d.picked.includes(i + 1);
                const cell = make("div", "position:relative");
                const im = make("img", `width:100%;display:block;cursor:pointer;border-radius:4px;box-sizing:border-box;border:3px solid ${picked ? "#5c5" : "transparent"}`,
                    { src: picture(d, file) + "&preview=webp;80", loading: "lazy", title: "Click: upscale and save this version" });
                im.onclick = async () => {
                    if (picked && !confirm("This version was already chosen. Upscale and save it again?")) return;
                    im.style.borderColor = "#fb3";
                    try { await post("/mtg/pick", { id: d.id, n: i + 1, client_id: api.clientId }); } catch (e) { alert(e.message); }
                    refresh();
                };
                const zoom = make("button", BUTTON + ";position:absolute;right:6px;top:6px;opacity:.85", { textContent: "large", title: "Show it large in a new tab" });
                zoom.onclick = () => window.open(picture(d, file), "_blank");
                cell.append(im, zoom);
                if (picked) cell.append(make("div", "position:absolute;left:6px;bottom:6px;background:#2a2;color:#fff;border-radius:4px;padding:1px 6px", { textContent: "chosen" }));
                row.append(cell);
            });
            box.append(head, row);
        }
    }

    keepWidth(node.addDOMWidget("versions", "mtg_versions", box, { serialize: false, hideOnZoom: false, getMinHeight: () => 200 })).serialize = false;
    api.addEventListener("executed", (e) => { if (e.detail?.output?.draft) refresh(); });
    api.addEventListener("reconnected", refresh);
    refresh();
}

// --- Paint over a spot --------------------------------------------------------------------------

function painter(node) {
    const name = node.widgets.find((w) => w.name === "picture");
    const index = node.widgets.findIndex((w) => w.name === "strokes");
    node.widgets.splice(index, 1);
    let strokes = [], current = null, image = null, shown = null, radius = 0.02;

    const box = make("div", "width:100%;height:100%;display:flex;flex-direction:column;gap:6px;background:#1b1b1f;color:#ddd;font:12px sans-serif;border-radius:4px;padding:6px;box-sizing:border-box");
    const bar = make("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap");
    const show = make("button", BUTTON, { textContent: "show picture" });
    const undo = make("button", BUTTON, { textContent: "undo" });
    const clear = make("button", BUTTON, { textContent: "clear" });
    const size = make("input", "flex:1;min-width:70px", { type: "range", min: 4, max: 120, value: 20, title: "Brush size" });
    const info = make("span", "color:#999", { textContent: "" });
    const stage = make("div", "flex:1;min-height:0;display:flex;justify-content:center;align-items:flex-start;overflow:hidden");
    const canvas = make("canvas", "max-width:100%;max-height:100%;cursor:crosshair;touch-action:none");
    bar.append(show, undo, clear, make("span", "", { textContent: "brush" }), size, info);
    stage.append(canvas);
    box.append(bar, stage);

    function draw(cursor) {
        const c = canvas.getContext("2d");
        if (!image) { c.clearRect(0, 0, canvas.width, canvas.height); return; }
        const w = canvas.width;
        c.drawImage(image, 0, 0);
        const layer = document.createElement("canvas");
        layer.width = w; layer.height = canvas.height;
        const l = layer.getContext("2d");
        l.strokeStyle = l.fillStyle = "#ff2020";
        l.lineCap = l.lineJoin = "round";
        for (const s of strokes) {
            l.lineWidth = 2 * s.r * w;
            l.beginPath();
            s.p.forEach(([x, y], i) => (i ? l.lineTo(x * w, y * w) : l.moveTo(x * w, y * w)));
            if (s.p.length === 1) l.lineTo(s.p[0][0] * w + 0.01, s.p[0][1] * w);
            l.stroke();
        }
        c.globalAlpha = 0.5; c.drawImage(layer, 0, 0); c.globalAlpha = 1;
        if (cursor) {
            c.strokeStyle = "#fff"; c.lineWidth = 2;
            c.beginPath(); c.arc(cursor[0] * w, cursor[1] * w, radius * w, 0, 7); c.stroke();
        }
    }
    async function load(keep) {
        const wanted = name.value.trim();
        if (!wanted) { info.textContent = "Enter a card name or drop a picture."; return; }
        if (!keep && wanted !== shown) strokes = [];
        const r = await api.fetchApi("/mtg/picture?name=" + encodeURIComponent(wanted));
        if (!r.ok) { image = null; shown = null; draw(); info.textContent = (await r.json()).error; return; }
        image = await createImageBitmap(await r.blob());
        shown = wanted;
        canvas.width = image.width; canvas.height = image.height;
        info.textContent = r.headers.get("X-File") + ": paint over the spot";
        draw();
    }
    // The picture is scaled by the graph zoom, so positions come from the size on the screen.
    const at = (e) => {
        const b = canvas.getBoundingClientRect(), k = 1 / b.width;
        return [+((e.clientX - b.left) * k).toFixed(4), +((e.clientY - b.top) * k).toFixed(4)];
    };
    canvas.onpointerdown = (e) => {
        if (!image || e.button) return;
        e.stopPropagation(); e.preventDefault();
        try { canvas.setPointerCapture(e.pointerId); } catch { /* not a real pointer */ }
        current = { r: radius, p: [at(e)] };
        strokes.push(current);
        draw(at(e));
    };
    canvas.onpointermove = (e) => { if (current) { e.stopPropagation(); current.p.push(at(e)); } draw(at(e)); };
    canvas.onpointerup = canvas.onpointercancel = () => { current = null; draw(); };
    canvas.onpointerleave = () => draw();
    size.oninput = () => { radius = size.value / 1000; };
    undo.onclick = () => { strokes.pop(); draw(); };
    clear.onclick = () => { strokes = []; draw(); };
    show.onclick = () => load(false);
    const before = name.callback;
    name.callback = function () { const r = before?.apply(this, arguments); if (name.value.trim() !== shown) load(false); return r; };

    const widget = node.addDOMWidget("strokes", "mtg_painter", box, {
        hideOnZoom: false, getMinHeight: () => 300,
        getValue: () => JSON.stringify(strokes),
        setValue: (v) => { try { strokes = JSON.parse(v || "[]"); } catch { strokes = []; } draw(); },
    });
    keepWidth(widget);
    const configured = node.onConfigure;
    node.onConfigure = function () { configured?.apply(this, arguments); if (name.value.trim()) load(true); };
    node.onDragOver = (e) => !!e.dataTransfer?.types?.includes("Files");
    node.onDragDrop = (e) => {
        const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
        if (!file) return false;
        const body = new FormData();
        body.append("image", file); body.append("subfolder", "mtg_post");
        api.fetchApi("/upload/image", { method: "POST", body }).then(async (r) => {
            if (!r.ok) return alert("Could not upload the picture: " + r.statusText);
            name.value = (await r.json()).name;
            load(false);
        });
        return true;
    };
    return widget;
}

// --- Copy the card list of the check ------------------------------------------------------------

function copyList(node) {
    let list = "";
    const button = node.addWidget("button", "copy card list", null, async () => {
        if (!list) return alert("Run the check first. If it is empty after that, there is nothing to make again from the web.");
        await navigator.clipboard.writeText(list);
        button.label = "copied"; app.graph.setDirtyCanvas(true, true);
        setTimeout(() => { button.label = "copy card list"; app.graph.setDirtyCanvas(true, true); }, 1500);
    }, { serialize: false });
    button.serialize = false;
    const done = node.onExecuted;
    node.onExecuted = function (output) { done?.apply(this, arguments); list = output?.text?.join("\n") ?? ""; };
}

app.registerExtension({
    name: "MTGPrintArt.ChooseRepair",
    setup() {
        // Here and not in the node, otherwise every open workflow sends its own message.
        api.addEventListener("executed", (e) => {
            if (e.detail?.output?.draft) app.extensionManager?.toast?.add({ severity: "info", summary: "Versions are ready", life: 12000,
                detail: "Click the best one in the box \"Choose a version\". Only that one is upscaled and saved." });
        });
    },
    nodeCreated(node) {
        if (node.comfyClass === "MTGChooseVersion") chooser(node);
        if (node.comfyClass === "MTGRepairPicture") painter(node);
        if (node.comfyClass === "MTGCheckCards") copyList(node);
    },
});
