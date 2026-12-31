import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// "choose pictures" button and drag and drop of several files for the MTG Post Pictures node.
async function addPictures(node, files) {
    const lines = [];
    for (const file of files) {
        if (!file.type.startsWith("image/")) continue;
        const body = new FormData();
        body.append("image", file);
        body.append("subfolder", "mtg_post");
        const r = await api.fetchApi("/upload/image", { method: "POST", body });
        if (!r.ok) { alert(`Could not upload ${file.name}: ${r.statusText}`); continue; }
        lines.push((await r.json()).name);
    }
    const list = node.widgets.find((w) => w.name === "pictures");
    const old = list.value.split("\n").map((l) => l.trim()).filter(Boolean);
    list.value = [...old, ...lines.filter((l) => !old.includes(l))].join("\n");
    app.graph.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "MTGPrintArt.PostPictures",
    nodeCreated(node) {
        if (node.comfyClass !== "MTGPostPictures") return;
        const button = node.addWidget("button", "choose pictures ...", null, () => {
            const input = document.createElement("input");
            Object.assign(input, { type: "file", multiple: true, accept: "image/*" });
            input.onchange = () => addPictures(node, [...input.files]);
            input.click();
        }, { serialize: false });
        button.serialize = false;
        node.onDragOver = (e) => !!e.dataTransfer?.types?.includes("Files");
        node.onDragDrop = (e) => { addPictures(node, [...e.dataTransfer.files]); return true; };
    },
});
