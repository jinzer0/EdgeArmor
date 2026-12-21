import test from "node:test";
import assert from "node:assert/strict";

class Element {
  constructor() { this.listeners = new Map(); this.hidden = true; this.files = []; this.value = ""; }
  addEventListener(name, handler) { this.listeners.set(name, handler); }
  removeAttribute(name) { this[name] = ""; }
  dispatch(name) { return this.listeners.get(name)?.(); }
}
const elements = new Map();
for (const name of ["image-input", "protect-button", "defense-status", "protected-preview", "protected-download", "defense-api-key", "reset-button"]) elements.set(name, new Element());
globalThis.document = { getElementById: id => elements.get(id) };
globalThis.window = new Element();
let nextUrl = 0;
const revoked = [];
URL.createObjectURL = () => `blob:test-${nextUrl++}`;
URL.revokeObjectURL = url => revoked.push(url);
await import("../extension/defense_panel.js");
const image = elements.get("image-input");
const button = elements.get("protect-button");
const preview = elements.get("protected-preview");
const download = elements.get("protected-download");
const png = Buffer.from([137,80,78,71,13,10,26,10,0]).toString("base64");
const reply = () => Response.json({status:"success",media_type:"image/png",image_base64:png});
function choose() {
  image.files = [new File(["input"],"portrait.jpg",{type:"image/jpeg"})];
  image.dispatch("change");
}

test("selected image enables protection and result can be downloaded", async () => {
  choose();
  assert.equal(button.disabled, false);
  globalThis.fetch = async () => reply();
  await button.dispatch("click");
  assert.equal(preview.hidden, false);
  assert.equal(download.hidden, false);
  assert.equal(download.download, "portrait.protected.png");
  assert.equal(preview.src, download.href);
  const old = download.href;
  image.dispatch("change");
  assert.equal(download.hidden, true);
  assert.ok(revoked.includes(old));
});

test("late response after file change cannot overwrite current image state", async () => {
  choose();
  let finish;
  globalThis.fetch = () => new Promise(resolve => { finish = resolve; });
  const pending = button.dispatch("click");
  // Allow file.arrayBuffer() to resolve before resetting the selection.
  await new Promise(resolve => setImmediate(resolve));
  image.dispatch("change");
  finish(reply());
  await pending;
  assert.equal(preview.hidden, true);
  assert.equal(download.hidden, true);
  assert.equal(button.disabled, false);
});

test("reset clears download and disables protection", async () => {
  choose();
  globalThis.fetch = async () => reply();
  await button.dispatch("click");
  elements.get("reset-button").dispatch("click");
  assert.equal(button.disabled, true);
  assert.equal(preview.hidden, true);
  assert.equal(download.href, "");
});
