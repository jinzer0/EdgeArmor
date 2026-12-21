import test from "node:test";
import assert from "node:assert/strict";
import { generateDefense, DEFENSE_URL } from "../extension/defense_client.js";

const png = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, 0]);
const file = new Blob([png], { type: "image/png" });
const success = () => Response.json({ status: "success", media_type: "image/png", image_base64: Buffer.from(png).toString("base64") });

test("sends selected image to loopback with optional key and returns PNG", async () => {
  const result = await generateDefense(file, {apiKey:" key ", fetchImpl:async (url, options) => {
    assert.equal(url, DEFENSE_URL);
    assert.equal(options.headers["X-API-Key"], "key");
    assert.equal(options.method, "POST");
    assert.deepEqual(Buffer.from(JSON.parse(options.body).image_base64, "base64"), Buffer.from(png));
    return success();
  }});
  assert.equal(result.blob.type, "image/png");
  assert.deepEqual(new Uint8Array(await result.blob.arrayBuffer()), png);
});

test("rejects empty/oversized inputs before sending", async () => {
  const fetchImpl = () => assert.fail("must not send");
  await assert.rejects(generateDefense(new Blob([]), {fetchImpl}), /10MB/);
  await assert.rejects(generateDefense({size:10*1024*1024+1}, {fetchImpl}), /10MB/);
});

test("shows model readiness errors and rejects non-image replies", async () => {
  await assert.rejects(generateDefense(file, {fetchImpl:async()=>Response.json({detail:"모델 없음"},{status:503})}), /모델 없음/);
  await assert.rejects(generateDefense(file, {fetchImpl:async()=>Response.json({status:"success",media_type:"text/html",image_base64:""})}), /응답/);
  await assert.rejects(generateDefense(file, {fetchImpl:async()=>Response.json({status:"success",media_type:"image/png",image_base64:btoa("invalid")})}), /PNG/);
});

test("timeout aborts the request", async () => {
  await assert.rejects(generateDefense(file, {timeoutMs:5, fetchImpl:(_, options)=>new Promise((resolve,reject)=>{
    options.signal.addEventListener("abort",()=>reject(new DOMException("Aborted","AbortError")));
  })}), /취소/);
});
