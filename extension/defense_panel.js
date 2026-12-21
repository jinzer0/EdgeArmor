import { generateDefense } from "./defense_client.js";

const input = document.getElementById("image-input");
const button = document.getElementById("protect-button");
const status = document.getElementById("defense-status");
const preview = document.getElementById("protected-preview");
const download = document.getElementById("protected-download");
const key = document.getElementById("defense-api-key");
let resultUrl = null;
let active = null;

function clearResult() {
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = null;
  preview.removeAttribute("src");
  preview.hidden = true;
  download.removeAttribute("href");
  download.hidden = true;
}

function resetDefense() {
  active?.abort();
  active = null;
  clearResult();
  button.disabled = !input.files?.length;
  status.textContent = "이미지를 선택한 뒤 보호 이미지 생성을 누르세요. 로컬 방어 서버가 필요합니다.";
}

input.addEventListener("change", resetDefense);
document.getElementById("reset-button").addEventListener("click", () => {
  resetDefense();
  button.disabled = true;
});
window.addEventListener("pagehide", () => { active?.abort(); clearResult(); });

button.addEventListener("click", async () => {
  const file = input.files?.[0];
  if (!file || active) return;
  const request = new AbortController();
  active = request;
  clearResult();
  button.disabled = true;
  status.textContent = "로컬 서버에서 이미지를 보호하고 있습니다. 첫 요청은 모델 로딩으로 오래 걸릴 수 있습니다.";
  try {
    const result = await generateDefense(file, { apiKey: key.value, signal: request.signal });
    // A file change/reset invalidates the previous request, including late responses.
    if (active !== request) return;
    resultUrl = URL.createObjectURL(result.blob);
    preview.src = resultUrl;
    preview.hidden = false;
    download.href = resultUrl;
    download.download = `${file.name.replace(/\.[^.]+$/, "") || "image"}.protected.png`;
    download.hidden = false;
    status.textContent = "보호 이미지가 생성되었습니다. 아래에서 PNG로 저장할 수 있습니다. 방어 효과는 이미지와 생성 모델에 따라 달라집니다.";
  } catch (error) {
    if (active === request) status.textContent = error.message || "이미지 보호에 실패했습니다.";
  } finally {
    if (active === request) {
      active = null;
      button.disabled = !input.files?.length;
    }
  }
});

resetDefense();
